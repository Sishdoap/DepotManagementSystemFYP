"""Helpers for working with the collaborator's depot CCTV footage.

The footage is a set of simultaneous recordings, one file per camera. Two
naming schemes exist:

    vlc-record-2026-08-12-09h15m42s-rtsp___175.138.143.18_558_Streaming_Channels_101-.mp4
        the 12 Aug hour, recorded by the collaborator with VLC; the number
        before "_Streaming" is the camera's RTSP port
    cam558_2026-11-13_09-00-02.mkv
        our own recordings of the live streams (scripts/record_streams.py),
        one folder per hour

Either way the date/time in the name is when the recording started and the
RTSP port is used as the camera id. `find_recordings` collects one folder
of simultaneous recordings for the pipeline scripts.

This module stays free of model code so it can be unit-tested; detection
itself lives in scripts/scan_trucks.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import datetime, time, timedelta
from pathlib import Path
from statistics import median
from typing import Iterable, Optional

from .frame_rate import rate_of, scaled_count


_VLC_NAME_RE = re.compile(
    r"vlc-record-(\d{4})-(\d{2})-(\d{2})-(\d{2})h(\d{2})m(\d{2})s-rtsp_+[\d.]+_(\d+)_"
)
_CAM_NAME_RE = re.compile(r"^cam(\d+)_(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})\.\w+$")
VIDEO_SUFFIXES = (".mp4", ".mkv")


@dataclass(frozen=True)
class RecordingInfo:
    """Camera id and recording start time parsed from a recording filename."""
    camera: str               # RTSP port, e.g. "558"
    started_at: datetime      # wall-clock time of the first frame


def parse_recording_name(name: str) -> Optional[RecordingInfo]:
    """Parse a VLC or own recording filename; None if it matches neither."""
    name = Path(name).name
    if m := _VLC_NAME_RE.search(name):
        y, mo, d, h, mi, s, port = m.groups()
    elif m := _CAM_NAME_RE.match(name):
        port, y, mo, d, h, mi, s = m.groups()
    else:
        return None
    return RecordingInfo(port, datetime(int(y), int(mo), int(d), int(h), int(mi), int(s)))


def find_recordings(videos_dir) -> dict[str, Path]:
    """{camera: video file} for one folder of simultaneous recordings.

    Takes .mp4 and .mkv files whose names parse. A camera with two files
    (our recorder starts a new file after a dropped connection) is an error
    rather than a silent pick: the pipeline treats each file as the whole
    period, so the caller must choose.
    """
    found: dict[str, list[Path]] = {}
    for p in sorted(Path(videos_dir).expanduser().iterdir()):
        if p.suffix.lower() in VIDEO_SUFFIXES and (info := parse_recording_name(p.name)):
            found.setdefault(info.camera, []).append(p)
    dup = {cam: ps for cam, ps in found.items() if len(ps) > 1}
    if dup:
        detail = "; ".join(f"{cam}: {', '.join(p.name for p in ps)}" for cam, ps in sorted(dup.items()))
        raise ValueError(f"more than one recording per camera in {videos_dir} ({detail})")
    return {cam: ps[0] for cam, ps in found.items()}


@dataclass(frozen=True)
class Detection:
    """One vehicle detection in one sampled frame."""
    t: float                  # seconds from the start of the video
    frame: int                # frame index in the video
    label: str                # detector class, e.g. "truck"
    conf: float
    box: tuple[float, float, float, float]   # x1, y1, x2, y2 in full-frame pixels
    track_id: Optional[int] = None           # tracker id; None for untracked scans

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2

    @property
    def longest_side(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(x2 - x1, y2 - y1)


@dataclass
class TruckPass:
    """A run of sampled frames in which a truck is visible on one camera."""
    detections: list[Detection] = field(default_factory=list)

    @property
    def start(self) -> float:
        return self.detections[0].t

    @property
    def end(self) -> float:
        return self.detections[-1].t

    @property
    def best(self) -> Detection:
        """The detection where the truck appears largest (best for reading text)."""
        return max(self.detections, key=lambda d: (d.area, d.conf))


def group_into_passes(
    detections: Iterable[Detection],
    *,
    max_gap_seconds: float = 5.0,
    min_detections: int = 2,
) -> list[TruckPass]:
    """Group per-frame detections from one camera into truck passes.

    Detections are sorted by time; a new pass starts whenever more than
    `max_gap_seconds` pass without a detection. This assumes one truck in
    view at a time, which holds at a single-lane gate. Passes with fewer
    than `min_detections` sampled frames are dropped as likely false
    positives (e.g. one frame where a parked van looks like a truck).
    """
    passes: list[TruckPass] = []
    current: Optional[TruckPass] = None
    for det in sorted(detections, key=lambda d: d.t):
        if current is None or det.t - current.end > max_gap_seconds:
            current = TruckPass()
            passes.append(current)
        current.detections.append(det)
    return [p for p in passes if len(p.detections) >= min_detections]


def group_by_track(detections: Iterable[Detection]) -> list[TruckPass]:
    """One pass per tracker id, sorted by start time.

    Replaces gap-based grouping for tracked scans: two trucks in view at
    once, or following each other closely, keep separate ids.
    Untracked detections (track_id None) are ignored.
    """
    by_id: dict[int, TruckPass] = {}
    for det in sorted(detections, key=lambda d: d.t):
        if det.track_id is not None:
            by_id.setdefault(det.track_id, TruckPass()).detections.append(det)
    return sorted(by_id.values(), key=lambda p: p.start)


def in_entry_lane_now(det: Detection, config: "CameraConfig") -> bool:
    """Is this one box a vehicle in the entry lane, near and big enough to be counted?

    The lane, size and nearness limits of `pass_rejections` for a single
    frame, used to choose the boxes drawn on the camera previews: without it
    every parked car behind the lane is boxed. Display only.
    """
    return (config.in_lane(det) and det.longest_side >= config.min_box_px
            and (config.min_bottom_px is None or det.box[3] >= config.min_bottom_px))


def entry_progress(detections: list[Detection], config: "CameraConfig", ends: int = 3) -> float:
    """Pixels the box centre advances in the entry direction (negative = the other way).

    Median of the first and of the last `ends` boxes, so one jumping box at
    either end of the track is not taken for movement. On a faster camera
    (`config.rate`) more boxes are used, covering the same time.
    """
    ends = scaled_count(ends, config.rate)
    axis, sign = DIRECTIONS[config.direction]
    pos = [d.center[axis] for d in detections]
    k = min(ends, max(1, len(pos) // 2))
    return sign * (median(pos[-k:]) - median(pos[:k]))


def pass_rejections(
    p: TruckPass,
    config: "CameraConfig",
    *,
    min_lane_fraction: float = 0.5,
) -> list[str]:
    """Every reason this pass is not a truck in the camera's entry lane; [] if it is.

    A pass is kept when it has `config.min_detections` sampled frames
    (flickers fail this), its largest box reaches `config.min_box_px` (far-
    away vehicles fail this), and at least `min_lane_fraction` of its box
    centres are inside the lane polygon (parked trucks, the outbound lane
    and yard traffic fail this).
    """
    reasons = []
    n = len(p.detections)
    if n < config.min_detections:
        reasons.append(f"only {n} frames (< {config.min_detections})")
    biggest = max(d.longest_side for d in p.detections)
    if biggest < config.min_box_px:
        reasons.append(f"small: largest box side {biggest:.0f} px (< {config.min_box_px:.0f})")
    in_lane = sum(config.in_lane(d) for d in p.detections) / n
    if in_lane < min_lane_fraction:
        reasons.append(f"outside entry lane ({in_lane:.0%} of box centres inside)")
    if config.min_bottom_px is not None:
        lowest = max(d.box[3] for d in p.detections)
        if lowest < config.min_bottom_px:
            reasons.append(f"far: lowest box edge {lowest:.0f} px (< {config.min_bottom_px:.0f})")
    (x0, y0), (x1, y1) = p.detections[0].center, p.detections[-1].center
    if config.direction is not None:
        axis, sign = DIRECTIONS[config.direction]
        progress = sign * ((x1 - x0, y1 - y0)[axis])
        if progress < -config.max_wrong_way_px:
            reasons.append(f"moves the wrong way ({-progress:.0f} px against {config.direction})")
    if config.stationary_s is not None:
        moved = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        if p.end - p.start >= config.stationary_s and moved < config.stationary_px:
            reasons.append(f"stationary ({p.end - p.start:.0f} s, moved {moved:.0f} px)")
    return reasons


def keep_entry_lane_passes(
    passes: Iterable[TruckPass],
    config: "CameraConfig",
    *,
    min_lane_fraction: float = 0.5,
) -> list[TruckPass]:
    """Drop passes that are not trucks in this camera's entry lane (see pass_rejections)."""
    return [p for p in passes
            if not pass_rejections(p, config, min_lane_fraction=min_lane_fraction)]


def load_tracks_csv(path) -> dict[str, list[Detection]]:
    """Read scripts/track_trucks.py output into {camera id: [Detection, ...]}."""
    import csv

    by_camera: dict[str, list[Detection]] = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            by_camera.setdefault(r["camera"], []).append(Detection(
                t=float(r["t"]), frame=int(r["frame"]), label=r["label"], conf=float(r["conf"]),
                box=tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2")),
                track_id=int(r["track_id"]),
            ))
    return by_camera


class TrackWriter:
    """Writes tracked detections as they come, in the format load_tracks_csv reads.

    With the tracks saved, event rules can be changed and checked in seconds
    instead of decoding the hour again. Holds no plates or images.
    """
    FIELDS = ("camera", "track_id", "t", "frame", "label", "conf", "x1", "y1", "x2", "y2")

    def __init__(self, path):
        import csv

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._file = open(path, "w", newline="")
        self._csv = csv.writer(self._file)
        self._csv.writerow(self.FIELDS)

    def write(self, camera: str, detections: Iterable[Detection]) -> None:
        for d in detections:
            if d.track_id is not None:
                self._csv.writerow([camera, d.track_id, round(d.t, 3), d.frame, d.label,
                                    round(d.conf, 3), *(round(v, 1) for v in d.box)])

    def close(self) -> None:
        self._file.close()


def crop_box(frame, box, pad_frac: float = 0.10):
    """The detection box cut from a frame (numpy image), padded by `pad_frac` per side.

    Returns (crop, (x0, y0)) with the crop's top-left corner in the frame,
    so positions inside the crop can be related back to the box.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad_frac, (y2 - y1) * pad_frac
    x0, y0 = max(0, int(x1 - px)), max(0, int(y1 - py))
    return frame[y0:min(h, int(y2 + py)), x0:min(w, int(x2 + px))], (x0, y0)


def wall_clock(info: RecordingInfo, seconds: float, offset_seconds: float = 0.0) -> datetime:
    """Wall-clock time of a moment `seconds` into the recording.

    `offset_seconds` corrects the filename start time (when VLC began
    recording) to the time actually shown in the video; see
    CameraConfig.clock_offsets.
    """
    return info.started_at + timedelta(seconds=seconds + offset_seconds)


# The cameras burn "MM-DD-YYYY Day HH:MM:SS" into the top-left corner, e.g.
# "08-12-2026 Wed 09:22:10" on 12 Aug 2026. Only the time is used: the date
# comes from the filename, and OCR often merges or drops the separators.
_OVERLAY_TIME_RE = re.compile(r"(\d{2})[:.;](\d{2})[:.;](\d{2})(?!\d)")


def parse_overlay_time(text: str) -> Optional[time]:
    """Time of day from OCR of the burned-in clock; None if not found."""
    m = _OVERLAY_TIME_RE.search(text.replace(" ", ""))
    if not m:
        return None
    h, mi, s = (int(g) for g in m.groups())
    if h > 23 or mi > 59 or s > 59:
        return None
    return time(h, mi, s)

# --- Camera configuration -------------------------------------------------

# In the order a truck meets them; src.events.camera_chain sorts by this.
CAMERA_ROLES = ("cab", "side", "codes", "backup", "ignore")


@dataclass(frozen=True)
class CameraConfig:
    """How one camera is used by the event extractor (config/cameras.yaml).

    role           "cab" (cab front: make, plate, fleet number), "side"
                   (close side view: side code, size/type, vehicle type,
                   rear plate as the truck leaves), "codes" (container
                   doors/roof: ISO 6346 code, size/type), "backup" (second
                   view of the codes), or "ignore".
    lane           polygon (full-frame pixels) around the entry lane. A
                   track counts only if most of its box centres fall inside,
                   which drops parked vehicles, the outbound lane and yard
                   traffic.
    min_box_px     a track is kept only if its largest box has a side at
                   least this long; small boxes are vehicles far away.
    min_detections a track needs this many sampled frames. 559 sees trucks
                   only briefly and close up, so it needs a lower value
                   (with a higher min_box_px) than the other cameras.
    direction      how entry trucks move across the image: "+x", "-x",
                   "+y" or "-y" (None = no check). A track whose box centre
                   moves more than `max_wrong_way_px` the other way is an
                   outbound truck. Needed on the side cameras, where the
                   outbound lane is as close as the entry lane.
    min_bottom_px  a track must have at least one box whose bottom edge
                   reaches this y (None = no check). On a side view the
                   bottom edge is where the wheels meet the ground, so it
                   says how far away the vehicle is: entry trucks in the
                   near lane reach >= 1364 px on 557/560, trucks in the
                   background beyond the barrier never pass ~1050 px.
    stationary_s / stationary_px
                   a track lasting at least `stationary_s` seconds whose
                   centre moves less than `stationary_px` is a parked
                   vehicle (None = no check).
    moved_px       how far a pass on this camera must advance in the entry
                   direction to show that the vehicle drove through (None =
                   this camera gives no evidence). Used per event, not per
                   pass: see src.events.drop_unmoved.
    leaving_px     a track in the entry lane that goes this far against the
                   entry direction shows a vehicle driving out through it
                   (None = no evidence from this camera). Only for cameras
                   looking down on the lane; see src.events.drop_leaving.
    light_max_height_px
                   on a side view, a vehicle whose box never gets this tall
                   is a light vehicle, not a truck (None = no check); see
                   src.vehicle_type.apply_height.
    anchor         "start" or "end": which end of a pass is compared with
                   the head camera when events are assembled. Side cameras
                   see a truck while it waits at the edge of the frame,
                   sometimes a minute before it reaches the barrier, so
                   their passes are matched by when they end.
    merge_gap_s    per-camera override of the assembly merge gap (None =
                   the default); see src.events.assemble_events.
    opens_events   False if an unmatched pass on this camera must be
                   dropped rather than open an event of its own (side
                   cameras).
    rate           how much faster than 4 fps the camera is sampled; set by
                   `at_frame_rate`, not in cameras.yaml.
    clock_offsets  seconds added to the filename start time so that video
                   time matches the clock burned into the frame, as a step
                   function: ((from video second, offset), ...), sorted.
                   A step function rather than offset + drift because the
                   measured offsets are flat except for one jump, when the
                   streams dropped frames (scripts/measure_clock_offsets.py).
    """
    camera: str
    role: str
    lane: tuple[tuple[float, float], ...] = ()
    min_box_px: float = 0.0
    min_detections: int = 3
    direction: Optional[str] = None
    max_wrong_way_px: float = 400.0
    min_bottom_px: Optional[float] = None
    stationary_s: Optional[float] = None
    stationary_px: float = 300.0
    moved_px: Optional[float] = None
    leaving_px: Optional[float] = None
    light_max_height_px: Optional[float] = None
    anchor: str = "start"
    merge_gap_s: Optional[float] = None
    opens_events: bool = True
    clock_offsets: tuple[tuple[float, float], ...] = ((0.0, 0.0),)
    rate: float = 1.0          # sampling rate relative to 4 fps (see at_frame_rate)

    def offset_at(self, seconds: float) -> float:
        """Clock offset in force `seconds` into the video."""
        offset = self.clock_offsets[0][1]
        for start, value in self.clock_offsets:
            if seconds >= start:
                offset = value
        return offset

    def in_lane(self, det: "Detection") -> bool:
        """Is the centre of the detection's box inside the entry lane?"""
        return point_in_polygon(*det.center, self.lane)


CLOCK_OFFSETS_FILE = "clock_offsets.yaml"


def at_frame_rate(config: CameraConfig, sample_every: int) -> CameraConfig:
    """`config` for a camera sampled every Nth frame: frame counts keep their duration."""
    rate = rate_of(sample_every)
    return replace(config, rate=rate, min_detections=scaled_count(config.min_detections, rate))


def _has_own_recordings(videos_dir) -> bool:
    """Does the folder hold files of our recorder (cam<port>_<date>_<time>)?"""
    folder = Path(videos_dir).expanduser()
    return folder.is_dir() and any(p.suffix.lower() in VIDEO_SUFFIXES and _CAM_NAME_RE.match(p.name)
                                   for p in folder.iterdir())


def load_camera_configs(path, videos_dir=None) -> dict[str, CameraConfig]:
    """Read config/cameras.yaml into {camera id: CameraConfig}.

    The clock offsets in cameras.yaml belong to the 12 Aug recording; every
    recording has its own (the start time in the filename and the camera's
    burned-in clock differ by a few seconds, differently each time). If
    `videos_dir` holds a `clock_offsets.yaml` (written by
    scripts/measure_clock_offsets.py --write), its offsets replace the
    configured ones: `{camera: offset}` or `{camera: [[from s, offset], ...]}`.

    Files of our own recorder without a measured offset get zero, not the
    12 Aug values: the recorder names every camera's file from the same PC
    clock, so the cameras nearly agree with each other (burned-in clocks:
    558/560/561 within 0.15 s on 23 Dec 13:00 and 0.7 s on 17 Nov 13:00; the
    worst found is 559, 2 s off on 16 Nov 17:00). Until 25 Dec such a folder fell back to the 12 Aug
    offsets, which moved the cameras up to 4 s against each other.
    """
    import yaml

    with open(path) as f:
        raw = yaml.safe_load(f)
    overrides = {}
    if videos_dir is not None and (Path(videos_dir).expanduser() / CLOCK_OFFSETS_FILE).exists():
        with open(Path(videos_dir).expanduser() / CLOCK_OFFSETS_FILE) as f:
            overrides = {str(k): v for k, v in (yaml.safe_load(f) or {}).items()}
    own = videos_dir is not None and _has_own_recordings(videos_dir)
    configs = {}
    for camera, spec in (raw.get("cameras") or {}).items():
        camera = str(camera)
        role = spec.get("role", "ignore")
        if role not in CAMERA_ROLES:
            raise ValueError(f"camera {camera}: unknown role {role!r} (expected one of {CAMERA_ROLES})")
        lane = tuple((float(x), float(y)) for x, y in spec.get("lane") or ())
        if role != "ignore" and len(lane) < 3:
            raise ValueError(f"camera {camera}: lane polygon needs at least 3 points")
        direction = spec.get("direction")
        if direction is not None and direction not in DIRECTIONS:
            raise ValueError(f"camera {camera}: direction must be one of {sorted(DIRECTIONS)}")
        anchor = spec.get("anchor", "start")
        if anchor not in ("start", "end"):
            raise ValueError(f"camera {camera}: anchor must be 'start' or 'end'")
        configs[camera] = CameraConfig(
            camera=camera, role=role, lane=lane,
            min_box_px=float(spec.get("min_box_px", 0)),
            min_detections=int(spec.get("min_detections", 3)),
            direction=direction,
            max_wrong_way_px=float(spec.get("max_wrong_way_px", 400)),
            min_bottom_px=(float(spec["min_bottom_px"]) if spec.get("min_bottom_px") is not None
                           else None),
            stationary_s=(float(spec["stationary_s"]) if spec.get("stationary_s") is not None
                          else None),
            stationary_px=float(spec.get("stationary_px", 300)),
            moved_px=(float(spec["moved_px"]) if spec.get("moved_px") is not None else None),
            leaving_px=(float(spec["leaving_px"]) if spec.get("leaving_px") is not None else None),
            light_max_height_px=(float(spec["light_max_height_px"])
                                 if spec.get("light_max_height_px") is not None else None),
            anchor=anchor,
            merge_gap_s=(float(spec["merge_gap_s"]) if spec.get("merge_gap_s") is not None
                         else None),
            opens_events=bool(spec.get("opens_events", True)),
            clock_offsets=_parse_clock_offsets(overrides.get(
                camera, 0 if own else spec.get("clock_offset_s", 0))),
        )
    return configs


# direction -> (axis index into a centre (x, y), sign of entry movement)
DIRECTIONS = {"+x": (0, 1), "-x": (0, -1), "+y": (1, 1), "-y": (1, -1)}


def _parse_clock_offsets(value) -> tuple[tuple[float, float], ...]:
    """A single number, or a list of [from video second, offset] steps."""
    if isinstance(value, (int, float)):
        return ((0.0, float(value)),)
    steps = tuple(sorted((float(start), float(offset)) for start, offset in value))
    if not steps:
        raise ValueError("clock_offset_s list is empty")
    return steps


def point_in_polygon(x: float, y: float, polygon) -> bool:
    """Ray-casting test: is (x, y) inside the polygon (list of (x, y) vertices)?"""
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside
