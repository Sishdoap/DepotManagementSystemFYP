"""Camera setup (config/cameras.yaml): role, entry lane, size limits and clock offsets."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, TYPE_CHECKING

from backend.cameras.frame_rate import rate_of, scaled_count
from backend.cameras.recording_names import VIDEO_SUFFIXES, _CAM_NAME_RE

if TYPE_CHECKING:                     # only for the annotation; tracks.py imports this module
    from backend.detection.tracks import Detection

# In the order a truck meets them; backend.detection.events.camera_chain sorts by this.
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
                   pass: see backend.detection.events.drop_unmoved.
    leaving_px     a track in the entry lane that goes this far against the
                   entry direction shows a vehicle driving out through it
                   (None = no evidence from this camera). Only for cameras
                   looking down on the lane; see backend.detection.events.drop_leaving.
    light_max_height_px
                   on a side view, a vehicle whose box never gets this tall
                   is a light vehicle, not a truck (None = no check); see
                   backend.vehicles.vehicle_type.apply_height.
    anchor         "start" or "end": which end of a pass is compared with
                   the head camera when events are assembled. Side cameras
                   see a truck while it waits at the edge of the frame,
                   sometimes a minute before it reaches the barrier, so
                   their passes are matched by when they end.
    merge_gap_s    per-camera override of the assembly merge gap (None =
                   the default); see backend.detection.events.assemble_events.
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
                   streams dropped frames.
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
    `videos_dir` holds a `clock_offsets.yaml`, its offsets replace the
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
