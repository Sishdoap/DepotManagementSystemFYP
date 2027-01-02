"""Tracked vehicles on one camera, and which of them count as trucks entering the depot.

This module stays free of model code so it can be unit-tested; detection
itself lives in backend/detection/live_tracking.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Iterable, Optional

from backend.cameras.frame_rate import scaled_count
from backend.cameras.camera_config import CameraConfig, DIRECTIONS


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


class TrackWriter:
    """Writes tracked detections as they come, one row per box.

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
