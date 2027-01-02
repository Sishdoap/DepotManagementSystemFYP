"""Truck crops saved for reading: which of them to read, and keeping them for later."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence



CODE_ROLES = ("side", "codes", "backup")
PLATE_ROLES = ("cab", "side", "codes")


@dataclass(frozen=True)
class SpooledCrop:
    """A truck crop saved by the tracking stage for later reading."""
    camera: str
    track_id: int
    frame: int
    t: float
    box: tuple[float, float, float, float]    # detection box, full-frame pixels
    origin: tuple[int, int]                   # crop's top-left corner in the frame
    path: str

    @property
    def longest_side(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(x2 - x1, y2 - y1)


def select_frames(crops: Sequence[SpooledCrop], budget: Optional[int]) -> list[SpooledCrop]:
    """At most `budget` crops, evenly spaced in time (all of them if budget is None)."""
    crops = sorted(crops, key=lambda c: (c.t, c.frame))
    if budget is None or len(crops) <= budget:
        return crops
    if budget <= 0:
        return []
    if budget == 1:
        return [crops[len(crops) // 2]]
    idx = sorted({round(i * (len(crops) - 1) / (budget - 1)) for i in range(budget)})
    return [crops[i] for i in idx]


def plan_reads(crops: Iterable[SpooledCrop], roles: dict[str, str], *, min_box_px: float = 600.0,
               max_frames_per_camera: Optional[int] = 60, plate_cameras=None) -> list[SpooledCrop]:
    """The crops `read_event` reads, in reading order (camera, then time)."""
    by_cam: dict[str, list[SpooledCrop]] = {}
    for c in crops:
        role = roles.get(c.camera, "ignore")
        if c.longest_side >= min_box_px and (role in CODE_ROLES
                                             or reads_plates(c.camera, roles, plate_cameras)):
            by_cam.setdefault(c.camera, []).append(c)
    return [c for _, cs in sorted(by_cam.items()) for c in select_frames(cs, max_frames_per_camera)]


def reads_plates(camera: str, roles: dict[str, str], plate_cameras=None) -> bool:
    """Whether plates are read on `camera`: a plate role, and in `plate_cameras` when given."""
    return roles.get(camera) in PLATE_ROLES and (plate_cameras is None or camera in plate_cameras)


def keep_job_crops(pass_uid: str, crops: Sequence[SpooledCrop], out_dir) -> "Path":
    """Keep a final event's crops for reading again later; returns its folder.

    The OCR process deletes a truck's crops once it is read, and the replay
    stores only the fused result. For the test hours the per-frame reads
    (single frame vs fused, the plate modes) are needed after the fact, so
    `run_live.py --keep-crops DIR` calls this before the delete:
    `DIR/<pass_uid>/<camera>/<file>` (hard link where possible, else a copy)
    plus `crops.json`, the SpooledCrop list with the new paths
    (`load_kept_crops`). Nothing the pipeline outputs changes.
    """
    import json
    import os
    import shutil
    from dataclasses import asdict, replace
    from pathlib import Path

    folder = Path(out_dir) / pass_uid
    kept = []
    for c in crops:
        dst = folder / c.camera / Path(c.path).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            try:
                os.link(c.path, dst)
            except OSError:
                try:
                    shutil.copy2(c.path, dst)
                except OSError:
                    continue                          # crop already gone: skip it
        kept.append(replace(c, path=str(dst)))
    (folder / "crops.json").parent.mkdir(parents=True, exist_ok=True)
    (folder / "crops.json").write_text(json.dumps([asdict(c) for c in kept]))
    return folder


def load_kept_crops(folder) -> list[SpooledCrop]:
    """The crops `keep_job_crops` saved in `folder`."""
    import json
    from pathlib import Path

    rows = json.loads((Path(folder) / "crops.json").read_text())
    return [SpooledCrop(r["camera"], r["track_id"], r["frame"], r["t"], tuple(r["box"]),
                        tuple(r["origin"]), r["path"]) for r in rows]


def _load_rgb(path: str):
    import cv2
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
