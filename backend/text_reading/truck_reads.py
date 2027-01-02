"""Read container codes and plates of one finished event from saved crops (live mode).

The video is still being written or streamed, so there is no going back to
a frame: the tracking stage saves the truck crops the readers need
(`SpooledCrop`) and this module reads them once the event is final
(backend/detection/live_events.py).

- Codes: cameras with role side / codes / backup, boxes whose longest
  side is at least `min_box_px` (600), crop = box + 10% per side, PaddleOCR
  at 0/90/180/270 degrees, `read_container_code` per rotation, best
  rotation per frame, then the code rule (`voting.DEFAULT_CODE_FUSER`).
- Plates: cameras with role cab / side / codes, same size limit, the
  0-degree OCR output with fragment positions as fractions of the truck
  box, `plates_in_frame`, `fuse_plates` per kind.

The 0-degree OCR call is shared: one PaddleOCR pass gives both the code
fragments and the plate fragments of a frame.

- A frame budget (`max_frames_per_camera`): a truck waiting under a side
  camera gives 200+ frames; reading all of them at four rotations takes
  minutes, and the next truck is waiting. Frames are taken evenly spaced
  in time, so arrival (cab plate) and departure (trailer plate) are both
  covered;
- Crops are stored as JPEG (quality 95) between tracking and reading.

Reading starts while the truck is still assembling (`OcrService`,
2026-11-20): crops are read ahead and cached, and the final job takes them
from the cache. Frame selection (`plan_reads`) and per-crop reading are
unchanged, so the final readings are the same as reading everything at the
end; only the waiting time after the event is final shrinks.

`TextReader` is the OCR seam: `PaddleTextReader` in production, a fake in
tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np

from backend.cameras.frame_rate import independent_reads
from backend.container_codes.voting import (CODE_FUSERS, DEFAULT_CODE_FUSER, STATUS_RANK,
                                            FrameRead, FusedRead, best_reading)
from backend.plates.plate_reading import (TRAILER, VEHICLE, FusedPlate, Fragment, PlateRead,
                                          fuse_plates, plates_in_frame)
from backend.records.evidence import code_region
from backend.text_reading.crops import CODE_ROLES, SpooledCrop, _load_rgb, plan_reads, reads_plates
from backend.text_reading.text_reader import TextReader

ROTATIONS = (0, 90, 180, 270)


@dataclass
class EventReads:
    """Everything read from one event's crops."""
    code_reads: dict[tuple[str, int], list[FrameRead]] = field(default_factory=dict)
    plate_reads: list[PlateRead] = field(default_factory=list)
    frames_read: int = 0
    from_cache: int = 0          # of frames_read, read while the truck was still in view


PLATE_MODES = ("ocr", "detector", "both")


def read_crop(reader: TextReader, crop_rgb: np.ndarray, crop: SpooledCrop, *,
              codes: bool, plates: bool, rotations: Iterable[int] = ROTATIONS,
              plate_detector=None, plate_mode: str = "ocr"
              ) -> tuple[list[FrameRead], list[PlateRead]]:
    """Code readings (one per rotation) and plate candidates of one crop.

    Plates (`plate_mode`): "ocr" = text lines of the whole crop that look like
    a plate and sit low on the truck (the baseline); "detector" = the plate
    detector's boxes read one by one (backend.plates.plate_detector); "both" = the union.
    """
    from PIL import Image
    from backend.container_codes.recovery import read_container_code

    if plate_mode not in PLATE_MODES:
        raise ValueError(f"plate_mode must be one of {PLATE_MODES}")
    if plate_mode != "ocr" and plate_detector is None:
        raise ValueError(f"plate_mode {plate_mode!r} needs a plate detector")
    frame_reads, plate_reads = [], []
    boxes0 = reader.read(crop_rgb) if codes or plate_mode != "detector" else []
    if plates and plate_mode != "ocr":
        from backend.plates.plate_detector import read_detected_plates
        plate_reads = read_detected_plates(reader, plate_detector, crop_rgb, truck_box=crop.box,
                                           origin=crop.origin, camera=crop.camera, frame=crop.frame)
    if plates and plate_mode != "detector":
        x1, y1, x2, y2 = crop.box
        bw, bh = max(x2 - x1, 1e-6), max(y2 - y1, 1e-6)
        ox, oy = crop.origin
        frags = []
        for b in boxes0:
            xs = [p[0] + ox for p in b.poly]
            ys = [p[1] + oy for p in b.poly]
            frags.append(Fragment(b.text, b.conf, (min(xs) - x1) / bw, (min(ys) - y1) / bh,
                                  (max(xs) - x1) / bw, (max(ys) - y1) / bh))
        have = {r.plate for r in plate_reads}
        plate_reads += [r for r in plates_in_frame(frags, camera=crop.camera, frame=crop.frame)
                        if r.plate not in have]
    if codes:
        pil = None
        for rot in rotations:
            if rot == 0:
                boxes = boxes0
            else:
                pil = pil or Image.fromarray(crop_rgb)
                boxes = reader.read(np.asarray(pil.rotate(rot, expand=True)))
            r = read_container_code([(b.text, b.conf) for b in boxes])
            confs = [b.conf for b in boxes]
            frame_reads.append(FrameRead(
                camera=crop.camera, frame=crop.frame, status=r.status, code=r.code or None,
                size_type=r.size_type or None, edits=r.edits,
                conf=round(sum(confs) / len(confs), 3) if confs else 0.0,
                rotation=rot, box_px=crop.longest_side,
                text_box=code_region(boxes, r.code) if r.code else None))
    return frame_reads, plate_reads


def read_one(reader: TextReader, crop: SpooledCrop, roles: dict[str, str], load=None,
             plate_detector=None, plate_mode: str = "ocr", plate_cameras=None):
    """(code reads, plate reads) of one planned crop; None if its file is gone."""
    img = (load or _load_rgb)(crop.path)
    if img is None:
        return None
    role = roles[crop.camera]
    return read_crop(reader, img, crop, codes=role in CODE_ROLES,
                     plates=reads_plates(crop.camera, roles, plate_cameras),
                     plate_detector=plate_detector, plate_mode=plate_mode)


def read_event(reader: TextReader, crops: Iterable[SpooledCrop], roles: dict[str, str], *,
               min_box_px: float = 600.0, max_frames_per_camera: Optional[int] = 60,
               load=None, cache: Optional["ReadCache"] = None,
               plate_detector=None, plate_mode: str = "ocr", plate_cameras=None) -> EventReads:
    """Read every selected crop of one event.

    `roles` maps camera -> role (config/cameras.yaml); `load(path)` returns
    the RGB crop (default: read the JPEG with OpenCV). Crops already in
    `cache` (read while the truck was still in view) are not read again:
    a crop's reading depends only on the crop and its camera's role, so the
    result is the same as reading them now. `plate_cameras` (None = every
    plate camera) limits plate reading to those cameras; codes are unchanged.
    """
    out = EventReads()
    for c in plan_reads(crops, roles, min_box_px=min_box_px,
                        max_frames_per_camera=max_frames_per_camera, plate_cameras=plate_cameras):
        got = cache.get(c.path) if cache is not None else None
        if got is None:
            got = read_one(reader, c, roles, load, plate_detector, plate_mode, plate_cameras)
            if got is None:
                continue
        else:
            out.from_cache += 1
        frs, prs = got
        if frs:
            out.code_reads[(c.camera, c.frame)] = frs
        out.plate_reads += prs
        out.frames_read += 1
    return out


class ReadCache:
    """Readings of single crops by path, oldest dropped beyond `max_items`."""

    def __init__(self, max_items: int = 5000):
        from collections import OrderedDict
        self.max_items = max_items
        self._d: "OrderedDict[str, tuple]" = OrderedDict()

    def get(self, path: str):
        return self._d.get(path)

    def put(self, path: str, value) -> None:
        self._d[path] = value
        self._d.move_to_end(path)
        while len(self._d) > self.max_items:
            self._d.popitem(last=False)

    def drop(self, paths: Iterable[str]) -> None:
        for p in paths:
            self._d.pop(p, None)

    def __contains__(self, path: str) -> bool:
        return path in self._d

    def __len__(self) -> int:
        return len(self._d)


def fuse_event(reads: EventReads, fuser=None, *, gaps: Optional[Mapping[str, int]] = None
               ) -> tuple[FusedRead, FusedPlate, FusedPlate]:
    """Fused code(s), vehicle plate and trailer plate of one event.

    `gaps` (backend.cameras.frame_rate.vote_gaps): cameras sampled faster than 4 fps, whose
    equal readings on nearly the same moment count as one vote.
    """
    fuser = fuser or CODE_FUSERS[DEFAULT_CODE_FUSER]()
    frames = [best_reading(rs) for _, rs in sorted(reads.code_reads.items())]
    plates = reads.plate_reads
    if gaps:
        frames = independent_reads(frames, gaps, value=lambda r: r.code,
                                   strength=lambda r: (STATUS_RANK[r.status], -r.edits, r.conf))
        plates = independent_reads(plates, gaps, value=lambda r: r.plate, strength=lambda r: r.conf)
    return (fuser.fuse(frames), fuse_plates(plates, VEHICLE), fuse_plates(plates, TRAILER))


def save_code_reads(pass_uid: str, reads: EventReads, out_dir) -> "Path":
    """Keep a final event's per-frame code readings (`run_live.py --save-code-reads DIR`).

    `DIR/<pass_uid>.json`: every rotation of every frame read. With them another
    fusion rule can be applied to exactly the readings the pipeline had.
    """
    import json
    from dataclasses import asdict
    from pathlib import Path

    path = Path(out_dir) / f"{pass_uid}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(r) for _, rs in sorted(reads.code_reads.items()) for r in rs]))
    return path


def load_code_reads(path) -> EventReads:
    """The readings `save_code_reads` saved, as `fuse_event` takes them (codes only)."""
    import json
    from pathlib import Path

    out = EventReads()
    for r in json.loads(Path(path).read_text()):
        r["text_box"] = tuple(r["text_box"]) if r["text_box"] else None
        out.code_reads.setdefault((r["camera"], r["frame"]), []).append(FrameRead(**r))
    return out


def read_crop_all_modes(reader: TextReader, crop_rgb: np.ndarray, crop: SpooledCrop, *,
                        codes: bool, plates: bool, plate_detector=None
                        ) -> tuple[list[FrameRead], list[PlateRead], list[PlateRead]]:
    """(code reads, OCR-mode plate reads, detector-mode plate reads) of one crop.

    Two `read_crop` calls, one per plate mode, with the full-crop OCR done
    only once. "both" mode is the union (`plates_for_mode`): plate fusion
    counts frames per plate, so dropping a duplicate plate within a frame,
    as `read_crop` does in "both" mode, does not change the vote.
    """
    frame_reads, ocr_plates = read_crop(reader, crop_rgb, crop, codes=codes, plates=plates,
                                        plate_mode="ocr")
    det_plates = []
    if plates and plate_detector is not None:
        _, det_plates = read_crop(reader, crop_rgb, crop, codes=False, plates=True,
                                  plate_detector=plate_detector, plate_mode="detector")
    return frame_reads, ocr_plates, det_plates


def plates_for_mode(ocr_plates: Sequence[PlateRead], det_plates: Sequence[PlateRead],
                    mode: str) -> list[PlateRead]:
    """The plate reads a pipeline in `mode` would have (see `read_crop_all_modes`)."""
    if mode == "ocr":
        return list(ocr_plates)
    if mode == "detector":
        return list(det_plates)
    if mode == "both":
        return list(det_plates) + list(ocr_plates)
    raise ValueError(f"mode must be one of {PLATE_MODES}")
