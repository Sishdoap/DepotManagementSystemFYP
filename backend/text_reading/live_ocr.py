"""Read container codes and plates of one finished event from saved crops (live mode).

The video is still being written or streamed, so there is no going back to
a frame: the tracking stage saves the truck crops the readers need
(`SpooledCrop`) and this module reads them once the event is final
(backend/detection/live_events.py).

- Codes: cameras with role side / codes / backup, boxes whose longest
  side is at least `min_box_px` (600), crop = box + 10% per side, PaddleOCR
  at 0/90/180/270 degrees, `read_container_code` per rotation, best
  rotation per frame, then the code rule (`fusion.DEFAULT_CODE_FUSER`).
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

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np

from backend.cameras.frame_rate import independent_reads
from backend.container_codes.voting import (CODE_FUSERS, DEFAULT_CODE_FUSER, STATUS_RANK,
                                            FrameRead, FusedRead, best_reading)
from backend.plates.plate_reading import (TRAILER, VEHICLE, FusedPlate, Fragment, PlateRead,
                                          fuse_plates, plates_in_frame)
from backend.records.evidence import code_region

CODE_ROLES = ("side", "codes", "backup")
PLATE_ROLES = ("cab", "side", "codes")
ROTATIONS = (0, 90, 180, 270)


@dataclass(frozen=True)
class TextBox:
    """One OCR text line: text, confidence, polygon in image pixels."""
    text: str
    conf: float
    poly: tuple[tuple[float, float], ...]


class TextReader(ABC):
    """Finds and reads text lines in an RGB image."""

    @abstractmethod
    def read(self, image_rgb: np.ndarray) -> list[TextBox]:
        ...


def start_paddle_ocr(use_gpu: bool, det_max_side: Optional[int] = None,
                     gpu_mem_mb: Optional[int] = None):
    """PaddleOCR with this project's settings.

    `det_max_side` caps the image size used for *text detection* (the
    found text lines are still recognised from the full-resolution
    image). By default PP-OCRv5 detects at full resolution, so a
    4000-px side-camera crop at four rotations is a long, memory-hungry
    GPU job; on a GPU that also drives the display and another
    program, the PC ran out of memory, the screen blinked black and
    Paddle died with CUDA error 999 (2026-11-13). Footage readers
    pass 1920.

    `gpu_mem_mb` caps the GPU memory Paddle's allocator may take
    (FLAGS_gpu_memory_limit_mb). Over the cap Paddle raises an
    out-of-memory error instead of growing until Windows starts
    spilling GPU memory into system RAM. It is read when paddle is
    first imported, so it only applies if paddle is not imported yet.
    """
    import os
    import sys
    for flag in ("FLAGS_use_mkldnn", "FLAGS_enable_pir_in_executor", "FLAGS_enable_pir_api"):
        os.environ.setdefault(flag, "0")     # Paddle 3.x crashes with the new executor + oneDNN
    if gpu_mem_mb is not None:
        if "paddle" in sys.modules:
            import warnings
            warnings.warn("paddle already imported; gpu_mem_mb not applied")
        os.environ["FLAGS_gpu_memory_limit_mb"] = str(int(gpu_mem_mb))
    from paddleocr import PaddleOCR
    limits = ({} if det_max_side is None
              else {"text_det_limit_type": "max", "text_det_limit_side_len": det_max_side})
    return PaddleOCR(
        lang="en",
        use_textline_orientation=True,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        device="gpu" if use_gpu else "cpu",
        enable_mkldnn=False,
        text_recognition_model_name="PP-OCRv5_server_rec",
        text_det_thresh=0.2,
        text_det_box_thresh=0.4,
        text_det_unclip_ratio=2.0,
        **limits,
    )


class PaddleTextReader(TextReader):
    """PaddleOCR with the project's settings and the footage memory caps."""

    def __init__(self, use_gpu: bool = True, det_max_side: Optional[int] = 1920,
                 gpu_mem_mb: Optional[int] = 6144):
        self._paddle = start_paddle_ocr(use_gpu, det_max_side=det_max_side, gpu_mem_mb=gpu_mem_mb)

    def read(self, image_rgb: np.ndarray) -> list[TextBox]:
        res = self._paddle.predict(np.ascontiguousarray(image_rgb))[0]
        return [TextBox(t, float(c), tuple((float(x), float(y)) for x, y in poly))
                for t, c, poly in zip(res["rec_texts"], res["rec_scores"], res["rec_polys"])
                if t.strip()]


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


class OcrService:
    """The OCR process's work loop, without the process (testable).

    Two kinds of job arrive (backend.records.pass_recorder): a **prefetch** of a truck
    still in view (its crops so far) and the **final** job once the truck's
    event is final. Final jobs always go first; between them the service
    reads the crops a prefetch would select, one crop per `step`, so most
    of a truck is read while it is still assembling and its final job only
    reads what came after (live, the event is final ~47 s after the truck
    leaves the last camera — the OCR used to start only then).

    The final reading is `read_event` with the same selection rules; the
    prefetch only fills the cache. A newer prefetch of the same truck
    replaces the older plan (more crops can change which frames the budget
    picks; crops read for the old plan stay cached and are used when still
    picked).
    """

    def __init__(self, reader: TextReader, roles: dict[str, str], *,
                 max_frames_per_camera: Optional[int] = 60, min_box_px: float = 600.0,
                 load=None, cache: Optional[ReadCache] = None, plate_detector=None,
                 plate_mode: str = "ocr", plate_cameras=None):
        self.plate_cameras = frozenset(plate_cameras) if plate_cameras else None
        self.plate_detector = plate_detector
        self.plate_mode = plate_mode
        self.reader = reader
        self.roles = roles
        self.max_frames_per_camera = max_frames_per_camera
        self.min_box_px = min_box_px
        self.load = load
        self.cache = cache or ReadCache()
        self.finals: list = []                         # OcrJob, oldest first
        self.todo: dict[str, list[SpooledCrop]] = {}   # pass uid -> crops still to prefetch
        self.prefetched = 0

    def add_prefetch(self, pass_uid: str, crops: Sequence[SpooledCrop]) -> None:
        plan = plan_reads(crops, self.roles, min_box_px=self.min_box_px,
                          max_frames_per_camera=self.max_frames_per_camera,
                          plate_cameras=self.plate_cameras)
        todo = [c for c in plan if c.path not in self.cache]
        self.todo.pop(pass_uid, None)
        if todo:
            self.todo[pass_uid] = todo                 # re-inserted: goes behind older trucks

    def add_final(self, job) -> None:
        self.todo.pop(job.pass_uid, None)
        self.finals.append(job)

    @property
    def idle(self) -> bool:
        return not self.finals and not self.todo

    def step(self):
        """Do one unit of work: a whole final job (returns (job, reads, error)) or one
        prefetch crop (returns None)."""
        if self.finals:
            job = self.finals.pop(0)
            try:
                reads, err = read_event(self.reader, job.crops, self.roles,
                                        min_box_px=self.min_box_px,
                                        max_frames_per_camera=self.max_frames_per_camera,
                                        load=self.load, cache=self.cache,
                                        plate_detector=self.plate_detector,
                                        plate_mode=self.plate_mode,
                                        plate_cameras=self.plate_cameras), None
            except Exception as e:                    # one bad event must not stop the pipeline
                reads, err = EventReads(), f"{type(e).__name__}: {e}"
            self.cache.drop(c.path for c in job.crops)
            return job, reads, err
        if self.todo:
            uid = next(iter(self.todo))
            crop = self.todo[uid].pop(0)
            if not self.todo[uid]:
                del self.todo[uid]
            if crop.path not in self.cache:
                try:
                    got = read_one(self.reader, crop, self.roles, self.load,
                                   self.plate_detector, self.plate_mode, self.plate_cameras)
                except Exception:                     # a bad crop is read again (or not) when final
                    got = None
                if got is not None:
                    self.cache.put(crop.path, got)
                    self.prefetched += 1
        return None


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


def load_kept_crops(folder) -> list[SpooledCrop]:
    """The crops `keep_job_crops` saved in `folder`."""
    import json
    from pathlib import Path

    rows = json.loads((Path(folder) / "crops.json").read_text())
    return [SpooledCrop(r["camera"], r["track_id"], r["frame"], r["t"], tuple(r["box"]),
                        tuple(r["origin"]), r["path"]) for r in rows]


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


def _load_rgb(path: str):
    import cv2
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
