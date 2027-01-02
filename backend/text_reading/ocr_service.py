"""The OCR process's work loop: read ahead while a truck is in view, final trucks first."""

from __future__ import annotations

from typing import Optional, Sequence

from backend.text_reading.crops import SpooledCrop, plan_reads
from backend.text_reading.text_reader import TextReader
from backend.text_reading.truck_reads import EventReads, ReadCache, read_event, read_one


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
