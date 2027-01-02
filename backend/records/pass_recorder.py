"""From live events to vehicle profiles in the database (live mode, FR5/FR6).

`PassRecorder` sits between the event assembler (backend/detection/live_events.py) and
the database (backend/database/tables.py truck_passes):

- Every tracked detection's vehicle-type probabilities and every saved
  OCR crop are handed to it as frames are processed (`add_types`,
  `add_crop`).
- On each assembler update, *provisional* events are written straight
  away with what is known without OCR (cameras, times, vehicle type so
  far), so the web page can show a truck while it is still in view. An
  event that was provisional and has disappeared (the assembler split or
  joined passes differently once more tracks ended) is deleted.
- A provisional event is written as "provisional" while the truck is in
  view and as "left" once it has left every camera (LiveUpdate.in_view),
  so the web page can show its card before the event is final. Its crops
  so far are submitted as a `PrefetchJob` whenever they change, so the OCR
  process reads ahead (backend.text_reading.ocr_service.OcrService); the final readings are
  unchanged.
- *Final* events get a thumbnail per camera (`thumbnail(uid, crop)`,
  the largest crop; on 561 the frame the make was read from — `thumbnails`
  — for the web page's profile card) and are submitted
  for OCR (`submit(job)`; in
  backend/commands/run_live.py a separate process with PaddleOCR). OCR is the slow
  step, so it runs off the main loop.
- When an OCR result comes back (`on_reads`), codes, plates and vehicle
  type are fused into a profile (backend.records.profiles) and written as final.
  Container codes are then checked against the trucks finalised within
  the last few minutes (backend.container_codes.voting.resolve_shared_codes); a neighbour
  whose codes change is rewritten too.
- The values being final, `evidence(uid, items)` gets the frame each code and
  plate was read from (backend.records.evidence) for the card, and only then
  `discard(crops)` deletes the truck's crops.

Truck make (backend.vehicles.truck_make), when a make classifier is given, comes from
camera 561's frames the same way (`add_makes`) and is fused per truck once
the vehicle type is known; without one, `make` stays None.

Vehicle type is fused with cameras weighted equally (`per_camera=True`).
That variant was chosen on the 12 Aug hour, which is the development set
since the live streams arrived (see the brief), so using it on new days
is fine.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Callable, Optional

from backend.database.passes import delete_pass, upsert_pass
from backend.detection.events import Event
from backend.cameras.frame_rate import BASE_SAMPLE_EVERY, rate_of, scaled_count, vote_gaps
from backend.container_codes.voting import FusedRead, ReadFuser, resolve_shared_codes
from backend.detection.live_events import LiveUpdate, event_id
from backend.text_reading.truck_reads import EventReads, fuse_event
from backend.text_reading.crops import SpooledCrop
from backend.records.profiles import VehicleProfile, build_profile, refresh_codes
from backend.records.evidence import Evidence, choose_evidence
from backend.vehicles.truck_make import (MAKE_CAMERAS, FrameMake, FusedMake, TruckMakeClassifier,
                                         fuse_make)
from backend.vehicles.vehicle_type import (FrameType, apply_height, fuse_vehicle_type,
                                           truck_or_light, vehicle_height)


@dataclass
class OcrJob:
    """One final event to read."""
    pass_uid: str
    crops: list[SpooledCrop]


@dataclass
class PrefetchJob:
    """A truck still assembling: its crops so far, to read ahead (backend.text_reading.ocr_service.OcrService)."""
    pass_uid: str
    crops: list[SpooledCrop]


@dataclass
class _Final:
    event: Event
    profile: VehicleProfile
    code: FusedRead = field(default_factory=lambda: FusedRead(None, "failed"))
    make: Optional[FusedMake] = None
    crops: list[SpooledCrop] = field(default_factory=list)   # until its reads are back


class PassRecorder:
    def __init__(self, engine, submit: Callable[[OcrJob], None], *, source: str = "live",
                 share_window_s: float = 180.0, keep_s: float = 1800.0,
                 clock: Callable[[], float] = None,
                 thumbnail: Optional[Callable[[str, SpooledCrop], None]] = None,
                 make_model: Optional[TruckMakeClassifier] = None, prefetch: bool = True,
                 light_max_height: Optional[dict[str, float]] = None,
                 sample_every: Optional[dict[str, int]] = None,
                 evidence: Optional[Callable[[str, list[Evidence]], None]] = None,
                 discard: Optional[Callable[[list[SpooledCrop]], None]] = None,
                 code_fuser: Optional[ReadFuser] = None):
        import time
        # camera -> every Nth frame, for cameras not at 4 fps (backend.cameras.frame_rate)
        self.sample_every = dict(sample_every or {})
        self.vote_gaps = vote_gaps(self.sample_every)
        self.light_max_height = dict(light_max_height or {})   # side camera -> px (CameraConfig)
        self.prefetch = prefetch                      # submit PrefetchJobs for trucks still assembling
        self.prefetched: dict[str, tuple] = {}        # pass_uid -> (crop paths, left) last update
        self.code_fuser = code_fuser                  # None = voting.DEFAULT_CODE_FUSER
        self.make_model = make_model                  # threshold + applicable types; None = no make
        self.makes: dict[tuple[str, int], dict[int, FrameMake]] = defaultdict(dict)
        self.engine = engine
        self.submit = submit
        self.source = source
        self.share_window_s = share_window_s
        self.keep_s = keep_s
        self.clock = clock or time.time
        self.thumbnail = thumbnail
        self.evidence = evidence                      # saves the pictures the values were read from
        self.discard = discard                        # deletes a truck's crops once it is done
        self.types: dict[tuple[str, int], dict[int, FrameType]] = defaultdict(dict)
        self.crops: dict[tuple[str, int], list[SpooledCrop]] = defaultdict(list)
        self.provisional: dict[str, VehicleProfile] = {}
        self.provisional_events: dict[str, Event] = {}
        self.pending: dict[str, Event] = {}          # submitted for OCR, result not back yet
        self.finals: dict[str, _Final] = {}
        self.written: dict[str, tuple] = {}          # pass_uid -> last written state

    # -- inputs from the tracking stage ------------------------------------------
    def add_types(self, camera: str, types: dict[tuple[int, int], FrameType]) -> None:
        for (tid, frame), ft in types.items():
            self.types[(camera, tid)][frame] = ft

    def add_makes(self, camera: str, makes: dict[tuple[int, int], FrameMake]) -> None:
        for (tid, frame), fm in makes.items():
            self.makes[(camera, tid)][frame] = fm

    def add_crop(self, crop: SpooledCrop) -> None:
        self.crops[(crop.camera, crop.track_id)].append(crop)

    # -- event updates ------------------------------------------------------------
    def _vehicle_type(self, e: Event, detections) -> object:
        frames = []
        for p in e.passes:
            by_frame = self.types.get((p.camera, p.track_id), {})
            kept = {d.frame for d in detections.get((p.camera, p.track_id), [])}
            frames += [ft for f, ft in by_frame.items() if f in kept]
        fused = truck_or_light(fuse_vehicle_type(frames, per_camera=True))
        # Height relative to each side camera's limit; the camera that saw the vehicle tallest decides.
        ratios = []
        for cam, limit in self.light_max_height.items():
            h = vehicle_height([d.box for p in e.passes if p.camera == cam
                                for d in detections.get((p.camera, p.track_id), [])],
                               nth=scaled_count(3, rate_of(self.sample_every.get(cam, BASE_SAMPLE_EVERY))))
            if h is not None:
                ratios.append(h / limit)
        return apply_height(fused, max(ratios, default=None), 1.0)

    def _make(self, e: Event, detections, vehicle_type: str) -> Optional[FusedMake]:
        """Fused make of the event's kept 561 frames; None without a make model."""
        if self.make_model is None:
            return None
        frames = []
        for p in e.passes:
            by_frame = self.makes.get((p.camera, p.track_id), {})
            kept = {d.frame for d in detections.get((p.camera, p.track_id), [])}
            frames += [fm for f, fm in by_frame.items() if f in kept]
        return fuse_make(frames, vehicle_type, threshold=self.make_model.unknown_threshold,
                         applies_to=self.make_model.applies_to_types)

    def _profile(self, uid: str, e: Event, detections) -> tuple[VehicleProfile, Optional[FusedMake]]:
        vtype = self._vehicle_type(e, detections)
        fm = self._make(e, detections, vtype.vehicle_type)
        p = build_profile(uid, e.entry_time, e.end, tuple(e.cameras), vtype=vtype,
                          make=fm.make if fm else None)
        _add_make_note(p, fm)
        return p, fm

    def _crops(self, e: Event, detections) -> list[SpooledCrop]:
        out = []
        for p in e.passes:
            kept = {d.frame for d in detections.get((p.camera, p.track_id), [])}
            out += [c for c in self.crops.get((p.camera, p.track_id), []) if c.frame in kept]
        return out

    def _write(self, profile: VehicleProfile, status: str, event: Event) -> None:
        """Upsert the pass with its camera tracks (pass_tracks: arrival and barrier times, FR7)."""
        tracks = tuple((p.camera, p.track_id, p.start, p.end) for p in event.passes)
        state = (status, profile.codes, profile.vehicle_type, round(profile.vehicle_type_conf, 2),
                 profile.cameras, profile.plate, profile.trailer_plate, profile.end_time,
                 tuple(profile.notes), tracks, profile.make)
        if self.written.get(profile.pass_uid) == state:
            return
        upsert_pass(self.engine, profile, status=status, source=self.source, updated_at=self.clock(),
                    tracks=event.passes)
        self.written[profile.pass_uid] = state

    def on_update(self, up: LiveUpdate) -> None:
        """Write provisional events (and send their crops so far for reading ahead),
        submit final ones for OCR."""
        seen = set()
        for e in up.provisional:
            uid = event_id(e)
            seen.add(uid)
            p, fm = self._profile(uid, e, up.detections)
            self.provisional[uid] = p
            self.provisional_events[uid] = e
            left = uid not in up.in_view
            self._write(p, "left" if left else "provisional", e)
            crops = self._crops(e, up.detections)
            paths = frozenset(c.path for c in crops)
            prev = self.prefetched.get(uid)                  # (paths, left) at the last update
            if crops and self.prefetch and (prev is None or prev[0] != paths):
                self.submit(PrefetchJob(uid, crops))
            if crops and left and self.thumbnail is not None and prev != (paths, True):
                for c in thumbnails(crops, fm).values():     # the card shows once the truck has left
                    self.thumbnail(uid, c)
            self.prefetched[uid] = (paths, left)
        for e in up.finalized:
            uid = event_id(e)
            seen.add(uid)
            self.provisional.pop(uid, None)
            self.provisional_events.pop(uid, None)
            self.prefetched.pop(uid, None)
            # Until OCR is back the pass is "reading", with its final passes and type.
            p, fm = self._profile(uid, e, up.detections)
            self.finals[uid] = _Final(e, p, make=fm)
            self._write(p, "reading", e)
            self.pending[uid] = e
            crops = self._crops(e, up.detections)
            if self.thumbnail is not None:
                for c in thumbnails(crops, fm).values():   # saved before OCR deletes the crops
                    self.thumbnail(uid, c)
            self.finals[uid].crops = crops
            self.submit(OcrJob(uid, crops))
        for uid in [u for u in self.provisional if u not in seen]:
            del self.provisional[uid]                 # re-assembled differently
            self.provisional_events.pop(uid, None)
            self.prefetched.pop(uid, None)
            delete_pass(self.engine, uid)
            self.written.pop(uid, None)

    def on_reads(self, pass_uid: str, reads: EventReads) -> VehicleProfile:
        """OCR result of a final event: fuse, resolve shared codes, write final."""
        f = self.finals[pass_uid]
        self.pending.pop(pass_uid, None)
        code, plate, trailer = fuse_event(reads, self.code_fuser, gaps=self.vote_gaps)
        e = f.event
        vt_profile = f.profile
        f.code = code
        f.profile = build_profile(pass_uid, e.entry_time, e.end, tuple(e.cameras), code=code,
                                  plate=plate, trailer=trailer,
                                  vtype=_FusedTypeView(vt_profile), make=vt_profile.make)
        _add_make_note(f.profile, f.make)
        # one container, one truck: among recently finalised trucks
        window = timedelta(seconds=self.share_window_s)
        near = {u: x for u, x in self.finals.items()
                if u not in self.pending and abs(x.event.entry_time - e.entry_time) <= 2 * window}
        resolve_shared_codes({u: x.code for u, x in near.items()},
                             {u: x.event.entry_time for u, x in near.items()},
                             window_s=self.share_window_s)
        for u, x in near.items():
            changed = refresh_codes(x.profile, x.code)
            if u == pass_uid or changed:
                self._write(x.profile, "final", x.event)
        if self.evidence is not None:                 # before the crops go; the values are decided now
            self.evidence(pass_uid, choose_evidence(f.profile.codes, f.profile.plate,
                                                    f.profile.trailer_plate, reads, f.crops))
        if self.discard is not None:
            self.discard(f.crops)
        f.crops = []
        self._prune()
        return f.profile

    def _prune(self) -> None:
        """Forget finals, types and crop lists older than `keep_s` (by event time)."""
        if not self.finals:
            return
        newest = max(x.event.end for x in self.finals.values())
        cutoff = newest - timedelta(seconds=self.keep_s)
        for u in [u for u, x in self.finals.items() if x.event.end < cutoff and u not in self.pending]:
            e = self.finals.pop(u).event
            self.written.pop(u, None)
            for p in e.passes:
                self.types.pop((p.camera, p.track_id), None)
                self.makes.pop((p.camera, p.track_id), None)
                self.crops.pop((p.camera, p.track_id), None)

    def drop_crops_before(self, t_by_camera: dict[str, float], keep_s: float,
                          fps: float = 20.0) -> list[SpooledCrop]:
        """Crop lists of tracks whose newest crop is older than `keep_s` (video seconds) on
        their camera and that no pending or provisional event uses; returns them for deletion.

        Type entries of such tracks go too, including tracks that never got a
        crop (boxes below the crop size): a track is old when its newest frame
        is more than `keep_s` × `fps` frames behind the newest frame typed on
        its camera (frame indexes run on across files and do not jump over a
        recording gap, so they are compared with each other, not with video
        time). Without this a day-long replay keeps every background track's
        types.
        """
        used = set()
        for e in list(self.pending.values()) + list(self.provisional_events.values()):
            used |= {(p.camera, p.track_id) for p in e.passes}
        out = []
        for key in list(self.crops):
            cam, _ = key
            cs = self.crops[key]
            if key in used or not cs or cam not in t_by_camera:
                continue
            if t_by_camera[cam] - max(c.t for c in cs) > keep_s:
                out += self.crops.pop(key)
                self.types.pop(key, None)
                self.makes.pop(key, None)
        newest: dict[str, int] = {}
        for (cam, _), by_frame in self.types.items():
            if by_frame:
                newest[cam] = max(newest.get(cam, 0), max(by_frame))
        for key in [k for k, by_frame in self.types.items()
                    if k not in used and k not in self.crops and by_frame
                    and newest[k[0]] - max(by_frame) > keep_s * fps]:
            del self.types[key]
            self.makes.pop(key, None)
        return out


def thumbnails(crops: list[SpooledCrop], make: Optional[FusedMake] = None) -> dict[str, SpooledCrop]:
    """The card's picture per camera: the largest crop, except on the make camera,
    where it is the frame the make was read from best (a front view, not the
    container passing close by) when that frame was saved."""
    best: dict[str, SpooledCrop] = {}
    for c in crops:
        if c.camera not in best or c.longest_side > best[c.camera].longest_side:
            best[c.camera] = c
    if make is not None and make.best_frame is not None:
        for c in crops:
            if c.camera in MAKE_CAMERAS and c.frame == make.best_frame:
                best[c.camera] = c
    return best


def _add_make_note(p: VehicleProfile, fm: Optional[FusedMake]) -> None:
    if fm is not None and fm.make is not None and fm.note:
        p.notes.append(f"make: {fm.note}")


class _FusedTypeView:
    """The vehicle type already fused for a profile, in FusedType's shape."""

    def __init__(self, p: VehicleProfile):
        self.vehicle_type = p.vehicle_type
        self.conf = p.vehicle_type_conf
