"""Tests for live events -> profiles -> database (backend/records/pass_recorder.py)."""

from datetime import datetime, timedelta

import pytest

from backend.database.tables import init_schema, make_engine
from backend.database.passes import list_passes
from backend.detection.events import CameraPass, Event
from backend.detection.tracks import Detection
from backend.container_codes.voting import FrameRead
from backend.detection.live_events import LiveUpdate, event_id
from backend.text_reading.truck_reads import EventReads
from backend.text_reading.crops import SpooledCrop
from backend.records.pass_recorder import PassRecorder
from backend.vehicles.vehicle_type import FrameType

T0 = datetime(2026, 11, 13, 11, 39, 2)
A, C = "EMCU6461774", "MSKU3398188"


@pytest.fixture
def engine():
    eng = make_engine("sqlite:///:memory:")
    init_schema(eng)
    yield eng
    eng.dispose()


def event(tid, offset_s, cams=("561", "557")):
    passes = [CameraPass(cam, tid, T0 + timedelta(seconds=offset_s + i * 5),
                         T0 + timedelta(seconds=offset_s + i * 5 + 20)) for i, cam in enumerate(cams)]
    return Event(passes)


def dets(e, frames=(0, 5, 10)):
    return {(p.camera, p.track_id): [Detection(f * 0.25, f, "truck", 0.9, (0, 0, 800, 300), p.track_id)
                                     for f in frames] for p in e.passes}


def recorder(engine, jobs):
    rec = PassRecorder(engine, jobs.append, source="replay", clock=lambda: 1.0)
    return rec


def code_reads(*codes_sizes, camera="557"):
    """One camera's readings, codes in the order they face it; the truck box is
    largest when the last code comes into view (front container, then rear)."""
    reads = EventReads()
    peak = sum(n for _, _, n in codes_sizes[:-1])
    i = 0
    for code, size, n in codes_sizes:
        for _ in range(n):
            reads.code_reads[(camera, i)] = [FrameRead(camera, i, "verified", code, size,
                                                       box_px=1000 - 10 * abs(i - peak))]
            i += 1
    return reads


def add_types(rec, e, top="container_carrier"):
    for p in e.passes:
        rec.add_types(p.camera, {(p.track_id, f): FrameType(p.camera, f, {top: 0.9, "other": 0.1})
                                 for f in (0, 5, 10)})


def test_provisional_then_final(engine):
    jobs = []
    rec = recorder(engine, jobs)
    e = event(1, 0)
    add_types(rec, e)
    rec.add_crop(SpooledCrop("557", 1, 5, 1.25, (0, 0, 800, 300), (0, 0), "/x.jpg"))
    rec.add_crop(SpooledCrop("557", 1, 99, 9.0, (0, 0, 800, 300), (0, 0), "/y.jpg"))   # not kept
    rec.on_update(LiveUpdate(provisional=[e], detections=dets(e), in_view={event_id(e)}))
    rows = list_passes(engine)
    assert len(rows) == 1 and rows[0]["status"] == "provisional"
    assert rows[0]["vehicle_type"] == "truck" and rows[0]["codes"] == ()
    # crops so far go out for reading ahead, not as the final job
    assert [type(j).__name__ for j in jobs] == ["PrefetchJob"]
    assert [c.frame for c in jobs[0].crops] == [5]

    rec.on_update(LiveUpdate(finalized=[e], detections=dets(e)))
    assert len(jobs) == 2 and type(jobs[1]).__name__ == "OcrJob" and jobs[1].pass_uid == event_id(e)
    assert [c.frame for c in jobs[1].crops] == [5]           # only crops of kept detections
    assert list_passes(engine)[0]["status"] == "reading"      # until OCR is back

    p = rec.on_reads(event_id(e), code_reads((A, "45G1", 6)))
    row = list_passes(engine)[0]
    assert row["status"] == "final" and row["codes"] == (A,) and row["size_type"] == "45G1"
    assert row["capacity_class"] == "heavy" and p.code == A


def test_left_status_and_prefetch_only_when_crops_change(engine):
    jobs = []
    rec = recorder(engine, jobs)
    e = event(1, 0)
    crop = SpooledCrop("557", 1, 5, 1.25, (0, 0, 800, 300), (0, 0), "/x.jpg")
    rec.add_crop(crop)
    rec.on_update(LiveUpdate(provisional=[e], detections=dets(e), in_view={event_id(e)}))
    rec.on_update(LiveUpdate(provisional=[e], detections=dets(e), in_view={event_id(e)}))
    assert len(jobs) == 1                                       # same crops: not sent again
    rec.add_crop(SpooledCrop("557", 1, 10, 2.5, (0, 0, 800, 300), (0, 0), "/z.jpg"))
    rec.on_update(LiveUpdate(provisional=[e], detections=dets(e)))   # no track in progress
    assert list_passes(engine)[0]["status"] == "left"
    assert len(jobs) == 2 and [c.frame for c in jobs[1].crops] == [5, 10]
    off = PassRecorder(engine, (sent := []).append, clock=lambda: 1.0, prefetch=False)
    off.add_crop(crop)
    off.on_update(LiveUpdate(provisional=[event(1, 0)], detections=dets(e)))
    assert sent == []


def test_pictures_written_once_the_truck_has_left(engine):
    shots = []
    rec = PassRecorder(engine, [].append, clock=lambda: 1.0,
                       thumbnail=lambda uid, c: shots.append(c.frame))
    e = event(1, 0)
    rec.add_crop(SpooledCrop("557", 1, 5, 1.25, (0, 0, 800, 300), (0, 0), "/x.jpg"))
    rec.on_update(LiveUpdate(provisional=[e], detections=dets(e), in_view={event_id(e)}))
    assert shots == []                                          # still in view: no card yet
    rec.on_update(LiveUpdate(provisional=[e], detections=dets(e)))   # same crops, now left
    rec.on_update(LiveUpdate(provisional=[e], detections=dets(e)))
    assert shots == [5]                                         # once, not every update


def test_vanished_provisional_event_is_deleted(engine):
    rec = recorder(engine, [])
    e1, e2 = event(1, 0), event(2, 0, cams=("561",))
    rec.on_update(LiveUpdate(provisional=[e1], detections=dets(e1)))
    rec.on_update(LiveUpdate(provisional=[e2], detections=dets(e2)))   # re-assembled
    assert [r["pass_uid"] for r in list_passes(engine)] == [event_id(e2)]


def test_neighbour_rewritten_when_later_result_owns_its_container(engine):
    jobs = []
    rec = recorder(engine, jobs)
    first, second = event(1, 0), event(2, 15)
    rec.on_update(LiveUpdate(finalized=[first, second], detections={**dets(first), **dets(second)}))
    # the second truck's OCR comes back first and lists the first truck's container
    rec.on_reads(event_id(second), code_reads((A, "22G1", 20), (C, "22G1", 6)))
    row = {r["pass_uid"]: r for r in list_passes(engine)}[event_id(second)]
    assert row["codes"] == (A, C) and row["capacity_class"] == "heavy"
    # then the first truck's: C is its main code, so the second truck loses it
    rec.on_reads(event_id(first), code_reads((C, "22G1", 12)))
    rows = {r["pass_uid"]: r for r in list_passes(engine)}
    assert rows[event_id(first)]["codes"] == (C,)
    assert rows[event_id(second)]["codes"] == (A,)
    assert rows[event_id(second)]["capacity_class"] == "medium"
    assert "dropped second container" in rows[event_id(second)]["notes"]


def test_far_apart_trucks_keep_the_same_code(engine):
    rec = recorder(engine, [])
    a, b = event(1, 0), event(2, 3600)
    rec.on_update(LiveUpdate(finalized=[a, b], detections={**dets(a), **dets(b)}))
    rec.on_reads(event_id(a), code_reads((C, "22G1", 10)))
    rec.on_reads(event_id(b), code_reads((A, "22G1", 20), (C, "22G1", 6)))
    rows = {r["pass_uid"]: r for r in list_passes(engine)}
    assert rows[event_id(b)]["codes"] == (A, C)


def test_old_crop_lists_dropped_unless_in_use(engine):
    rec = recorder(engine, [])
    e = event(1, 0)
    rec.on_update(LiveUpdate(provisional=[e], detections=dets(e)))
    used = SpooledCrop("557", 1, 5, 10.0, (0, 0, 800, 300), (0, 0), "/a.jpg")
    stale = SpooledCrop("557", 9, 5, 10.0, (0, 0, 800, 300), (0, 0), "/b.jpg")
    rec.add_crop(used)
    rec.add_crop(stale)
    assert rec.drop_crops_before({"557": 1000.0}, keep_s=600) == [stale]
    assert rec.drop_crops_before({"557": 1000.0}, keep_s=600) == []


def stored_tracks(engine, pass_uid):
    """[(camera, track id, start, end)] stored with a pass, by start."""
    from sqlalchemy import select
    from backend.database.tables import pass_tracks as t, truck_passes as p
    with engine.connect() as conn:
        return [tuple(r) for r in conn.execute(
            select(t.c.camera, t.c.track_id, t.c.start, t.c.end).join(p, t.c.pass_id == p.c.id)
            .where(p.c.pass_uid == pass_uid).order_by(t.c.start))]


def test_camera_tracks_written_with_the_pass(engine):
    rec = recorder(engine, [])
    e = event(1, 0)
    rec.on_update(LiveUpdate(provisional=[e], detections=dets(e)))
    got = stored_tracks(engine, event_id(e))
    assert [r[:2] for r in got] == [("561", 1), ("557", 1)]
    assert got[0][2:] == (T0.timestamp(), T0.timestamp() + 20)
    rec.on_update(LiveUpdate(finalized=[e], detections=dets(e)))
    rec.on_reads(event_id(e), code_reads((A, "22G1", 4)))
    assert len(stored_tracks(engine, event_id(e))) == 2       # final keeps them


def test_types_of_old_tracks_without_crops_dropped(engine):
    rec = recorder(engine, [])
    e = event(1, 0)
    rec.on_update(LiveUpdate(provisional=[e], detections=dets(e)))   # 557 track 1 in use
    ft = FrameType("557", 0, {"truck": 1.0})
    rec.add_types("557", {(1, 0): ft, (2, 0): ft, (3, 30_000): ft})
    rec.drop_crops_before({"557": 1500.0}, keep_s=900, fps=20)
    # track 2: 30 000 frames (1500 s at 20 fps) behind the newest, no crops, unused -> gone
    assert set(k for k in rec.types if k[0] == "557") == {("557", 1), ("557", 3)}


def test_thumbnail_per_camera_is_the_largest_crop(engine):
    shots = []
    rec = PassRecorder(engine, lambda job: None, clock=lambda: 1.0,
                       thumbnail=lambda uid, c: shots.append((uid, c.camera, c.frame)))
    e = event(1, 0)
    for frame, w in ((0, 700), (5, 900), (10, 800)):
        rec.add_crop(SpooledCrop("557", 1, frame, frame / 4, (0, 0, w, 300), (0, 0), f"/{frame}.jpg"))
    rec.add_crop(SpooledCrop("561", 1, 5, 1.25, (0, 0, 650, 300), (0, 0), "/c.jpg"))
    rec.on_update(LiveUpdate(finalized=[e], detections=dets(e)))
    assert sorted(shots) == [(event_id(e), "557", 5), (event_id(e), "561", 5)]


class _MakeRule:
    """What PassRecorder needs from a make model: threshold and applicable types."""
    unknown_threshold = 0.5
    applies_to_types = ("container_carrier", "tanker", "box_truck")


def add_makes(rec, e, **p):
    from backend.vehicles.truck_make import FrameMake
    for x in e.passes:
        rec.add_makes(x.camera, {(x.track_id, f): FrameMake(x.camera, f, dict(p)) for f in (0, 5, 10)})


def test_make_fused_from_561_and_kept_through_ocr(engine):
    rec = PassRecorder(engine, [].append, source="replay", clock=lambda: 1.0, make_model=_MakeRule())
    e = event(1, 0)
    add_types(rec, e)
    add_makes(rec, e, scania=0.7, volvo=0.3)
    rec.on_update(LiveUpdate(provisional=[e], detections=dets(e)))
    rows = list_passes(engine)
    assert rows[0]["make"] == "scania"
    rec.on_update(LiveUpdate(finalized=[e], detections=dets(e)))
    p = rec.on_reads(event_id(e), code_reads((A, "22G1", 4)))
    assert p.make == "scania" and list_passes(engine)[0]["make"] == "scania"


def test_make_from_front_frames_with_its_picture_and_note(engine):
    from backend.vehicles.truck_make import FrameMake
    shots = []
    rec = PassRecorder(engine, [].append, clock=lambda: 1.0, make_model=_MakeRule(),
                       thumbnail=lambda uid, c: shots.append((c.camera, c.frame)))
    e = event(1, 0)
    add_types(rec, e)
    # frame 0: grille, far away; 5: cab closer; 10: container filling the frame (touches the edge)
    rec.add_makes("561", {(1, 0): FrameMake("561", 0, {"scania": 0.55, "other_make": 0.45}),
                          (1, 5): FrameMake("561", 5, {"scania": 0.9, "other_make": 0.1}),
                          (1, 10): FrameMake("561", 10, {"scania": 0.0, "other_make": 1.0},
                                             at_edge=True)})
    for frame, w in ((0, 650), (5, 700), (10, 1400)):
        rec.add_crop(SpooledCrop("561", 1, frame, frame / 4, (0, 0, w, 300), (0, 0), f"/{frame}.jpg"))
    rec.on_update(LiveUpdate(finalized=[e], detections=dets(e)))
    p = rec.on_reads(event_id(e), code_reads((A, "22G1", 4)))
    assert p.make == "scania"                       # all three frames would give other_make (0.52)
    assert ("561", 5) in shots and ("561", 10) not in shots    # the cab, not the largest crop
    assert any(n.startswith("make: 2 of 3 561 front frames") for n in p.notes)


def test_no_make_without_model_or_for_light_vehicles(engine):
    rec = recorder(engine, [])
    e = event(1, 0)
    add_types(rec, e)
    add_makes(rec, e, scania=1.0)
    rec.on_update(LiveUpdate(provisional=[e], detections=dets(e)))
    assert list_passes(engine)[0]["make"] is None                      # no make model given
    rec2 = PassRecorder(engine, [].append, clock=lambda: 1.0, make_model=_MakeRule())
    e2 = event(2, 100)
    add_types(rec2, e2, top="light_vehicle")
    add_makes(rec2, e2, scania=1.0)
    rec2.on_update(LiveUpdate(provisional=[e2], detections=dets(e2)))
    row = {r["pass_uid"]: r for r in list_passes(engine)}[event_id(e2)]
    assert row["vehicle_type"] == "light_vehicle" and row["make"] is None


@pytest.mark.parametrize("height, want", [(300, "light_vehicle"), (1000, "truck")])
def test_side_view_height_decides_the_type(engine, height, want):
    rec = PassRecorder(engine, [].append, clock=lambda: 1.0, light_max_height={"557": 700.0})
    e = event(1, 0)
    add_types(rec, e)                                    # the model says container carrier
    d = {(p.camera, p.track_id): [Detection(f * 0.25, f, "car", 0.9, (0, 0, 1300, height), p.track_id)
                                  for f in (0, 5, 10)] for p in e.passes}
    rec.on_update(LiveUpdate(provisional=[e], detections=d))
    assert list_passes(engine)[0]["vehicle_type"] == want


def test_faster_camera_votes_by_time_not_by_frame(engine):
    from backend.plates.plate_reading import VEHICLE, PlateRead
    for i, (every, want) in enumerate([(None, "BQB7404"), ({"561": 2}, None)]):
        rec = PassRecorder(engine, [].append, clock=lambda: 1.0, sample_every=every)
        e = event(i + 1, i * 1000)
        add_types(rec, e)
        rec.on_update(LiveUpdate(finalized=[e], detections=dets(e)))
        reads = EventReads(plate_reads=[PlateRead("BQB7404", VEHICLE, 0.9, "561", f) for f in (0, 2)])
        assert rec.on_reads(event_id(e), reads).plate == want


def test_side_height_ignores_a_stray_tall_box_at_a_faster_rate(engine):
    # four tall boxes in 0.3 s: more than the 3rd tallest covers at 10 fps
    heights = [300] * 20 + [1000] * 4
    for i, (every, want) in enumerate([(None, "truck"), ({"557": 2}, "light_vehicle")]):
        rec = PassRecorder(engine, [].append, clock=lambda: 1.0, light_max_height={"557": 700.0},
                           sample_every=every)
        e = event(i + 1, i * 1000)
        add_types(rec, e)
        d = {(p.camera, p.track_id): [Detection(f * 0.1, f * 2, "car", 0.9, (0, 0, 1300, h), p.track_id)
                                      for f, h in enumerate(heights)] for p in e.passes}
        rec.on_update(LiveUpdate(provisional=[e], detections=d))
        rows = {r["pass_uid"]: r for r in list_passes(engine)}
        assert rows[event_id(e)]["vehicle_type"] == want


def test_evidence_is_saved_before_the_crops_are_deleted(engine):
    order = []
    rec = PassRecorder(engine, lambda job: None, source="replay", clock=lambda: 1.0,
                       evidence=lambda uid, items: order.append(
                           ("evidence", uid, [(i.slot, i.value, i.path) for i in items])),
                       discard=lambda crops: order.append(("discard", [c.path for c in crops])))
    e = event(1, 0)
    add_types(rec, e)
    rec.add_crop(SpooledCrop("557", 1, 5, 1.25, (0, 0, 800, 300), (0, 0), "/x.jpg"))
    rec.on_update(LiveUpdate(finalized=[e], detections=dets(e)))
    assert order == []
    reads = EventReads()
    for f in (5, 6):
        reads.code_reads[("557", f)] = [FrameRead("557", f, "verified", A, "45G1")]
    rec.on_reads(event_id(e), reads)
    assert order == [("evidence", event_id(e), [("code1", A, "/x.jpg")]), ("discard", ["/x.jpg"])]
