"""Tests for live event assembly: same events as the batch pipeline, finalised in time."""

import csv
from datetime import datetime
from pathlib import Path

import pytest

from backend.detection.events import extract_events
from backend.cameras.camera_config import CameraConfig, load_camera_configs
from backend.detection.tracks import Detection
from backend.cameras.recording_names import RecordingInfo, parse_recording_name
from backend.detection.live_events import LiveEventAssembler, event_id
from backend.cameras.live_source import replay_files

root_dir = Path(__file__).resolve().parents[2]

START = datetime(2026, 11, 13, 9, 0, 0)
LANE = ((0, 0), (5000, 0), (5000, 1440), (0, 1440))


def cfg(cam, role, **kw):
    return CameraConfig(camera=cam, role=role, lane=LANE, min_box_px=0, **kw)


CONFIGS = {"561": cfg("561", "cab"), "558": cfg("558", "codes")}
RECS = {c: RecordingInfo(c, START) for c in CONFIGS}


def track(cam, tid, t0, t1, step=0.25):
    n = int((t1 - t0) / step) + 1
    return [Detection(t=t0 + i * step, frame=int((t0 + i * step) * 20), label="truck", conf=0.9,
                      box=(1000, 400, 2000, 1200), track_id=tid) for i in range(n)]


def pass_sets(events):
    return sorted(tuple(sorted((p.camera, p.track_id) for p in e.passes)) for e in events)


def two_trucks():
    return {"561": track("561", 1, 10, 20) + track("561", 2, 100, 110),
            "558": track("558", 7, 15, 30) + track("558", 8, 105, 120)}


def test_replay_matches_batch():
    tracks = two_trucks()
    batch = extract_events(tracks, CONFIGS, RECS).events
    live = LiveEventAssembler(CONFIGS, RECS).replay(tracks)
    assert pass_sets(e for _, e in live) == pass_sets(batch) == [(("558", 7), ("561", 1)),
                                                                (("558", 8), ("561", 2))]


def test_event_is_final_about_a_minute_after_the_truck_leaves():
    live = LiveEventAssembler(CONFIGS, RECS)
    finalised = live.replay(two_trucks())
    first_time, first = finalised[0]
    assert pass_sets([first]) == [(("558", 7), ("561", 1))]
    lag = (first_time - first.end).total_seconds()
    assert live.final_after_end_s < lag < live.final_after_end_s + 10


def test_provisional_until_final_and_reported_once():
    live = LiveEventAssembler(CONFIGS, RECS)
    for cam, dets in {"561": track("561", 1, 0, 10), "558": track("558", 7, 5, 20)}.items():
        for d in dets:
            live.add_frame(cam, d.t, [d])
    for cam in CONFIGS:
        live.add_frame(cam, 30.0, [])                  # tracks ended, event not yet final
    up = live.update()
    assert len(up.provisional) == 1 and not up.finalized
    for cam in CONFIGS:
        live.add_frame(cam, 200.0, [])
    up = live.update()
    assert len(up.finalized) == 1 and not up.provisional
    assert not live.update().finalized                 # never reported twice


def test_track_in_progress_holds_the_event():
    live = LiveEventAssembler(CONFIGS, RECS)
    for d in track("561", 1, 0, 10):
        live.add_frame("561", d.t, [d])
    for d in track("558", 7, 5, 300):                 # truck stands under 558 for minutes
        live.add_frame("558", d.t, [d])
    live.add_frame("561", 300.0, [])
    assert not live.update().finalized


def test_parked_car_outside_the_lane_does_not_hold_the_event():
    lane = ((0, 0), (3000, 0), (3000, 1440), (0, 1440))
    configs = {c: CameraConfig(camera=c, role=r, lane=lane, min_box_px=0)
               for c, r in (("561", "cab"), ("558", "codes"))}
    live = LiveEventAssembler(configs, RECS)
    for cam, dets in {"561": track("561", 1, 0, 10), "558": track("558", 7, 5, 20)}.items():
        for d in dets:
            live.add_frame(cam, d.t, [d])
    # a car parked beside the lane, re-tracked under a new id once the truck no longer hides it
    parked = [Detection(t=12 + i * 0.25, frame=0, label="car", conf=0.5, box=(3800, 100, 4000, 250), track_id=9)
              for i in range(int(288 / 0.25))]
    for d in parked:
        live.add_frame("561", d.t, [d])
    live.add_frame("558", 300.0, [])
    up = live.update()
    assert len(up.finalized) == 1 and up.in_view == set()


@pytest.mark.parametrize("box, held", [
    ((2500, 820, 2770, 920), False),     # car park behind the lane: small and far
    ((1000, 800, 2300, 1100), False),    # big enough, but its wheels are behind the lane
    ((1000, 400, 2300, 1300), True),     # a truck standing in the lane
])
def test_only_a_vehicle_near_enough_to_pass_holds_the_event(box, held):
    # A side camera looks across the lane, so its lane polygon also covers the car park behind.
    configs = {"561": cfg("561", "cab"),
               "557": CameraConfig(camera="557", role="side", lane=LANE, min_box_px=1200, min_bottom_px=1250)}
    live = LiveEventAssembler(configs, {c: RecordingInfo(c, START) for c in configs})
    for d in track("561", 1, 0, 10):
        live.add_frame("561", d.t, [d])
    for i in range(int(195 / 0.25)):     # first seen while the truck passes, still there minutes later
        t = 5 + i * 0.25
        live.add_frame("557", t, [Detection(t=t, frame=0, label="car", conf=0.5, box=box, track_id=9)])
    live.add_frame("561", 200.0, [])
    up = live.update()
    assert len(up.finalized) == (0 if held else 1)
    assert len(up.in_view) == (1 if held else 0)


def test_held_event_keeps_its_tracks_past_keep_s():
    live = LiveEventAssembler(CONFIGS, RECS, keep_s=60)
    for d in track("561", 1, 0, 10):
        live.add_frame("561", d.t, [d])
    standing = track("558", 7, 5, 300)               # truck stands under 558 for minutes
    for i, d in enumerate(standing):
        live.add_frame("558", d.t, [d])
        live.add_frame("561", d.t, [])
        if d.t > 20 and i % 20 == 0:                 # 561's track has ended by then
            up = live.update()
            assert not up.finalized and len(up.provisional) == 1
    for cam in CONFIGS:
        live.add_frame(cam, 400.0, [])
    up = live.update()
    assert pass_sets(up.finalized) == [(("558", 7), ("561", 1))]


def test_in_view_while_a_track_is_in_progress_then_left():
    live = LiveEventAssembler(CONFIGS, RECS)
    for d in track("561", 1, 0, 10):
        live.add_frame("561", d.t, [d])
    for d in track("558", 7, 5, 40):                  # still under 558 after 561 has ended
        live.add_frame("558", d.t, [d])
    live.add_frame("561", 40.0, [])
    up = live.update()
    assert len(up.provisional) == 1 and up.in_view == {event_id(up.provisional[0])}
    live.add_frame("558", 50.0, [])                   # 558 has lost it too
    live.add_frame("561", 50.0, [])
    up = live.update()
    assert len(up.provisional) == 1 and not up.finalized and up.in_view == set()


def test_slowest_camera_sets_now():
    live = LiveEventAssembler(CONFIGS, RECS)
    live.add_frame("561", 100.0, [])
    assert live.now() is None                          # 558 has not reported yet
    live.add_frame("558", 40.0, [])
    assert live.now() == datetime(2026, 11, 13, 9, 0, 40)


def test_stalled_camera_is_left_out_of_now():
    live = LiveEventAssembler(CONFIGS, RECS)
    live.add_frame("561", 100.0, [])
    live.add_frame("558", 40.0, [])
    live.set_stalled("558", True)
    assert live.now() == datetime(2026, 11, 13, 9, 1, 40)
    live.set_stalled("558", False)
    assert live.now() == datetime(2026, 11, 13, 9, 0, 40)


def test_update_hands_over_kept_detections():
    live = LiveEventAssembler(CONFIGS, RECS)
    for cam, dets in {"561": track("561", 1, 0, 10), "558": track("558", 7, 5, 20)}.items():
        for d in dets:
            live.add_frame(cam, d.t, [d])
    for cam in CONFIGS:
        live.add_frame(cam, 30.0, [])
    up = live.update()
    assert set(up.detections) == {("561", 1), ("558", 7)}
    assert len(up.detections[("558", 7)]) == len(track("558", 7, 5, 20))


def test_event_id_is_stable():
    e = extract_events(two_trucks(), CONFIGS, RECS).events[0]
    assert event_id(e) == "20261113-090010_561_1"


FOOTAGE_TRACKS = root_dir / "results" / "events" / "tracks.csv"


@pytest.mark.skipif(not FOOTAGE_TRACKS.exists() or not (root_dir / "videos").exists(),
                    reason="12 Aug tracks/footage not present (gitignored)")
def test_replay_of_the_12_aug_hour_gives_the_batch_events():
    configs = load_camera_configs(root_dir / "config" / "cameras.yaml")
    recs = {c: parse_recording_name(p.name) for c, (p,) in replay_files([root_dir / "videos"]).items()}
    tracks = {}
    with open(FOOTAGE_TRACKS) as f:
        for r in csv.DictReader(f):
            tracks.setdefault(r["camera"], []).append(Detection(
                float(r["t"]), int(r["frame"]), r["label"], float(r["conf"]),
                tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2")), int(r["track_id"])))
    batch = extract_events(tracks, configs, recs).events
    live = LiveEventAssembler(configs, recs).replay(tracks)
    assert len(batch) == 16
    assert pass_sets(e for _, e in live) == pass_sets(batch)
    assert all(t is not None for t, _ in live)        # all final before the recording ended


class TestLeavingTruck:
    """drop_leaving in live order: the leaving truck may still be in view, or already forgotten."""
    CONFIGS = {"561": cfg("561", "cab", direction="+y", moved_px=120, leaving_px=200),
               "558": cfg("558", "codes", direction="-y", moved_px=120, leaving_px=200)}

    @staticmethod
    def moving(cam, tid, t0, t1, y0, y1):
        dets = track(cam, tid, t0, t1)
        n = max(1, len(dets) - 1)
        return [Detection(d.t, d.frame, d.label, d.conf,
                          (1000, y0 + (y1 - y0) * i / n, 2000, y0 + (y1 - y0) * i / n + 800), tid)
                for i, d in enumerate(dets)]

    def replay(self, tracks, **kw):
        live = LiveEventAssembler(self.CONFIGS, RECS, **kw)
        return [e for _, e in live.replay(tracks)]

    def test_leaving_truck_still_in_view_when_the_event_would_be_final(self):
        false_entry = self.moving("561", 1, 10, 20, 400, 800)
        out = self.moving("558", 2, 5, 25, 0, 500)               # drives out, then waits in view
        out += [Detection(d.t, d.frame, d.label, d.conf, out[-1].box, 2)
                for d in track("558", 2, 25.25, 300)]
        assert self.replay({"561": false_entry, "558": out}) == []

    def test_dropped_event_does_not_come_back_when_old_tracks_are_forgotten(self):
        out = self.moving("561", 1, 0, 10, 1500, 400)
        false_entry = self.moving("561", 2, 30, 35, 400, 800)     # ends 25 s after the leaving track
        later = self.moving("558", 3, 400, 405, 1000, 900)        # keeps the clock running
        assert self.replay({"561": out + false_entry, "558": later}, keep_s=100.0) == []

    def test_arrival_is_still_reported(self):
        tracks = {"561": self.moving("561", 1, 10, 20, 400, 1500),
                  "558": self.moving("558", 2, 15, 30, 1500, 400)}
        assert pass_sets(self.replay(tracks)) == [(("558", 2), ("561", 1))]
