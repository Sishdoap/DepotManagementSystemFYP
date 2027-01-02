"""Tests for tracked vehicles and the entry-lane rules (no video files or models needed)."""

from pathlib import Path

import pytest

from backend.detection.tracks import (in_entry_lane_now, Detection, TrackWriter, group_by_track,
                                      pass_rejections)
from backend.cameras.camera_config import CameraConfig, load_camera_configs, point_in_polygon

root_dir = Path(__file__).resolve().parents[2]

SQUARE = ((0, 0), (1000, 0), (1000, 1000), (0, 1000))


def det(t, area_side=100.0, conf=0.9, track_id=None, at=(0.0, 0.0)):
    x, y = at
    return Detection(t=t, frame=int(t * 20), label="truck", conf=conf,
                     box=(x, y, x + area_side, y + area_side), track_id=track_id)


class TestLaneFilter:
    def test_point_in_polygon(self):
        assert point_in_polygon(500, 500, SQUARE)
        assert not point_in_polygon(1500, 500, SQUARE)
        # Non-convex: an L shape with the top-right quadrant cut away.
        ell = ((0, 0), (1000, 0), (1000, 500), (500, 500), (500, 1000), (0, 1000))
        assert point_in_polygon(250, 750, ell)
        assert not point_in_polygon(750, 750, ell)

    def test_group_by_track_keeps_overlapping_trucks_apart(self):
        dets = [det(0, track_id=1), det(0, track_id=2), det(0.5, track_id=1), det(0.5, track_id=2)]
        passes = group_by_track(dets + [det(0.2)])               # untracked one ignored
        assert [len(p.detections) for p in passes] == [2, 2]
        assert {p.detections[0].track_id for p in passes} == {1, 2}

    def test_keeps_large_trucks_in_lane(self):
        cfg = CameraConfig("558", "codes", SQUARE, min_box_px=300)
        in_lane = group_by_track([det(t, 400, track_id=1, at=(100, 100)) for t in (0, 0.5, 1)])
        assert [pass_rejections(p, cfg) for p in in_lane] == [[]]

    def test_drops_out_of_lane_small_and_short_passes(self):
        cfg = CameraConfig("558", "codes", SQUARE, min_box_px=300)
        outside = [det(t, 400, track_id=1, at=(2000, 100)) for t in (0, 0.5, 1)]
        small = [det(t, 100, track_id=2, at=(100, 100)) for t in (0, 0.5, 1)]
        short = [det(t, 400, track_id=3, at=(100, 100)) for t in (0, 0.5)]
        assert all(pass_rejections(p, cfg) for p in group_by_track(outside + small + short))

    def test_lane_fraction_threshold(self):
        cfg = CameraConfig("558", "codes", SQUARE, min_box_px=0)
        # 2 of 4 centres in the lane: kept at 0.5, dropped at 0.75.
        dets = [det(0, 100, track_id=1, at=(100, 100)), det(1, 100, track_id=1, at=(100, 100)),
                det(2, 100, track_id=1, at=(2000, 100)), det(3, 100, track_id=1, at=(2000, 100))]
        p = group_by_track(dets)[0]
        assert pass_rejections(p, cfg, min_lane_fraction=0.5) == []
        assert pass_rejections(p, cfg, min_lane_fraction=0.75)

    def test_rejections_list_every_failed_check(self):
        cfg = CameraConfig("559", "backup", SQUARE, min_box_px=300, min_detections=3)
        p = group_by_track([det(0, 100, track_id=1, at=(2000, 100))])[0]
        reasons = pass_rejections(p, cfg)
        assert len(reasons) == 3
        assert reasons[0].startswith("only 1 frames") and reasons[1].startswith("small")
        assert reasons[2].startswith("outside entry lane")

    def moving(self, xs, ys=None, side=400, dt=0.5):
        ys = ys or [100] * len(xs)
        return group_by_track([det(i * dt, side, track_id=1, at=(x, y))
                               for i, (x, y) in enumerate(zip(xs, ys))])[0]

    def test_wrong_way_rejected(self):
        cfg = CameraConfig("557", "side", SQUARE, direction="-x", max_wrong_way_px=200)
        assert pass_rejections(self.moving([100, 300, 500]), cfg)[-1].startswith("moves the wrong way")
        assert pass_rejections(self.moving([500, 300, 100]), cfg) == []
        # Small movement the "wrong" way is tolerated (jitter, short fragments).
        assert pass_rejections(self.moving([100, 150, 200]), cfg) == []

    def test_vertical_direction(self):
        cfg = CameraConfig("558", "codes", SQUARE, direction="-y", max_wrong_way_px=200)
        assert pass_rejections(self.moving([100] * 3, [100, 300, 500]), cfg)
        assert pass_rejections(self.moving([100] * 3, [500, 300, 100]), cfg) == []

    def test_stationary_rejected_only_when_long(self):
        cfg = CameraConfig("557", "side", SQUARE, stationary_s=10, stationary_px=300)
        parked = self.moving([100, 110, 120], dt=6.0)        # 12 s, moved 20 px
        brief = self.moving([100, 110, 120], dt=1.0)         # 2 s
        assert pass_rejections(parked, cfg)[-1].startswith("stationary")
        assert pass_rejections(brief, cfg) == []

    def test_far_vehicle_rejected_by_bottom_edge(self):
        cfg = CameraConfig("557", "side", SQUARE, min_bottom_px=450)
        far = self.moving([100, 110, 120], ys=[10, 10, 10], side=400)    # bottom 410
        near = self.moving([100, 110, 120], ys=[10, 60, 60], side=400)   # bottom reaches 460
        assert pass_rejections(far, cfg)[-1].startswith("far")
        assert pass_rejections(near, cfg) == []

    def test_kept_pass_has_no_rejections(self):
        cfg = CameraConfig("558", "codes", SQUARE, min_box_px=300)
        p = group_by_track([det(t, 400, track_id=1, at=(100, 100)) for t in (0, 0.5, 1)])[0]
        assert pass_rejections(p, cfg) == []


@pytest.mark.parametrize("camera, box, shown", [
    ("557", (1000, 100, 3000, 1400), True),       # truck in the near lane
    ("557", (2000, 700, 2300, 900), False),       # car parked behind the lane
    ("557", (1000, 300, 2300, 1040), False),      # big, but beyond the barrier
    ("561", (2000, 300, 2800, 1100), True),
    ("561", (4300, 500, 5100, 1300), False),      # camera bracket, right of the lane
])
def test_preview_boxes_only_vehicles_in_the_entry_lane(camera, box, shown):
    cfg = load_camera_configs(root_dir / "config" / "cameras.yaml")[camera]
    assert in_entry_lane_now(Detection(0.0, 0, "car", 0.9, box, 1), cfg) is shown


def test_best_is_the_largest_detection():
    p = group_by_track([det(0, 50, track_id=1), det(0.5, 300, track_id=1), det(1.0, 120, track_id=1)])[0]
    assert p.best.t == 0.5


def test_saved_tracks(tmp_path):
    w = TrackWriter(tmp_path / "sub" / "tracks.csv")
    w.write("561", [Detection(1.25, 25, "truck", 0.875, (1.0, 2.0, 3.5, 4.0), 7),
                    Detection(1.25, 25, "truck", 0.9, (0, 0, 1, 1), None)])   # no id: not a track
    w.write("558", [])
    w.close()
    assert (tmp_path / "sub" / "tracks.csv").read_text().splitlines() == [
        "camera,track_id,t,frame,label,conf,x1,y1,x2,y2", "561,7,1.25,25,truck,0.875,1.0,2.0,3.5,4.0"]
