"""Tests for footage helpers (no video files or models needed)."""

from datetime import datetime
from pathlib import Path

import pytest

from backend.detection.footage import (in_entry_lane_now, CameraConfig, Detection, RecordingInfo,
                                       TrackWriter, group_by_track, load_camera_configs,
                                       parse_recording_name, pass_rejections, point_in_polygon,
                                       wall_clock)

root_dir = Path(__file__).resolve().parents[2]

NAME = "vlc-record-2026-08-12-09h15m42s-rtsp___175.138.143.18_558_Streaming_Channels_101-.mp4"
SQUARE = ((0, 0), (1000, 0), (1000, 1000), (0, 1000))


def det(t, area_side=100.0, conf=0.9, track_id=None, at=(0.0, 0.0)):
    x, y = at
    return Detection(t=t, frame=int(t * 20), label="truck", conf=conf,
                     box=(x, y, x + area_side, y + area_side), track_id=track_id)


class TestRecordingName:
    def test_parses_camera_and_start(self):
        info = parse_recording_name(NAME)
        assert info.camera == "558"
        assert info.started_at == datetime(2026, 8, 12, 9, 15, 42)

    def test_accepts_full_path(self):
        assert parse_recording_name("/x/videos/" + NAME).camera == "558"

    def test_rejects_other_names(self):
        assert parse_recording_name("clip.mp4") is None

    def test_wall_clock(self):
        info = parse_recording_name(NAME)
        assert wall_clock(info, 90.5) == datetime(2026, 8, 12, 9, 17, 12, 500000)

    def test_parses_own_recordings(self):
        info = parse_recording_name("/rec/2026-11-13/0900/cam561_2026-11-13_09-00-02.mkv")
        assert info == RecordingInfo("561", datetime(2026, 11, 13, 9, 0, 2))
        assert parse_recording_name("cam561_2026-11-13.mkv") is None


def test_clock_offsets_file_overrides_config(tmp_path):
    cfg = tmp_path / "cameras.yaml"
    cfg.write_text("cameras:\n"
                   "  558: {role: codes, lane: [[0,0],[1,0],[1,1]], clock_offset_s: [[0, 6.59], [2090, 8.43]]}\n"
                   "  561: {role: cab, lane: [[0,0],[1,0],[1,1]], clock_offset_s: 3.16}\n")
    videos = tmp_path / "0900"
    videos.mkdir()
    assert load_camera_configs(cfg, videos_dir=videos)["558"].offset_at(3000) == 8.43   # no file yet
    (videos / "clock_offsets.yaml").write_text("558: 1.25\n")
    configs = load_camera_configs(cfg, videos_dir=videos)
    assert configs["558"].offset_at(3000) == 1.25
    assert configs["561"].offset_at(0) == 3.16          # not measured: config value kept


def test_own_recordings_do_not_get_the_12_aug_offsets(tmp_path):
    cfg = tmp_path / "cameras.yaml"
    cfg.write_text("cameras:\n"
                   "  558: {role: codes, lane: [[0,0],[1,0],[1,1]], clock_offset_s: [[0, 6.59], [2090, 8.43]]}\n"
                   "  561: {role: cab, lane: [[0,0],[1,0],[1,1]], clock_offset_s: 3.16}\n")
    hour = tmp_path / "1300"
    hour.mkdir()
    (hour / "cam558_2026-12-23_13-00-02.mkv").touch()
    configs = load_camera_configs(cfg, videos_dir=hour)
    assert configs["558"].offset_at(3000) == 0 and configs["561"].offset_at(0) == 0
    (hour / "clock_offsets.yaml").write_text("558: 1.25\n")      # a measured value still wins
    configs = load_camera_configs(cfg, videos_dir=hour)
    assert configs["558"].offset_at(0) == 1.25 and configs["561"].offset_at(0) == 0


class TestCameraConfig:
    def write(self, tmp_path, text):
        path = tmp_path / "cameras.yaml"
        path.write_text(text)
        return path

    def test_loads_roles_lane_and_offsets(self, tmp_path):
        configs = load_camera_configs(self.write(tmp_path, """
cameras:
  558:
    role: codes
    lane: [[0, 0], [10, 0], [10, 10]]
    min_box_px: 500
    clock_offset_s: [[2090, 8.4], [0, 6.6]]
  557:
    role: ignore
"""))
        cfg = configs["558"]
        assert cfg.role == "codes" and cfg.min_box_px == 500
        assert cfg.lane == ((0, 0), (10, 0), (10, 10))
        assert cfg.clock_offsets == ((0, 6.6), (2090, 8.4))    # sorted
        assert configs["557"].role == "ignore"

    def test_single_number_offset(self, tmp_path):
        configs = load_camera_configs(self.write(tmp_path, """
cameras:
  561: {role: cab, lane: [[0, 0], [1, 0], [1, 1]], clock_offset_s: 3.2}
"""))
        assert configs["561"].offset_at(0) == configs["561"].offset_at(5000) == 3.2

    def test_offset_is_a_step_function(self):
        cfg = CameraConfig("558", "codes", SQUARE, clock_offsets=((0, 6.6), (2090, 8.4)))
        assert cfg.offset_at(0) == 6.6
        assert cfg.offset_at(2089.9) == 6.6
        assert cfg.offset_at(2090) == 8.4

    def test_side_camera_settings(self, tmp_path):
        configs = load_camera_configs(self.write(tmp_path, """
cameras:
  560:
    role: side
    lane: [[0, 0], [1, 0], [1, 1]]
    direction: -x
    min_bottom_px: 1250
    stationary_s: 10
    anchor: end
    merge_gap_s: 40
    opens_events: false
"""))
        cfg = configs["560"]
        assert (cfg.role, cfg.direction, cfg.min_bottom_px, cfg.stationary_s) == ("side", "-x", 1250, 10)
        assert (cfg.anchor, cfg.merge_gap_s, cfg.opens_events) == ("end", 40, False)

    def test_defaults_leave_new_checks_off(self, tmp_path):
        cfg = load_camera_configs(self.write(tmp_path, """
cameras:
  561: {role: cab, lane: [[0, 0], [1, 0], [1, 1]]}
"""))["561"]
        assert cfg.direction is None and cfg.min_bottom_px is None and cfg.stationary_s is None
        assert cfg.anchor == "start" and cfg.merge_gap_s is None and cfg.opens_events

    @pytest.mark.parametrize("bad", ["direction: left", "anchor: middle"])
    def test_rejects_bad_direction_or_anchor(self, tmp_path, bad):
        with pytest.raises(ValueError):
            load_camera_configs(self.write(tmp_path, f"""
cameras:
  560:
    role: side
    lane: [[0, 0], [1, 0], [1, 1]]
    {bad}
"""))

    def test_rejects_unknown_role(self, tmp_path):
        with pytest.raises(ValueError, match="role"):
            load_camera_configs(self.write(tmp_path, "cameras:\n  1: {role: parking}\n"))

    def test_active_camera_needs_lane(self, tmp_path):
        with pytest.raises(ValueError, match="lane"):
            load_camera_configs(self.write(tmp_path, "cameras:\n  1: {role: codes}\n"))

    def test_wall_clock_applies_offset(self):
        info = parse_recording_name(NAME)
        assert wall_clock(info, 10, 6.5) == datetime(2026, 8, 12, 9, 15, 58, 500000)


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


def test_cameras_yaml_sets_movement_and_height_rules():
    cfg = load_camera_configs(root_dir / "config" / "cameras.yaml")
    assert {c for c, k in cfg.items() if k.moved_px == 120} == {"557", "558", "559", "560", "561"}
    assert {c for c, k in cfg.items() if k.leaving_px == 200} == {"558", "559", "561"}
    assert {c: k.light_max_height_px for c, k in cfg.items() if k.light_max_height_px} == {"557": 700, "560": 700}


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
