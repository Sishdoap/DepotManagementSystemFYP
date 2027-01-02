"""Tests for recording names and the camera setup (no video files needed)."""

from datetime import datetime
from pathlib import Path

import pytest

from backend.cameras.camera_config import CameraConfig, load_camera_configs
from backend.cameras.recording_names import RecordingInfo, parse_recording_name, wall_clock

root_dir = Path(__file__).resolve().parents[2]

NAME = "vlc-record-2026-08-12-09h15m42s-rtsp___175.138.143.18_558_Streaming_Channels_101-.mp4"
SQUARE = ((0, 0), (1000, 0), (1000, 1000), (0, 1000))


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


def test_cameras_yaml_sets_movement_and_height_rules():
    cfg = load_camera_configs(root_dir / "config" / "cameras.yaml")
    assert {c for c, k in cfg.items() if k.moved_px == 120} == {"557", "558", "559", "560", "561"}
    assert {c for c, k in cfg.items() if k.leaving_px == 200} == {"558", "559", "561"}
    assert {c: k.light_max_height_px for c, k in cfg.items() if k.light_max_height_px} == {"557": 700, "560": 700}
