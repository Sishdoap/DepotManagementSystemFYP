"""Tests for per-camera frame rates (backend/cameras/frame_rate.py) and the rules that depend on them."""

import pytest

from backend.cameras.camera_config import CameraConfig, at_frame_rate
from backend.detection.tracks import Detection, entry_progress
from backend.cameras.frame_rate import (independent_reads, parse_camera_rates, rate_of,
                                        scaled_count, vote_gaps)
from backend.container_codes.voting import FrameRead
from backend.text_reading.truck_reads import EventReads, fuse_event
from backend.plates.plate_reading import VEHICLE, PlateRead

LANE = ((0, 0), (5000, 0), (5000, 1440), (0, 1440))


def plates(plate, *frames, camera="561", conf=0.9):
    return [PlateRead(plate, VEHICLE, conf, camera, f) for f in frames]


def codes(*items, camera="557"):
    """EventReads from (frame, status, code) items."""
    return EventReads(code_reads={(camera, f): [FrameRead(camera, f, st, c, "22G1")] for f, st, c in items})


class TestScaling:
    @pytest.mark.parametrize("n, every, want", [
        (3, 5, 3), (3, 2, 6), (3, 1, 11), (5, 2, 11), (1, 2, 1), (1, 1, 1), (3, 10, 2)])
    def test_counts_keep_their_duration(self, n, every, want):
        assert scaled_count(n, rate_of(every)) == want

    def test_base_rate_changes_nothing(self):
        cfg = CameraConfig("557", "side", LANE, min_detections=5)
        assert at_frame_rate(cfg, 5) == cfg
        assert vote_gaps({"561": 5, "557": 10}) == {}

    def test_config_at_a_faster_rate(self):
        cfg = at_frame_rate(CameraConfig("557", "side", LANE, min_detections=5), 2)
        assert (cfg.min_detections, cfg.rate) == (11, 2.5)

    def test_movement_ignores_a_jumping_box_of_the_same_duration(self):
        # 0.1 s apart; the last three boxes (0.2 s) jump, the vehicle itself stands still
        cfg = CameraConfig("561", "cab", LANE, direction="+y")
        d = [Detection(i * 0.1, i * 2, "truck", 0.9, (0, y, 100, y + 100), 1)
             for i, y in enumerate([0] * 13 + [500] * 3)]
        assert entry_progress(d, cfg) == 500
        assert entry_progress(d, at_frame_rate(cfg, 2)) < 500 / 1.5


class TestParse:
    def test_single_cameras_over_the_default(self):
        assert parse_camera_rates(["561=2"], ["561", "557"]) == {"561": 2, "557": 5}
        assert parse_camera_rates(None, ["561"], 4) == {"561": 4}

    @pytest.mark.parametrize("bad", ["561", "561=0", "561=x", "999=2", "=2"])
    def test_bad_items(self, bad):
        with pytest.raises(ValueError):
            parse_camera_rates([bad], ["561", "557"])


class TestVotes:
    def test_neighbouring_frames_do_not_confirm_each_other(self):
        r = EventReads(plate_reads=plates("KQ6028", 20, 22))
        assert fuse_event(r)[1].plate == "KQ6028"                      # what a bare frame count accepts
        assert fuse_event(r, gaps={"561": 5})[1].plate is None

    def test_plate_read_apart_in_time_is_kept(self):
        # 23 Dec 14:54, camera 561 at 10 fps: read on these frames, 0.1 to 0.8 s apart
        r = EventReads(plate_reads=plates("WKA1234", 28, 30, 36) + plates("KA1284", 22))
        out = fuse_event(r, gaps={"561": 5})[1]
        assert (out.plate, out.support) == ("WKA1234", 2)

    def test_repeated_misread_does_not_outvote_the_plate(self):
        r = EventReads(plate_reads=plates("BAD123", 10, 12, 14) + plates("BPA8281", 0, 6))
        assert fuse_event(r)[1].plate == "BAD123"
        assert fuse_event(r, gaps={"561": 5})[1].plate == "BPA8281"

    def test_cameras_without_a_gap_keep_every_vote(self):
        r = plates("A1234", 0, 1, 2, camera="557") + plates("A1234", 0, 1, 2)
        kept = independent_reads(r, {"561": 5}, value=lambda x: x.plate, strength=lambda x: x.conf)
        assert [(x.camera, x.frame) for x in kept] == [("557", 0), ("557", 1), ("557", 2), ("561", 0)]

    def test_strongest_reading_stands_for_its_group(self):
        r = codes((0, "inferred", "CSNU1817063"), (2, "verified", "CSNU1817063"),
                  (6, "inferred", "CSNU1817063"))
        code = fuse_event(r, gaps={"557": 5})[0]
        assert (code.code, code.status, code.support) == ("CSNU1817063", "verified", 2)

    def test_code_seen_for_an_instant_is_rejected(self):
        r = codes((0, "verified", "CSNU1817063"), (2, "verified", "CSNU1817063"))
        assert fuse_event(r)[0].code == "CSNU1817063"
        assert fuse_event(r, gaps={"557": 5})[0].code is None
