"""Tests for the files the live run and the gate replay share with the web pages."""

import numpy as np

import sys
from pathlib import Path

current_dir = Path(__file__).resolve().parent
root_dir = current_dir.parent

if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from PIL import Image

from src.dashboard_io import clear_frames, write_gate_frame


class TestGateFrames:
    def picture(self, tmp_path, colour):
        path = tmp_path / "truck.jpg"
        Image.new("RGB", (200, 100), colour).save(path)
        return path

    def test_shows_the_picture_with_its_annotation(self, tmp_path):
        frames = tmp_path / "frames"
        write_gate_frame("A", self.picture(tmp_path, (200, 0, 0)), frame_dir=frames, annotation="CSQU3054383")
        img = Image.open(frames / "gate_A.png").convert("RGB")
        assert img.size == (200, 100) and img.getpixel((5, 5))[0] > 150
        assert img.getpixel((190, 90)) == (0, 0, 0)          # the strip behind the text
        assert not list(frames.glob("*.tmp"))

    def test_grey_without_a_picture_and_replaced_by_the_next(self, tmp_path):
        frames = tmp_path / "frames"
        write_gate_frame("A", None, frame_dir=frames)
        assert Image.open(frames / "gate_A.png").getpixel((5, 5)) == (40, 40, 40)
        write_gate_frame("A", self.picture(tmp_path, (0, 0, 200)), frame_dir=frames)
        assert Image.open(frames / "gate_A.png").getpixel((5, 5))[2] > 150

    def test_clear_frames(self, tmp_path):
        frames = tmp_path / "frames"
        write_gate_frame("A", None, frame_dir=frames)
        clear_frames(frames)
        assert not list(frames.iterdir())
        clear_frames(tmp_path / "none")


class TestLiveFiles:
    """Files the live pipeline writes for the web pages."""

    def test_camera_preview_round_trip(self, tmp_path):
        from src.dashboard_io import write_camera_preview
        img = np.zeros((1440, 5120, 3), np.uint8)
        path = write_camera_preview("557", img, [(100, 100, 900, 600, "#3")], live_dir=tmp_path,
                                    label="11:06:02")
        assert path == tmp_path / "cam_557.jpg"
        img = Image.open(path)
        assert img.format == "JPEG" and img.size == (1920, 540)
        assert not list(tmp_path.glob("*.tmp"))

    def test_thumbnail_and_status(self, tmp_path):
        from src.dashboard_io import (read_status, thumbnail_path, write_pass_thumbnail,
                                      write_status)
        p = write_pass_thumbnail("uid1", "561", np.zeros((900, 1800, 3), np.uint8), live_dir=tmp_path)
        assert p == thumbnail_path("uid1", "561", live_dir=tmp_path) and p.exists()
        assert Image.open(p).size == (1600, 800)          # enlarged in the UI: not shrunk to card size
        assert read_status(live_dir=tmp_path) is None
        write_status({"mode": "replay", "lag_s": 3.0}, live_dir=tmp_path)
        assert read_status(live_dir=tmp_path) == {"mode": "replay", "lag_s": 3.0}

    def test_mask_plate(self):
        from src.dashboard_io import mask_plate
        assert mask_plate("BQB7404") == "BQB•••4"
        assert mask_plate("T/BF7421") == "T/BF•••1"
        assert mask_plate("WDX7232A") == "WDX••••A"
        assert mask_plate(None) == "—"
