"""Tests for the plate detector's data helpers and seam (src/plate_detector.py)."""

import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import numpy as np
import pytest

from src.live_ocr import SpooledCrop, TextBox, TextReader, read_crop
from src.plate_detector import (PlateBox, PlateDetector, parse_boxes, plate_patch,
                                read_detected_plates, region_yolo_lines)


class FakeDetector(PlateDetector):
    def __init__(self, boxes):
        self.boxes = boxes
        self.calls = 0

    def detect(self, image_rgb):
        self.calls += 1
        return list(self.boxes)


class FakeReader(TextReader):
    """A small image is a plate patch: reads the plate. The whole crop: a fleet number high
    on the cab and a plate-like text low on it (what the OCR-only reader would take)."""

    def __init__(self, plate="BQB 7404"):
        self.plate = plate
        self.sizes = []

    def read(self, image_rgb):
        h, w = image_rgb.shape[:2]
        self.sizes.append((w, h))
        if w < 1000:
            return [TextBox(self.plate, 0.95, ((5, 5), (w - 5, 5), (w - 5, h - 5), (5, h - 5)))]
        return [TextBox("SG 3281", 0.9, ((300, 40), (420, 40), (420, 70), (300, 70))),
                TextBox("WDX 7232", 0.9, ((700, 250), (820, 250), (820, 280), (700, 280)))]


def crop():
    return SpooledCrop("561", 1, 7, 1.0, (10.0, 10.0, 1010.0, 310.0), (0, 0), "/x.jpg")


IMG = np.zeros((330, 1100, 3), np.uint8)
PLATE = PlateBox(400, 250, 560, 280, 0.8)


def test_plate_patch_cuts_with_margin_and_enlarges():
    patch, (ox, oy), s = plate_patch(IMG, PLATE)
    assert (ox, oy) == (376, 245) and s == pytest.approx(3.2)          # 96 px / 30 px
    assert patch.shape[0] == round(40 * 3.2) and patch.shape[1] == round(208 * 3.2)
    big, _, s1 = plate_patch(IMG, PlateBox(0, 0, 500, 200, 0.9))
    assert s1 == 1.0                                                    # already big enough


def test_detected_plate_read_and_mapped_back_to_the_truck_box():
    reads = read_detected_plates(FakeReader(), FakeDetector([PLATE]), IMG, truck_box=crop().box,
                                 origin=(0, 0), camera="561", frame=7)
    assert [(r.plate, r.kind, r.camera, r.frame) for r in reads] == [("BQB7404", "vehicle", "561", 7)]
    x1, y1, x2, y2 = reads[0].box
    assert x1 == pytest.approx((376 + 5 / 3.2 - 10) / 1000, abs=1e-3) and y2 < 0.93


def test_plate_modes():
    det = FakeDetector([PLATE])
    _, ocr = read_crop(FakeReader(), IMG, crop(), codes=False, plates=True)
    assert [r.plate for r in ocr] == ["WDX7232"] and det.calls == 0     # baseline: low text only
    _, d = read_crop(FakeReader(), IMG, crop(), codes=False, plates=True,
                     plate_detector=det, plate_mode="detector")
    assert [r.plate for r in d] == ["BQB7404"]
    _, both = read_crop(FakeReader(), IMG, crop(), codes=False, plates=True,
                        plate_detector=det, plate_mode="both")
    assert sorted(r.plate for r in both) == ["BQB7404", "WDX7232"]
    _, none = read_crop(FakeReader(), IMG, crop(), codes=False, plates=True,
                        plate_detector=FakeDetector([]), plate_mode="detector")
    assert none == []                                                   # no box, no plate
    with pytest.raises(ValueError):
        read_crop(FakeReader(), IMG, crop(), codes=False, plates=True, plate_mode="detector")


def test_detector_mode_skips_the_whole_crop_ocr_when_no_codes_are_read():
    r = FakeReader()
    read_crop(r, IMG, crop(), codes=False, plates=True, plate_detector=FakeDetector([PLATE]),
              plate_mode="detector")
    assert all(w < 1000 for w, _ in r.sizes)                            # only the plate patch


def test_parse_boxes():
    assert parse_boxes("10 20 30 40;1 2 3 4") == [(10, 20, 30, 40), (1, 2, 3, 4)]
    assert parse_boxes("") == [] and parse_boxes(None) == []


def test_region_lines_are_normalised_to_the_region():
    # region 1000..2000 x 0..1000; plate 1400..1600 x 900..950
    (line,) = region_yolo_lines([(1400, 900, 1600, 950)], (1000, 0, 2000, 1000))
    cls, cx, cy, w, h = line.split()
    assert cls == "0"
    assert [float(v) for v in (cx, cy, w, h)] == pytest.approx([0.5, 0.925, 0.2, 0.05])


def test_region_lines_clip_and_drop_outside_boxes():
    lines = region_yolo_lines([(900, 900, 1100, 1100),        # half outside: clipped
                               (3000, 0, 3100, 50)],           # fully outside: dropped
                              (1000, 0, 2000, 1000))
    assert len(lines) == 1
    _, cx, cy, w, h = map(float, lines[0].split())
    assert (cx, cy, w, h) == pytest.approx((0.05, 0.95, 0.1, 0.1))
