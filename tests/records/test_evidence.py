"""Tests for the pictures values were read from (backend/records/evidence.py)."""

import json

import numpy as np

from backend.records.page_files import evidence_path, write_pass_evidence
from backend.container_codes.voting import FrameRead
from backend.text_reading.truck_reads import EventReads, read_crop
from backend.text_reading.crops import SpooledCrop
from backend.text_reading.text_reader import TextBox, TextReader
from backend.plates.plate_reading import PlateRead
from backend.records.evidence import Evidence, choose_evidence, code_region, render

A, C = "EMCU6461774", "MSKU3398188"


def line(text, x1, y1, x2, y2, conf=0.9):
    return TextBox(text, conf, ((x1, y1), (x2, y1), (x2, y2), (x1, y2)))


def crop(cam="557", frame=1, box=(100, 100, 1100, 600), origin=(50, 60)):
    return SpooledCrop(cam, 1, frame, frame / 4, box, origin, f"/{cam}_{frame}.jpg")


def test_code_region_joins_near_parts_and_skips_other_text_and_copies():
    boxes = [line("EMCU", 100, 50, 200, 80), line("646177 4", 210, 50, 380, 80),
             line("EVERGREEN", 100, 300, 600, 400), line("45G1", 100, 90, 180, 120),
             line("EMCU 646177", 900, 700, 1100, 730, conf=0.5)]
    # the far copy is the longer single line, so it is the one shown, and not stretched to the near one
    assert code_region(boxes, A) == (900, 700, 1100, 730)
    assert code_region(boxes[:4], A) == (100, 50, 380, 80)
    assert code_region([line("EVERGREEN", 0, 0, 9, 9)], A) is None


def test_code_region_accepts_one_misread_character():
    assert code_region([line("EMCU6461714", 0, 0, 110, 20)], A) == (0, 0, 110, 20)


def test_only_frames_that_read_the_reported_value_count():
    reads = EventReads()
    reads.code_reads[("557", 1)] = [FrameRead("557", 1, "verified", C, text_box=(0, 0, 90, 90))]
    reads.code_reads[("557", 2)] = [FrameRead("557", 2, "inferred", A, conf=0.99, text_box=(0, 0, 90, 90))]
    reads.code_reads[("557", 3)] = [FrameRead("557", 3, "verified", A, conf=0.9, text_box=(0, 0, 40, 10)),
                                    FrameRead("557", 3, "failed", rotation=90)]
    reads.code_reads[("557", 4)] = [FrameRead("557", 4, "verified", A, conf=0.88, rotation=90,
                                              text_box=(0, 0, 80, 20))]
    ev = choose_evidence((A,), None, None, reads, [crop(frame=f) for f in (1, 2, 3, 4)])
    # verified before inferred; then the larger text of the nearly equal confidences
    assert [(e.slot, e.value, e.frame, e.rotation, e.frames) for e in ev] == [("code1", A, 4, 90, 3)]


def test_plates_by_kind_in_crop_pixels_and_nothing_for_unread_values():
    reads = EventReads(plate_reads=[
        PlateRead("BQB7404", "vehicle", 0.9, "557", 1, (0.1, 0.8, 0.2, 0.9)),
        PlateRead("T/BF7421", "trailer", 0.9, "557", 9, (0.1, 0.8, 0.2, 0.9))])   # its crop is gone
    ev = choose_evidence((A,), "BQB7404", "T/BF7421", reads, [crop()])
    assert [e.slot for e in ev] == ["plate"]
    assert ev[0].box == (150, 440, 250, 490)        # 100 + 0.1*1000 - 50, 100 + 0.8*500 - 60, ...
    assert choose_evidence((), None, None, reads, [crop()]) == []


def test_render_turns_the_picture_like_the_reader_did():
    from PIL import Image
    img = np.zeros((300, 500, 3), np.uint8)
    img[40:60, 400:440] = 255                        # white text block
    for rot in (0, 90, 180, 270):
        turned = np.asarray(Image.fromarray(img).rotate(rot, expand=True))
        ys, xs = np.nonzero(turned[..., 0])
        box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
        close, whole = render(img, Evidence("code1", A, "557", 1, "", box, rot))
        assert whole.shape == turned.shape
        h, w = close.shape[:2]
        assert w >= 240 and close[h // 2, w // 2].min() > 250 and close[0, 0].max() < 5


def test_read_crop_places_the_code_without_changing_the_reading():
    class Fake(TextReader):
        def read(self, image):
            return [line("EMCU 646177 4", 10, 20, 210, 40)] if image.shape[0] < image.shape[1] else []

    frs, _ = read_crop(Fake(), np.zeros((300, 500, 3), np.uint8), crop(), codes=True, plates=False)
    assert (frs[0].status, frs[0].code, frs[0].text_box) == ("verified", A, (10, 20, 210, 40))
    assert frs[1].code is None and frs[1].text_box is None


def test_files_written_and_missing_crop_skipped(tmp_path):
    items = [Evidence("code1", A, "558", 1, "ok", (10, 10, 60, 30), 0, 5),
             Evidence("trailer", "T/BF7421", "558", 2, "gone", None)]
    img = np.full((200, 300, 3), 90, np.uint8)
    saved = write_pass_evidence("u1", items, live_dir=tmp_path, load=lambda p: img if p == "ok" else None)
    assert saved == {"code1": {"value": A, "camera": "558", "frames": 5}}
    assert json.loads((tmp_path / "evidence" / "u1.json").read_text()) == saved
    assert evidence_path("u1", "code1", live_dir=tmp_path).exists()
    assert evidence_path("u1", "code1", whole=True, live_dir=tmp_path).exists()
    assert not evidence_path("u1", "trailer", live_dir=tmp_path).exists()
