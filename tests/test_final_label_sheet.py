"""Tests for scripts/make_final_label_sheet.py (matching, blanking, blinding)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import make_final_label_sheet as sheet
import make_test_label_sheet as base
from src.footage import load_camera_configs


def make_pass(uid, tracks, entry_time=1000.0):
    return {"pass_uid": uid, "entry_time": entry_time, "cameras": "561 558", "container_codes": "CSQU3054383",
            "size_type": "22G1", "vehicle_type": "truck", "vehicle_type_conf": 0.9, "make": "volvo",
            "plate": "ABC1234", "trailer_plate": "T/AB12", "code_status": "verified", "code_support": 5,
            "plate_support": 3, "trailer_plate_support": 2, "notes": "code: also read",
            "tracks": [{"camera": c, "track_id": i, "start": 0.0, "end": 1.0} for c, i in tracks]}


def test_versions_match_by_opening_track_not_by_time():
    new = [make_pass("20261224-100000_561_5", [("561", 5)]), make_pass("20261224-100011_561_6", [("561", 6)])]
    old = [make_pass("20261224-100011_561_5", [("561", 5)]), make_pass("20261224-100022_561_6", [("561", 6)])]
    assert sheet.match_versions(new, old) == [(new[0], old[0]), (new[1], old[1])]


def test_leftover_new_entry_takes_the_old_one_sharing_its_tracks():
    new = [make_pass("a_561_5", [("561", 5), ("558", 9)])]
    old = [make_pass("b_558_9", [("558", 9)]), make_pass("c_561_70", [("561", 70)])]
    assert sheet.match_versions(new, old) == [(new[0], old[0]), (None, old[1])]


def test_every_entry_appears_once_even_if_tracks_are_shared():
    new = [make_pass("a_561_5", [("561", 5), ("558", 9)])]
    old = [make_pass("b_561_5", [("561", 5)]), make_pass("c_558_9", [("558", 9)])]
    assert sheet.match_versions(new, old) == [(new[0], old[0]), (None, old[1])]


def test_half_the_rows_are_blank_and_the_choice_is_repeatable():
    ids = [f"h-{i:02d}" for i in range(51)]
    assert len(sheet.blank_rows(ids)) == 25
    assert sheet.blank_rows(ids) == sheet.blank_rows(ids[::-1])
    assert sheet.blank_rows(ids) != sheet.blank_rows(ids, seed=1)


def test_labeller_sees_no_prediction_or_version():
    row = base.prefilled_row("2026-12-24_1000", 1, make_pass("20261224-100000_561_5", [("561", 5)]))
    shown = sheet.sheet_row(row, blank=False)
    assert shown["container_code"] == "CSQU3054383" and shown["pass_uid"] == ""
    assert all(v == "" for c, v in shown.items() if c.startswith("pred_"))


def test_blank_row_leaves_no_code_or_plate_anywhere_in_the_page():
    row = base.prefilled_row("2026-12-24_1000", 1, make_pass("20261224-100000_561_5", [("561", 5)]))
    shown = sheet.sheet_row(row, blank=True)
    html = sheet.sheet_html([shown], {row["row"]: {"thumbs": [], "plates": [], "crops": []}}, ["2026-12-24_1000"])
    for secret in ("CSQU3054383", "22G1", "ABC1234", "T/AB12", "20261224-100000"):
        assert secret not in html
    assert shown["make"] == "volvo" and "container_code" not in shown["suggested"]


def test_old_entry_time_loses_its_clock_offset(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text((Path(__file__).resolve().parent.parent / "config/cameras.yaml").read_text())
    configs = load_camera_configs(cfg)
    late = make_pass("x_561_5", [("561", 5)], entry_time=5100.0 + configs["561"].offset_at(100))
    assert abs(sheet.true_entry_time(late, True, 5000.0, configs) - 5100.0) < 0.01
    assert sheet.true_entry_time(late, False, 5000.0, configs) == late["entry_time"]


def test_spread_keeps_first_and_last():
    assert sheet.spread(list(range(100)), 5)[0] == 0 and sheet.spread(list(range(100)), 5)[-1] == 99
    assert sheet.spread([1, 2], 5) == [1, 2]


def test_hour_heading_uses_the_real_month():
    assert base.hour_label("2026-12-26_1400") == "26 Dec 14:00"
    assert base.hour_label("2026-11-16_1300") == "16 Nov 13:00"
