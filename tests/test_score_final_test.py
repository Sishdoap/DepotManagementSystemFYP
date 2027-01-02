"""Scoring two versions on one set of labels (scripts/score_final_test.py)."""

import sys
from pathlib import Path

import pytest

root = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(root), str(root / "scripts")]

import score_final_test as sf
from src.label_rows import LABEL_COLUMNS, PRED

CODE = "CSQU3054383"


def label(n, time, real="yes", **kw):
    row = {c: "" for c in LABEL_COLUMNS}
    row.update(row=f"h-{n:02d}", hour="h", entry_time=time, real_pass=real, checked="yes",
               vehicle_type="truck", **kw)
    return row


def pred(**kw):
    return {**{c: "" for c in PRED}, **kw}


DUP = "duplicate of another row"
OUT = "no — outbound / not entering"


def test_wilson_matches_known_values():
    lo, hi = sf.wilson(25, 27)
    assert (round(lo, 3), round(hi, 3)) == (0.766, 0.979)
    assert sf.wilson(0, 10)[0] == 0 and sf.wilson(10, 10)[1] == pytest.approx(1)


def test_mcnemar_exact():
    assert sf.mcnemar(0, 0) == 1
    assert sf.mcnemar(6, 0) == pytest.approx(2 / 64)
    assert sf.mcnemar(3, 3) == 1


def test_duplicates_join_the_vehicle_before_or_after():
    rows = [label(1, "10:00"), label(2, "10:01", DUP), label(3, "10:02", OUT),
            label(4, "10:03", DUP, notes="rest is in the next entry"), label(5, "10:04")]
    assert [[r["row"] for r in v] for v in sf.group_vehicles(rows)] == [["h-01", "h-02"], ["h-05", "h-04"]]


def test_duplicate_without_a_vehicle_is_an_error():
    with pytest.raises(ValueError):
        sf.group_vehicles([label(1, "10:00", DUP)])


def test_version_with_only_the_duplicate_still_found_the_vehicle():
    vehicle = [label(1, "10:00"), label(2, "10:01", DUP)]
    row, entries = sf.with_prediction(vehicle, {"h-02": pred(pred_plate="ABC1")})
    assert (row["row"], row["pred_plate"], entries) == ("h-01", "ABC1", 1)
    assert sf.with_prediction(vehicle, {})[1] == 0


def test_type_outcome():
    assert sf.type_outcome("", "truck") == ""
    assert sf.type_outcome("truck", "unknown") == "missed"
    assert sf.type_outcome("truck", "light_vehicle") == "wrong"


def test_make_is_scored_on_trucks_with_a_visible_make():
    r = label(1, "10:00", make="scania", **{"pred_make": "scania"})
    assert sf.outcomes(r)["make"] == "correct"
    assert sf.outcomes(dict(r, vehicle_type="light_vehicle"))["make"] == ""
    assert sf.outcomes(dict(r, make="make_not_visible"))["make"] == ""


def test_report_counts_both_versions():
    rows = [label(1, "10:00", container_code=CODE, plate="ABC 1"),
            label(2, "10:01", DUP), label(3, "10:02", OUT),
            label(4, "10:03", container_code=CODE, plate="XYZ 9")]
    good = pred(pred_code=CODE, pred_code_status="inferred", pred_plate="ABC1")
    preds = {"new": {"h-01": good, "h-04": pred(pred_plate="XYZ9")},
             "old": {"h-01": good, "h-02": pred(), "h-03": pred(pred_code=CODE, pred_code_status="verified")}}
    key = {r["row"]: {"prefilled": "yes"} for r in rows}
    md, per = sf.report(rows, key, preds)
    lines = {ln.split(" | ")[0].strip("| "): ln for ln in md.split("## Rows")[0].splitlines()}
    assert "| 2/2 = 100%" in lines["vehicles found (of those in the sheet)"]
    assert "1/2 = 50%" in lines["vehicles found (of those in the sheet)"]
    assert "0/2 = 0%" in lines["false entries"] and "2/3 = 67%" in lines["false entries"]
    assert lines["false entries (not duplicates) with a code"].endswith("| 0 | 1 |")
    assert per[0]["new_code_raw"] == "missed" and per[0]["new_code_inferred"] == "correct"
    assert per[1]["new_plate"] == "correct" and per[1]["old_plate"] == "missed"
    assert CODE not in md and "ABC" not in md
