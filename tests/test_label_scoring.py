"""Tests for test-hour label scoring (src/label_scoring.py)."""

import sys
from pathlib import Path

current_dir = Path(__file__).resolve().parent
root_dir = current_dir.parent

if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.label_scoring import (
    REAL, STUCK, OutcomeTally, TypeTally, code_char_accuracies, code_outcome, codes_at_level,
    pass_category, plate_key, plate_outcome, prefill_share, was_edited,
)

A, B = "EMCU6461774", "MSKU3398188"


def row(**kw):
    base = dict(real_pass="yes", notes="", container_code="", code_legible="",
                pred_code="", pred_code_status="failed", suggested="")
    base.update(kw)
    return base


class TestPassCategory:
    def test_real_and_false_causes(self):
        assert pass_category(row()) == REAL
        assert pass_category(row(real_pass="no — not a vehicle")) == "not_vehicle"
        assert pass_category(row(real_pass="no — outbound / not entering")) == "outbound"
        assert pass_category(row(real_pass="duplicate of another row")) == "duplicate"
        assert pass_category(row(real_pass="")) == "unlabelled"

    def test_stuck_note_wins_over_false_cause_both_spellings(self):
        assert pass_category(row(real_pass="duplicate of another row", notes="stuck truck")) == STUCK
        assert pass_category(row(real_pass="no — not a vehicle", notes="Struck truck")) == STUCK

    def test_real_pass_wins_over_stuck_note(self):
        assert pass_category(row(notes="stuck truck behind it")) == REAL


class TestCodes:
    def test_levels_drop_codes_below_status(self):
        r = row(pred_code=A, pred_code_status="inferred")
        assert codes_at_level(r, "raw") == []
        assert codes_at_level(r, "recovered") == []
        assert codes_at_level(r, "inferred") == [A]
        r = row(pred_code=A, pred_code_status="recovered")
        assert codes_at_level(r, "raw") == [] and codes_at_level(r, "recovered") == [A]

    def test_outcomes_with_label(self):
        assert code_outcome(row(container_code=A, pred_code=A, pred_code_status="verified"), "raw") == "correct"
        assert code_outcome(row(container_code=A, pred_code=B, pred_code_status="verified"), "raw") == "wrong"
        assert code_outcome(row(container_code=A, pred_code=A, pred_code_status="inferred"), "raw") == "missed"
        two = f"{A} {B}"
        assert code_outcome(row(container_code=two, pred_code=A, pred_code_status="verified"), "raw") == "partial"

    def test_blank_label_outcomes(self):
        assert code_outcome(row(pred_code=A, pred_code_status="verified"), "raw") == "unconfirmed"
        assert code_outcome(row(), "raw") == "none_both"
        assert code_outcome(row(code_legible="no", pred_code=A, pred_code_status="verified"), "raw") == "not_legible"
        # A labelled code is scored even if marked partially legible.
        assert code_outcome(row(code_legible="partial", container_code=A), "raw") == "missed"

    def test_label_case_and_spaces(self):
        assert code_outcome(row(container_code=f" {A.lower()} ", pred_code=A,
                                pred_code_status="verified"), "raw") == "correct"

    def test_char_accuracy_against_closest(self):
        r = row(container_code=f"{A} {B}", pred_code="EMCU6461775", pred_code_status="verified")
        (acc,) = code_char_accuracies(r, "raw")
        assert abs(acc - 10 / 11) < 1e-9
        assert code_char_accuracies(row(pred_code=A, pred_code_status="verified"), "raw") == []


class TestPlates:
    def test_key_strips_trailer_prefix_and_spacing(self):
        assert plate_key("T/BF 7421") == "BF7421"
        assert plate_key("t / bf7421") == "BF7421"
        assert plate_key(" wxy 1234 ") == "WXY1234"
        assert plate_key(None) == ""

    def test_key_keeps_a_leading_t_that_is_part_of_the_plate(self):
        assert plate_key("TBA1234") == "TBA1234"

    def test_outcomes(self):
        assert plate_outcome("WXY1234", "WXY 1234") == "correct"
        assert plate_outcome("WXY1284", "WXY1234") == "wrong"
        assert plate_outcome("", "WXY1234") == "missed"
        assert plate_outcome("WXY1234", "") == "unconfirmed"
        assert plate_outcome("WXY1234", "", "no") == "not_legible"
        assert plate_outcome("", "") == "none_both"


class TestTallies:
    def test_outcome_tally_accuracy_over_scored_only(self):
        t = OutcomeTally()
        for o in ("correct", "correct", "wrong", "missed", "unconfirmed", "none_both"):
            t.add(o)
        assert t.scored == 4 and t.accuracy == 0.5
        assert OutcomeTally().accuracy is None

    def test_type_tally(self):
        t = TypeTally()
        t.add("container_carrier", "container_carrier")
        t.add("container_carrier", "unknown")
        t.add("tanker", "container_carrier")
        t.add("box_truck", "")          # blank prediction = abstention
        t.add("", "tanker")             # unlabelled: ignored
        assert t.n == 4 and t.correct == 1 and t.abstained == 2
        assert t.accuracy == 0.25 and t.accuracy_when_answered == 0.5
        assert t.per_class()["container_carrier"] == (1, 2)


class TestPrefill:
    def test_edited_and_share(self):
        rows = [row(container_code=A, suggested="container_code plate"),
                row(container_code=A, suggested="plate"),
                row(container_code="", suggested="container_code")]
        assert not was_edited(rows[0], "container_code") and was_edited(rows[1], "container_code")
        assert prefill_share(rows, "container_code") == (1, 2)


class TestCodesOutcome:
    def test_preds_given_directly(self):
        from src.label_scoring import codes_outcome
        assert codes_outcome([A.lower()], row(container_code=A)) == "correct"
        assert codes_outcome([None], row(container_code=A)) == "missed"
        assert codes_outcome([A], row()) == "unconfirmed"
        assert codes_outcome([], row(code_legible="no")) == "not_legible"
