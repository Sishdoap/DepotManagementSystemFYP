"""Scoring the frozen pipeline's test-hour passes against the user's labels.

Used by scripts/score_test_labels.py on the labelling sheet's export
(results/test_replays/labels/labels.csv, made by
scripts/make_test_label_sheet.py). Each row is one pass the frozen
pipeline (tag test-freeze-1) produced in a replayed test hour, or a
vehicle the labeller added because the pipeline missed it. The pred_*
columns are the pipeline's output; the other columns are the labels.

Design decisions:

- **Pass categories.** `real_pass` says whether a pass is a real inbound
  vehicle. Everything else is a false pass with a cause. One cause is
  kept apart from the rest: a single truck stood in the inbound lane
  facing outwards and was re-tracked dozens of times (16 Nov). The
  labeller noted those rows ("stuck truck"; typed "struck truck"), and
  they are reported as their own cause so the false-pass rate can be
  given with and without them. False passes are never scored for
  codes, plates or type.
- **The sheet was pre-filled from the predictions.** A label left as
  pre-filled is still a label: every row was checked by the labeller,
  and a pre-fill that was wrong had to be edited. But agreement is
  biased towards the prediction, so `prefill_share` reports how many
  scored labels were left unedited (the sheet's `suggested` column lists
  the fields not yet edited).
- **A blank label is not always "nothing there".** A blank container
  code may mean no container or a code the labeller could not read.
  The label alone can't tell these apart, so outcomes are split:
  `not_legible` (the labeller said so: excluded), `unconfirmed` (the
  pipeline output a code or plate and the labeller cleared it — the
  pipeline said something a person could not confirm), and
  `none_both` (neither side has a value). Only `correct`, `partial`,
  `wrong` and `missed` need a labelled value, and accuracy is taken over
  those.
- **Trust levels for codes**, as in src/ocr_eval.py: `raw` keeps only
  verified codes, `recovered` adds type-forced fixes, `inferred` adds
  computed check digits (option B: inferred, unverified). The replay
  stored one status per pass, so a level drops a pass's codes when its
  status is below the level. Per-frame reads were not kept by the
  replay, so single-frame numbers need a separate re-read.
- **Plates** are compared after removing spaces, punctuation and the
  trailer "T/" prefix, so "T/BF 7421" and "BF7421" match. Plate text is
  personal data: callers report outcomes, never plate values.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Mapping, Optional

from .iso6346_recovery import INFERRED, RECOVERED, VERIFIED
from .ocr_eval import char_accuracy, vehicle_outcome

REAL = "real"
STUCK = "stuck"
FALSE_CAUSES = {
    "no — not a vehicle": "not_vehicle",
    "no — outbound / not entering": "outbound",
    "duplicate of another row": "duplicate",
}
STUCK_MARKERS = ("stuck truck", "struck truck")
CATEGORIES = (REAL, STUCK, "not_vehicle", "outbound", "duplicate", "unlabelled")

CODE_LEVELS = {
    "raw": {VERIFIED},
    "recovered": {VERIFIED, RECOVERED},
    "inferred": {VERIFIED, RECOVERED, INFERRED},
}
NOT_LEGIBLE = ("no", "partial")
# Outcomes that need a labelled value; accuracy is taken over these.
SCORED = ("correct", "partial", "wrong", "missed")
OUTCOMES = SCORED + ("unconfirmed", "not_legible", "none_both")


def is_yes(value: str) -> bool:
    return (value or "").strip().lower() in ("yes", "1", "true")


def pass_category(row: Mapping[str, str]) -> str:
    """REAL, STUCK, a false-pass cause, or 'unlabelled'.

    The stuck-truck note wins over the real_pass choice the labeller
    made for that row (some stuck rows say "outbound" or "not a vehicle"),
    unless the row is marked a real pass.
    """
    real_pass = (row.get("real_pass") or "").strip()
    if real_pass == "yes":
        return REAL
    notes = (row.get("notes") or "").lower()
    if any(m in notes for m in STUCK_MARKERS):
        return STUCK
    return FALSE_CAUSES.get(real_pass, "unlabelled")


def was_edited(row: Mapping[str, str], column: str) -> bool:
    """True if the labeller changed the field (the sheet drops it from `suggested`)."""
    return column not in (row.get("suggested") or "").split()


def codes_at_level(row: Mapping[str, str], level: str) -> list[str]:
    """The pass's predicted codes, or none if its status is below `level`."""
    if row.get("pred_code_status") not in CODE_LEVELS[level]:
        return []
    return (row.get("pred_code") or "").upper().split()


def code_outcome(row: Mapping[str, str], level: str) -> str:
    """A real pass's codes at a trust level against its label (see module docstring)."""
    return codes_outcome(codes_at_level(row, level), row)


def codes_outcome(preds, row: Mapping[str, str]) -> str:
    """Predicted codes (already at a trust level, e.g. from a re-read) against a row's label."""
    truth = (row.get("container_code") or "").upper().split()
    preds = [p.upper() for p in preds if p]
    if truth:
        return vehicle_outcome(preds, truth)
    if (row.get("code_legible") or "").strip() in NOT_LEGIBLE:
        return "not_legible"
    return "unconfirmed" if preds else "none_both"


def code_char_accuracies(row: Mapping[str, str], level: str) -> list[float]:
    """Character accuracy of each output code against the closest labelled code."""
    truth = (row.get("container_code") or "").upper().split()
    if not truth:
        return []
    return [max(char_accuracy(p, t) for t in truth) for p in codes_at_level(row, level)]


def plate_key(text: Optional[str]) -> str:
    """A plate reduced for comparison: no trailer prefix, spaces or punctuation."""
    t = (text or "").upper().strip()
    t = re.sub(r"^T\s*/", "", t)
    return re.sub(r"[^A-Z0-9]", "", t)


def plate_outcome(pred: Optional[str], label: Optional[str], legible: str = "") -> str:
    """One plate against its label: correct, wrong, missed, unconfirmed, not_legible, none_both."""
    p, t = plate_key(pred), plate_key(label)
    if t:
        if not p:
            return "missed"
        return "correct" if p == t else "wrong"
    if (legible or "").strip() in NOT_LEGIBLE:
        return "not_legible"
    return "unconfirmed" if p else "none_both"


@dataclass
class OutcomeTally:
    """Outcome counts for one result line."""
    counts: Counter = field(default_factory=Counter)

    def add(self, outcome: str) -> None:
        self.counts[outcome] += 1

    @property
    def scored(self) -> int:
        return sum(self.counts[k] for k in SCORED)

    @property
    def accuracy(self) -> Optional[float]:
        """Share of passes with a labelled value that were exactly right."""
        return self.counts["correct"] / self.scored if self.scored else None


@dataclass
class TypeTally:
    """Vehicle type (or size/type) label against prediction.

    A prediction of 'unknown' or blank is an abstention: counted
    separately and as not correct.
    """
    pairs: Counter = field(default_factory=Counter)

    def add(self, label: str, pred: str) -> None:
        if label:
            self.pairs[(label, pred or "unknown")] += 1

    @property
    def n(self) -> int:
        return sum(self.pairs.values())

    @property
    def correct(self) -> int:
        return sum(c for (t, p), c in self.pairs.items() if t == p)

    @property
    def abstained(self) -> int:
        return sum(c for (t, p), c in self.pairs.items() if p == "unknown" and t != "unknown")

    @property
    def accuracy(self) -> Optional[float]:
        return self.correct / self.n if self.n else None

    @property
    def accuracy_when_answered(self) -> Optional[float]:
        answered = self.n - self.abstained
        return self.correct / answered if answered else None

    def per_class(self) -> dict[str, tuple[int, int]]:
        """label -> (correct, total)."""
        out: dict[str, list[int]] = {}
        for (t, p), c in self.pairs.items():
            cell = out.setdefault(t, [0, 0])
            cell[1] += c
            if t == p:
                cell[0] += c
        return {k: (v[0], v[1]) for k, v in sorted(out.items())}


def prefill_share(rows, column: str) -> tuple[int, int]:
    """(left as pre-filled, total) over rows whose `column` label is non-blank."""
    labelled = [r for r in rows if (r.get(column) or "").strip()]
    return sum(not was_edited(r, column) for r in labelled), len(labelled)
