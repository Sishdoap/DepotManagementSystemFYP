"""Score the final test (24-26 Dec 2026): two frozen versions on the same labels.

Inputs: the labelling sheet's export, key.csv (row -> entry of each version,
written by scripts/make_final_label_sheet.py) and both versions' replay
databases. Outcome definitions are those of src/label_scoring.py.

How entries are counted (set before any score was seen):

- **A vehicle** is a row labelled a real pass plus the rows labelled as its
  duplicates (a duplicate belongs to the real row before it, or after it when
  the note says "next entry"). A version *found* the vehicle if it made any of
  those entries; the further ones are its duplicates. Without this, a version
  that lost only the first of two entries would be charged with a miss and a
  false entry for a vehicle it did register.
- **Accuracy is over all labelled vehicles**, so both versions share one
  denominator; a vehicle a version did not find counts as missed. The sheet
  only holds what either version saw: vehicles both missed are not in it (the
  hand count of three hours covers those).
- **Subsets**: rows whose codes and plates were blank on the sheet; hours the
  user labelled without / with an AI tool's help; and codes / trailer plates
  without the labels that were worked out rather than read (DERIVED_*).
- 95% intervals are Wilson intervals. They treat vehicles as independent, so
  they are, if anything, too narrow. New vs old is compared on the same
  vehicles with an exact McNemar test.

Plates and codes are never written to the outputs.

Usage:
    python scripts/score_final_test.py --labels <export.csv> --out <dir>
"""

import argparse
import csv
import math
import sys
from collections import Counter
from pathlib import Path

current_dir = Path(__file__).resolve().parent
root_dir = current_dir.parent
for p in (root_dir, current_dir):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import make_test_label_sheet as base
from src.label_scoring import (CODE_LEVELS, OUTCOMES, REAL, SCORED, code_outcome, codes_at_level,
                               is_yes, pass_category, plate_outcome)
from src.vehicle_type import reported_class

VERSIONS = ("new", "old")
# Sheet hours labelled before the AI tool was used (from the notes' style; the user
# checked every row either way).
BY_HAND_HOURS = ("2026-12-26_1400", "2026-12-26_1000", "2026-12-24_0900", "2026-12-25_1100")
# Labels noted as worked out (check digit) or as a likely reading, not plainly read.
DERIVED_CODES = {"2026-12-25_1000-03", "2026-12-26_0900-04", "2026-12-24_1000-02",
                 "2026-12-24_1300-06", "2026-12-25_1300-03", "2026-12-26_1300-07",
                 "2026-12-25_0900-01"}
DERIVED_TRAILERS = {"2026-12-25_1000-01", "2026-12-25_1000-08", "2026-12-25_1000-16",
                    "2026-12-25_1200-06", "2026-12-26_1200-09", "2026-12-26_1100-12",
                    "2026-12-24_1000-17", "2026-12-25_1500-08", "2026-12-25_0900-03",
                    "2026-12-24_1100-03"}
PRED = [c for c in base.LABEL_COLUMNS if c.startswith("pred_")]


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval of k successes in n."""
    if not n:
        return (0.0, 1.0)
    p, z2 = k / n, z * z
    mid = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return (max(0.0, mid - half), min(1.0, mid + half))


def mcnemar(only_a: int, only_b: int) -> float:
    """Exact two-sided p-value for paired outcomes that differ."""
    n = only_a + only_b
    if not n:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def group_vehicles(rows: list[dict]) -> list[list[dict]]:
    """[[real row, its duplicate rows...]] in time order."""
    ordered = sorted(rows, key=lambda r: r["entry_time"])
    vehicles, waiting = [], []
    for r in ordered:
        cat = pass_category(r)
        if cat == REAL:
            vehicles.append([r] + waiting)
            waiting = []
        elif cat == "duplicate":
            if "next entry" in r["notes"].lower():
                waiting.append(r)
            elif vehicles:
                vehicles[-1].append(r)
            else:
                raise ValueError(f"{r['row']}: duplicate with no earlier vehicle")
    if waiting:
        raise ValueError(f"{waiting[0]['row']}: duplicate with no later vehicle")
    return vehicles


def with_prediction(vehicle: list[dict], preds: dict) -> tuple[dict, int]:
    """(label row carrying the version's prediction, number of its entries)."""
    made = [r["row"] for r in vehicle if r["row"] in preds]
    out = dict(vehicle[0], **{c: "" for c in PRED})
    if made:
        out.update({c: preds[made[0]][c] for c in PRED})
    return out, len(made)


def type_outcome(label: str, pred: str) -> str:
    """'' when unlabelled, else correct / wrong / missed (no answer)."""
    if not label:
        return ""
    if pred in ("", "unknown"):
        return "missed"
    return "correct" if label == pred else "wrong"


def outcomes(r: dict) -> dict:
    """Every scored outcome of one vehicle for one version."""
    truck = reported_class(r["vehicle_type"]) == "truck"
    out = {f"code_{lvl}": code_outcome(r, lvl) for lvl in CODE_LEVELS}
    out["size_type"] = type_outcome(r["size_type"].strip().upper() if len(r["size_type"].strip()) == 4 else "",
                                    r["pred_size_type"].strip().upper())
    out["plate"] = plate_outcome(r["pred_plate"], r["plate"], r["plate_legible"])
    out["trailer_plate"] = plate_outcome(r["pred_trailer_plate"], r["trailer_plate"])
    out["truck_light"] = type_outcome(reported_class(r["vehicle_type"]), reported_class(r["pred_vehicle_type"]))
    make = r["make"] if truck and r["make"] != "make_not_visible" else ""
    out["make"] = type_outcome(make, r["pred_make"])
    return out


FIELDS = [("code_raw", "Container codes, raw"), ("code_recovered", "Container codes, + type fixes"),
          ("code_inferred", "Container codes, + inferred"), ("size_type", "Size/type"),
          ("plate", "Vehicle plate"), ("trailer_plate", "Trailer plate"),
          ("truck_light", "Truck or light vehicle"), ("make", "Make (trucks)")]


def share(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.0f}% ({100 * lo:.0f}–{100 * hi:.0f})" if n else "–"


def score_field(scored, field, keep=lambda row: True):
    """{version: (correct, n)} and the paired p-value over the kept vehicles."""
    res, both = {}, []
    for row, by_version in scored:
        if keep(row) and by_version["new"][field] in SCORED:
            both.append(tuple(by_version[v][field] == "correct" for v in VERSIONS))
    for i, v in enumerate(VERSIONS):
        res[v] = (sum(b[i] for b in both), len(both))
    only_new = sum(a and not b for a, b in both)
    only_old = sum(b and not a for a, b in both)
    return res, only_new, only_old, mcnemar(only_new, only_old)


def field_table(scored, keep_for=lambda field: (lambda row: True)):
    out = ["| | new | old | right only in new / old | p |", "|---|---|---|---|---|"]
    for field, name in FIELDS:
        res, a, b, p = score_field(scored, field, keep_for(field))
        out.append(f"| {name} | {share(*res['new'])} | {share(*res['old'])} | {a} / {b} | {p:.3f} |")
    return out


def report(rows, key, preds) -> tuple[str, list[dict]]:
    """rows: labels; key: row -> key.csv line; preds: {version: {row: prediction columns}}."""
    vehicles = group_vehicles(rows)
    n = len(vehicles)
    scored, per_row, found, extra = [], [], {}, {}
    for vehicle in vehicles:
        by_version = {}
        for v in VERSIONS:
            r, entries = with_prediction(vehicle, preds[v])
            by_version[v] = dict(outcomes(r), entries=entries)
        scored.append((vehicle[0], by_version))
        per_row.append({"row": vehicle[0]["row"], **{f"{v}_{k}": x for v in VERSIONS
                                                   for k, x in by_version[v].items()}})
    md = ["# Final test, 24–26 Dec 2026 (daytime, 21 hours)", "",
          f"{n} vehicles in {len(rows)} labelled rows. Labels were AI-assisted and every row was checked "
          "by the author. Brackets: 95% Wilson intervals. Generated by `scripts/score_final_test.py`.", "",
          "## Vehicles and false entries", "",
          "| | new | old |", "|---|---|---|"]
    causes = {}
    for v in VERSIONS:
        found[v] = sum(b[v]["entries"] > 0 for _, b in scored)
        extra[v] = sum(max(0, b[v]["entries"] - 1) for _, b in scored)
        causes[v] = Counter(pass_category(r) for r in rows if r["row"] in preds[v]
                            and pass_category(r) not in (REAL, "duplicate"))
        causes[v]["duplicate"] = extra[v]
    line = lambda name, f: md.append(f"| {name} | {f('new')} | {f('old')} |")
    line("entries made", lambda v: len(preds[v]))
    line("vehicles found (of those in the sheet)", lambda v: share(found[v], n))
    line("false entries", lambda v: share(sum(causes[v].values()), len(preds[v])))
    for c in ("outbound", "not_vehicle", "duplicate", "unlabelled"):
        line(f"— {c}", lambda v: causes[v][c])
    line("false entries (not duplicates) with a code",
         lambda v: sum(bool(codes_at_level(preds[v][r["row"]], "inferred")) for r in rows
                       if r["row"] in preds[v] and pass_category(r) not in (REAL, "duplicate")))
    md += ["", "## Accuracy per vehicle, all rows", ""] + field_table(scored)

    md += ["", "Outcome counts:", "", "| | version | " + " | ".join(OUTCOMES) + " |",
           "|" + "---|" * (len(OUTCOMES) + 2)]
    for field, name in FIELDS:
        for v in VERSIONS:
            c = Counter(b[v][field] for _, b in scored)
            md.append(f"| {name} | {v} | " + " | ".join(str(c[o]) for o in OUTCOMES) + " |")

    blank = {r for r, k in key.items() if k["prefilled"] == "no"}
    subsets = [
        ("Rows with codes and plates left blank on the sheet", lambda f: lambda r: r["row"] in blank),
        ("Rows pre-filled with the system's answer", lambda f: lambda r: r["row"] not in blank),
        ("Hours labelled by hand", lambda f: lambda r: r["hour"] in BY_HAND_HOURS),
        ("Hours labelled with AI help", lambda f: lambda r: r["hour"] not in BY_HAND_HOURS),
        ("Without labels that were worked out, not read",
         lambda f: lambda r: r["row"] not in (DERIVED_TRAILERS if f == "trailer_plate" else
                                             DERIVED_CODES if f.startswith("code_") else ())),
    ]
    for name, keep_for in subsets:
        md += ["", f"## {name}", ""] + field_table(scored, keep_for)
    return "\n".join(md) + "\n", per_row


def load_predictions(test: Path, key: list[dict]) -> dict:
    """{version: {row: pred_* columns}}, joined to the sheet's rows by pass_uid."""
    preds = {v: {} for v in VERSIONS}
    for v in VERSIONS:
        for hour in sorted({k["hour"] for k in key}):
            by_uid = {p["pass_uid"]: p for p in base.load_passes(test / v / hour / "check.db")}
            for k in key:
                if k["hour"] == hour and k[f"{v}_uid"]:
                    row = base.prefilled_row(hour, 0, by_uid.pop(k[f"{v}_uid"]))
                    preds[v][k["row"]] = {c: str(row[c]) for c in PRED}
            if by_uid:
                raise ValueError(f"{v} {hour}: {len(by_uid)} entries are not in key.csv")
    return preds


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--test-dir", default="results/test_replays/test2")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--as-duplicate", nargs="*", default=[],
                    help="Score these rows as duplicates instead (sensitivity check; labels are not changed).")
    args = ap.parse_args()

    rows = base.read_csv(Path(args.labels))
    key = base.read_csv(Path(args.test_dir) / "labels" / "key.csv")
    if {r["row"] for r in rows} != {k["row"] for k in key}:
        sys.exit("labels and key.csv do not list the same rows")
    if any(not is_yes(r["checked"]) or pass_category(r) == "unlabelled" for r in rows):
        sys.exit("some rows are not checked or have no real_pass answer")
    for r in rows:
        if r["row"] in args.as_duplicate:
            r["real_pass"] = "duplicate of another row"
    md, per_row = report(rows, {k["row"]: k for k in key}, load_predictions(Path(args.test_dir), key))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "final_scores.md").write_text(md, encoding="utf-8")
    base_cols = list(per_row[0])
    with (out / "per_vehicle.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=base_cols)
        w.writeheader()
        w.writerows(per_row)
    print(md)


if __name__ == "__main__":
    main()
