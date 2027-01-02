"""Compare the present code rule with the approach/leaving split on the same readings.

The replays (run_live.py --save-code-reads) ran the present rule and kept every
frame's code readings. Both rules are applied here to those same readings, so
the rule is the only difference; detection, tracking and OCR are shared. The
present rule's codes are checked against what the replay itself stored.

Fixed before the footage was read or labelled (brief section 0a, 31 Dec 2026):
- main set: daytime hours (09:00-16:00) of 22-23 Dec; the later hours are a
  second set, reported separately;
- main number: trucks with every labelled code right and nothing extra, raw
  level (check digit confirmed), with an exact paired test between the rules;
- the new rule is adopted only if more trucks are fully right and no more
  trucks get a wrong code.

A truck's outcome is backend.evaluation.label_scoring's, as in the December final test, except
that a truck is scored only when every container on it could be read by the
labeller: with one of two codes missing from the label, a right second code would
count as wrong. Such trucks are left out and counted.

Usage:
    python -m backend.evaluation.score_container_split --check                  # rules agree with the replays?
    python -m backend.evaluation.score_container_split --labels labels.csv      # score, once
"""

import argparse
import csv
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from backend.evaluation.score_final_test import mcnemar, share
from backend.container_codes.voting import CODE_FUSERS, resolve_shared_codes
from backend.evaluation.label_rows import load_passes, read_csv
from backend.evaluation.label_scoring import (CODE_LEVELS, REAL, SCORED, code_outcome, is_yes,
                                              pass_category)
from backend.text_reading.truck_reads import fuse_event, load_code_reads

PRESENT, SPLIT = "whole-pass", "split-pass"
DAYTIME = range(9, 16)          # hours of the main set


def hour_set(hour: str) -> str:
    """'2026-12-22_1300' -> 'day' or 'evening'."""
    return "day" if int(hour[-4:-2]) in DAYTIME else "evening"


def fuse_passes(reads: dict, times: dict, rule: str) -> dict:
    """{pass: FusedRead} of one hour under a rule, shared containers resolved across trucks."""
    fused = {u: fuse_event(r, CODE_FUSERS[rule]())[0] for u, r in reads.items()}
    resolve_shared_codes(fused, times)
    return fused


def hour_predictions(test: Path, hour: str) -> tuple[dict, list[str]]:
    """({rule: {pass: FusedRead}}, passes where the present rule differs from the replay's own codes)."""
    passes = load_passes(test / "replay" / hour / "check.db")
    reads = {p["pass_uid"]: load_code_reads(test / "reads" / hour / f"{p['pass_uid']}.json") for p in passes}
    times = {p["pass_uid"]: datetime.fromtimestamp(p["entry_time"]) for p in passes}
    out = {rule: fuse_passes(reads, times, rule) for rule in (PRESENT, SPLIT)}
    differ = [p["pass_uid"] for p in passes
              if (p["container_codes"] or "").split() != list(out[PRESENT][p["pass_uid"]].codes)]
    return out, differ


def outcomes(label: dict, fused, level: str) -> str:
    return code_outcome(dict(label, pred_code=" ".join(fused.codes), pred_code_status=fused.status), level)


def gives_wrong_code(label: dict, fused, level: str) -> bool:
    """Whether the truck gets any code at this level that is not on its label."""
    codes = set(fused.codes) if fused.status in CODE_LEVELS[level] else set()
    return bool(codes - set(label["container_code"].upper().split()))


def compare(labels: list[dict], preds: dict, level: str) -> dict:
    """Counts for one set of real rows: {rule: Counter}, discordant trucks and the paired p-value."""
    out = {rule: Counter() for rule in preds}
    only = Counter()
    for r in labels:
        n = min(2, len(r["container_code"].split()))
        good = {}
        for rule, by_row in preds.items():
            o = outcomes(r, by_row[r["row"]], level)
            good[rule] = o == "correct"
            c = out[rule]
            c[o] += 1
            if o in SCORED:
                c["scored"] += 1
                c[f"scored{n}"] += 1
                c[f"correct{n}"] += good[rule]
            c["wrong_code"] += gives_wrong_code(r, by_row[r["row"]], level)
            c["code_without_container"] += o == "unconfirmed"
        if good[PRESENT] != good[SPLIT]:
            only[SPLIT if good[SPLIT] else PRESENT] += 1
    return {"rules": out, "only": only, "p": mcnemar(only[PRESENT], only[SPLIT])}


def adopt(result: dict) -> bool:
    """The rule fixed beforehand: more trucks fully right and no more trucks with a wrong code."""
    a, b = result["rules"][PRESENT], result["rules"][SPLIT]
    return b["correct"] > a["correct"] and b["wrong_code"] <= a["wrong_code"]


def fully_labelled(row: dict) -> bool:
    """No container, or every container's code read by the labeller."""
    return row["containers"] in ("0", str(len(row["container_code"].split())))


def section(title: str, labels: list[dict], preds: dict) -> list[str]:
    left_out = [r for r in labels if not fully_labelled(r)]
    labels = [r for r in labels if fully_labelled(r)]
    lines = [f"## {title}", "", f"{len(labels) + len(left_out)} real vehicles; {len(left_out)} left out because "
             "a code on them could not be read or the containers could not be counted.", ""]
    for level in ("raw", "inferred"):
        res = compare(labels, preds, level)
        a, b = res["rules"][PRESENT], res["rules"][SPLIT]
        lines += [f"**{'Raw (check digit confirmed)' if level == 'raw' else 'With recovered and inferred codes'}**",
                  "", "| | present rule | split rule |", "|---|---|---|",
                  f"| every code right | {share(a['correct'], a['scored'])} | {share(b['correct'], b['scored'])} |",
                  f"| one container | {share(a['correct1'], a['scored1'])} | {share(b['correct1'], b['scored1'])} |",
                  f"| two containers | {share(a['correct2'], a['scored2'])} | {share(b['correct2'], b['scored2'])} |"]
        lines += [f"| {name} | {a[k]} | {b[k]} |" for name, k in (
            ("partly right", "partial"), ("wrong", "wrong"), ("missed", "missed"),
            ("trucks given a wrong code", "wrong_code"),
            ("code given, no code labelled", "code_without_container"))]
        lines += ["", f"Right only with the split rule: {res['only'][SPLIT]}; only with the present rule: "
                  f"{res['only'][PRESENT]}; exact paired p = {res['p']:.3f}.", ""]
        if level == "raw":
            lines += [f"Adoption rule on this set: {'met' if adopt(res) else 'not met'}.", ""]
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--test-dir", default="results/test_replays/test3")
    ap.add_argument("--check", action="store_true", help="Only check the present rule against the replays.")
    ap.add_argument("--labels", help="The sheet's export, every row checked.")
    args = ap.parse_args()
    test = Path(args.test_dir)

    fused, n, differ = {}, 0, []
    for hour in sorted(p.name for p in (test / "replay").iterdir() if (p / "check.db").exists()):
        fused[hour], d = hour_predictions(test, hour)
        n += len(fused[hour][PRESENT])
        differ += d
    print(f"present rule = the replay's stored codes on {n - len(differ)}/{n} entries"
          + (f"; differs: {', '.join(differ)}" if differ else ""))
    if args.check or not args.labels:
        return

    rows = read_csv(Path(args.labels))
    key = {k["row"]: k for k in read_csv(test / "labels" / "key.csv")}
    if {r["row"] for r in rows} != set(key):
        sys.exit("labels and key.csv do not list the same rows")
    if any(not is_yes(r["checked"]) or pass_category(r) == "unlabelled" for r in rows):
        sys.exit("some rows are not labelled yet")
    preds = {rule: {r: fused[k["hour"]][rule][k["pass_uid"]] for r, k in key.items()}
             for rule in (PRESENT, SPLIT)}
    real = [r for r in rows if pass_category(r) == REAL]
    parts = {s: [r for r in real if hour_set(key[r["row"]]["hour"]) == s] for s in ("day", "evening")}
    lines = ["# Two-container split: fresh test, 22-23 Dec 2026", "",
             "Same readings, two rules. Labels made without seeing either rule's answer. "
             "Brackets: 95% Wilson intervals. Generated by `backend/evaluation/score_container_split.py`.", ""]
    lines += section("Main set: daytime", parts["day"], preds)
    if parts["evening"]:
        lines += section("Second set: evening and night", parts["evening"], preds)
    out = test / "scores"
    out.mkdir(exist_ok=True)
    (out / "container_split.md").write_text("\n".join(lines), encoding="utf-8")
    with (out / "per_vehicle.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row", "set", "labelled"] + [f"{r}_{lv}" for r in (PRESENT, SPLIT) for lv in ("raw", "inferred")])
        for r in real:
            w.writerow([r["row"], hour_set(key[r["row"]]["hour"]), len(r["container_code"].split())]
                       + [outcomes(r, preds[rule][r["row"]], lv) for rule in (PRESENT, SPLIT)
                          for lv in ("raw", "inferred")])
    print("\n".join(lines))


if __name__ == "__main__":
    main()
