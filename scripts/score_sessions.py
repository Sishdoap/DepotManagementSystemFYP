"""Score every labelled session with the latest version (the combined Nov + Dec figures).

Sessions: nov (16-17 Nov), dec22 (22-23 Dec, codes only), dec24 (24-26 Dec).
Definitions are those of src/label_scoring.py and scripts/score_final_test.py.
Codes are scored under the old (whole-pass) and new (split-pass) rule from the
same per-frame readings; everything else does not depend on that rule.

Prints counts only, never plates or codes.

Usage:
    python scripts/score_sessions.py dec24 dec22 nov [--out DIR]
"""

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
for p in (root_dir, root_dir / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import score_container_split as cs  # noqa: E402
import score_final_test as sf  # noqa: E402
from score_test_rereads import load_pass_reads  # noqa: E402
from src.fusion import CODE_FUSERS, resolve_shared_codes  # noqa: E402
from src.label_rows import load_passes, predictions, read_csv  # noqa: E402
from src.label_scoring import OUTCOMES, REAL, SCORED, pass_category  # noqa: E402
from src.live_ocr import EventReads, fuse_event, load_code_reads  # noqa: E402
from src.vehicle_type import reported_class  # noqa: E402
from src.visit_lookup import make_query, rank_visits  # noqa: E402

R = Path("results/test_replays")
OLD, NEW = "whole-pass", "split-pass"
NOV_HOURS = ["2026-11-16_0400", "2026-11-16_0700", "2026-11-16_1300", "2026-11-16_1400", "2026-11-16_1600",
             "2026-11-16_1700", "2026-11-16_1800", "2026-11-17_0200", "2026-11-17_0400", "2026-11-17_1200",
             "2026-11-17_1300", "2026-11-17_1500"]


def when(r):
    return datetime.strptime(r["entry_time"], "%Y-%m-%d %H:%M:%S")


def fuse_all(reads, times):
    """{rule: {id: FusedRead}}, shared containers resolved."""
    out = {}
    for rule in (OLD, NEW):
        f = {u: fuse_event(r, CODE_FUSERS[rule]())[0] for u, r in reads.items()}
        ids = {u: i for i, u in enumerate(f)}
        resolve_shared_codes({ids[u]: o for u, o in f.items()}, {ids[u]: times[u] for u in f})
        out[rule] = f
    return out


def with_codes(pred, fused):
    return dict(pred, pred_code=" ".join(fused.codes), pred_code_status=fused.status)


def load_dec24(crops: Path):
    T = R / "test2"
    rows = read_csv(T / "labels/exports/labels_export_20261229.csv")
    key = read_csv(T / "labels/key.csv")
    stored = sf.load_predictions(T, key)["new"]
    reads = {}
    for k in key:
        if k["new_uid"]:
            fr, planned, _ = load_pass_reads(crops / k["hour"] / k["new_uid"])
            reads[k["row"]] = EventReads({c: fr[c] for c in planned})
    lab = {r["row"]: r for r in rows}
    fused = fuse_all(reads, {u: when(lab[u]) for u in reads})
    preds = {"as scored (old rule)": stored,
             "old rule": {u: with_codes(stored[u], f) for u, f in fused[OLD].items()},
             "new rule": {u: with_codes(stored[u], f) for u, f in fused[NEW].items()}}
    return sf.group_vehicles(rows), rows, preds, None


def load_nov(crops: Path):
    """Labelled rows matched one-to-one to the new replay's entries; unmatched entries returned."""
    rows = [dict(r, pred_vehicle_type=r["pred_vehicle_type"]) for r in read_csv(R / "labels/labels.csv")]
    passes, reads = {}, {}
    for h in NOV_HOURS:
        for p in load_passes(R / "test4/replay" / h / "check.db"):
            passes[p["pass_uid"]] = (h, p)
            reads[p["pass_uid"]] = load_code_reads(R / "test4/reads" / h / f"{p['pass_uid']}.json")
    times = {u: datetime.fromtimestamp(p["entry_time"]) for u, (_, p) in passes.items()}
    fused = fuse_all(reads, times)
    differ = [u for u, (_, p) in passes.items()
              if (p["container_codes"] or "").split() != list(fused[NEW][u].codes)]
    print(f"nov: stored codes = new rule on {len(passes) - len(differ)}/{len(passes)} entries")
    # closest pairs first, real rows before the others, at most 60 s apart
    pairs = sorted((pass_category(r) != REAL, abs((times[u] - when(r)).total_seconds()), r["row"], u)
                   for r in rows if r["added"] != "yes" for u, (h, _) in passes.items() if h == r["hour"]
                   and abs((times[u] - when(r)).total_seconds()) <= 60)
    row_of, used = {}, set()
    for _, gap, row, u in pairs:
        if row not in used and u not in row_of:
            row_of[u] = row
            used.add(row)
    gaps = [abs((times[u] - when(next(r for r in rows if r["row"] == x))).total_seconds()) for u, x in row_of.items()]
    print(f"nov: {len(row_of)} of {len(passes)} entries matched, largest time difference {max(gaps):.0f} s")
    extra = [(passes[u][0], u, times[u].strftime("%H:%M:%S")) for u in passes if u not in row_of]
    col = {u: predictions(p) for u, (_, p) in passes.items()}
    preds = {"as scored (old version)": {r["row"]: {c: r[c] for c in sf.PRED} for r in rows if r["added"] != "yes"},
             "old rule": {x: with_codes(col[u], fused[OLD][u]) for u, x in row_of.items()},
             "new rule": {x: with_codes(col[u], fused[NEW][u]) for u, x in row_of.items()}}
    vehicles = [[r] for r in rows if pass_category(r) == REAL]
    return vehicles, rows, preds, extra


def complete(r):
    """(every applicable field filled in, and every one right) for a vehicle's profile."""
    o = sf.outcomes(r)
    truck = reported_class(r["vehicle_type"]) == "truck"
    need_code = bool(r["container_code"].split())
    filled = (bool(r["pred_plate"]) or not r["plate"].strip()) and r["pred_vehicle_type"] not in ("", "unknown") \
        and (not truck or r["make"] in ("", "make_not_visible") or r["pred_make"] not in ("", "unknown")) and (not need_code or bool(r["pred_code"]))
    right = filled and all(o[f] in ("correct", "", "none_both", "not_legible") for f in
                           ("code_inferred", "plate", "truck_light", "make"))
    return filled, right


def lookup(vehicles, preds):
    """Every truck searched by its labelled numbers among all entries of the session."""
    visits, time_of = [], {}
    for v in vehicles:
        for r in v:
            time_of[r["row"]] = when(r).timestamp()
    for row, p in preds.items():
        if row in time_of:
            visits.append({"pass_uid": row, "codes": p["pred_code"].split(), "plate": p["pred_plate"],
                           "trailer_plate": p["pred_trailer_plate"], "entry_time": time_of[row]})
    c = Counter()
    for v in vehicles:
        r = v[0]
        if reported_class(r["vehicle_type"]) != "truck":
            continue
        codes = r["container_code"].split()
        ids = {"codes": ",".join(codes), "plate": r["plate"], "trailer": r["trailer_plate"]}
        mine = {x["row"] for x in v}
        found = rank_visits(make_query(**ids), visits)
        near = rank_visits(make_query(**ids, start=time_of[r["row"]] - 1800, end=time_of[r["row"]] + 1800,
                                      around=time_of[r["row"]]), visits)
        for name in ("trucks",) + (("container trucks",) if codes else ()):
            c[name] += 1
            c[name + " found"] += any(m.visit["pass_uid"] in mine for m in found)
            c[name + " first"] += bool(found) and found[0].visit["pass_uid"] in mine
            c[name + " first, time known"] += bool(near) and near[0].visit["pass_uid"] in mine
    return c


def report(name, vehicles, rows, preds, extra, out: Path):
    print(f"\n# {name}: {len(vehicles)} vehicles, {len(rows)} labelled rows")
    res = {}
    for version, by_row in preds.items():
        scored, per = [], {}
        for v in vehicles:
            r, n = sf.with_prediction(v, by_row)
            scored.append((r, n))
        cats = Counter(pass_category(r) for r in rows if r["row"] in by_row)
        false = {k: n for k, n in cats.items() if k not in (REAL,)}
        dup = sum(max(0, n - 1) for _, n in scored)
        new_ones = len(extra or ()) if "as scored" not in version else 0
        total = len(by_row) + new_ones
        lines = [("vehicles found", sum(n > 0 for _, n in scored), len(scored)),
                 ("false entries", dup + sum(n for k, n in false.items() if k != "duplicate") +
                  (false.get("duplicate", 0) if name == "nov" else 0) + new_ones, total)]
        for f, label in sf.FIELDS:
            o = [sf.outcomes(r)[f] for r, _ in scored]
            per[f] = Counter(o)
            lines.append((label, per[f]["correct"], sum(per[f][x] for x in SCORED)))
        for k, label in ((1, "raw, one container"), (2, "raw, two containers")):
            o = [sf.outcomes(r)["code_raw"] for r, _ in scored if len(r["container_code"].split()) == k]
            lines.append((label, o.count("correct"), len(o)))
        filled = [complete(r) for r, _ in scored]
        lines += [("profile complete", sum(a for a, _ in filled), len(filled)),
                  ("profile complete and right", sum(b for _, b in filled), len(filled))]
        L = lookup(vehicles, by_row)
        for g in ("container trucks", "trucks"):
            lines += [(f"lookup, {g} {k}", L[f"{g} {k}"], L[g]) for k in ("found", "first", "first, time known")]
        res[version] = {"lines": lines, "outcomes": {k: dict(v) for k, v in per.items()}, "false": false,
                        "duplicates": dup, "unmatched": new_ones}
        raw = {r["row"]: sf.outcomes(r)["code_raw"] == "correct" for r, _ in scored}
        res[version]["raw_ok"] = raw
    heads = list(preds)
    print(f"{'':36s}" + "".join(f"{h:>32s}" for h in heads))
    for i, (label, _, _) in enumerate(res[heads[0]]["lines"]):
        print(f"{label:36s}" + "".join(f"{sf.share(*res[h]['lines'][i][1:]):>32s}" for h in heads))
    for h in heads:
        print(h, "| false:", res[h]["false"], "dup:", res[h]["duplicates"], "unmatched:", res[h]["unmatched"])
        for f in ("code_raw", "code_recovered", "code_inferred", "size_type", "plate", "trailer_plate", "truck_light", "make"):
            print("   ", f, {k: res[h]["outcomes"][f].get(k, 0) for k in OUTCOMES if res[h]["outcomes"][f].get(k)})
    a, b = res["old rule"]["raw_ok"], res["new rule"]["raw_ok"]
    print("raw codes: right only with new rule", sum(b[k] and not a[k] for k in a),
          "| only with old", sum(a[k] and not b[k] for k in a))
    for h in heads:
        res[h].pop("raw_ok")
    (out / f"scores_{name}.json").write_text(json.dumps(res, indent=1))
    if extra:
        print("entries without a labelled row:", extra)


def dec22():
    rows = read_csv(R / "test3/labels/exports/container_labels_3_final_corrected.csv")
    key = {k["row"]: k for k in read_csv(R / "test3/labels/key.csv")}
    fused = {h: cs.hour_predictions(R / "test3", h)[0] for h in sorted({k["hour"] for k in key.values()})}
    preds = {rule: {r: fused[k["hour"]][rule][k["pass_uid"]] for r, k in key.items()} for rule in (OLD, NEW)}
    print(f"\n# dec22: {len(rows)} entries, {sum(pass_category(r) == REAL for r in rows)} labelled real;",
          sum("same truck" in r["notes"] or "same van" in r["notes"] for r in rows), "noted as the same vehicle as the entry before")
    for part in ("day", "evening", "all"):
        sel = [r for r in rows if part == "all" or cs.hour_set(key[r["row"]]["hour"]) == part]
        ok = [r for r in sel if cs.fully_labelled(r)]
        for level in ("raw", "recovered", "inferred"):
            c = cs.compare(ok, preds, level)["rules"]
            print(f"{part:8s}{level:10s}", " | ".join(
                f"{n}: {sf.share(c[x]['correct'], c[x]['scored'])}, one {c[x]['correct1']}/{c[x]['scored1']}, "
                f"two {c[x]['correct2']}/{c[x]['scored2']}, wrong code {c[x]['wrong_code']}" for n, x in (("old", OLD), ("new", NEW))))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sessions", nargs="+", choices=["dec24", "dec22", "nov"])
    ap.add_argument("--dec24-crops", type=Path, default=Path("/mnt/c/DepotRecordings/test2_crops"),
                    help="Kept crops of 24-26 Dec with their per-frame readings.")
    ap.add_argument("--out", type=Path, default=R / "test4")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for s in args.sessions:
        if s == "dec22":
            dec22()
        else:
            report(s, *{"dec24": load_dec24, "nov": load_nov}[s](args.dec24_crops), args.out)


if __name__ == "__main__":
    main()
