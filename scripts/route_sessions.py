"""Routing on the recorded arrivals of each labelled session.

Same simulation, gates, routers and seeds as scripts/run_gate_test.py; only
the arrival list changes. Container or not comes from the labels.

Usage:
    python scripts/route_sessions.py dec24|dec22|nov [--out DIR]
"""

import argparse
import csv
import json
import multiprocessing as mp
import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
for p in (root_dir, root_dir / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_gate_test as g  # noqa: E402
from src.db import list_passes, make_readonly_engine  # noqa: E402
from src.gate_replay import add_readings, join_days, visit_from_label  # noqa: E402

R = Path("results/test_replays")


def rows(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def passes(folder):
    return [p for db in sorted(Path(folder).glob("*/check.db"))
            for p in list_passes(make_readonly_engine(db), limit=10_000)]


def session(name):
    """(visits, first hour of a day, seconds kept per day)"""
    if name == "dec24":
        return rows(R / "test2/labels/exports/labels_export_20261229.csv"), R / "test2/new", 9, 9 * 3600.0
    if name == "dec22":          # 22 Dec 12:30-24:00, 23 Dec 10:55-24:00 without 14:00-16:00
        rs = rows(R / "test3/labels/exports/container_labels_3_final_corrected.csv")
        rs = [r for r in rs if "same truck" not in r["notes"] and "same van" not in r["notes"]]
        for r in rs:             # containers were counted even where no code could be read
            r["code_legible"] = "no" if r["containers"] != "0" else "n/a"
        return rs, R / "test3/replay", 10, 16 * 3600.0
    rs = [r for r in rows(R / "labels/labels.csv") if r["hour"].startswith("2026-11-17_1")]
    return rs, R / "test4/replay", 12, 6 * 3600.0          # 17 Nov 12:00-15:33 without 14:00-15:00


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("session", choices=["dec24", "dec22", "nov"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, default=R / "test4")
    args = ap.parse_args()
    name = args.session
    rs, folder, first, seconds = session(name)
    visits = add_readings([v for v in map(visit_from_label, rs) if v], passes(folder))
    timed, length = join_days(visits, first_hour=first, day_seconds=seconds)
    print(f"# {name}: {len(visits)} vehicles, {sum(v.needs_inspection for v in visits)} inspected")
    tasks = [("december", gates, router, seed, None, timed, length)
             for gates in g.GATES for router in g.ROUTERS for seed in range(30)]
    with mp.Pool(args.workers) as pool:
        out = pool.map(g.run_one, tasks, chunksize=4)
    cells = g.summarise(out)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"routing_{name}.json").write_text(json.dumps(cells, indent=1))
    g.show(cells)


if __name__ == "__main__":
    main()
