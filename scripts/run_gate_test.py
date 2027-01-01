"""FR7 with the depot's own inspection facts: container trucks only, 5-minute inspections.

Infinity Logistics (2026-12-31): an inspection takes about 5 minutes on
average, three trucks can be inspected at once, and trucks without a
container leave through a separate bypass gate. The user's test setting is
gates of 3, 5 and 7 minutes; three equal 5-minute gates are run as well,
because only the average is known and the routers live off the difference.

Spread per gate is an assumption: one sixth of the mean, as in
run_evaluation.py. The routers are used as evaluated before (nothing
retuned). "UnstrictFIFOv2 x3" is exploratory: the same rule with its two
time constants (tuned for ~100 s inspections) multiplied by 3.

Parts:
- december: the 213 labelled vehicles of 24-26 Dec 2026 at their real times.
  Arrivals are fixed, so the seeds only vary the inspection times.
- busy:     random (Poisson) container trucks at higher rates, 8 h after a
  1 h warm-up. Three gates of 3/5/7 min can serve 0.68 trucks/min.

Usage:
    python scripts/run_gate_test.py --labels <labels_export.csv> --passes-db <passes.db>
                                    [--parts december busy] [--out results/gate_test]
"""

import argparse
import csv
import json
import multiprocessing as mp
import random
import statistics
import sys
import time
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
for p in (root_dir, root_dir / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_evaluation as base  # noqa: E402
from src.arrival_source import RecordedArrivals  # noqa: E402
from src.db import init_schema, list_passes, make_engine, make_readonly_engine  # noqa: E402
from src.evaluation import bootstrap_ci  # noqa: E402
from src.gate_replay import add_readings, code_rule_errors, join_days, visit_from_label  # noqa: E402
from src.image_source import SyntheticImageSource  # noqa: E402
from src.ocr import MockOCRAdapter  # noqa: E402
from src.router import UnstrictFIFOv2Router  # noqa: E402
from src.simulation import DepotSimulation, GateConfig, SimulationConfig  # noqa: E402
from src.synthetic_images import CLEAN, ContainerImageGenerator  # noqa: E402

GATES = {name: tuple(GateConfig(g, m * 60.0, m * 10.0) for g, m in zip("ABC", minutes))
         for name, minutes in (("3/5/7 min", (3, 5, 7)), ("5/5/5 min", (5, 5, 5)))}
BUSY_RATES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
WARMUP_S, BUSY_S = 3600.0, 8 * 3600.0


def build_v2_x3(seed: int):
    return UnstrictFIFOv2Router(lookahead_seconds=270.0, max_wait_seconds=900.0)


ROUTERS = {**base.ROUTERS, "UnstrictFIFOv2 x3": build_v2_x3}


def load_visits(labels: Path, passes_db: Path):
    with open(labels, encoding="utf-8-sig", newline="") as f:
        visits = [v for v in map(visit_from_label, csv.DictReader(f)) if v]
    return add_readings(visits, list_passes(make_readonly_engine(passes_db), limit=10_000))


def run_one(task) -> dict:
    part, gates, router, seed, rate, timed, duration = task
    engine = make_engine("sqlite:///:memory:")
    init_schema(engine)
    busy = part == "busy"
    r = DepotSimulation(
        config=SimulationConfig(duration_seconds=duration, warmup_seconds=WARMUP_S if busy else 0.0,
                                arrival_rate_per_minute=rate or 1.0, gates=GATES[gates], seed=seed,
                                image_config=CLEAN),
        router=ROUTERS[router](seed), ocr=MockOCRAdapter(error_rate=0.05, rng=random.Random(seed)),
        engine=engine, image_source=SyntheticImageSource(ContainerImageGenerator(rng=random.Random(seed))),
        arrivals=None if busy else RecordedArrivals(timed), write_clock=False,
    ).run()
    engine.dispose()
    waits, totals = sorted(r.wait_times), sorted(r.sojourn_times)
    return {
        "part": part, "gates": gates, "rate": rate, "router": router, "seed": seed,
        "inspected": r.n_arrivals, "bypassed": r.n_bypassed, "unfinished": r.n_unfinished, "held": r.n_held,
        "mean_wait": statistics.mean(waits), "p95_wait": waits[int(0.95 * (len(waits) - 1))],
        "max_wait": waits[-1], "waited_share": sum(w > 1 for w in waits) / len(waits),
        "mean_total": statistics.mean(totals), "p95_total": totals[int(0.95 * (len(totals) - 1))],
        **{f"served_{g}": r.per_gate_throughput[g] for g in "ABC"},
        "busy_share": statistics.mean(r.per_gate_utilization.values()),
    }


def summarise(rows: list[dict]) -> list[dict]:
    """Per setting and router: means, and the paired change against StrictFIFO (95% CI over seeds)."""
    cells: dict = {}
    for r in rows:
        cells.setdefault((r["part"], r["gates"], r["rate"]), {}).setdefault(r["router"], []).append(r)
    out = []
    for (part, gates, rate), by_router in cells.items():
        strict = {r["seed"]: r for r in by_router["StrictFIFO"]}
        for name, recs in by_router.items():
            s = {k: statistics.mean(r[k] for r in recs) for k in recs[0]
                 if k not in ("part", "gates", "rate", "router", "seed")}
            for k in ("mean_total", "mean_wait"):
                m, lo, hi = bootstrap_ci([r[k] - strict[r["seed"]][k] for r in recs])
                s[f"{k}_change"], s[f"{k}_change_ci"] = m, [lo, hi]
                ref = statistics.mean(r[k] for r in strict.values())
                s[f"{k}_change_pct"] = 100 * m / ref if ref else 0.0
            s["max_wait_any_seed"] = max(r["max_wait"] for r in recs)
            out.append({"part": part, "gates": gates, "rate": rate, "router": name, **s})
    return out


def show(cells: list[dict]) -> None:
    last = None
    for c in cells:
        key = (c["part"], c["gates"], c["rate"])
        if key != last:
            print(f"\n== {c['part']}, gates {c['gates']}" + (f", {c['rate']}/min" if c["rate"] else "") +
                  f": {c['inspected']:.0f} inspected, {c['bypassed']:.0f} bypass, gates busy {c['busy_share']:.0%}")
            print(f"{'router':<18}{'total':>8}{'change':>8} {'95% CI (s)':>16}{'wait':>8}{'change (s, CI)':>24}"
                  f"{'p95 wait':>9}{'max':>7}{'waited':>8}{'held':>6}  served A/B/C")
            last = key
        lo, hi = c["mean_total_change_ci"]
        wl, wh = c["mean_wait_change_ci"]
        print(f"{c['router']:<18}{c['mean_total']:>8.1f}{c['mean_total_change_pct']:>+7.1f}% [{lo:>+6.1f},{hi:>+6.1f}]"
              f"{c['mean_wait']:>8.1f}{c['mean_wait_change']:>+9.1f} [{wl:>+5.1f},{wh:>+5.1f}]"
              f"{c['p95_wait']:>9.0f}{c['max_wait_any_seed']:>7.0f}{c['waited_share']:>8.0%}{c['held']:>6.1f}"
              f"  {c['served_A']:.0f}/{c['served_B']:.0f}/{c['served_C']:.0f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--passes-db", required=True, type=Path)
    ap.add_argument("--parts", nargs="+", default=["december", "busy"], choices=["december", "busy"])
    ap.add_argument("--rates", nargs="+", type=float, default=BUSY_RATES, help="busy part: container trucks/min")
    ap.add_argument("--gates", nargs="+", default=list(GATES), choices=list(GATES))
    ap.add_argument("--tag", default="", help="added to the output file names, to run a part in pieces")
    ap.add_argument("--n-seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 4))
    ap.add_argument("--out", type=Path, default=Path("results/gate_test"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    visits = load_visits(args.labels, args.passes_db)
    timed, length = join_days(visits)
    rule = code_rule_errors(visits)
    print(f"{len(visits)} vehicles, {sum(v.needs_inspection for v in visits)} inspected; "
          f"if 'a code was read' decided: {rule}")

    for part in args.parts:
        t0 = time.time()
        settings = [(g, r) for g in args.gates for r in ([None] if part == "december" else args.rates)]
        tasks = [(part, g, router, seed, rate, timed if part == "december" else None,
                  length if part == "december" else WARMUP_S + BUSY_S)
                 for g, rate in settings for router in ROUTERS for seed in range(args.n_seeds)]
        with mp.Pool(min(args.workers, len(tasks))) as pool:
            rows = pool.map(run_one, tasks, chunksize=4)
        cells = summarise(rows)
        with open(args.out / f"{part}{args.tag}_runs.csv", "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        (args.out / f"{part}{args.tag}_summary.json").write_text(json.dumps(
            {"cells": cells, "n_seeds": args.n_seeds, "code_rule": rule,
             "gates": {k: [g.__dict__ for g in v] for k, v in GATES.items()}}, indent=2))
        show(cells)
        print(f"\n{len(rows)} runs in {time.time() - t0:.0f} s -> {args.out}")


if __name__ == "__main__":
    main()
