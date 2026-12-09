"""M9 (FR7): the routing evaluation with what the recordings measured.

scripts/run_evaluation.py compares the routers at simulated loads of
1.5-2.4 trucks/min with every truck alike. The depot recordings (13-15
Nov, scripts/measure_arrivals.py -> results/arrivals/summary.json) give:

- the real arrival rate: ~0.135 trucks/min in day hours (07-19), 0.28 in
  the busiest hour — 5-9x below the simulated loads;
- the capacity-class mix of the arrivals (medium ~57%, heavy ~31%, ...).

They do *not* give gate service times: trucks drive through the camera
checkpoint in ~20 s without stopping, and gates A/B/C are simulated
(option B, 2026-10-30). So this script keeps the gates' assumed service
times and adds, per capacity class, an **assumed** multiplier on them
(default light 0.7, medium 1.0, heavy 1.3, unknown 1.0), rescaled so its
mean over the measured mix is 1 — the gates' mean service times stay
those of run_evaluation.py and the classes only add truck-to-truck
spread. Routers do not see the class.

Two grids, same five routers and 30 seeds as run_evaluation.py:

- real:   the measured day rate and busiest-hour rate, 12 simulated hours
          per run (at 0.135/min a 2-hour run holds only ~15 trucks);
- stress: the simulated loads 1.5-2.4/min, 2 hours, now with the class mix
          (compare with results/results.csv, which has no classes).

Arrivals stay Poisson; the recordings show them burstier (day-hour gap CV
~1.5), which this run does not model — say so in the report.

Usage:
    python scripts/run_m9_evaluation.py [--summary results/arrivals/summary.json]
                                        [--out results/m9] [--grid real stress]
"""

import argparse
import json
import sys
import time
from pathlib import Path

current_dir = Path(__file__).resolve().parent
root_dir = current_dir.parent
for p in (root_dir, current_dir):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_evaluation as base  # noqa: E402  (same routers, tables and candidate)
from src.evaluation import (  # noqa: E402
    EvaluationConfig,
    pairwise_tests,
    run_evaluation,
    save_records_csv,
    save_statistics_json,
    summarize_cells,
)

ASSUMED_FACTORS = {"light": 0.7, "medium": 1.0, "heavy": 1.3, "unknown": 1.0}
STRESS_RATES = base.CONFIG.arrival_rates


def class_mix(summary: dict) -> dict[str, float]:
    """Shares of each capacity class among the measured trucks."""
    counts = summary["capacity_class_mix"]
    total = sum(counts.values())
    return {k: v / total for k, v in sorted(counts.items())}


def normalised_factors(factors: dict[str, float], mix: dict[str, float]) -> dict[str, float]:
    """Scale factors so their mean over the mix is 1 (gate mean service times unchanged)."""
    mean = sum(share * factors.get(c, 1.0) for c, share in mix.items())
    return {c: factors.get(c, 1.0) / mean for c in mix}


def real_rates(summary: dict) -> tuple[float, ...]:
    r = summary["rate_per_minute"]
    return tuple(round(x, 3) for x in (r["day"], r["busiest_hour"]))


def run_grid(name: str, config: EvaluationConfig, out: Path) -> None:
    print(f"\n===== {name}: rates {config.arrival_rates}, {config.duration_seconds / 3600:g} h, "
          f"{config.n_seeds} seeds =====")
    t0 = time.time()
    records = run_evaluation(base.ROUTERS, config, progress=False)
    print(f"{len(records)} runs in {time.time() - t0:.0f} s")
    out.mkdir(parents=True, exist_ok=True)
    save_records_csv(records, out / "results.csv")
    cells = summarize_cells(records)
    tests = [t for metric in ("mean_sojourn", "p95_sojourn", "mean_wait", "p95_wait")
             for t in pairwise_tests(records, baseline_router=base.CANDIDATE, metric=metric)]
    save_statistics_json(cells, tests, out / "statistics.json")

    base.print_table(cells, "mean_sojourn", "Mean time in system (s)")
    base.print_table(cells, "mean_wait", "Mean queue wait (s)")
    base.print_reduction(cells, "mean_sojourn")
    base.print_reduction(cells, "p95_sojourn")
    print(f"\nPairwise vs {base.CANDIDATE} (mean_sojourn, Bonferroni):")
    for t in tests:
        if t.metric == "mean_sojourn":
            verdict = {"a<b": f"{base.CANDIDATE} faster", "a>b": f"{t.router_b} faster",
                       "ns": "no significant difference"}[t.direction]
            print(f"  rate={t.arrival_rate:<5g} vs {t.router_b:<14} p_corr={t.p_value_corrected:.4f}  {verdict}")
    util = {}
    for r in records:
        if r.router_name == base.CANDIDATE:
            util.setdefault(r.arrival_rate, []).append((r.util_A + r.util_B + r.util_C) / 3)
    print("mean gate utilisation (" + base.CANDIDATE + "): " +
          ", ".join(f"{k:g}/min {sum(v) / len(v):.0%}" for k, v in sorted(util.items())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", default="results/arrivals/summary.json")
    ap.add_argument("--out", default="results/m9")
    ap.add_argument("--grid", nargs="+", default=["real", "stress"], choices=["real", "stress"])
    ap.add_argument("--n-seeds", type=int, default=base.CONFIG.n_seeds)
    args = ap.parse_args()

    summary = json.loads(Path(args.summary).read_text())
    mix = class_mix(summary)
    factors = normalised_factors(ASSUMED_FACTORS, mix)
    print(f"measured from {summary['trucks']} trucks, {summary['recorded_hours']:.1f} h")
    print("class mix: " + ", ".join(f"{c} {s:.0%}" for c, s in mix.items()))
    print("service factor (assumed, mean 1 over the mix): " +
          ", ".join(f"{c} {f:.2f}" for c, f in factors.items()))
    classes = dict(class_mix=tuple(mix.items()), class_service_factor=tuple(factors.items()))
    out = Path(args.out)
    (out).mkdir(parents=True, exist_ok=True)
    (out / "inputs.json").write_text(json.dumps({
        "summary": args.summary, "class_mix": mix, "assumed_factors": ASSUMED_FACTORS,
        "service_factor": factors, "real_rates": real_rates(summary), "stress_rates": STRESS_RATES,
        "gates": [g.__dict__ for g in base.CONFIG.gates], "n_seeds": args.n_seeds,
    }, indent=2))

    if "real" in args.grid:
        run_grid("real", EvaluationConfig(arrival_rates=real_rates(summary), n_seeds=args.n_seeds,
                                          duration_seconds=12 * 3600.0,
                                          ocr_error_rate=base.CONFIG.ocr_error_rate, **classes),
                 out / "real")
    if "stress" in args.grid:
        run_grid("stress", EvaluationConfig(arrival_rates=STRESS_RATES, n_seeds=args.n_seeds,
                                            duration_seconds=base.CONFIG.duration_seconds,
                                            ocr_error_rate=base.CONFIG.ocr_error_rate, **classes),
                 out / "stress")


if __name__ == "__main__":
    main()
