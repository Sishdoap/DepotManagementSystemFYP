"""Replay the trucks the depot cameras recorded on the Gates page (FR7, FR8).

Each labelled vehicle of the chosen day arrives at its real time. Trucks
with a container queue for simulated gates A/B/C (3, 5 and 7 minutes) and
are placed by Unstrict FIFO v2; the others use the bypass gate. Pictures
and readings are the live system's own. Writes a database and gate frames
of its own.

Usage:
    python -m backend.commands.run_gate_replay [--day 2026-12-25] [--from 10:00] [--speed 30]
    python -m backend.commands.serve_ui        # its Gates page reads results/gate_replay by default
"""

import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from backend.evaluation.run_gate_test import GATES, load_visits
from backend.routing.arrival_source import RecordedArrivals
from backend.records.page_files import clear_frames, thumbnail_path
from backend.database.tables import drop_schema, init_schema, make_engine, make_readonly_engine
from backend.database.passes import list_passes
from backend.database.gate_queue import set_replay_start
from backend.routing.gate_replay import timed_arrivals
from backend.routing.router import UnstrictFIFOv2Router
from backend.routing.simulation import DepotSimulation, SimulationConfig

PICTURE_CAMERAS = ("557", "560", "558", "561", "559")   # side views first: they show the container
EMPTYING_S = 1800.0                                     # after the last truck


def add_pictures(visits, passes, live_dir: Path):
    """Give each visit its first available camera picture."""
    uid = {datetime.fromtimestamp(p["entry_time"]).replace(microsecond=0): p["pass_uid"] for p in passes}
    out = []
    for v in visits:
        paths = [thumbnail_path(uid[v.entry], c, live_dir=live_dir) for c in PICTURE_CAMERAS] if v.entry in uid else []
        out.append(replace(v, picture=next((p for p in paths if p.exists()), None)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path,
                    default="results/test_replays/test2/labels/exports/labels_export_20261229.csv")
    ap.add_argument("--passes-db", type=Path, default="results/lookup_demo/passes.db")
    ap.add_argument("--live-dir", type=Path, default="results/lookup_demo/live", help="folder with thumbs/")
    ap.add_argument("--day", default="2026-12-25", help="recorded day (default: the busiest)")
    ap.add_argument("--from", dest="start", default="09:00", help="start time, HH:MM")
    ap.add_argument("--speed", type=float, default=30.0, help="times faster than real time")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/gate_replay"))
    args = ap.parse_args()

    start = datetime.strptime(f"{args.day} {args.start}", "%Y-%m-%d %H:%M")
    visits = [v for v in load_visits(args.labels, args.passes_db)
              if v.entry.date() == start.date() and v.entry >= start]
    if not visits:
        ap.error(f"no recorded trucks on {args.day} from {args.start}")
    visits = add_pictures(visits, list_passes(make_readonly_engine(args.passes_db), limit=10_000), args.live_dir)
    timed = timed_arrivals(visits, start)

    args.out.mkdir(parents=True, exist_ok=True)
    frames = args.out / "frames"
    clear_frames(frames)
    engine = make_engine(f"sqlite:///{args.out / 'sim.db'}")
    drop_schema(engine)
    init_schema(engine)
    set_replay_start(engine, start.timestamp())

    sim = DepotSimulation(
        config=SimulationConfig(duration_seconds=timed[-1][0] + EMPTYING_S, gates=GATES["3/5/7 min"], seed=args.seed),
        router=UnstrictFIFOv2Router(), engine=engine,
        fast_mode=False, realtime_factor=1.0 / args.speed, frame_dir=frames,
        arrivals=RecordedArrivals(timed))
    print(f"{args.day} from {args.start}: {len(visits)} vehicles, {sum(v.needs_inspection for v in visits)} to inspect, "
          f"{args.speed:g}x speed (~{sim.config.duration_seconds / args.speed / 60:.0f} min). Ctrl-C to stop.", flush=True)
    try:
        r = sim.run()
        print(f"done: {r.n_completed} inspected, {r.n_bypassed} bypassed")
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
