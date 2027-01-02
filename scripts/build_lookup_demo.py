"""Join several recorded hours into one database and picture folder for the web UI.

run_live.py writes one database and one --live-dir per replayed hour. To look
up a visit across days (web/lookup.html) they have to be in one place, as they
are when the pipeline runs live. Copies truck passes, containers, camera tracks
and the pictures; the sources are only read. Plates are personal data: keep the
output under results/ (not in git).

Usage:
    python scripts/build_lookup_demo.py results/test_replays/test2/new/* --out results/lookup_demo
    python scripts/serve_ui.py --passes-db results/lookup_demo/passes.db --live-dir results/lookup_demo/live
"""

import argparse
import shutil
import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from sqlalchemy import select

from src.db import (init_schema, make_engine, make_readonly_engine, pass_containers, pass_tracks,
                    transaction, truck_passes)


def copy_passes(source, target) -> int:
    """Final passes of one database into another; one already there is skipped. Returns how many."""
    n = 0
    with source.connect() as src, transaction(target) as dst:
        have = set(dst.execute(select(truck_passes.c.pass_uid)).scalars())
        for row in src.execute(select(truck_passes).where(truck_passes.c.status == "final")).all():
            values = dict(row._mapping)
            old_id = values.pop("id")
            if values["pass_uid"] in have:
                continue
            new_id = dst.execute(truck_passes.insert().values(**values)).inserted_primary_key[0]
            for table in (pass_containers, pass_tracks):
                for child in src.execute(select(table).where(table.c.pass_id == old_id)).all():
                    c = dict(child._mapping)
                    c.pop("id")
                    dst.execute(table.insert().values(**{**c, "pass_id": new_id}))
            n += 1
    return n


def copy_pictures(source: Path, target: Path) -> int:
    n = 0
    for sub in ("thumbs", "evidence"):
        for f in sorted((source / sub).glob("*")) if (source / sub).is_dir() else ():
            if f.suffix in (".jpg", ".json"):
                (target / sub).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, target / sub / f.name)
                n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hours", nargs="+", type=Path, help="folders holding check.db and live/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--db-name", default="check.db")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    target = make_engine(f"sqlite:///{args.out / 'passes.db'}")
    init_schema(target)
    passes = pictures = 0
    for hour in args.hours:
        if not (hour / args.db_name).is_file():
            print(f"skipped {hour.name}: no {args.db_name}")
            continue
        source = make_readonly_engine(hour / args.db_name)
        passes += copy_passes(source, target)
        source.dispose()
        pictures += copy_pictures(hour / "live", args.out / "live")
    target.dispose()
    print(f"{passes} visits and {pictures} pictures in {args.out}")


if __name__ == "__main__":
    main()
