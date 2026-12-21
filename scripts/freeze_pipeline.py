"""Write the frozen-pipeline manifest for the test set (R3): what exactly is scored.

The test hours (16-17 Nov) are replayed for the labelling sheet and scored
with the pipeline as it is at the freeze commit. This manifest records,
next to that commit (git tag `test-freeze-1`):

- every model file the live pipeline loads, by sha256 (they are gitignored,
  so the hash is what ties a result to a model);
- config/cameras.yaml by sha256 (pass rules per camera);
- scripts/run_live.py's defaults (sampling, detector size and threshold,
  OCR frame budget and caps, plate mode) and the defaults of the pass
  assembler, the tracked COCO classes and the make rule;
- the FR4 decision: plates are scored three ways (ocr, detector, both) on
  the same labels, decided before any test hour was looked at;
- the test-hour rule (seeded order, skip missing hours, >= 100 trucks).

Usage:
    python scripts/freeze_pipeline.py            # writes config/frozen_pipeline.json
"""

import hashlib
import inspect
import json
import sys
from datetime import datetime
from pathlib import Path

current_dir = Path(__file__).resolve().parent
root_dir = current_dir.parent
for p in (root_dir, current_dir):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

MODELS = {
    "vehicle_detector": "models/yolov8n.pt",
    "vehicle_type": "models/vehicle_type.pt",
    "truck_make": "models/truck_make.pt",
    "plate_detector": "models/plate_detector.pt",
}
CARDS = {
    "vehicle_type": "models/model_card.json",
    "truck_make": "models/truck_make_card.json",
    "plate_detector": "models/plate_detector_card.json",
}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def defaults(fn) -> dict:
    return {k: v.default for k, v in inspect.signature(fn).parameters.items()
            if v.default is not inspect.Parameter.empty and isinstance(v.default, (int, float, str, bool, type(None)))}


def main():
    import run_live
    from src.live_events import LiveEventAssembler
    from src.live_ocr import read_event
    from src.live_tracking import VEHICLE_CLASSES
    from src.plates import MAX_FIXES, MIN_DIGITS, MIN_LETTERS, MIN_VEHICLE_DIGITS
    from src.truck_make import MAKE_CAMERAS, fuse_make

    root = root_dir
    parser = run_live.build_parser()
    cli = {a.dest: a.default for a in parser._actions
           if a.dest != "help" and isinstance(a.default, (int, float, str, bool, type(None), list))}
    for k in ("root", "spool", "env", "db", "live_dir"):       # paths on this machine, not rules
        cli.pop(k, None)
    manifest = {
        "freeze": "test-freeze-1",
        "written": datetime.now().isoformat(timespec="seconds"),
        "purpose": "pipeline used to pre-fill the 16-17 Nov labelling sheet and to score FR1/FR3-type/FR4 once",
        "models": {k: {"path": p, "sha256": sha256(root / p)} for k, p in MODELS.items()},
        "model_cards_sha256": {k: sha256(root / p) for k, p in CARDS.items()},
        "config": {"config/cameras.yaml": sha256(root / "config/cameras.yaml")},
        "tracked_coco_classes": {str(k): v for k, v in VEHICLE_CLASSES.items()},
        "run_live_defaults": cli,
        "assembler_defaults": defaults(LiveEventAssembler.__init__),
        "ocr_defaults": defaults(read_event),
        "plate_format": {"min_letters": MIN_LETTERS, "min_digits_trailer": MIN_DIGITS,
                         "min_digits_vehicle": MIN_VEHICLE_DIGITS, "max_lookalike_fixes": MAX_FIXES},
        "make": {"cameras": list(MAKE_CAMERAS), **defaults(fuse_make),
                 "scored_on": "other repo's 18-19 Nov test (decision 2026-11-20); predicted, not scored, here"},
        "fr4_plate_modes_scored": ["ocr", "detector", "both"],
        "fr4_note": "decided 2026-11-21 before any test hour was viewed: all three plate readers are "
                    "scored on the same labels; ocr is the pipeline default",
        "test_hours_rule": "16 Nov + 17 Nov hours in the seeded order of the brief (random.Random(20261115) "
                           "shuffle of 16-18 Nov); 18 Nov and missing hours skipped and reported; label whole "
                           "hours in that order until >= 100 trucks; light vehicles labelled too",
        "after_freeze": "any later change is scored on the same labels and reported as before/after, "
                        "never in place of this result",
    }
    out = root / "config/frozen_pipeline.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out.relative_to(root)}")
    for k, v in manifest["models"].items():
        print(f"  {k:17} {v['sha256'][:12]}  {v['path']}")


if __name__ == "__main__":
    main()
