"""Train the plate-detector variants (FR4) and score them on the validation splits.

Variants (one seed each, same settings):
    y26_mixed    YOLO26n,  depot 12-14 Nov + Roboflow train   (main candidate)
    y26_depot    YOLO26n,  depot 12-14 Nov only
    v8_mixed     YOLOv8n,  depot 12-14 Nov + Roboflow train   (baseline)

Selection: highest mAP50 on **val_depot** (15 Nov), the domain the
pipeline runs on; ties -> recall. val_public (Roboflow valid) is reported
too. The test splits (test_depot = 16-17 Nov, test_public) are NOT touched
here: scripts/score_plate_detector.py scores the chosen model on them once.

Settings: imgsz 640, 100 epochs (patience 30), batch 16, seed 0,
deterministic, fliplr 0 (mirrored plate text is not a real plate), images
cached in RAM (fewer disk reads). Starting weights: models/yolo26n.pt
(sha256 9b09cc8b…, Ultralytics assets v8.4.0) and models/yolov8n.pt (COCO).

Output (gitignored): results/plates/runs/<variant>/ (Ultralytics run),
results/plates/val_scores.csv.

Round 2 (2026-11-21): the dataset gained the user's camera-558 rear plates
(scripts/build_plate_dataset.py); only the mixed variants are retrained
(`--tag r2`), scored on val_depot and per camera (val_depot_561 /
val_depot_558). The choice between them is again per-truck plate reading
on the 12 Aug hour (user decision, round 1).

Usage:
    python scripts/train_plate_detector.py                 # all variants
    python scripts/train_plate_detector.py --only y26_mixed
    python scripts/train_plate_detector.py --only y26_mixed v8_mixed --tag r2 \\
        --eval-splits val_depot val_depot_561 val_depot_558 val_public
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path

current_dir = Path(__file__).resolve().parent
root_dir = current_dir.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

VARIANTS = {
    "y26_mixed": ("models/yolo26n.pt", "mixed"),
    "y26_depot": ("models/yolo26n.pt", "depot"),
    "v8_mixed": ("models/yolov8n.pt", "mixed"),
}


def depot_only_yaml(ds: Path) -> Path:
    """A data yaml whose train list holds only the depot images."""
    imgs = sorted((ds / "images" / "train").glob("depot_*.jpg"))
    lst = ds / "train_depot.txt"
    lst.write_text("".join(f"{p.resolve()}\n" for p in imgs))
    y = ds / "data_depot.yaml"
    y.write_text(f"path: {ds.resolve()}\ntrain: {lst.resolve()}\nval: images/val\nnames:\n  0: plate\n")
    return y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="datasets/plates")
    ap.add_argument("--out", default="results/plates")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--tag", default="", help="Suffix for run names and the scores file (e.g. r2).")
    ap.add_argument("--cache", default="ram", choices=("ram", "disk", "none"),
                    help="Image cache; 'none' when WSL memory is tight (round 2 crashed WSL once).")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-splits", nargs="+", default=["val_depot", "val_public"])
    args = ap.parse_args()

    from ultralytics import YOLO

    ds = Path(args.data)
    out = Path(args.out).resolve()
    rows = []
    for base, (weights, data) in VARIANTS.items():
        if args.only and base not in args.only:
            continue
        name = f"{base}_{args.tag}" if args.tag else base
        yaml = ds / "data.yaml" if data == "mixed" else depot_only_yaml(ds)
        run = out / "runs" / name
        if run.exists():
            shutil.rmtree(run)
        model = YOLO(weights)
        model.train(data=str(yaml), imgsz=args.imgsz, epochs=args.epochs, patience=30, batch=16,
                    seed=0, deterministic=True, fliplr=0.0,
                    cache=False if args.cache == "none" else args.cache, workers=args.workers,
                    project=str(out / "runs"), name=name, exist_ok=True, plots=True, verbose=False)
        best = YOLO(str(run / "weights" / "best.pt"))
        for split in args.eval_splits:
            m = best.val(data=str(ds / f"eval_{split}.yaml"), imgsz=args.imgsz, split="val",
                         batch=16, verbose=False, plots=False, project=str(out / "val"),
                         name=f"{name}_{split}", exist_ok=True)
            rows.append({"variant": name, "split": split, "precision": round(m.box.mp, 4),
                         "recall": round(m.box.mr, 4), "map50": round(m.box.map50, 4),
                         "map50_95": round(m.box.map, 4)})
            print(rows[-1], flush=True)
    if rows:
        f = out / (f"val_scores_{args.tag}.csv" if args.tag else "val_scores.csv")
        new = not f.exists()
        with open(f, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
