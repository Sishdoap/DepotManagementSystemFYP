"""Build the plate-detector dataset (FR4): depot camera-561 boxes + Roboflow Malaysia.

Splits (decided 2026-11-21; see src/plate_detector.py):

    train        depot 12, 13, 14 Nov  +  Roboflow train
    val          depot 15 Nov          +  Roboflow valid     (epochs, threshold)
    test_depot   depot 16, 17 Nov  — this repo's FR4 test days: scored once, frozen model
    test_public  Roboflow test

Depot sets: camera 561 fronts (other repo `data/stream_label/plates`) and,
since 2026-11-21, camera 558 rears (`plates_158`: trailer plate "T/..." and
the prime mover's plate repeated at the back), same day split. Extra
splits `val_depot_561` / `val_depot_558` and `test_depot_561` /
`test_depot_558` report the cameras apart.

Depot frames marked "none" (no readable plate) are kept as background images
(empty label file); "skip" frames are left out. Images are hard-linked (copied
if that fails), not re-encoded. Extra yaml files `eval_<split>.yaml` point
Ultralytics' val at one split each (val_depot / val_public for reporting the
two sources apart).

Output, gitignored (`/datasets`): it holds plates (personal data).
    datasets/plates/images/<split>/*.jpg, labels/<split>/*.txt
    datasets/plates/data.yaml, eval_*.yaml
    datasets/plates/manifest.csv   id, source, day, hour, split, boxes (no plate text)

Usage:
    python scripts/build_plate_dataset.py
"""

import argparse
import csv
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

current_dir = Path(__file__).resolve().parent
root_dir = current_dir.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.plate_detector import parse_boxes, region_yolo_lines  # noqa: E402

DEPOT_SPLIT = {"2026-11-12": "train", "2026-11-13": "train", "2026-11-14": "train",
               "2026-11-15": "val", "2026-11-16": "test_depot", "2026-11-17": "test_depot"}
RF_SPLIT = {"train": "train", "valid": "val", "test": "test_public"}


def link(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depot", default=str(Path.home() / "Development/truck_vision_pipeline_claude"),
                    help="The other repo (data/stream_label/plates).")
    ap.add_argument("--sets", nargs="+", default=["plates:561", "plates_158:558"],
                    help="<folder under data/stream_label>:<this repo's camera> per depot set.")
    ap.add_argument("--roboflow", default="datasets/fyp-hq4ka__license-plate-malaysia-kqy48/v2")
    ap.add_argument("--out", default="datasets/plates")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    cams = [s.split(":")[1] for s in args.sets]
    splits = (["train", "val", "val_depot", "val_public", "test_depot", "test_public"]
              + [f"{s}_depot_{c}" for c in cams for s in ("val", "test")])
    for s in splits:
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)

    manifest, counts = [], Counter()

    def put(split, img: Path, name: str, lines, source, day="", hour="", camera=""):
        targets = [split] + ([f"val_{source}"] if split == "val" else [])
        if camera and split in ("val", "test_depot"):
            targets.append(f"{split.split('_')[0]}_depot_{camera}")
        for s in targets:
            link(img, out / "images" / s / name)
            (out / "labels" / s / (Path(name).stem + ".txt")).write_text(
                "".join(l + "\n" for l in lines))
        manifest.append({"id": Path(name).stem, "source": source, "camera": camera, "day": day,
                         "hour": hour, "split": split, "boxes": len(lines)})
        key = f"{source}{camera}"
        counts[(split, key, "images")] += 1
        counts[(split, key, "boxes")] += len(lines)
        counts[(split, key, "background")] += not lines

    # depot: the user's boxes, one folder per camera
    base = Path(args.depot)
    clipped = 0
    for spec in args.sets:
        folder, camera = spec.split(":")
        pl = base / "data/stream_label" / folder
        items = {r["id"]: r for r in csv.DictReader(open(pl / "items.csv"))}
        for r in csv.DictReader(open(pl / "labels.csv")):
            it = items.get(r["id"])
            if it is None or r["status"] == "skip":
                continue
            split = DEPOT_SPLIT.get(it["day"])
            if split is None:
                sys.exit(f"{r['id']}: day {it['day']} has no split here — refusing to guess")
            region = tuple(float(v) for v in it["region"].split(","))
            boxes = parse_boxes(r["boxes"]) if r["status"] == "plate" else []
            lines = region_yolo_lines(boxes, region)
            clipped += len(boxes) - len(lines)
            hour = r["id"].split("_")[2][:2]
            put(split, base / it["image"], f"depot_{r['id']}.jpg", lines, "depot", it["day"], hour,
                camera)

    # Roboflow Malaysia (already YOLO, one class)
    rf = Path(args.roboflow)
    for sub, split in RF_SPLIT.items():
        for img in sorted((rf / sub / "images").glob("*.jpg")):
            lab = rf / sub / "labels" / (img.stem + ".txt")
            lines = [l.strip() for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
            lines = ["0 " + l.split(maxsplit=1)[1] for l in lines]
            put(split, img, f"rf_{img.name}", lines, "public")

    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    absout = out.resolve()
    (out / "data.yaml").write_text(
        f"# plate detector: depot 561 (12-14 Nov train, 15 Nov val) + Roboflow Malaysia (CC BY 4.0)\n"
        f"path: {absout}\ntrain: images/train\nval: images/val\nnames:\n  0: plate\n")
    for s in splits[2:]:
        (out / f"eval_{s}.yaml").write_text(
            f"path: {absout}\ntrain: images/train\nval: images/{s}\nnames:\n  0: plate\n")

    print(f"{'split':12} {'source':10} {'images':>7} {'boxes':>6} {'background':>10}")
    for s in ("train", "val", "test_depot", "test_public"):
        for src in [f"depot{c}" for c in cams] + ["public"]:
            if counts[(s, src, "images")]:
                print(f"{s:12} {src:10} {counts[(s, src, 'images')]:7} {counts[(s, src, 'boxes')]:6} "
                      f"{counts[(s, src, 'background')]:10}")
    if clipped:
        print(f"{clipped} depot boxes fell outside their region image and were dropped")


if __name__ == "__main__":
    main()
