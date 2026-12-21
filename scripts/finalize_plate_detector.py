"""Choose the plate-detector variant and threshold, freeze it into models/ with a card (FR4).

Rules (fixed before looking at the scores, 2026-11-21):
- variant: highest mAP50 on val_depot (15 Nov) in results/plates/val_scores.csv;
  ties -> higher recall, then the smaller/newer model (y26 before v8);
- confidence threshold: on val_depot, the threshold (0.05 steps, 0.05-0.60)
  with the highest F1 at IoU 0.5; ties -> the lower one (missed plates cost
  more than extra boxes, whose text the plate-format check mostly rejects).

**Rule changed after seeing the scores (2026-11-21, user decision):** the
rule above picked YOLOv8n by a tie on val_depot mAP50 (y26_depot and
v8_mixed both 0.9299; recall broke it), while all three variants were
within about one plate of 42 on val_depot. The depot-only variant was
dropped (val_public mAP50 0.17: it learned these trucks, not plates), and
the two mixed variants are compared on what matters, per-truck plate
reading on the 12 Aug hour (development data) — `--variant` freezes a given
variant with its own threshold for that comparison; the rule above still
sets each variant's threshold.

The test splits are not used. Writes models/plate_detector.pt (gitignored)
and models/plate_detector_card.json (gitignored with the weights; the card
is copied into results/plates/ for the record).

Usage:
    python scripts/finalize_plate_detector.py                       # by the rule
    python scripts/finalize_plate_detector.py --variant y26_mixed \\
        --weights-out results/plates/cand_y26.pt --card-out results/plates/cand_y26.json
"""

import csv
import json
import shutil
import sys
from pathlib import Path

current_dir = Path(__file__).resolve().parent
root_dir = current_dir.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.vehicle_type import sha256_of  # noqa: E402

ORDER = {"y26_mixed": 0, "y26_depot": 1, "v8_mixed": 2}


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def prf_at(preds, gts, thr):
    """Greedy one-to-one matching at IoU 0.5 over images; preds: {img: [(conf, box)]}."""
    tp = fp = fn = 0
    for img, gt in gts.items():
        ps = sorted((p for p in preds.get(img, []) if p[0] >= thr), key=lambda p: -p[0])
        used = set()
        for _, box in ps:
            best, bi = 0.0, None
            for i, g in enumerate(gt):
                if i not in used and (v := iou(box, g)) > best:
                    best, bi = v, i
            if bi is not None and best >= 0.5:
                used.add(bi)
                tp += 1
            else:
                fp += 1
        fn += len(gt) - len(used)
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0), tp, fp, fn


def load_split(ds: Path, split: str):
    from PIL import Image
    gts = {}
    for img in sorted((ds / "images" / split).glob("*.jpg")):
        w, h = Image.open(img).size
        boxes = []
        for line in (ds / "labels" / split / (img.stem + ".txt")).read_text().splitlines():
            if line.strip():
                _, cx, cy, bw, bh = map(float, line.split())
                boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
        gts[str(img)] = boxes
    return gts


def predict(model, imgs, imgsz):
    out = {}
    for img in imgs:
        r = model.predict(img, imgsz=imgsz, conf=0.01, verbose=False)[0]
        out[img] = [(float(c), tuple(map(float, b)))
                    for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]
    return out


def main():
    import argparse
    from ultralytics import YOLO

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default=None,
                    help="Skip the variant rule (a run name in results/plates/runs, e.g. y26_mixed_r2).")
    ap.add_argument("--scores", default="results/plates/val_scores.csv")
    ap.add_argument("--weights-out", default="models/plate_detector.pt")
    ap.add_argument("--card-out", default="models/plate_detector_card.json")
    ap.add_argument("--note", default="", help="Why this variant (written into the card).")
    args = ap.parse_args()

    res = Path("results/plates")
    ds = Path("datasets/plates")
    scores = list(csv.DictReader(open(args.scores)))
    depot = [r for r in scores if r["split"] == "val_depot"]
    best = sorted(depot, key=lambda r: (-float(r["map50"]), -float(r["recall"]),
                                        ORDER.get(r["variant"].rsplit("_r", 1)[0], 9)))[0]
    if args.variant:
        best = next(r for r in depot if r["variant"] == args.variant)
    variant = best["variant"]
    weights = res / "runs" / variant / "weights" / "best.pt"
    print(f"variant {variant}: val_depot mAP50 {best['map50']}, recall {best['recall']}")

    imgsz = 640
    model = YOLO(str(weights))
    gts = load_split(ds, "val_depot")
    preds = predict(model, list(gts), imgsz)
    table = []
    for i in range(1, 13):
        thr = round(0.05 * i, 2)
        p, r, f1, tp, fp, fn = prf_at(preds, gts, thr)
        table.append({"conf": thr, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
                      "tp": tp, "fp": fp, "fn": fn})
        print(table[-1])
    chosen = sorted(table, key=lambda t: (-t["f1"], t["conf"]))[0]
    print(f"threshold {chosen['conf']} (F1 {chosen['f1']})")

    dst = Path(args.weights_out)
    shutil.copy2(weights, dst)
    val = {r["split"]: {k: float(r[k]) for k in ("precision", "recall", "map50", "map50_95")}
           for r in scores if r["variant"] == variant}
    card = {
        "task": "licence-plate boxes in a truck crop (COCO truck box + 10% padding), any camera",
        "classes": ["plate"],
        "variant": variant,
        "architecture": "YOLO26n" if variant.startswith("y26") else "YOLOv8n",
        "imgsz": imgsz,
        "conf_threshold": chosen["conf"],
        "conf_threshold_rule": "max F1 at IoU 0.5 on val_depot (15 Nov), 0.05 steps, ties -> lower",
        "threshold_table_val_depot": table,
        "weights_sha256": sha256_of(dst),
        "data": {
            "train": ("depot cameras 561 (front) + 558 (rear) 12-14 Nov (user-labelled)"
                      if variant.endswith("_r2") else "depot camera 561 12-14 Nov (user-labelled)")
                     + (" + Roboflow License Plate (Malaysia) v2 train" if "mixed" in variant else ""),
            "val": "depot 15 Nov + Roboflow valid",
            "test_depot": "16-17 Nov (FR4 test days; not used for training or choice)",
            "test_public": "Roboflow test",
            "roboflow_citation": "License Plate (Malaysia) Dataset, FYP, Roboflow Universe, 2024 (CC BY 4.0)",
        },
        "val_scores": val,
        "selection_rule": "highest val_depot mAP50; ties -> recall, then y26 before v8",
        "selection_override": args.note or None,
        "train_args": {"epochs": 100, "patience": 30, "batch": 16, "seed": 0, "fliplr": 0.0,
                       "imgsz": imgsz, "start": "yolo26n.pt (COCO)" if variant.startswith("y26")
                       else "yolov8n.pt (COCO)"},
    }
    card_out = Path(args.card_out)
    card_out.write_text(json.dumps(card, indent=2))
    if card_out.parent != res:
        shutil.copy2(card_out, res / card_out.name)
    print(f"wrote {dst} ({card['weights_sha256'][:8]}…) and {card_out}")


if __name__ == "__main__":
    main()
