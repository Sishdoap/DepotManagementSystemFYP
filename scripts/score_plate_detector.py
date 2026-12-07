"""Score the frozen plate detector on the test splits, once (FR4).

The detector (models/plate_detector.pt, card models/plate_detector_card.json)
was trained on depot 12-14 Nov + Roboflow train and chosen on 15 Nov
(val_depot) and the 12 Aug hour. Its threshold was set on val_depot. This
script touches the held-out splits for the first and only time:

    test_depot      16-17 Nov, cameras 561 (front) + 558 (rear), user-labelled
    test_depot_561  the front-camera part
    test_depot_558  the rear-camera part
    test_public     Roboflow "License Plate (Malaysia)" test (CC BY 4.0)

Two views, both reported:
- **Ultralytics val** (P/R at its own F1-optimal confidence, mAP50,
  mAP50-95): the same numbers as results/plates/val_scores_r2.csv, so test
  sits next to val directly.
- **At the frozen threshold** (card conf_threshold, 0.45): greedy one-to-one
  matching at IoU 0.5 (the code that set the threshold,
  finalize_plate_detector.prf_at) -> P/R/F1/TP/FP/FN, plus how many no-plate
  frames got at least one box. This is what the pipeline actually runs with.

Nothing here feeds back into the model, threshold or pipeline: the test
splits are spent after this run. The script refuses to overwrite an earlier
result unless --force (use only to regenerate the same numbers, e.g. after
losing the file). Weights must match the card's sha256.

Output (gitignored with results/): results/plates/test_scores.csv,
results/plates/test_scores.md.

Usage:
    python scripts/score_plate_detector.py
"""

import argparse
import csv
import json
import sys
from pathlib import Path

current_dir = Path(__file__).resolve().parent
root_dir = current_dir.parent
for p in (root_dir, current_dir):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from finalize_plate_detector import load_split, predict, prf_at  # noqa: E402
from src.vehicle_type import sha256_of  # noqa: E402

SPLITS = ["test_depot", "test_depot_561", "test_depot_558", "test_public"]
VAL_OF = {"test_depot": "val_depot", "test_depot_561": "val_depot_561",
          "test_depot_558": "val_depot_558", "test_public": "val_public"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="models/plate_detector.pt")
    ap.add_argument("--card", default="models/plate_detector_card.json")
    ap.add_argument("--data", default="datasets/plates")
    ap.add_argument("--out", default="results/plates")
    ap.add_argument("--force", action="store_true", help="Overwrite an existing test_scores.csv.")
    args = ap.parse_args()

    out = Path(args.out)
    csv_out, md_out = out / "test_scores.csv", out / "test_scores.md"
    if csv_out.exists() and not args.force:
        sys.exit(f"{csv_out} exists: the test splits were already scored (use --force to regenerate).")

    card = json.loads(Path(args.card).read_text())
    sha = sha256_of(Path(args.weights))
    if sha != card["weights_sha256"]:
        sys.exit(f"weights sha256 {sha[:8]}… does not match the card ({card['weights_sha256'][:8]}…)")
    thr, imgsz = card["conf_threshold"], card["imgsz"]
    print(f"{card['variant']} ({sha[:8]}…), threshold {thr}, imgsz {imgsz}")

    from ultralytics import YOLO
    model = YOLO(args.weights)
    ds = Path(args.data)
    rows = []
    for split in SPLITS:
        m = model.val(data=str(ds / f"eval_{split}.yaml"), imgsz=imgsz, split="val", batch=16,
                      verbose=False, plots=False, project=str((out / "val").resolve()),
                      name=f"test_{card['variant']}_{split}", exist_ok=True)
        gts = load_split(ds, split)
        preds = predict(model, list(gts), imgsz)
        p, r, f1, tp, fp, fn = prf_at(preds, gts, thr)
        neg = [img for img, g in gts.items() if not g]
        neg_hit = sum(1 for img in neg if any(c >= thr for c, _ in preds.get(img, [])))
        rows.append({
            "variant": card["variant"], "split": split, "images": len(gts),
            "plates": sum(len(g) for g in gts.values()), "no_plate_images": len(neg),
            "precision": round(m.box.mp, 4), "recall": round(m.box.mr, 4),
            "map50": round(m.box.map50, 4), "map50_95": round(m.box.map, 4),
            "thr": thr, "p_thr": round(p, 4), "r_thr": round(r, 4), "f1_thr": round(f1, 4),
            "tp": tp, "fp": fp, "fn": fn, "no_plate_images_with_box": neg_hit,
        })
        print(rows[-1], flush=True)

    out.mkdir(parents=True, exist_ok=True)
    with open(csv_out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    val = card["val_scores"]
    lines = [
        "# Plate detector — test splits (FR4)",
        "",
        f"Model `{card['variant']}` ({card['architecture']}, sha256 {sha[:8]}…), "
        f"imgsz {imgsz}, frozen threshold {thr}. Scored once by "
        "`scripts/score_plate_detector.py`; the test splits were not used for "
        "training, model choice or threshold.",
        "",
        "## Ultralytics val (same definition as the val scores)",
        "",
        "| split | images | plates | P | R | mAP50 | mAP50-95 | val mAP50 (same split type) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        v = val.get(VAL_OF[r["split"]], {})
        lines.append(f"| {r['split']} | {r['images']} | {r['plates']} | {r['precision']:.3f} | "
                     f"{r['recall']:.3f} | {r['map50']:.3f} | {r['map50_95']:.3f} | "
                     f"{v.get('map50', float('nan')):.3f} |")
    lines += [
        "",
        f"## At the frozen threshold {thr} (IoU 0.5, one-to-one)",
        "",
        "| split | P | R | F1 | TP | FP | FN | no-plate frames with a box |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['split']} | {r['p_thr']:.3f} | {r['r_thr']:.3f} | {r['f1_thr']:.3f} | "
                     f"{r['tp']} | {r['fp']} | {r['fn']} | "
                     f"{r['no_plate_images_with_box']}/{r['no_plate_images']} |")
    lines += [
        "",
        "Box detection only: whether the plate is then *read* correctly is scored "
        "per pass in `results/test_replays/scores/` (detector / ocr / both modes).",
        "",
    ]
    md_out.write_text("\n".join(lines))
    print(f"wrote {csv_out} and {md_out}")


if __name__ == "__main__":
    main()
