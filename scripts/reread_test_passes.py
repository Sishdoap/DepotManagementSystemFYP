"""Read the kept crops of the test-hour passes again, frame by frame, in every plate mode.

The frozen replays of the 16–17 Nov test hours stored one fused result
per pass, which is enough for the pass-level scores
(scripts/score_test_labels.py) but not for single frame vs fused, per-
frame raw vs recovered, or the plate detector's "detector" and "both"
modes. So the hours that hold real passes are replayed again with the
same frozen code and `run_live.py --keep-crops`, which keeps each final
pass's crops, and this script reads them:

- the frames the pipeline itself reads (`plan_reads`: boxes ≥ 600 px,
  at most 60 per camera, evenly spaced) — fusing these reproduces the
  pipeline's result, which `score_test_rereads.py` checks against the
  original replay;
- plus each camera's largest-box crop if the budget skipped it (the
  "one frame per truck" baseline of scripts/score_fr1.py), flagged
  `planned = 0` so it never enters a fused result;
- each crop once through `read_crop_all_modes`: four rotations for codes,
  the OCR-mode plate candidates and the detector-mode ones (the plate
  detector, models/plate_detector.pt, frozen sha256 checked).

Per pass, written next to its crops and skipped when present (resumable):
    <kept>/<pass_uid>/reads.csv    one row per (frame, rotation)
    <kept>/<pass_uid>/plates.csv   one row per plate candidate (source ocr|detector)
Plate text is personal data: these files stay under results/ (gitignored)
and are never printed.

Usage:
    python scripts/reread_test_passes.py results/test_replays/reread/*/crops
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

current_dir = Path(__file__).resolve().parent
root_dir = current_dir.parent

if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.footage import load_camera_configs
from src.live_ocr import (CODE_ROLES, _load_rgb, load_kept_crops, plan_reads, reads_plates,
                          read_crop_all_modes)

READ_COLUMNS = ["pass_uid", "camera", "frame", "t", "box_px", "planned", "rotation", "status",
                "code", "size_type", "edits", "mean_conf"]
PLATE_COLUMNS = ["pass_uid", "camera", "frame", "planned", "source", "kind", "plate", "conf"]


def crops_to_read(crops, roles, min_box_px=600.0, max_frames_per_camera=60):
    """(crop, planned) pairs: the pipeline's plan, then any camera's largest box it skipped."""
    plan = plan_reads(crops, roles, min_box_px=min_box_px,
                      max_frames_per_camera=max_frames_per_camera)
    planned = {c.path for c in plan}
    out = [(c, True) for c in plan]
    by_cam = {}
    for c in plan:
        by_cam.setdefault(c.camera, []).append(c)
    for cam in by_cam:
        candidates = [c for c in crops if c.camera == cam and c.longest_side >= min_box_px]
        largest = max(candidates, key=lambda c: c.longest_side)
        if largest.path not in planned:
            out.append((largest, False))
    return out


def check_sha(path, want):
    got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if got != want:
        sys.exit(f"{path}: sha256 {got[:8]}… is not the frozen {want[:8]}…")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kept", nargs="+", help="--keep-crops folders (one per replayed hour)")
    ap.add_argument("--config", default="config/cameras.yaml")
    ap.add_argument("--freeze", default="config/frozen_pipeline.json")
    ap.add_argument("--plate-weights", default="models/plate_detector.pt")
    ap.add_argument("--plate-card", default="models/plate_detector_card.json")
    args = ap.parse_args()

    frozen = json.loads(Path(args.freeze).read_text())
    check_sha(args.plate_weights, frozen["models"]["plate_detector"]["sha256"])
    roles = {c: cfg.role for c, cfg in load_camera_configs(args.config).items()}

    from src.live_ocr import PaddleTextReader
    from src.plate_detector import UltralyticsPlateDetector
    d = frozen["run_live_defaults"]
    reader = PaddleTextReader(use_gpu=True, det_max_side=d["det_max_side"], gpu_mem_mb=d["gpu_mem_mb"])
    detector = UltralyticsPlateDetector(args.plate_weights, args.plate_card)

    folders = sorted(p for k in args.kept for p in Path(k).iterdir() if (p / "crops.json").exists())
    todo = [p for p in folders if not (p / "plates.csv").exists()]
    print(f"{len(folders)} passes kept, {len(todo)} to read", flush=True)
    t0 = time.time()
    for i, folder in enumerate(todo, 1):
        uid = folder.name
        crops = load_kept_crops(folder)
        reads, plates = [], []
        for crop, planned in crops_to_read(crops, roles, max_frames_per_camera=d["frames_per_camera"]):
            img = _load_rgb(crop.path)
            if img is None:
                continue
            role = roles.get(crop.camera, "ignore")
            frs, ocr_p, det_p = read_crop_all_modes(
                reader, img, crop, codes=role in CODE_ROLES,
                plates=reads_plates(crop.camera, roles), plate_detector=detector)
            for f in frs:
                reads.append([uid, f.camera, f.frame, f"{crop.t:.3f}", f"{f.box_px:.1f}", int(planned),
                              f.rotation, f.status, f.code or "", f.size_type or "", f.edits, f.conf])
            for source, prs in (("ocr", ocr_p), ("detector", det_p)):
                for p in prs:
                    plates.append([uid, p.camera, p.frame, int(planned), source, p.kind, p.plate,
                                   f"{p.conf:.3f}"])
        with (folder / "reads.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(READ_COLUMNS)
            w.writerows(reads)
        tmp = folder / "plates.csv.tmp"                 # plates.csv last: it marks the pass done
        with tmp.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(PLATE_COLUMNS)
            w.writerows(plates)
        tmp.rename(folder / "plates.csv")
        print(f"[{i}/{len(todo)}] {uid}: {len({(r[1], r[2]) for r in reads})} code frames, "
              f"{len(plates)} plate candidates ({time.time() - t0:.0f} s)", flush=True)
    print(f"Done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
