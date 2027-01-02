"""Single frame vs fused codes, and the three plate modes, on the labelled test passes.

Second half of the test-hour scoring (the first is
backend/evaluation/score_test_labels.py, from the replay's fused results). Inputs:

    results/test_replays/labels/labels.csv            the user's labels
    results/test_replays/reread/<hour>/check.db       the second replay (same frozen code,
                                                      run_live.py --keep-crops)
    results/test_replays/reread/<hour>/crops/<uid>/   kept crops + reads.csv / plates.csv
                                                      (backend/evaluation/reread_test_passes.py)

Passes of the second replay are matched to the labelled rows by pass_uid,
else by entry time (≤ 3 s). Fusing the planned frames must reproduce the
first replay's result; the agreement is reported first, because the
tables below are only the frozen pipeline's numbers if it holds.

FR1 rows, each at the raw / recovered / inferred trust levels
(backend/evaluation/code_accuracy.py; labelled code = ground truth, outcomes as in
backend/evaluation/label_scoring.py):

    per frame      every planned frame of a camera on passes with a labelled
                   code (units are frames; correct = any of the pass's codes)
    one frame      the camera's largest truck box per pass — a pipeline
                   without fusion
    multi-frame    one camera's planned frames fused (MultiContainerFuser)
    all cameras    every planned frame fused — the pipeline's own result

FR4: vehicle and trailer plate, fused per camera and over all cameras, in
modes ocr (frozen), detector and both (backend.text_reading.truck_reads.plates_for_mode).

Outputs (results/ is gitignored; no codes or plates are written):
    results/test_replays/scores/reread_scores.md

Usage:
    python -m backend.evaluation.score_test_rereads
"""

import argparse
import csv
import sqlite3
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from backend.container_codes.voting import FrameRead, MultiContainerFuser
from backend.container_codes.recovery import FAILED
from backend.evaluation.label_scoring import (OUTCOMES, REAL, OutcomeTally, codes_outcome,
                                              pass_category, plate_key, plate_outcome)
from backend.text_reading.truck_reads import PLATE_MODES, plates_for_mode
from backend.evaluation.code_accuracy import LEVELS, best_at_level, outcome
from backend.plates.plate_reading import TRAILER, VEHICLE, PlateRead, fuse_plates

root_dir = Path(__file__).resolve().parents[2]

MATCH_S = 3.0


def load_second_replay(root: Path):
    """{uid: (entry epoch, crops folder)} over every replayed hour under `root`."""
    out = {}
    for hour in sorted(p for p in root.iterdir() if (p / "check.db").exists()):
        con = sqlite3.connect(hour / "check.db")
        for uid, t in con.execute("SELECT pass_uid, entry_time FROM truck_passes WHERE status = ?",
                                  ("final",)):
            out[uid] = (t, hour / "crops" / uid)
        con.close()
    return out


def match(rows, second):
    """{label row id: crops folder of the same pass in the second replay}."""
    by_time = sorted((t, uid) for uid, (t, _) in second.items())
    out, used = {}, set()
    for r in rows:
        if r["pass_uid"] in second:
            out[r["row"]] = second[r["pass_uid"]][1]
            used.add(r["pass_uid"])
    for r in rows:
        if r["row"] in out:
            continue
        t = datetime.strptime(r["entry_time"], "%Y-%m-%d %H:%M:%S").timestamp()
        near = [(abs(t2 - t), uid) for t2, uid in by_time if uid not in used and abs(t2 - t) <= MATCH_S]
        if near:
            uid = min(near)[1]
            out[r["row"]] = second[uid][1]
            used.add(uid)
    return out


def load_pass_reads(folder: Path):
    """(frames {(cam, frame): [FrameRead per rotation]}, planned {(cam, frame)},
    plates {source: [PlateRead]} of planned frames)."""
    frames, planned = defaultdict(list), set()
    with (folder / "reads.csv").open() as f:
        for r in csv.DictReader(f):
            key = (r["camera"], int(r["frame"]))
            frames[key].append(FrameRead(
                camera=r["camera"], frame=int(r["frame"]), status=r["status"],
                code=r["code"] or None, size_type=r["size_type"] or None, edits=int(r["edits"]),
                conf=float(r["mean_conf"]), rotation=int(r["rotation"]), box_px=float(r["box_px"])))
            if r["planned"] == "1":
                planned.add(key)
    plates = {"ocr": [], "detector": []}
    with (folder / "plates.csv").open() as f:
        for r in csv.DictReader(f):
            if r["planned"] == "1":
                plates[r["source"]].append(PlateRead(r["plate"], r["kind"], float(r["conf"]),
                                                     r["camera"], int(r["frame"])))
    return dict(frames), planned, plates


def fused_codes(frames, keys, level, fuser):
    reads = [best_at_level(frames[k], level) for k in sorted(keys)]
    return fuser.fuse(reads).codes if reads else []


def table(lines, cols=("level", "method", "camera")):
    out = ["| " + " | ".join(cols) + " | n | " + " | ".join(OUTCOMES) + " | accuracy (of scored) |",
           "|" + "---|" * (len(OUTCOMES) + 5)]
    for level, method, scope, t in lines:
        acc = f"{t.counts['correct']}/{t.scored} ({100 * t.accuracy:.0f}%)" if t.scored else "–"
        out.append(f"| {level} | {method} | {scope} | {sum(t.counts.values())} | " +
                   " | ".join(str(t.counts[o]) for o in OUTCOMES) + f" | {acc} |")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels", default=str(root_dir / "results/test_replays/labels/labels.csv"))
    ap.add_argument("--reread", default=str(root_dir / "results/test_replays/reread"))
    ap.add_argument("--out", default=str(root_dir / "results/test_replays/scores/reread_scores.md"))
    args = ap.parse_args()

    with open(args.labels, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["added"] != "yes"]
    second = load_second_replay(Path(args.reread))
    hours = {p.name for p in Path(args.reread).iterdir() if (p / "check.db").exists()}
    in_hours = [r for r in rows if r["hour"] in hours]
    folders = match(in_hours, second)
    real = [r for r in in_hours if pass_category(r) == REAL]
    data = {}
    for r in in_hours:
        folder = folders.get(r["row"])
        if folder is not None and (folder / "plates.csv").exists():
            data[r["row"]] = load_pass_reads(folder)
    fuser = MultiContainerFuser()

    # ---- reproduction check (every pass of the replayed hours) ----
    same_code = same_plate = same_trailer = 0
    for r in in_hours:
        if r["row"] not in data:
            continue
        frames, planned, plates = data[r["row"]]
        codes = fused_codes(frames, [k for k in frames if k in planned], "inferred", fuser)
        same_code += sorted(codes) == sorted(r["pred_code"].split())
        same_plate += plate_key(fuse_plates(plates["ocr"], VEHICLE).plate) == plate_key(r["pred_plate"])
        same_trailer += plate_key(fuse_plates(plates["ocr"], TRAILER).plate) == plate_key(r["pred_trailer_plate"])
    n_read = len(data)
    md = ["# Test hours: single frame vs fused, and plate modes", "",
          f"Second replay of {len(hours)} hours ({', '.join(sorted(hours))}) with the frozen code "
          f"and `--keep-crops`; kept crops read again by `backend/evaluation/reread_test_passes.py`.", "",
          f"- Labelled pipeline passes in these hours: {len(in_hours)} ({len(real)} real); "
          f"matched to the second replay and read: {n_read}; real passes read: "
          f"{sum(r['row'] in data for r in real)}.",
          f"- Reproduces the first replay (fused planned frames vs the labelled sheet's "
          f"pred_* columns): codes {same_code}/{n_read}, vehicle plate {same_plate}/{n_read}, "
          f"trailer plate {same_trailer}/{n_read}.", ""]

    scored = [r for r in real if r["row"] in data]
    cameras = sorted({k[0] for r in scored for k in data[r["row"]][0]})
    code_lines, frame_lines = [], []
    for level in LEVELS:
        for cam in cameras:
            per_frame, one, multi = OutcomeTally(), OutcomeTally(), OutcomeTally()
            for r in scored:
                frames, planned, _ = data[r["row"]]
                keys = [k for k in frames if k[0] == cam]
                if not keys:
                    continue
                pk = [k for k in keys if k in planned]
                truth = r["container_code"].upper().split()
                if truth:
                    for k in pk:
                        b = best_at_level(frames[k], level)
                        per_frame.add(outcome(b.code if b.status != FAILED else None, truth))
                largest = max(keys, key=lambda k: frames[k][0].box_px)
                b = best_at_level(frames[largest], level)
                one.add(codes_outcome([b.code] if b.status != FAILED else [], r))
                if pk:
                    multi.add(codes_outcome(fused_codes(frames, pk, level, fuser), r))
            frame_lines.append((level, "per frame (frames)", cam, per_frame))
            code_lines.append((level, "one frame (largest box)", cam, one))
            code_lines.append((level, "multi-frame", cam, multi))
        allc = OutcomeTally()
        for r in scored:
            frames, planned, _ = data[r["row"]]
            allc.add(codes_outcome(fused_codes(frames, [k for k in frames if k in planned],
                                               level, fuser), r))
        code_lines.append((level, "all cameras fused", "all", allc))
    md += ["## FR1 — per pass", "",
           "n = real passes the camera saw. Accuracy over passes with a labelled code; "
           "one frame of a 2×20 truck can at best be `partial`.", ""]
    md += table(code_lines) + [""]
    md += ["## FR1 — per frame", "",
           "Planned frames on real passes with a labelled code; a frame is correct if it "
           "reads any of the pass's codes (`false_code` / `correct_none` do not apply).", ""]
    md += table(frame_lines) + [""]

    plate_lines = []
    for mode in PLATE_MODES:
        for kind, col, leg in ((VEHICLE, "plate", "plate_legible"), (TRAILER, "trailer_plate", None)):
            scopes = {"all": None}
            scopes.update({c: c for c in cameras})
            for name, cam in scopes.items():
                t = OutcomeTally()
                for r in scored:
                    _, _, plates = data[r["row"]]
                    reads = plates_for_mode(plates["ocr"], plates["detector"], mode)
                    if cam is not None:
                        if cam not in {k[0] for k in data[r["row"]][0]}:
                            continue
                        reads = [p for p in reads if p.camera == cam]
                    fused = fuse_plates(reads, kind)
                    t.add(plate_outcome(fused.plate, r[col], r[leg] if leg else ""))
                if sum(t.counts.values()):
                    plate_lines.append((mode, kind, name, t))
    md += ["## FR4 — plates by mode", "",
           "Fused per pass (≥ 2 frames, backend/plates/plate_reading.py). Per-camera rows: passes that "
           "camera saw. `ocr` is the frozen mode.", ""]
    md += table(plate_lines, ("mode", "plate", "camera"))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
