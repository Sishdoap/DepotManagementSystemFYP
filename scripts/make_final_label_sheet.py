"""Build the labelling sheet for the final test (24-26 Dec 2026, two versions).

Same sheet as scripts/make_test_label_sheet.py (its page and crop helpers are
reused), with four differences set down before any footage was viewed:

- **Entries of both versions.** The new freeze (test-freeze-2) and the old one
  (test-freeze-1) replayed the same hours. An entry both made is one row; an
  entry only one made has its own row, so false entries of either are judged.
  Both runs number tracks alike, so entries match by the track that opened
  them (the end of pass_uid), not by time: the old version's times are 3-8 s
  late (its clock-offset fault). Its rows are shown with the time put right.
- **The labeller cannot tell the versions apart.** The sheet carries no
  pass_uid, version or prediction text; which row belongs to which entry is in
  key.csv, for the scorer.
- **Half the rows have codes and plates left blank** (seeded), so accuracy can
  also be given where the pipeline's answer could not influence the label.
- **Pictures come from the crops the pipeline itself used**
  (run_live.py --keep-crops), not from a new search of the video, which picked
  parked cars in the November sheet. Entries only the old version made have no
  kept crops: their tracks are cut from the video with the saved track boxes.

Hours are listed in the seeded replay order: if labelling has to stop early,
the hours done are still a random sample.

Outputs (results/ is gitignored), under <test dir>/labels:
    label_sheet.html, labels_prefilled.csv, key.csv, crops/

Usage:
    python scripts/make_final_label_sheet.py                # crops + sheet
    python scripts/make_final_label_sheet.py --no-crops     # sheet only
"""

import argparse
import csv
import json
import random
import sys
from datetime import datetime
from pathlib import Path

current_dir = Path(__file__).resolve().parent
root_dir = current_dir.parent
for p in (root_dir, current_dir):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import make_test_label_sheet as base

SEED = 20261227
BLANKED = ("container_code", "size_type", "plate", "trailer_plate")
CAMERA_ORDER = ("561", "558", "559", "560", "557")
PLATE_FRAMES = 20          # frames per camera searched for a plate
KEY_COLUMNS = ["row", "hour", "prefilled", "new_uid", "old_uid"]


def opening_track(pass_uid: str) -> str:
    """'20261117-131312_561_399' -> '561_399': the track that opened the entry."""
    return pass_uid.split("_", 1)[1]


def track_keys(p: dict) -> set:
    return {(t["camera"], str(t["track_id"])) for t in p["tracks"]}


def match_versions(new: list[dict], old: list[dict]) -> list[tuple]:
    """[(new pass or None, old pass or None)]; every pass appears exactly once.

    First by opening track. A new entry left over takes the unmatched old
    entry it shares most tracks with, if any (another camera opened it).
    """
    by_track = {opening_track(p["pass_uid"]): p for p in old}
    pairs, left = [], []
    for n in new:
        o = by_track.pop(opening_track(n["pass_uid"]), None)
        (pairs if o is not None else left).append((n, o))
    for n, _ in left:
        shared = [(len(track_keys(n) & track_keys(o)), k) for k, o in by_track.items()]
        best = max(shared, default=(0, None))
        pairs.append((n, by_track.pop(best[1]) if best[0] else None))
    return pairs + [(None, o) for o in by_track.values()]


def true_entry_time(p: dict, is_old: bool, hour_start: float, old_configs) -> float:
    """Entry time on the recording's clock; the old version's offset is removed."""
    if not is_old:
        return p["entry_time"]
    cfg = old_configs[opening_track(p["pass_uid"]).split("_")[0]]
    return p["entry_time"] - cfg.offset_at(p["entry_time"] - hour_start)


def blank_rows(row_ids: list[str], seed: int = SEED) -> set:
    """The seeded half of the rows whose codes and plates are not pre-filled."""
    return set(random.Random(seed).sample(sorted(row_ids), len(row_ids) // 2))


def sheet_row(row: dict, blank: bool) -> dict:
    """A pre-filled row as the labeller may see it: no predictions, no version."""
    out = {c: ("" if c.startswith("pred_") or c == "pass_uid" else v) for c, v in row.items()}
    if blank:
        out.update({c: "" for c in BLANKED})
        out["suggested"] = " ".join(c for c in out["suggested"].split() if c not in BLANKED)
        out["pred_notes"] = "blank"
    return out


def spread(items: list, n: int) -> list:
    """At most n items, evenly spaced, first and last included."""
    if len(items) <= n:
        return list(items)
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


def save_pictures(row_id, cam, frames, plate_detector, out_dir) -> list:
    """frames: [(seconds of day text, load() -> BGR crop)] of one camera in time order."""
    import cv2
    import numpy as np
    from src.plate_detector import plate_patch

    out, found, cache = [], [], {}

    def picture(i):
        if i not in cache:
            cache[i] = frames[i][1]()
        return cache[i]

    index = list(range(len(frames)))
    general = sorted({index[int(f * (len(index) - 1))] for f in base.CROP_FRACTIONS})
    for k, i in enumerate(general):
        img = picture(i)
        if img is None:
            continue
        name = f"{row_id}_{cam}_{k}.jpg"
        cv2.imwrite(str(out_dir / name), base.shrink(img), [cv2.IMWRITE_JPEG_QUALITY, 85])
        out.append(("crop", f"camera {cam}, {frames[i][0]}", name))
    if cam in base.PLATE_CAMERAS:
        for i in spread(index, PLATE_FRAMES):
            img = picture(i)
            if img is None:
                continue
            rgb = np.ascontiguousarray(img[:, :, ::-1])
            plates = plate_detector.detect(rgb)
            if plates:
                pb = max(plates, key=lambda q: q.conf * (q.y2 - q.y1))
                patch, _, _ = plate_patch(rgb, pb, margin=0.6, min_plate_h=base.PLATE_ZOOM_H, max_scale=6.0)
                found.append((pb.conf * (pb.y2 - pb.y1), i, patch[:, :, ::-1].copy()))
        chosen = []
        for c in sorted(found, key=lambda c: -c[0]):
            if len(chosen) < base.PLATES_PER_CAMERA and all(abs(c[1] - o[1]) >= 3 for o in chosen):
                chosen.append(c)
        for j, (_, i, patch) in enumerate(sorted(chosen, key=lambda c: c[1])):
            pname, vname = f"{row_id}_{cam}_plate{j}.jpg", f"{row_id}_{cam}_platecar{j}.jpg"
            cv2.imwrite(str(out_dir / pname), patch, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(out_dir / vname), base.shrink(picture(i)), [cv2.IMWRITE_JPEG_QUALITY, 85])
            out.append(("plate", f"plate zoom, camera {cam}, {frames[i][0]}", pname))
            out.append(("plate_vehicle", f"camera {cam}, {frames[i][0]}: frame of the plate zoom", vname))
    return out


def kept_frames(folder: Path, started: dict) -> dict:
    """{camera: [(clock, load)]} from the crops the new version kept."""
    import cv2

    by_cam = {}
    for c in sorted(json.loads((folder / "crops.json").read_text()), key=lambda c: c["t"]):
        path = str(folder / c["camera"] / Path(c["path"]).name)
        clock = datetime.fromtimestamp(started[c["camera"]] + c["t"]).strftime("%H:%M:%S")
        by_cam.setdefault(c["camera"], []).append((clock, lambda path=path: cv2.imread(path)))
    return by_cam


def video_frames(p: dict, detections: dict, videos: dict, started: dict) -> dict:
    """The same for an entry without kept crops: saved track boxes, cut from the video."""
    by_cam = {}
    for cam, track in base.longest_tracks(p).items():
        dets = [d for d in detections.get(cam, []) if d.track_id == int(track["track_id"])]
        if not dets or cam not in videos:
            continue
        reader = base.FrameReader(videos[cam])
        frames = []
        for d in spread(sorted(dets, key=lambda d: d.t), PLATE_FRAMES):
            frame = reader.at(d.t)
            if frame is None:
                continue
            crop = base.padded(frame, d.box)[0].copy()
            clock = datetime.fromtimestamp(started[cam] + d.t).strftime("%H:%M:%S")
            frames.append((clock, lambda crop=crop: crop))
        reader.release()
        if frames:
            by_cam[cam] = frames
    return by_cam


def sheet_html(rows, images, hours) -> str:
    """The November page without its prediction panel, and with its own autosave."""
    html = base.render_html(rows, images, hours)
    swaps = [("depot-test-labels-v1", "depot-final-test-labels-v1"),
             ("<title>Test Hour Labels</title>", "<title>Final Test Labels</title>"),
             ("<h1>Test hour labels</h1>", "<h1>Final test labels, 24–26 Dec</h1>"),
             ("pipeline passes</small>", "entries</small>"),
             ('const pred = row.added === "yes" ? "" : `', 'const pred = row.pred_notes !== "blank" ? "" : '
              '`<div class="pred">Codes and plates are left blank here on purpose: read them from the pictures.</div>`;\n'
              '  const unused = true ? "" : `')]
    for a, b in swaps:
        if html.count(a) != 1:
            raise ValueError(f"page template changed: {a!r} found {html.count(a)} times")
        html = html.replace(a, b)
    return html


def write_csv(path, columns, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-dir", default="results/test_replays/test2")
    ap.add_argument("--recordings", default="/mnt/c/DepotRecordings")
    ap.add_argument("--kept-crops", default="/mnt/c/DepotRecordings/test2_crops")
    ap.add_argument("--old-config", required=True, help="cameras.yaml of the old freeze (its clock offsets).")
    ap.add_argument("--no-crops", action="store_true")
    ap.add_argument("--only-hours", nargs="*", default=None, help="Make pictures for these hours only.")
    args = ap.parse_args()

    from src.footage import find_recordings, load_camera_configs, load_tracks_csv, parse_recording_name

    test = Path(args.test_dir)
    out_dir = test / "labels"
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    old_configs = load_camera_configs(args.old_config)
    hours = sorted(p.name for p in (test / "new").iterdir())
    for h in hours:
        for v in ("new", "old"):
            if "EXIT 0" not in (test / v / h / "run.log").read_text():
                sys.exit(f"{v} {h} did not finish")
    random.Random(SEED).shuffle(hours)               # the order the hours were replayed in

    detector = None
    if not args.no_crops:
        from src.plate_detector import UltralyticsPlateDetector
        detector = UltralyticsPlateDetector()
    existing = {r["row"]: r for r in base.read_csv(out_dir / "labels.csv")} \
        if (out_dir / "labels.csv").exists() else {}

    rows, key, images = [], [], {}
    for hour in hours:
        videos = find_recordings(Path(args.recordings) / hour.replace("_", "/"))
        started = {c: parse_recording_name(v.name).started_at.timestamp() for c, v in videos.items()}
        pairs = match_versions(base.load_passes(test / "new" / hour / "check.db"),
                               base.load_passes(test / "old" / hour / "check.db"))
        timed = sorted(((true_entry_time(n or o, n is None, min(started.values()), old_configs), n, o)
                        for n, o in pairs), key=lambda x: x[0])
        detections = None
        for i, (t, n, o) in enumerate(timed, 1):
            p = n or o
            row = base.prefilled_row(hour, i, dict(p, entry_time=t))
            rows.append(row)
            key.append({"row": row["row"], "hour": hour, "new_uid": n["pass_uid"] if n else "",
                        "old_uid": o["pass_uid"] if o else ""})
            marker = crops_dir / f"{row['row']}.json"
            if detector is not None and not marker.exists() and (args.only_hours is None or hour in args.only_hours):
                kept = Path(args.kept_crops) / hour / p["pass_uid"]
                if n is not None and (kept / "crops.json").exists():
                    frames = kept_frames(kept, started)
                else:
                    detections = detections or load_tracks_csv(test / "tracks" / f"{hour}.csv")
                    frames = video_frames(p, detections, videos, started)
                listed = []
                for cam in sorted(frames, key=lambda c: CAMERA_ORDER.index(c) if c in CAMERA_ORDER else 9):
                    listed += save_pictures(row["row"], cam, frames[cam], detector, crops_dir)
                marker.write_text(json.dumps(listed))
            listed = json.loads(marker.read_text()) if marker.exists() else []
            of = lambda kind: [(cap, f"crops/{name}") for k, cap, name in listed if k == kind]
            images[row["row"]] = {"thumbs": [], "plates": of("plate"), "crops": of("crop") + of("plate_vehicle")}
        if detector is not None:
            print(f"{hour}: {len(timed)} rows", flush=True)

    blank = blank_rows([r["row"] for r in rows])
    for k in key:
        k["prefilled"] = "no" if k["row"] in blank else "yes"
    shown = [sheet_row(r, r["row"] in blank) for r in rows]
    shown = [dict(base.merge_existing(r, existing[r["row"]]), pred_notes=r["pred_notes"])
             if r["row"] in existing else r for r in shown]
    known = {r["row"] for r in rows}
    shown += [{c: r.get(c, "") for c in base.LABEL_COLUMNS} for k, r in existing.items() if k not in known]
    write_csv(out_dir / "key.csv", KEY_COLUMNS, key)
    write_csv(out_dir / "labels_prefilled.csv", base.LABEL_COLUMNS, shown)
    (out_dir / "label_sheet.html").write_text(sheet_html(shown, images, hours), encoding="utf-8")
    print(f"{len(rows)} rows, {len(blank)} with codes and plates blank -> {out_dir}/label_sheet.html")


if __name__ == "__main__":
    main()
