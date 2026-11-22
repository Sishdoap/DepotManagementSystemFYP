"""Build the labelling sheet for the 16-17 Nov test hours (frozen pipeline).

The test hours were replayed once with the frozen pipeline (tag
test-freeze-1, config/frozen_pipeline.json) into
results/test_replays/<date>_<hour>/check.db. This script turns those
passes into a correction job: every final pass becomes a row pre-filled
with the pipeline's prediction, shown beside full-resolution pictures of
the vehicle from each camera that saw it, and the user corrects the
fields, marks false passes, and adds the vehicles the pipeline missed.

It differs from scripts/make_label_sheet.py (the 12 Aug / M3 sheet) in
three ways, all because the test passes come from the live pipeline, not
from the offline event scripts:

- predictions come from the truck_passes table, not events/fused/plates
  CSVs, and keep their support counts and the pipeline's notes;
- the live pipeline saves only 640 px thumbnails (the largest crop per
  camera), too small to read a code or plate. So for every camera of a
  pass the script seeks the hour's recording to three moments of that
  camera's longest track (20/50/80 % of its span; seeking 5 s early,
  more than the 4 s keyframe interval, and decoding forward, since a
  direct HEVC seek can smear the frame), finds the vehicle
  with the same detector the pipeline used (largest box in the entry
  lane, else largest box, else the lane itself) and saves a padded
  full-resolution crop. Times map to the video with zero clock offsets,
  as the replay used (no clock_offsets.yaml in the test hours);
- the sheet has a row per replayed hour for vehicles the pipeline missed
  ("Add missed vehicle"), a "real pass" field for false passes and
  duplicates, and plate fields masked until "Show plates" is pressed
  (plates are personal data; results/ is gitignored).

Pre-filled values are predictions, not ground truth: the pred_* columns
keep the pipeline output for scoring, the shaded fields are the ones not
yet edited, and a row only counts once `checked` is "yes". Scoring
compares labels against pred_* — never against each other — so leaving a
correct pre-fill unedited is fine, but every row must be checked.

If labels.csv (exported from the sheet) is in the output folder it is
the starting point: earlier labels win over new pre-fills, and rows the
user added are kept.

Outputs (results/ is gitignored):
    results/test_replays/labels/labels_prefilled.csv
    results/test_replays/labels/label_sheet.html
    results/test_replays/labels/crops/<row>_<camera>_<k>.jpg

Usage:
    python scripts/make_test_label_sheet.py              # crops + sheet (~30 min first time)
    python scripts/make_test_label_sheet.py --no-crops   # sheet only, from thumbnails
"""

import argparse
import csv
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

current_dir = Path(__file__).resolve().parent
root_dir = current_dir.parent

if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.footage import find_recordings, load_camera_configs, parse_recording_name
from src.vehicle_type import CLASSES as VEHICLE_CLASSES

LABEL_COLUMNS = [
    "row", "hour", "pass_uid", "entry_time", "cameras", "added", "checked",
    "real_pass", "vehicle_type", "container_code", "size_type", "cargo_config", "code_legible",
    "make", "plate", "plate_legible", "trailer_plate", "notes",
    "pred_code", "pred_code_status", "pred_code_support", "pred_size_type",
    "pred_vehicle_type", "pred_vehicle_type_conf", "pred_make",
    "pred_plate", "pred_plate_support", "pred_trailer_plate", "pred_trailer_plate_support",
    "pred_notes", "suggested",
]
# Fields the user labels (the rest are identity or pipeline output).
EDITABLE = ["real_pass", "vehicle_type", "container_code", "size_type", "cargo_config",
            "code_legible", "make", "plate", "plate_legible", "trailer_plate", "notes"]
REAL_PASS = ["yes", "no — not a vehicle", "no — outbound / not entering", "duplicate of another row"]
VEHICLE_TYPES = list(VEHICLE_CLASSES)
CARGO_CONFIGS = ["none", "1x20", "2x20", "1x40-45", "n/a"]
LEGIBLE = ["yes", "partial", "no", "n/a"]
MAKES = ["scania", "volvo", "hino", "other_make", "make_not_visible"]
CROP_MAX_WIDTH = 1600
CROP_FRACTIONS = (0.2, 0.5, 0.8)
SEEK_LEAD_S = 5.0      # > the recordings' 4 s keyframe interval
VEHICLE_COCO = [2, 5, 6, 7]


def hour_label(hour: str) -> str:
    """'2026-11-16_1300' -> '16 Nov 13:00'."""
    d = datetime.strptime(hour, "%Y-%m-%d_%H%M")
    return d.strftime("%d Nov %H:%M")


def load_passes(db_path: Path) -> list[dict]:
    """Final passes of one replayed hour, in entry order, with their tracks."""
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    passes = [dict(r) for r in con.execute(
        "SELECT * FROM truck_passes WHERE status = ? ORDER BY entry_time", ("final",))]
    for p in passes:
        p["tracks"] = [dict(r) for r in con.execute(
            'SELECT camera, track_id, start, "end" FROM pass_tracks WHERE pass_id = ? ORDER BY start',
            (p["id"],))]
    con.close()
    return passes


def prefilled_row(hour: str, n: int, p: dict) -> dict:
    codes = p["container_codes"] or ""
    row = {c: "" for c in LABEL_COLUMNS}
    row.update(
        row=f"{hour}-{n:02d}", hour=hour, pass_uid=p["pass_uid"],
        entry_time=datetime.fromtimestamp(p["entry_time"]).strftime("%Y-%m-%d %H:%M:%S"),
        cameras=p["cameras"], added="no", checked="no",
        real_pass="yes",
        vehicle_type=p["vehicle_type"] if p["vehicle_type"] in VEHICLE_TYPES else "",
        container_code=codes, size_type=p["size_type"] or "",
        make=p["make"] if p["make"] in MAKES else "",
        plate=p["plate"] or "", trailer_plate=p["trailer_plate"] or "",
        pred_code=codes, pred_code_status=p["code_status"] or "",
        pred_code_support=p["code_support"] if p["code_support"] is not None else "",
        pred_size_type=p["size_type"] or "",
        pred_vehicle_type=p["vehicle_type"] or "",
        pred_vehicle_type_conf=(f"{p['vehicle_type_conf']:.2f}"
                                if p["vehicle_type_conf"] is not None else ""),
        pred_make=p["make"] or "",
        pred_plate=p["plate"] or "",
        pred_plate_support=p["plate_support"] if p["plate_support"] is not None else "",
        pred_trailer_plate=p["trailer_plate"] or "",
        pred_trailer_plate_support=(p["trailer_plate_support"]
                                    if p["trailer_plate_support"] is not None else ""),
        pred_notes=p["notes"] or "",
    )
    row["suggested"] = " ".join(c for c in EDITABLE if row[c] and c != "notes")
    return row


def merge_existing(row: dict, old: dict) -> dict:
    """Earlier labels win; a blank earlier label takes the new pre-fill and
    asks for a re-check (same rule as make_label_sheet.py)."""
    merged = dict(row)
    merged.update({c: old[c] for c in LABEL_COLUMNS if c in old and not c.startswith("pred_")})
    filled = [c for c in EDITABLE if c != "notes" and not old.get(c) and row[c]]
    for c in filled:
        merged[c] = row[c]
    if filled:
        merged["checked"] = "no"
        merged["suggested"] = " ".join(sorted(set(merged.get("suggested", "").split()) | set(filled)))
    return merged


def crop_requests(row_id: str, p: dict) -> list[tuple[str, float, str]]:
    """(camera, wall-clock epoch, crop name) for the longest track per camera."""
    longest = {}
    for t in p["tracks"]:
        cam = t["camera"]
        if cam not in longest or t["end"] - t["start"] > longest[cam]["end"] - longest[cam]["start"]:
            longest[cam] = t
    out = []
    for cam, t in sorted(longest.items()):
        span = t["end"] - t["start"]
        fracs = CROP_FRACTIONS if span >= 1.0 else (0.5,)
        for k, f in enumerate(fracs):
            out.append((cam, t["start"] + f * span, f"{row_id}_{cam}_{k}.jpg"))
    return out


def lane_bbox(lane):
    xs, ys = [x for x, _ in lane], [y for _, y in lane]
    return min(xs), min(ys), max(xs), max(ys)


def pick_box(boxes, cfg):
    """Largest vehicle box whose centre is in the entry lane, else largest box."""
    from src.footage import point_in_polygon

    if not boxes:
        return None
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    in_lane = [b for b in boxes if point_in_polygon((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, cfg.lane)]
    return max(in_lane or boxes, key=area)


def save_crops(hour_dir: Path, requests, configs, out_dir: Path, model) -> int:
    """Seek each camera's recording once, in time order, and save the crops."""
    import cv2

    videos = find_recordings(hour_dir)
    by_cam = {}
    for cam, t, name in requests:
        if not (out_dir / name).exists() and cam in videos:
            by_cam.setdefault(cam, []).append((t, name))
    saved = 0
    for cam, reqs in by_cam.items():
        info = parse_recording_name(videos[cam].name)
        cap = cv2.VideoCapture(str(videos[cam]))
        pos = None                                         # seconds of the next frame to decode
        for t, name in sorted(reqs):
            seconds = max(0.0, t - info.started_at.timestamp())   # zero clock offsets, as replayed
            # Seeking straight to an HEVC frame can decode it without its reference
            # frames (smeared picture, "Could not find ref with POC"). So seek a few
            # seconds early and decode forward, or just decode forward when the
            # target is close ahead.
            if pos is None or not (pos <= seconds < pos + SEEK_LEAD_S + 3):
                cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, seconds - SEEK_LEAD_S) * 1000)
            ok = True
            while ok and cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 < seconds:
                ok = cap.grab()
            ok, frame = cap.retrieve() if ok else (False, None)
            pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not ok:
                pos = None
                continue
            res = model.predict(frame, imgsz=1280, conf=0.1, classes=VEHICLE_COCO, verbose=False)[0]
            boxes = [tuple(map(float, b)) for b in res.boxes.xyxy.tolist()]
            box = pick_box(boxes, configs[cam]) or lane_bbox(configs[cam].lane)
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = box
            px, py = (x2 - x1) * 0.10, (y2 - y1) * 0.10
            crop = frame[max(0, int(y1 - py)):min(h, int(y2 + py)),
                         max(0, int(x1 - px)):min(w, int(x2 + px))]
            if crop.shape[1] > CROP_MAX_WIDTH:
                s = CROP_MAX_WIDTH / crop.shape[1]
                crop = cv2.resize(crop, (CROP_MAX_WIDTH, int(crop.shape[0] * s)),
                                  interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out_dir / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
            saved += 1
        cap.release()
    return saved


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replays-dir", default="results/test_replays")
    parser.add_argument("--recordings", default=str(Path.home() / "depot_recordings"))
    parser.add_argument("--config", default="config/cameras.yaml")
    parser.add_argument("--model", default="models/yolov8n.pt")
    parser.add_argument("--no-crops", action="store_true",
                        help="Skip the full-resolution crops (sheet shows thumbnails only).")
    args = parser.parse_args()

    replays = Path(args.replays_dir)
    out_dir = replays / "labels"
    (out_dir / "crops").mkdir(parents=True, exist_ok=True)
    hours = sorted(p.name for p in replays.iterdir() if (p / "DONE").exists() and (p / "check.db").exists())
    if not hours:
        sys.exit(f"no finished replays in {replays}")

    configs = load_camera_configs(args.config)
    model = None
    if not args.no_crops:
        from ultralytics import YOLO
        model = YOLO(args.model)

    existing_path = out_dir / "labels.csv"
    existing = {r["row"]: r for r in read_csv(existing_path)} if existing_path.exists() else {}

    rows, images, total = [], {}, 0
    for hour in hours:
        date, hh = hour.split("_")
        passes = load_passes(replays / hour / "check.db")
        reqs = []
        for n, p in enumerate(passes, 1):
            row = prefilled_row(hour, n, p)
            if row["row"] in existing:
                row = merge_existing(row, existing[row["row"]])
            rows.append(row)
            reqs += [(cam, t, name) for cam, t, name in crop_requests(row["row"], p)]
            thumbs = [(f"pipeline thumbnail — camera {cam}", f"../{hour}/live/thumbs/{p['pass_uid']}_{cam}.jpg")
                      for cam in p["cameras"].split()
                      if (replays / hour / "live" / "thumbs" / f"{p['pass_uid']}_{cam}.jpg").exists()]
            crops = [(f"camera {cam}, {datetime.fromtimestamp(t).strftime('%H:%M:%S')}", f"crops/{name}")
                     for cam, t, name in crop_requests(row["row"], p)]
            images[row["row"]] = {"crops": crops, "thumbs": thumbs}
        if model is not None:
            saved = save_crops(Path(args.recordings) / date / hh, reqs, configs, out_dir / "crops", model)
            total += saved
            print(f"{hour}: {len(passes)} passes, {saved} new crops", flush=True)
    # Rows the user added (missed vehicles) are kept from labels.csv.
    known = {r["row"] for r in rows}
    rows += [{c: r.get(c, "") for c in LABEL_COLUMNS} for k, r in existing.items() if k not in known]
    for r in rows:     # drop crops that could not be read
        if r["row"] in images:
            images[r["row"]]["crops"] = [c for c in images[r["row"]]["crops"]
                                         if (out_dir / c[1]).exists()]

    with (out_dir / "labels_prefilled.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LABEL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "label_sheet.html").write_text(render_html(rows, images, hours))
    print(f"{len(rows)} rows from {len(hours)} hours -> {out_dir}/label_sheet.html "
          f"({total} new crops)")
    if existing:
        print(f"Started from existing {existing_path} ({len(existing)} rows)")


def render_html(rows, images, hours) -> str:
    data = json.dumps({"rows": rows, "images": images, "columns": LABEL_COLUMNS,
                       "editable": EDITABLE,
                       "hours": [[h, hour_label(h)] for h in hours],
                       "options": {"real_pass": REAL_PASS, "vehicle_type": VEHICLE_TYPES,
                                   "cargo_config": CARGO_CONFIGS, "code_legible": LEGIBLE,
                                   "plate_legible": LEGIBLE, "make": MAKES}})
    return HTML_TEMPLATE.replace("/*DATA*/null", data.replace("</", "<\\/"))


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Test Hour Labels</title>
<style>
  :root { --bg:#f6f6f4; --card:#fff; --ink:#1d1d1b; --muted:#6b6b66; --line:#deded8;
          --ok:#1f7a4d; --bad:#b3261e; --warn:#8a5a00; --accent:#2a5bd7; --sugg:#fff6db; --added:#e8f0ff; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#161615; --card:#20201e; --ink:#ececea; --muted:#9a9a94; --line:#33332f;
            --ok:#5cc28d; --bad:#f2847b; --warn:#e6b85c; --accent:#7ea2ff; --sugg:#3a3320; --added:#1e2740; }
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
         font:14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
  header { position:sticky; top:0; z-index:2; background:var(--card); border-bottom:1px solid var(--line);
           padding:10px 16px; display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
  header h1 { font-size:16px; margin:0 8px 0 0; }
  .progress { color:var(--muted); }
  .spacer { flex:1; }
  button, header select { font:inherit; padding:6px 12px; border-radius:6px; border:1px solid var(--line);
           background:var(--card); color:var(--ink); cursor:pointer; }
  button.primary { background:var(--accent); border-color:var(--accent); color:#fff; }
  main { max-width:1500px; margin:0 auto; padding:16px; }
  h2.hour { font-size:17px; margin:28px 0 10px; display:flex; gap:12px; align-items:center; }
  h2.hour small { font-weight:400; color:var(--muted); font-size:13px; }
  .event { background:var(--card); border:1px solid var(--line); border-radius:10px;
           margin-bottom:18px; display:grid; grid-template-columns:minmax(0,1fr) 390px; overflow:hidden; }
  .event.done { border-color:var(--ok); }
  .event.added { background:var(--added); }
  .imgs { padding:12px; display:grid; grid-template-columns:repeat(auto-fill, minmax(300px, 1fr));
          gap:10px; min-width:0; align-content:start; }
  .imgs figure { margin:0; }
  .imgs img { max-width:100%; display:block; border-radius:6px; cursor:zoom-in; }
  .imgs figcaption { color:var(--muted); font-size:12px; margin-top:2px; }
  .imgs details { grid-column:1 / -1; }
  .imgs details summary { cursor:pointer; color:var(--muted); font-size:12px; }
  .thumbs { display:flex; flex-wrap:wrap; gap:8px; margin-top:6px; }
  .thumbs img { max-height:160px; }
  form { padding:12px 14px; border-left:1px solid var(--line); display:flex; flex-direction:column; gap:7px; }
  form h3 { font-size:15px; margin:0; }
  .meta { color:var(--muted); font-size:12px; margin-top:-4px; }
  label { display:grid; grid-template-columns:110px 1fr; align-items:center; gap:8px; font-size:13px; }
  input, select, textarea { font:inherit; padding:5px 7px; border-radius:5px; border:1px solid var(--line);
                            background:var(--bg); color:var(--ink); width:100%; min-width:0; }
  textarea { min-height:44px; resize:vertical; }
  .sugg { background:var(--sugg); }
  .hint { font-size:12px; grid-column:2; margin-top:-5px; }
  .hint.ok { color:var(--ok); } .hint.bad { color:var(--bad); } .hint.warn { color:var(--warn); }
  .pred { font-size:12px; color:var(--muted); border-top:1px dashed var(--line); padding-top:6px; }
  .pred details { margin-top:4px; white-space:pre-wrap; }
  body:not(.show-plates) .plate-field { -webkit-text-security:disc; text-security:disc; }
  body:not(.show-plates) .plate-text { filter:blur(5px); }
  .checked { display:flex; gap:8px; align-items:center; font-weight:600; }
  .checked input { width:auto; }
  .legend { font-size:12px; color:var(--muted); }
  .legend span { background:var(--sugg); padding:0 4px; border-radius:3px; }
  .remove { align-self:flex-start; font-size:12px; padding:3px 8px; }
  dialog { border:none; padding:0; max-width:96vw; max-height:96vh; background:transparent; }
  dialog img { max-width:96vw; max-height:96vh; display:block; }
  dialog::backdrop { background:rgba(0,0,0,.8); }
  @media (max-width: 900px) {
    .event { grid-template-columns:1fr; }
    form { border-left:none; border-top:1px solid var(--line); }
  }
</style>
</head>
<body>
<header>
  <h1>Test hour labels</h1>
  <span class="progress" id="progress"></span>
  <span class="legend"><span>shaded</span> = pipeline's guess, not yet edited</span>
  <span class="spacer"></span>
  <button id="plates">Show plates</button>
  <button id="import">Import CSV</button>
  <button class="primary" id="export">Export CSV</button>
  <input type="file" id="file" accept=".csv" hidden>
</header>
<main id="events"></main>
<dialog id="zoom"><img alt=""></dialog>
<script>
const DATA = /*DATA*/null;
// Bump when the sheet is regenerated with new columns, so an older
// autosave cannot override them (labels.csv holds exported corrections).
const KEY = "depot-test-labels-v1";
const COLS = DATA.columns;
const UPPER = ["container_code", "size_type", "plate", "trailer_plate"];

function blankRow(hour, id) {
  const r = Object.fromEntries(COLS.map(c => [c, ""]));
  return Object.assign(r, {row: id, hour, added: "yes", checked: "no", real_pass: "yes"});
}
function load() {
  let saved = null;
  try { saved = JSON.parse(localStorage.getItem(KEY) || "null"); } catch (e) {}
  const base = DATA.rows.map(r => ({...r}));
  if (!saved) return base;
  const byRow = Object.fromEntries(saved.map(r => [r.row, r]));
  const known = new Set(base.map(r => r.row));
  return base.map(r => ({...r, ...(byRow[r.row] || {})}))
    .concat(saved.filter(r => !known.has(r.row)));
}
let rows = load();
function save() {
  try { localStorage.setItem(KEY, JSON.stringify(rows)); } catch (e) {}
  updateProgress();
}

// ISO 6346 check digit (Appendix A of the brief).
function letterValue(ch) {
  let v = 10;
  for (let c = 65; c <= 90; c++) {
    if (v % 11 === 0) v++;
    if (String.fromCharCode(c) === ch) return v;
    v++;
  }
  return null;
}
function oneCodeHint(code) {
  if (!/^[A-Z]{3}[UJZ][0-9]{7}$/.test(code)) return ["bad", `${code}: format is 3 letters + U/J/Z + 7 digits`];
  let sum = 0;
  for (let i = 0; i < 10; i++) {
    const ch = code[i];
    sum += (/[0-9]/.test(ch) ? Number(ch) : letterValue(ch)) * Math.pow(2, i);
  }
  const check = (sum % 11) % 10;
  return Number(code[10]) === check
    ? ["ok", `${code}: check digit valid`]
    : ["warn", `${code}: check digit should be ${check}: typo, or printed wrong on the box?`];
}
function codeHint(value) {
  const codes = (value || "").toUpperCase().split(/\\s+/).filter(Boolean);
  if (!codes.length) return ["", ""];
  if (codes.length > 2) return ["bad", "at most two codes (2x20 ft)"];
  const hints = codes.map(oneCodeHint);
  const worst = ["bad", "warn", "ok"].find(level => hints.some(([c]) => c === level));
  return [worst, hints.map(([, t]) => t).join(" · ")];
}

function esc(s) {
  return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");
}
function field(row, col, kind) {
  const sugg = (row.suggested || "").split(" ").includes(col);
  const plate = col === "plate" || col === "trailer_plate";
  const cls = [sugg ? "sugg" : "", plate ? "plate-field" : ""].join(" ");
  const id = `f-${row.row}-${col}`;
  let input;
  if (kind === "select") {
    const opts = DATA.options[col];
    const extra = row[col] && !opts.includes(row[col]) ? [row[col]] : [];
    input = `<select id="${id}" data-col="${col}" class="${cls}">` + [""].concat(opts, extra).map(o =>
      `<option value="${esc(o)}" ${row[col] === o ? "selected" : ""}>${esc(o) || "—"}</option>`).join("") + "</select>";
  } else if (kind === "textarea") {
    input = `<textarea id="${id}" data-col="${col}" class="${cls}">${esc(row[col])}</textarea>`;
  } else {
    input = `<input id="${id}" data-col="${col}" value="${esc(row[col])}" class="${cls}" autocomplete="off" spellcheck="false">`;
  }
  return `<label for="${id}">${col.replace(/_/g, " ")}${input}</label>`;
}
function images(row) {
  const im = DATA.images[row.row];
  if (!im) return row.added === "yes"
    ? "<p>Added by you: describe the vehicle and its time in the fields; no pictures.</p>" : "<p>No images.</p>";
  const fig = ([cap, src]) =>
    `<figure><img src="${src}" alt="${esc(cap)}" loading="lazy"><figcaption>${esc(cap)}</figcaption></figure>`;
  const thumbs = im.thumbs.length
    ? `<details><summary>pipeline thumbnails (${im.thumbs.length})</summary><div class="thumbs">${im.thumbs.map(fig).join("")}</div></details>` : "";
  return (im.crops.map(fig).join("") || "<p>No full-resolution crops.</p>") + thumbs;
}
function card(row) {
  const pred = row.added === "yes" ? "" : `<div class="pred">Pipeline: ${esc(row.pred_vehicle_type) || "–"}
      ${row.pred_vehicle_type_conf ? "(" + esc(row.pred_vehicle_type_conf) + ")" : ""}
      · code ${esc(row.pred_code) || "none"} ${row.pred_code_status ? "(" + esc(row.pred_code_status) + ", " + esc(row.pred_code_support) + " frames)" : ""}
      ${row.pred_size_type ? "· " + esc(row.pred_size_type) : ""} · make ${esc(row.pred_make) || "–"}
      · plate <span class="plate-text">${esc(row.pred_plate) || "–"}</span> · trailer <span class="plate-text">${esc(row.pred_trailer_plate) || "–"}</span>
      ${row.pred_notes ? `<details><summary>pipeline notes</summary><span class="plate-text">${esc(row.pred_notes)}</span></details>` : ""}</div>`;
  const time = row.added === "yes"
    ? `<label for="f-${row.row}-entry_time">time seen<input id="f-${row.row}-entry_time" data-col="entry_time" value="${esc(row.entry_time)}" placeholder="HH:MM:SS"></label>
       <label for="f-${row.row}-cameras">cameras<input id="f-${row.row}-cameras" data-col="cameras" value="${esc(row.cameras)}" placeholder="e.g. 561 558"></label>`
    : `<div class="meta">${esc(row.entry_time)} · cameras ${esc(row.cameras)}</div>`;
  return `<section class="event ${row.checked === "yes" ? "done" : ""} ${row.added === "yes" ? "added" : ""}" data-row="${esc(row.row)}">
    <div class="imgs">${images(row)}</div>
    <form autocomplete="off">
      <h3>${row.added === "yes" ? "Missed vehicle " : "Pass "}${esc(row.row.split("-").pop())}</h3>
      ${time}
      ${row.added === "yes" ? "" : field(row, "real_pass", "select")}
      ${field(row, "vehicle_type", "select")}
      ${field(row, "container_code", "text")}
      <div class="hint" data-hint="code"></div>
      ${field(row, "size_type", "text")}
      ${field(row, "cargo_config", "select")}
      ${field(row, "code_legible", "select")}
      ${field(row, "make", "select")}
      ${field(row, "plate", "text")}
      ${field(row, "trailer_plate", "text")}
      ${field(row, "plate_legible", "select")}
      ${field(row, "notes", "textarea")}
      ${pred}
      <label class="checked"><input type="checkbox" data-col="checked" ${row.checked === "yes" ? "checked" : ""}>
        I have checked every field</label>
      ${row.added === "yes" ? '<button type="button" class="remove">Remove this row</button>' : ""}
    </form></section>`;
}
function render() {
  const main = document.getElementById("events");
  main.innerHTML = DATA.hours.map(([hour, label]) => {
    const hr = rows.filter(r => r.hour === hour);
    const n = hr.filter(r => r.added !== "yes").length;
    return `<h2 class="hour" id="h-${hour}">${esc(label)} <small>${n} pipeline passes</small>
      <button type="button" data-add="${hour}">Add missed vehicle</button></h2>` + hr.map(card).join("");
  }).join("");
  main.querySelectorAll("section").forEach(updateHint);
  updateProgress();
}
function rowOf(sec) { return rows.find(r => r.row === sec.dataset.row); }
function updateHint(sec) {
  const [cls, text] = codeHint(rowOf(sec).container_code);
  const hint = sec.querySelector('[data-hint="code"]');
  hint.className = "hint " + cls;
  hint.textContent = text;
}
function updateProgress() {
  const n = rows.filter(r => r.checked === "yes").length;
  const added = rows.filter(r => r.added === "yes").length;
  document.getElementById("progress").textContent = `${n} / ${rows.length} checked · ${added} missed vehicles added`;
}

document.getElementById("events").addEventListener("input", ev => {
  const el = ev.target, col = el.dataset.col;
  if (!col) return;
  const sec = el.closest("section"), row = rowOf(sec);
  if (col === "checked") {
    row.checked = el.checked ? "yes" : "no";
    sec.classList.toggle("done", el.checked);
  } else {
    row[col] = UPPER.includes(col) ? el.value.toUpperCase().trim().replace(/\\s+/g, " ") : el.value;
    el.classList.remove("sugg");
    row.suggested = (row.suggested || "").split(" ").filter(c => c && c !== col).join(" ");
    if (col === "container_code") updateHint(sec);
  }
  save();
});
document.getElementById("events").addEventListener("click", ev => {
  const t = ev.target;
  if (t.tagName === "IMG") {
    const dlg = document.getElementById("zoom");
    dlg.querySelector("img").src = t.src;
    dlg.showModal();
  } else if (t.dataset.add) {
    const hour = t.dataset.add;
    const used = rows.filter(r => r.hour === hour && r.added === "yes").map(r => Number(r.row.split("-m").pop()));
    const id = `${hour}-m${String((used.length ? Math.max(...used) : 0) + 1).padStart(2, "0")}`;
    const last = rows.map(r => r.hour).lastIndexOf(hour);
    rows.splice(last >= 0 ? last + 1 : rows.length, 0, blankRow(hour, id));
    save(); render();
    document.querySelector(`[data-row="${id}"]`).scrollIntoView({block: "center"});
  } else if (t.classList.contains("remove")) {
    const sec = t.closest("section");
    if (!confirm("Remove this added vehicle?")) return;
    rows = rows.filter(r => r.row !== sec.dataset.row);
    save(); render();
  }
});
document.getElementById("zoom").addEventListener("click", ev => ev.currentTarget.close());
document.getElementById("plates").addEventListener("click", ev => {
  const on = document.body.classList.toggle("show-plates");
  ev.target.textContent = on ? "Hide plates" : "Show plates";
});

function toCsv() {
  const q = v => { v = String(v ?? ""); return /[",\\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; };
  return [COLS.join(",")].concat(rows.map(r => COLS.map(c => q(r[c])).join(","))).join("\\n") + "\\n";
}
document.getElementById("export").addEventListener("click", () => {
  const blob = new Blob([toCsv()], {type: "text/csv"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "labels.csv";
  a.click();
  URL.revokeObjectURL(a.href);
});
function parseCsv(text) {
  const out = []; let row = [], cur = "", q = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (q) {
      if (ch === '"' && text[i + 1] === '"') { cur += '"'; i++; }
      else if (ch === '"') q = false;
      else cur += ch;
    } else if (ch === '"') q = true;
    else if (ch === ",") { row.push(cur); cur = ""; }
    else if (ch === "\\n" || ch === "\\r") {
      if (ch === "\\r" && text[i + 1] === "\\n") i++;
      row.push(cur); cur = ""; if (row.some(v => v !== "")) out.push(row); row = [];
    } else cur += ch;
  }
  if (cur !== "" || row.length) { row.push(cur); out.push(row); }
  const [head, ...body] = out;
  return body.map(r => Object.fromEntries(head.map((h, i) => [h, r[i] ?? ""])));
}
document.getElementById("import").addEventListener("click", () => document.getElementById("file").click());
document.getElementById("file").addEventListener("change", async ev => {
  const file = ev.target.files[0];
  if (!file) return;
  const imported = parseCsv(await file.text());
  const byRow = Object.fromEntries(imported.map(r => [r.row, r]));
  const known = new Set(rows.map(r => r.row));
  rows = rows.map(r => ({...r, ...(byRow[r.row] || {})}))
    .concat(imported.filter(r => !known.has(r.row)));
  save(); render();
});
render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
