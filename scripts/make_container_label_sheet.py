"""Build the label sheet for the two-container test (22-23 Dec 2026): container codes only.

One row per entry of the replays (scripts/score_container_split.py compares
two code rules on them). Differences from the December final-test sheet
(scripts/make_final_label_sheet.py), learnt from it:

- **Nothing is pre-filled** and no answer of either rule is on the page.
- **It asks for the number of containers first**, then for the front and the
  rear code in separate boxes: seven December labels had missed a real second
  container.
- **More pictures of the container**: up to 8 per side camera, spaced by how
  far the truck moved rather than by time, so a truck that waits does not
  fill the sheet with the same picture. Pictures can be turned (side codes
  are printed vertically).
- **Whole camera views when the pipeline kept too few pictures** (often a
  truck only the front camera followed), so a container the pipeline never
  saw can still be labelled, and counts as missed.

Daytime hours (the main set) come first. Hours not replayed yet are skipped;
run again when they are done (pictures already made are kept, and the page's
autosave survives because rows keep their names).

Outputs (gitignored) under <test dir>/labels: label_sheet.html, key.csv, crops/

Usage:
    python scripts/make_container_label_sheet.py
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

current_dir = Path(__file__).resolve().parent
root_dir = current_dir.parent
for p in (root_dir, current_dir):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import make_test_label_sheet as base
from make_final_label_sheet import spread, write_csv
from score_container_split import hour_set

PICTURES = {"557": 8, "560": 8, "558": 6, "561": 2}      # camera -> pictures, in page order
CAPTIONS = {"557": "side view", "560": "side view", "558": "rear, from above", "561": "front"}
MAX_WIDTH = 2000
VIEW_CAMERAS = ("561", "557", "558")
MIN_CONTAINER_PICTURES = 3                  # of 557/558/560; below this, whole views are added
VIEW_TIMES = (-8, -2, 4, 10, 16)            # seconds around the entry's end
KEY_COLUMNS = ["row", "hour", "pass_uid"]
COLUMNS = ["row", "hour", "entry_time", "checked", "real_pass", "containers", "front_code", "rear_code",
           "container_code", "code_legible", "notes"]


def by_movement(crops: list[dict], n: int) -> list[dict]:
    """At most n crops of one camera, evenly spaced along the truck's movement; first and last kept."""
    crops = sorted(crops, key=lambda c: c["t"])
    if len(crops) <= n:
        return crops
    moved = [0.0]
    for a, b in zip(crops, crops[1:]):
        moved.append(moved[-1] + sum(abs(p - q) for p, q in zip(a["box"], b["box"])))
    if not moved[-1]:
        return spread(crops, n)
    chosen = {min(range(len(crops)), key=lambda i: (abs(moved[i] - moved[-1] * k / (n - 1)), i))
              for k in range(n)}
    return [crops[i] for i in sorted(chosen)]


def longest_side(crop: dict) -> float:
    x1, y1, x2, y2 = crop["box"]
    return max(x2 - x1, y2 - y1)


def save_pictures(row_id: str, folder: Path, started: dict, out_dir: Path) -> list:
    """[[camera, caption, file]] of one entry, from the crops the pipeline read."""
    import cv2

    crops = json.loads((folder / "crops.json").read_text())
    out = []
    for cam, n in PICTURES.items():
        mine = [c for c in crops if c["camera"] == cam]
        near = [c for c in mine if longest_side(c) >= 600]          # what the pipeline reads
        for k, c in enumerate(by_movement(near or mine, n)):
            img = cv2.imread(str(folder / cam / Path(c["path"]).name))
            if img is None:
                continue
            name = f"{row_id}_{cam}_{k}.jpg"
            cv2.imwrite(str(out_dir / name), base.shrink(img, MAX_WIDTH), [cv2.IMWRITE_JPEG_QUALITY, 88])
            clock = datetime.fromtimestamp(started[cam] + c["t"]).strftime("%H:%M:%S")
            out.append([cam, f"{cam} {CAPTIONS[cam]}, {clock}", name])
    return out


def view_times(entry: float, end: float) -> list[float]:
    """The entry's start and the moments around its end, when the truck drives past."""
    return [entry] + [end + d for d in VIEW_TIMES if end + d > entry]


def started_at(path: Path) -> float:
    from src.footage import parse_recording_name
    return parse_recording_name(path.name).started_at.timestamp()


def file_at(files: list[Path], t: float) -> Path:
    """The file recording at time t (an hour has two after the recorder restarted)."""
    return max((f for f in files if started_at(f) <= t), key=started_at, default=files[0])


def save_views(row_id: str, entry: float, end: float, files: dict, out_dir: Path) -> list:
    """Whole frames of the recordings around one entry: [[camera, caption, file]]."""
    import cv2

    out = []
    for cam in VIEW_CAMERAS:
        readers = {}
        for k, t in enumerate(view_times(entry, end)):
            path = file_at(files[cam], t)
            readers.setdefault(path, base.FrameReader(path))
            frame = readers[path].at(t - started_at(path))
            if frame is None:
                continue
            name = f"{row_id}_{cam}_view{k}.jpg"
            cv2.imwrite(str(out_dir / name), base.shrink(frame, MAX_WIDTH), [cv2.IMWRITE_JPEG_QUALITY, 88])
            out.append([cam, f"{cam} whole view, {datetime.fromtimestamp(t):%H:%M:%S}", name])
        for reader in readers.values():
            reader.release()
    return out


def page(rows: list[dict], images: dict) -> str:
    data = json.dumps({"rows": rows, "images": images, "columns": COLUMNS, "real": base.REAL_PASS},
                      ensure_ascii=False).replace("</", "<\\/")
    return PAGE.replace("/*DATA*/null", data)


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Container code labels</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { --line:#d5d9de; --ink:#1d2733; --soft:#5c6875; --accent:#1f6feb; --ok:#1a7f37; --warn:#9a6700; --bad:#b42318; }
  * { box-sizing:border-box; }
  body { margin:0; font:15px/1.45 system-ui, "Segoe UI", sans-serif; color:var(--ink); background:#f3f5f7; }
  header { position:sticky; top:0; z-index:2; display:flex; flex-wrap:wrap; gap:10px 16px; align-items:center;
           padding:10px 18px; background:#fff; border-bottom:1px solid var(--line); }
  h1 { font-size:17px; margin:0; } .spacer { flex:1; }
  button { font:inherit; padding:6px 12px; border:1px solid var(--line); border-radius:6px; background:#fff; cursor:pointer; }
  button.primary { background:var(--accent); border-color:var(--accent); color:#fff; }
  main { max-width:1500px; margin:0 auto; padding:16px; }
  .help { background:#fff; border:1px solid var(--line); border-radius:8px; padding:10px 16px; margin-bottom:16px; }
  .help ul { margin:6px 0; padding-left:20px; }
  .entry { display:grid; grid-template-columns:minmax(0,1fr) 330px; background:#fff; border:1px solid var(--line);
           border-radius:8px; margin-bottom:18px; }
  .entry.done { border-color:var(--ok); }
  .pics { padding:12px; } .pics h3 { margin:6px 0; font-size:13px; color:var(--soft); }
  .strip { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:6px; margin-bottom:8px; }
  figure { margin:0; } figure img { width:100%; height:150px; object-fit:contain; background:#111; border-radius:4px; cursor:zoom-in; }
  figcaption { font-size:11.5px; color:var(--soft); }
  form { border-left:1px solid var(--line); padding:14px; } form h2 { margin:0 0 8px; font-size:15px; }
  form > div { position:sticky; top:70px; }
  label { display:block; margin-bottom:10px; font-weight:600; font-size:13px; }
  label input, label select, label textarea { display:block; width:100%; font:inherit; font-weight:400; padding:6px 8px;
           border:1px solid #aab2bb; border-radius:5px; margin-top:3px; }
  input.code { font-family:ui-monospace, Consolas, monospace; text-transform:uppercase; letter-spacing:.06em; }
  .hint { font-size:12px; min-height:17px; margin:-6px 0 8px; } .ok{color:var(--ok)} .warn{color:var(--warn)} .bad{color:var(--bad)}
  label.check { display:flex; gap:8px; align-items:center; } label.check input { width:auto; margin:0; }
  dialog { width:97vw; height:96vh; max-width:none; max-height:none; padding:0; border:0; background:#111; }
  dialog .bar { position:fixed; top:16px; left:24px; z-index:3; display:flex; gap:8px; }
  dialog .view { width:100%; height:100%; overflow:auto; display:grid; place-items:center; }
  dialog canvas { display:block; }
  @media (max-width:900px) { .entry { grid-template-columns:1fr; } form { border-left:0; border-top:1px solid var(--line); }
    .strip { grid-template-columns:repeat(2,minmax(0,1fr)); } }
</style></head><body>
<header><h1>Container code labels, 22–23 Dec</h1><span id="progress"></span><span class="spacer"></span>
  <button id="next">Next unchecked</button><button id="import">Import CSV</button>
  <button class="primary" id="export">Export CSV</button><input type="file" id="file" accept=".csv" hidden></header>
<main><div class="help"><b>For each entry</b><ul>
  <li>Count the containers first. Two 20 ft containers can stand close together: look for a gap and a second set of doors.</li>
  <li>Front = the one behind the cab. Its code usually shows in the early side pictures; the rear one's in the late ones and from above.</li>
  <li>Type only what you can read. If a character is unclear, leave that code empty; do not work it out from the check digit.</li>
  <li>Click a picture to enlarge it, then turn or zoom it. Your work is saved in this browser as you go.</li></ul></div>
<div id="list"></div></main>
<dialog id="zoom"><div class="bar"><button data-do="turn">Turn</button><button data-do="in">Zoom in</button>
  <button data-do="out">Zoom out</button><button data-do="prev">Previous</button><button data-do="nextpic">Next</button>
  <button data-do="close">Close</button></div><div class="view"><canvas></canvas></div></dialog>
<script>
const DATA = /*DATA*/null, KEY = "depot-container-split-v1", COLS = DATA.columns;
let rows = DATA.rows.map(r => ({...r}));
try { const s = JSON.parse(localStorage.getItem(KEY) || "{}"); rows = rows.map(r => ({...r, ...(s[r.row] || {})})); } catch (e) {}
const byId = id => rows.find(r => r.row === id);
const esc = s => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");
const clean = s => (s || "").toUpperCase().replace(/[^A-Z0-9]/g, "");
function save() {
  const s = {}; rows.forEach(r => s[r.row] = r);
  try { localStorage.setItem(KEY, JSON.stringify(s)); } catch (e) {}
  document.getElementById("progress").textContent = rows.filter(r => r.checked === "yes").length + " of " + rows.length + " checked";
}
function letter(ch) { let v = 10; for (let c = 65; c <= 90; c++) { if (v % 11 === 0) v++; if (String.fromCharCode(c) === ch) return v; v++; } }
function codeHint(code) {
  if (!code) return ["", ""];
  if (!/^[A-Z]{3}[UJZ][0-9]{7}$/.test(code)) return ["bad", "Format is 3 letters, then U, J or Z, then 7 digits"];
  let sum = 0; for (let i = 0; i < 10; i++) sum += (/[0-9]/.test(code[i]) ? +code[i] : letter(code[i])) * 2 ** i;
  return sum % 11 % 10 === +code[10] ? ["ok", "Check digit fits"] : ["warn", "Check digit does not fit: look at the picture again"];
}
function problem(r) {
  if (!r.real_pass) return "Choose what this entry is";
  if (r.real_pass !== "yes") return "";
  if (!r.containers) return "Choose the number of containers";
  const n = [r.front_code, r.rear_code].filter(Boolean).length;
  if (r.containers === "0" && n) return "No container, but a code is filled in";
  if (r.containers === "1" && n > 1) return "One container, but two codes are filled in";
  if (r.front_code && r.front_code === r.rear_code) return "Both codes are the same";
  if ([r.front_code, r.rear_code].some(c => codeHint(c)[0] === "bad")) return "A code has the wrong format";
  return "";
}
function derive(r) {
  const codes = [r.front_code, r.rear_code].filter(Boolean), want = +r.containers || 0;
  r.container_code = codes.join(" ");
  r.code_legible = r.real_pass !== "yes" || !want ? "n/a" : codes.length === want ? "yes" : codes.length ? "partial" : "no";
}
const opts = (list, v) => ['<option value="">Choose…</option>'].concat(list.map(([k, t]) =>
  `<option value="${esc(k)}" ${k === v ? "selected" : ""}>${esc(t)}</option>`)).join("");
function card(r) {
  const pics = DATA.images[r.row] || [], cams = [...new Set(pics.map(p => p[0]))];
  const strips = cams.map(c => `<h3>Camera ${c}</h3><div class="strip">` + pics.filter(p => p[0] === c).map(p =>
    `<figure><img loading="lazy" src="crops/${esc(p[2])}" alt="${esc(p[1])}" tabindex="0"><figcaption>${esc(p[1])}</figcaption></figure>`).join("") + "</div>").join("");
  const code = (col, name) => `<label>${name}<input class="code" data-col="${col}" value="${esc(r[col])}" autocomplete="off" spellcheck="false"></label><div class="hint" data-hint="${col}"></div>`;
  return `<section class="entry" id="e-${esc(r.row)}" data-row="${esc(r.row)}"><div class="pics">${strips || "No pictures"}</div>
  <form><div><h2>${esc(r.entry_time)}</h2>
  <label>What is this entry?<select data-col="real_pass">${opts(DATA.real.map(v => [v, v === "yes" ? "yes, a vehicle entering" : v]), r.real_pass)}</select></label>
  <label>How many containers?<select data-col="containers">${opts([["0", "0, none"], ["1", "1"], ["2", "2"], ["?", "Can't tell"]], r.containers)}</select></label>
  ${code("front_code", "Front container, or the only one")}${code("rear_code", "Rear container")}
  <label>Notes<textarea data-col="notes" rows="2">${esc(r.notes)}</textarea></label>
  <label class="check"><input type="checkbox" data-col="checked" ${r.checked === "yes" ? "checked" : ""}>Checked</label>
  <div class="hint" data-hint="problem"></div></div></form></section>`;
}
function refresh(r) {
  const el = document.getElementById("e-" + r.row);
  for (const c of ["front_code", "rear_code"]) { const [k, t] = codeHint(r[c]), h = el.querySelector(`[data-hint=${c}]`); h.className = "hint " + k; h.textContent = t; }
  const h = el.querySelector("[data-hint=problem]"); h.className = "hint bad"; h.textContent = r.checked === "yes" || el.dataset.tried ? problem(r) : "";
  el.classList.toggle("done", r.checked === "yes");
}
const list = document.getElementById("list");
function draw() { list.innerHTML = rows.map(card).join(""); rows.forEach(refresh); save(); }
list.addEventListener("submit", e => e.preventDefault());
list.addEventListener("input", e => {
  const col = e.target.dataset.col; if (!col) return;
  const el = e.target.closest(".entry"), r = byId(el.dataset.row);
  if (col === "checked") {
    el.dataset.tried = "1"; r.checked = e.target.checked && !problem(r) ? "yes" : "no"; e.target.checked = r.checked === "yes";
  } else {
    r[col] = col.endsWith("_code") ? clean(e.target.value) : e.target.value;
    if (r.checked === "yes" && problem(r)) { r.checked = "no"; el.querySelector("[data-col=checked]").checked = false; el.dataset.tried = "1"; }
  }
  derive(r); refresh(r); save();
});
document.getElementById("next").onclick = () => { const r = rows.find(r => r.checked !== "yes"); if (r) document.getElementById("e-" + r.row).scrollIntoView(); };
document.getElementById("export").onclick = () => {
  rows.forEach(derive);
  const q = v => /[",\\n]/.test(v ?? "") ? '"' + String(v).replace(/"/g, '""') + '"' : (v ?? "");
  const csv = [COLS.join(",")].concat(rows.map(r => COLS.map(c => q(r[c])).join(","))).join("\\r\\n");
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([csv], {type: "text/csv"}));
  a.download = "container_labels.csv"; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
};
function parseCSV(t) {
  const out = [[""]]; let q = false;
  for (let i = 0; i < t.length; i++) { const c = t[i], row = out[out.length - 1];
    if (q) { if (c === '"' && t[i + 1] === '"') { row[row.length - 1] += c; i++; } else if (c === '"') q = false; else row[row.length - 1] += c; }
    else if (c === '"') q = true; else if (c === ",") row.push(""); else if (c === "\\n") out.push([""]); else if (c !== "\\r") row[row.length - 1] += c; }
  return out.filter(r => r.length > 1);
}
document.getElementById("import").onclick = () => document.getElementById("file").click();
document.getElementById("file").onchange = async e => {
  const [head, ...body] = parseCSV((await e.target.files[0].text()).replace(/^\\ufeff/, ""));
  for (const b of body) { const o = Object.fromEntries(head.map((h, i) => [h, b[i]])), r = byId(o.row); if (r) COLS.forEach(c => { if (c in o) r[c] = o[c]; }); }
  draw();
};
const dlg = document.getElementById("zoom"), cv = dlg.querySelector("canvas"); let pics = [], at = 0, turn = 0, scale = 1, img = new Image();
function paint() {
  const side = turn % 2, fit = Math.min(innerWidth * .96 / (side ? img.height : img.width), innerHeight * .94 / (side ? img.width : img.height)), k = fit * scale;
  cv.width = (side ? img.height : img.width) * k; cv.height = (side ? img.width : img.height) * k;
  const g = cv.getContext("2d"); g.translate(cv.width / 2, cv.height / 2); g.rotate(turn * Math.PI / 2); g.scale(k, k); g.drawImage(img, -img.width / 2, -img.height / 2);
}
function show(i) { at = (i + pics.length) % pics.length; img = new Image(); img.onload = paint; img.src = pics[at].src; }
function open_(el) { pics = [...el.closest(".pics").querySelectorAll("img")]; turn = 0; scale = 1; dlg.showModal(); show(pics.indexOf(el)); }
list.addEventListener("click", e => { if (e.target.tagName === "IMG") open_(e.target); });
list.addEventListener("keydown", e => { if (e.target.tagName === "IMG" && e.key === "Enter") open_(e.target); });
const act = {turn: () => { turn = (turn + 1) % 4; paint(); }, in: () => { scale = Math.min(6, scale * 1.5); paint(); }, out: () => { scale = Math.max(1, scale / 1.5); paint(); },
  prev: () => show(at - 1), nextpic: () => show(at + 1), close: () => dlg.close()};
dlg.addEventListener("click", e => act[e.target.dataset.do]?.());
dlg.addEventListener("keydown", e => { const k = {ArrowLeft: "prev", ArrowRight: "nextpic", r: "turn", "+": "in", "-": "out"}[e.key]; if (k) { e.preventDefault(); act[k](); } });
draw();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--test-dir", default="results/test_replays/test3")
    ap.add_argument("--recordings", default="/mnt/c/DepotRecordings")
    ap.add_argument("--kept-crops", default="/mnt/c/DepotRecordings/test3_crops")
    args = ap.parse_args()

    from src.live_source import replay_files

    test, out = Path(args.test_dir), Path(args.test_dir) / "labels"
    (out / "crops").mkdir(parents=True, exist_ok=True)
    done = [p.name for p in (test / "replay").iterdir()
            if (p / "run.log").exists() and "EXIT 0" in (p / "run.log").read_text()]
    rows, key, images = [], [], {}
    for hour in sorted(done, key=lambda h: (hour_set(h) != "day", h)):
        files = replay_files([Path(args.recordings) / hour.replace("_", "/")])
        started = {c: started_at(fs[0]) for c, fs in files.items()}      # the replay's time zero
        passes = base.load_passes(test / "replay" / hour / "check.db")
        for i, p in enumerate(passes, 1):
            row = f"{hour}-{i:02d}"
            rows.append(dict({c: "" for c in COLUMNS}, row=row, hour=hour, checked="no",
                             entry_time=datetime.fromtimestamp(p["entry_time"]).strftime("%Y-%m-%d %H:%M:%S")))
            key.append({"row": row, "hour": hour, "pass_uid": p["pass_uid"]})
            marker = out / "crops" / f"{row}.json"
            folder = Path(args.kept_crops) / hour / p["pass_uid"]
            if not marker.exists():
                found = save_pictures(row, folder, started, out / "crops") if (folder / "crops.json").exists() else []
                if sum(f[0] != "561" for f in found) < MIN_CONTAINER_PICTURES:
                    found += save_views(row, p["entry_time"], p["end_time"], files, out / "crops")
                marker.write_text(json.dumps(found))
            images[row] = json.loads(marker.read_text())
        print(f"{hour}: {len(passes)} entries", flush=True)
    write_csv(out / "key.csv", KEY_COLUMNS, key)
    (out / "label_sheet.html").write_text(page(rows, images), encoding="utf-8")
    print(f"{len(rows)} entries, {sum(not v for v in images.values())} without pictures -> {out}/label_sheet.html")


if __name__ == "__main__":
    main()
