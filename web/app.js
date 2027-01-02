/* Depot Traffic Management web UI: fetches JSON from the local server
   (src/ui_server.py) every 2 s and fills the page named by <body data-page>.

   Rules kept throughout:
   - Text from the server is inserted with textContent only (never innerHTML),
     so nothing in the database can inject markup or script.
   - Plates arrive already masked unless the server was started with
     --show-plates; this script never unmasks anything.
   - Code status is always shown with the code (verified / recovered /
     inferred / no code), so an inferred code never looks like a clean read. */
"use strict";

const REFRESH_MS = 2000;
const page = document.body.dataset.page;

// --- small helpers -----------------------------------------------------------
function el(tag, attrs, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    n.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return n;
}
const $ = (id) => document.getElementById(id);
function fill(id, ...nodes) { const n = $(id); if (n) n.replaceChildren(...nodes.flat()); }
const thumbUrl = (uid, cam) => `/img/thumb/${encodeURIComponent(uid)}/${cam}.jpg`;
const readUrl = (uid, slot, whole) => `/img/read${whole ? "whole" : ""}/${encodeURIComponent(uid)}/${slot}.jpg`;
const SLOT_LABEL = { code1: "Container code", code2: "Second container code", plate: "Plate", trailer: "Trailer plate" };

// Click a truck picture to see it whole. One <dialog> on the body, outside the
// refreshed sections, so the 2 s refresh never closes it. All of the truck's
// cameras are reachable from it (arrows), also those the card has no room for.
const viewer = (() => {
  let uid = null, cams = [], i = 0, dlg = null, img, title;
  const show = (k) => {
    i = (k + cams.length) % cams.length;
    // "557" = a camera's picture; "trailer@558" = the picture that value was read from
    const [what, cam] = cams[i].split("@");
    img.src = cam ? readUrl(uid, what, true) : thumbUrl(uid, what);
    img.alt = cam ? `${SLOT_LABEL[what]} as read at camera ${cam}` : `Truck at camera ${what}, enlarged`;
    title.textContent = (cam ? `${SLOT_LABEL[what]} read here · camera ${cam}` : `Camera ${what}`) + ` (${i + 1} of ${cams.length})`;
  };
  const build = () => {
    img = el("img", {});
    title = el("span", { class: "vtitle" });
    const btn = (text, label, fn) => {
      const b = el("button", { type: "button", "aria-label": label, text });
      b.addEventListener("click", fn);
      return b;
    };
    dlg = el("dialog", { class: "viewer", "aria-label": "Truck picture" },
      el("div", { class: "vbar" }, title,
        btn("‹", "Previous camera", () => show(i - 1)), btn("›", "Next camera", () => show(i + 1)),
        btn("✕", "Close", () => dlg.close())),
      img);
    dlg.addEventListener("click", (e) => { if (e.target === dlg) dlg.close(); });   // the backdrop
    dlg.addEventListener("keydown", (e) => {                                          // Esc closes by itself
      if (e.key === "ArrowLeft") show(i - 1);
      if (e.key === "ArrowRight") show(i + 1);
    });
    document.body.append(dlg);
  };
  return { open(u, list, cam) { if (!dlg) build(); uid = u; cams = list; show(Math.max(0, list.indexOf(cam))); dlg.showModal(); } };
})();
document.addEventListener("click", (e) => {
  const b = e.target.closest("button.zoom");
  if (b) viewer.open(b.dataset.uid, b.dataset.cams.split(" "), b.dataset.cam);
});
// Rebuild a section only when its data changed: no image reloads or lost
// scroll position/open <details> on every 2 s refresh.
const lastKey = {};
function fillIfChanged(id, data, build) {
  const k = JSON.stringify(data);
  if (lastKey[id] === k) return;
  lastKey[id] = k;
  fill(id, build());
}

const pad = (x) => String(x).padStart(2, "0");
function clock(ts) {
  if (ts === null || ts === undefined) return "—";
  const d = new Date(ts * 1000);
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}
function dayClock(ts) {
  const d = new Date(ts * 1000);
  return `${d.toLocaleDateString(undefined, { day: "2-digit", month: "short" })} ${clock(ts)}`;
}
function duration(s) {
  if (s === null || s === undefined) return "—";
  s = Math.round(s);
  if (s < 120) return `${s} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${pad(s % 60)} s`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ${pad(Math.floor((s % 3600) / 60))} min`;
  return `${Math.floor(s / 86400)} d ${Math.floor((s % 86400) / 3600)} h`;
}
const words = (s) => (s || "unknown").replaceAll("_", " ");

const STATUS_LABEL = { verified: "verified", recovered: "recovered", inferred: "inferred (unverified)", failed: "no code" };
function statusPill(status) {
  const s = status || "none";
  return el("span", { class: `pill st-${s}`, text: STATUS_LABEL[s] || "not reported" });
}
function metric(label, value, sub, extra) {
  return el("div", { class: "panel metric" },
    el("div", { class: "label", text: label }),
    el("div", { class: "value", text: value }),
    sub ? el("div", { class: "sub", text: sub }) : null,
    extra || null);
}
function emptyNote(text) { return el("p", { class: "empty", text }); }

function notice(text, isError) {
  const n = $("notice");
  if (!n) return;
  if (!text) { n.classList.add("hidden"); return; }
  n.className = `notice${isError ? " error" : ""}`;
  n.textContent = text;
}

async function getJSON(path) {
  const r = await fetch(path, { cache: "no-store" });
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
}

// Images: only change src when the file changed, so tiles don't flicker.
function setImage(img, base, version) {
  const want = `${base}?v=${version}`;
  if (img.getAttribute("src") !== want) img.setAttribute("src", want);
}

// --- status line (every page) -----------------------------------------------------
function renderStatus(st) {
  const bits = [];
  if (!st || !st.running) {
    bits.push(el("span", { class: "pill off", text: "pipeline not running" }));
  } else {
    if (st.mode === "live") bits.push(el("span", { class: "pill live", text: "LIVE" }));
    else bits.push(el("span", { class: "pill replay", text: `REPLAY ×${st.speed || "max"} · ${st.source}` }));
    if (st.video_time) {
      const t = new Date(st.video_time);
      bits.push(el("span", { class: "pill plain", text: `video ${dayClock(t.getTime() / 1000)}` }));
    }
    if (st.lag_s !== null && st.lag_s !== undefined && st.mode !== "live")
      bits.push(el("span", { class: "pill plain", text: `${Math.round(st.lag_s)} s behind` }));
    bits.push(el("span", { class: `pill ${st.ocr_pending > 5 ? "warn" : "plain"}`, text: `OCR queue ${st.ocr_pending}` }));
    if (st.stalled && st.stalled.length)
      bits.push(el("span", { class: "pill warn", text: `no data from ${st.stalled.join(", ")}` }));
    if (st.stale)
      bits.push(el("span", { class: "pill bad", text: `not reporting for ${duration(st.age_s)}` }));
  }
  fill("statusline", bits);
}

// --- truck cards ----------------------------------------------------------------------
const STATE_TEXT = {
  left: "Left the cameras: waiting for late camera fragments, reading ahead",
  reading: "Reading codes and plates…",
};

// Codes painted top to bottom get a taller picture, or they are too small to read.
function readImg(uid, slot) {
  const img = el("img", { alt: `${SLOT_LABEL[slot]} as read` });
  img.addEventListener("load", () => img.classList.toggle("tall", img.naturalHeight > 2 * img.naturalWidth));
  img.src = readUrl(uid, slot);
  return img;
}

function truckCard(c, latest) {
  const all = [...c.evidence.map((e) => `${e.slot}@${e.camera}`), ...c.thumbs].join(" ");
  const reads = c.evidence.map((e) =>
    el("figure", {},
      el("figcaption", {}, el("b", { text: SLOT_LABEL[e.slot] }), ` camera ${e.camera} · ${e.frames} frame${e.frames === 1 ? "" : "s"}`),
      el("button", { type: "button", class: "zoom", "data-uid": c.uid, "data-cam": `${e.slot}@${e.camera}`, "data-cams": all,
                     title: "Click for the whole picture", "aria-label": `Enlarge ${SLOT_LABEL[e.slot]}` },
        readImg(c.uid, e.slot)),
      el("div", { class: "mono", text: e.value })));
  const thumbs = c.thumbs.map((cam) =>
    el("figure", {},
      el("button", { type: "button", class: "zoom", "data-uid": c.uid, "data-cam": cam,
                     "data-cams": all,
                     title: "Click to enlarge", "aria-label": `Enlarge camera ${cam}` },
        el("img", { src: thumbUrl(c.uid, cam), alt: `Truck at camera ${cam}` })),
      el("figcaption", { text: cam })));
  const codeText = c.codes.length ? c.codes.join(" + ") : (c.final ? "No container code" : "Reading code…");
  const dl = el("dl", {},
    el("dt", { text: "Vehicle" }),
    el("dd", {}, `${words(c.vehicle_type)} `, el("span", { class: "when", text: `(${c.vehicle_type_conf ?? "—"})` })),
    el("dt", { text: "Plate" }), el("dd", { class: "mono", text: c.final ? c.plate : "reading…" }),
    el("dt", { text: "Trailer" }), el("dd", { class: "mono", text: c.final ? c.trailer_plate : "reading…" }),
    c.make ? el("dt", { text: "Make" }) : null, c.make ? el("dd", { text: words(c.make) }) : null,
    c.size_type ? el("dt", { text: "Size/type" }) : null, c.size_type ? el("dd", { class: "mono", text: c.size_type }) : null,
  );
  return el("article", { class: `panel card${c.final ? "" : " pending"}${latest ? " latest" : ""}` },
    el("div", { class: "thumbs" }, thumbs.length ? thumbs : el("div", { class: "none", text: "no picture" })),
    reads.length ? el("div", { class: "reads" }, reads) : null,
    el("div", {},
      el("div", { class: "when", text: `${dayClock(c.entry_time)} · cameras ${c.cameras.join(" ")}` }),
      c.final ? null : el("div", { class: "state", text: STATE_TEXT[c.status] || c.status }),
      el("div", { class: `code${c.codes.length ? "" : " none"}`, text: codeText }),
      c.final ? el("div", {}, statusPill(c.code_status),
        c.codes.length ? el("span", { class: "when", text: `  ${c.code_support} frame${c.code_support === 1 ? "" : "s"} agree` }) : null) : null,
      dl,
      c.notes.length ? el("details", {}, el("summary", { text: "Notes" }), el("div", { text: c.notes.join("; ") })) : null));
}

function inViewTable(rows) {
  if (!rows.length) return emptyNote("No truck at the checkpoint.");
  return el("div", { class: "tablewrap" }, el("table", {},
    el("thead", {}, el("tr", {}, ["Entered", "Cameras so far", "Vehicle so far", "Make so far"].map((h) => el("th", { text: h })))),
    el("tbody", {}, rows.map((r) => el("tr", {},
      el("td", { text: clock(r.entry_time) }), el("td", { class: "mono", text: r.cameras.join(" ") }),
      el("td", { text: words(r.vehicle_type) }), el("td", { text: r.make ? words(r.make) : "" }))))));
}

// --- camera tiles -----------------------------------------------------------------
const camTiles = new Map();   // camera -> {root, img, ph, cap}
function renderCameras(cameras, containerId) {
  const box = $(containerId);
  if (!box) return;
  if (!box.dataset.built) {
    box.replaceChildren(...cameras.map((c) => {
      const img = el("img", { alt: `Camera ${c.camera}, ${c.role}`, class: "hidden" });
      const ph = el("div", { class: "placeholder", text: "no frame yet" });
      const state = el("span", {});
      const cap = el("div", { class: "caption" }, el("span", {}, el("b", { text: c.camera }), ` · ${c.role}`), state);
      const root = el("div", { class: "cam" }, img, ph, cap);
      camTiles.set(`${containerId}:${c.camera}`, { root, img, ph, state });
      return root;
    }));
    box.dataset.built = "1";
  }
  for (const c of cameras) {
    const t = camTiles.get(`${containerId}:${c.camera}`);
    if (!t) continue;
    t.img.classList.toggle("hidden", !c.has_frame);
    t.ph.classList.toggle("hidden", c.has_frame);
    t.root.classList.toggle("stale", c.stale);
    t.state.textContent = c.stale ? "no new frame" : (c.has_frame ? clock(c.mtime) : "");
    if (c.has_frame) setImage(t.img, `/img/cam/${c.camera}.jpg`, Math.floor(c.mtime * 1000));
  }
}

// --- live video (Cameras page) ------------------------------------------------------
// Smooth video straight from the cameras through the local video program
// (scripts/serve_live_video.py), over WebRTC. It has no boxes: those are drawn on
// the pipeline's stills ("Detection view"), which stay underneath and show
// whenever a camera's video is missing.
const VIDEO_RETRY_MS = 8000, VIDEO_FROZEN_MS = 8000;
const videos = new Map();     // camera -> {pc, video, playing, frames, moved, retryAt, session}
let view = sessionStorage.getItem("cameraview") === "detect" ? "detect" : "live";

function stopVideo(cam) {
  const v = videos.get(cam);
  if (!v) return;
  videos.delete(cam);
  v.pc.close();
  v.video.remove();
  if (v.session) fetch(v.session, { method: "DELETE" }).catch(() => {});
}

async function startVideo(cam, port) {
  const tile = camTiles.get(`cams:${cam}`);
  const video = el("video", { class: "hidden", "aria-label": `Camera ${cam}, live video` });
  video.muted = video.autoplay = video.playsInline = true;
  const pc = new RTCPeerConnection();
  const v = { pc, video, playing: false, frames: 0, moved: Date.now(), retryAt: 0, session: null };
  videos.set(cam, v);
  tile.root.prepend(video);
  pc.addTransceiver("video", { direction: "recvonly" });
  pc.ontrack = (e) => { video.srcObject = new MediaStream([e.track]); };
  try {
    await pc.setLocalDescription(await pc.createOffer());
    const url = `http://${location.hostname}:${port}/cam${cam}/whep`;
    const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/sdp" }, body: pc.localDescription.sdp });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const where = r.headers.get("Location");
    v.session = where ? new URL(where, url).href : null;
    const sdp = await r.text();
    if (videos.get(cam) !== v) { if (v.session) fetch(v.session, { method: "DELETE" }).catch(() => {}); return; }
    await pc.setRemoteDescription({ type: "answer", sdp });
    v.moved = Date.now();
  } catch (e) {
    v.retryAt = Date.now() + VIDEO_RETRY_MS;
  }
}

// Called on every refresh: starts missing videos, notices frozen ones, and says per camera what is shown.
function renderVideos(data) {
  const offered = data.live_video_port && data.status.mode !== "replay";   // a replay is not today's video
  $("viewbar").classList.toggle("hidden", !offered);
  const live = offered && view === "live";
  for (const b of $("viewbar").children) b.setAttribute("aria-pressed", String(b.dataset.view === view));
  $("viewnote").textContent = live
    ? "Live video straight from the cameras. Boxes around vehicles are in the detection view."
    : "Latest frame from the pipeline with its tracked vehicles boxed, every ~2 s.";
  for (const { camera } of data.cameras) {
    const tile = camTiles.get(`cams:${camera}`);
    if (!live) stopVideo(camera);
    else {
      const v = videos.get(camera), now = Date.now();
      if (!v) startVideo(camera, data.live_video_port);
      else {
        const frames = v.video.getVideoPlaybackQuality().totalVideoFrames;   // currentTime runs on without a picture
        if (frames !== v.frames) { v.frames = frames; v.moved = now; v.playing = true; }
        else if (now - v.moved > VIDEO_FROZEN_MS) v.playing = false;
        if (v.retryAt ? now >= v.retryAt : now - v.moved > 2 * VIDEO_FROZEN_MS) { stopVideo(camera); startVideo(camera, data.live_video_port); }
      }
    }
    const playing = live && Boolean(videos.get(camera)?.playing);
    if (live) {
      videos.get(camera).video.classList.toggle("hidden", !playing);
      if (playing) { tile.img.classList.add("hidden"); tile.ph.classList.add("hidden"); }
      tile.state.textContent = playing ? "live video" : "connecting to live video…";
    }
  }
}

// --- gates -----------------------------------------------------------------------------
function gateMetrics(g) {
  if (!g.available) return [metric("Gate simulator", "—", g.reason)];
  if (!g.running) return [metric("Gate simulator", "—", "simulator has not started")];
  const busy = g.gates.filter((x) => x.busy).length;
  return [
    metric("Waiting trucks", String(g.waiting.length), g.waiting.length ? `longest ${duration(g.waiting[0].waited_s)}` : "queue empty"),
    metric("Gates busy", `${busy} / ${g.gates.length}`, g.gates.map((x) => `${x.gate}: ${x.busy ? "busy" : "idle"}`).join(" · ")),
    metric("Average wait (10 min)", g.avg_wait_s === null ? "—" : duration(g.avg_wait_s), "arrival → gate, completed trucks"),
    metric("Inspected", String(g.served_total), g.replay_time ? `depot time ${g.replay_time}` : `sim clock ${duration(g.sim_now)}`),
    metric("Bypass gate", String(g.bypassed_total), g.bypass_last_s === null ? "trucks without a container" : `no container · last ${duration(g.bypass_last_s)} ago`),
  ];
}

const gateImgs = {};   // one <img> per gate, moved into each rebuilt card (no reload flicker)
function gateCard(x, n) {
  let img;
  if (x.has_frame) {
    img = gateImgs[x.gate] || (gateImgs[x.gate] = el("img", { alt: `Gate ${x.gate} frame` }));
    setImage(img, `/img/gate/${x.gate}.png`, Math.floor(x.frame_mtime * 1000));
  } else img = el("div", { class: "placeholder", text: "no frame yet" });
  return el("div", { class: `panel gate${x.busy ? "" : " idle"}` },
    el("h3", {}, el("span", { class: `swatch bg-gate-${x.gate}` }), `Gate ${x.gate}`,
      el("span", { class: `pill ${x.busy ? "ok" : "off"}`, text: x.busy ? "busy" : "idle" })),
    img,
    el("div", { class: "occupant", text: x.busy ? x.plate : x.has_frame ? "idle (last truck shown)" : "idle" }),
    x.busy ? el("div", { class: "reason", text: `Why here: ${x.reason || "—"}` }) : null,
    x.busy ? el("div", { class: "stats", text: `waited ${duration(x.waited_s)} · at gate ${duration(x.since_s)}` }) : null,
    el("div", { class: "stats", text: `served (10 min): ${x.served_window} · avg service ${x.avg_service_s === null ? "—" : x.avg_service_s + " s"}` }));
}

function chart(history) {
  const gates = Object.keys(history);
  const n = gates.length ? history[gates[0]].length : 0;
  let max = 1;
  for (let i = 0; i < n; i++) max = Math.max(max, gates.reduce((a, g) => a + history[g][i], 0));
  const cols = [];
  for (let i = n - 1; i >= 0; i--) {          // oldest on the left, this minute on the right
    const col = el("div", { class: "col", title: `${i} min ago: ` + gates.map((g) => `${g} ${history[g][i]}`).join(", ") });
    for (const g of gates) {
      if (!history[g][i]) continue;
      const s = el("span", { class: `bg-gate-${g}` });
      s.style.height = `${(100 * history[g][i]) / max}%`;   // CSSOM, allowed by the page's CSP
      col.append(s);
    }
    cols.push(col);
  }
  return cols;
}

// --- pages -------------------------------------------------------------------------
let tick = 0;

async function overview() {
  const [p, cams, g] = await Promise.all([getJSON(`/api/passes?cards=1`), getJSON("/api/cameras"), getJSON("/api/gates")]);
  renderStatus(cams.status);
  if (!p.available) {
    notice(`${p.reason}. Start the pipeline: python scripts/run_live.py (or --replay <hour folder> --speed 1).`);
    fill("metrics");
    fillIfChanged("latest", null, () => emptyNote("No trucks yet."));
    fillIfChanged("inview", null, () => []);
  } else {
    notice(null);
    const s = p.summary;
    const total = s.carriers || 0;
    const bar = el("div", { class: "stackbar", title: "Code status of container trucks" },
      ["verified", "recovered", "inferred", "failed"].map((k) => {
        const span = el("span", { class: `bg-${k}`, title: `${STATUS_LABEL[k]}: ${s.code_status[k]}` });
        span.style.width = total ? `${(100 * s.code_status[k]) / total}%` : "0";
        return span;
      }));
    fill("metrics",
      metric("Trucks (last hour)", String(s.last_hour), `up to ${clock(p.ref_time)} video time`),
      metric("Container trucks with a code", total ? `${s.carriers_with_code} / ${total}` : "—",
        total ? `verified ${s.code_status.verified} · recovered ${s.code_status.recovered} · inferred ${s.code_status.inferred}` : "", bar),
      metric("Containers seen (last hour)", String(s.containers)),
      metric("In view / being read", `${s.in_view} / ${s.being_read}`));
    fillIfChanged("latest", p.cards, () => p.cards.length ? truckCard(p.cards[0], true) : emptyNote("No truck has passed yet."));
    fillIfChanged("inview", p.in_view, () => inViewTable(p.in_view));
  }
  renderCameras(cams.cameras, "cams");
  fill("gatemetrics", gateMetrics(g));
}

async function cameras() {
  const [cams, p] = await Promise.all([getJSON("/api/cameras"), getJSON("/api/passes?cards=0")]);
  renderStatus(cams.status);
  renderCameras(cams.cameras, "cams");
  renderVideos(cams);
  if (!cams.cameras.some((c) => c.has_frame))
    notice("No camera frames yet: the pipeline writes them while it runs.");
  else notice(null);
  fillIfChanged("inview", p.available ? p.in_view : p.reason,
    () => p.available ? inViewTable(p.in_view) : emptyNote(p.reason));
}

let trucksData = null;
function renderTruckTable() {
  if (!trucksData) return;
  const q = ($("search").value || "").trim().toLowerCase();
  const st = $("statusfilter").value;
  const hourOnly = $("houronly").checked;
  const rows = trucksData.table.filter((r) => {
    if (hourOnly && !r.last_hour) return false;
    if (st && r.code_status !== st) return false;
    if (!q) return true;
    return [r.codes.join(" "), r.plate, r.trailer_plate, r.vehicle_type, r.make, r.cameras.join(" "), r.size_type]
      .some((v) => (v || "").toLowerCase().includes(q));
  });
  $("count").textContent = `${rows.length} of ${trucksData.table.length}`;
  fillIfChanged("table", rows, () => rows.length ? rows.map((r) => el("tr", {},
    el("td", { text: dayClock(r.entry_time) }),
    el("td", { class: "mono", text: r.codes.join(" + ") || (r.status === "final" ? "—" : "reading…") }),
    el("td", {}, r.status === "final" ? statusPill(r.code_status) : el("span", { class: "pill warn", text: r.status })),
    el("td", { class: "mono", text: r.size_type || "" }),
    el("td", { text: words(r.vehicle_type) }),
    el("td", { text: r.make ? words(r.make) : "" }),
    el("td", { class: "mono", text: r.plate }),
    el("td", { class: "mono", text: r.trailer_plate }),
    el("td", { class: "mono", text: r.cameras.join(" ") }))) :
    el("tr", {}, el("td", { colspan: "9", class: "empty", text: "No trucks match." })));
}

async function trucks() {
  const n = $("ncards").value;
  const p = await getJSON(`/api/passes?cards=${encodeURIComponent(n)}`);
  renderStatus(p.status);
  if (!p.available) {
    notice(`${p.reason}. Start the pipeline: python scripts/run_live.py.`);
    trucksData = null;
    fillIfChanged("cards", null, () => []);
    fillIfChanged("table", null, () => []);
    $("count").textContent = "";
    return;
  }
  notice(null);
  fillIfChanged("cards", p.cards, () => p.cards.length ? p.cards.map((c) => truckCard(c, false)) : emptyNote("No truck has passed yet."));
  trucksData = p;
  renderTruckTable();
}

async function gates() {
  const [g, cams] = await Promise.all([getJSON("/api/gates"), getJSON("/api/cameras")]);
  renderStatus(cams.status);
  fill("gatemetrics", gateMetrics(g));
  if (!g.available || !g.running) {
    notice(!g.available ? `${g.reason}. Start it: python scripts/run_realtime_sim.py.` : "The simulator has not started yet.");
    for (const id of ["gates", "queue", "hold", "chart", "reads"]) fillIfChanged(id, null, () => []);
    return;
  }
  notice(null);
  fillIfChanged("gatesource", g.replay_time, () => g.replay_time ?
    ["Replaying the trucks the depot cameras recorded: ", el("b", { text: g.replay_time }), ". The gates, inspection times and routing are ",
      el("b", { text: "simulated" }), ". Trucks without a container use the bypass gate."] :
    ["Gates A, B and C are ", el("b", { text: "simulated" }), " (Unstrict FIFO router); the trucks here are made up. Times are simulated."]);
  fillIfChanged("gates", g.gates, () => g.gates.map((x) => gateCard(x)));
  const head = g.waiting[0];
  fillIfChanged("hold", head || null, () => head && head.note ? el("div", { class: "hold" }, el("b", { class: "mono", text: head.plate }), ` held: ${head.note}`) : []);
  fillIfChanged("queue", g.waiting, () => g.waiting.length ? el("div", { class: "tablewrap" }, el("table", {},
    el("thead", {}, el("tr", {}, ["#", "Plate", "Waited", "Note"].map((h) => el("th", { text: h })))),
    el("tbody", {}, g.waiting.map((w, i) => el("tr", {},
      el("td", { text: String(i + 1) }), el("td", { class: "mono", text: w.plate }),
      el("td", { text: duration(w.waited_s) }), el("td", { class: "wrap", text: w.note || "" })))))) :
    emptyNote("Queue is empty."));
  fillIfChanged("chart", g.history, () => chart(g.history));
  fillIfChanged("reads", g.reads, () => g.reads.length ? g.reads.map((r) => el("tr", {},
    el("td", { text: r.gate || "—" }), el("td", { class: "mono", text: r.plate }),
    el("td", { class: "mono", text: r.raw || "—" }),
    el("td", { class: "mono", text: r.final || "unrecoverable" }),
    el("td", {}, statusPill(r.final ? r.status : "failed"), r.edits ? ` ${r.edits} edit${r.edits === 1 ? "" : "s"}` : ""),
    el("td", { class: "mono", text: r.size_type || "" }))) :
    el("tr", {}, el("td", { colspan: "6", class: "empty", text: "No reads yet." })));
}

// --- find a visit --------------------------------------------------------------------
const KIND_LABEL = { code: "Container", plate: "Vehicle plate", trailer: "Trailer plate" };
const MATCH_TEXT = { exact: () => "matches", differs: () => "camera read something else", not_read: () => "not read",
  near: (m) => `${m.edits} character${m.edits === 1 ? "" : "s"} different` };
const MATCH_PILL = { exact: "ok", near: "warn", differs: "bad", not_read: "off" };

function lookupResult(r) {
  const card = truckCard(r.card, false);
  if (!r.asked) return card;
  card.prepend(el("div", { class: "match" },
    el("b", { text: r.possible_only ? "Possible match: check the pictures" : `${r.matched} of ${r.asked} number${r.asked === 1 ? "" : "s"} match` }),
    r.matches.map((m) => el("div", {},
      el("span", { class: `pill ${MATCH_PILL[m.result]}`, text: MATCH_TEXT[m.result](m) }),
      ` ${KIND_LABEL[m.kind]} `, el("span", { class: "mono", text: m.entered })))));
  return card;
}

// Local date and time fields -> unix seconds. Without a time: the whole day.
function lookupPeriod() {
  const day = $("l-date").value, time = $("l-time").value;
  if (!day && time) throw new Error("Enter a date as well as the time.");
  if (!day) return {};
  if (!time) {
    const next = new Date(`${day}T00:00`);
    next.setDate(next.getDate() + 1);
    return { start: new Date(`${day}T00:00`).getTime() / 1000, end: next.getTime() / 1000 - 0.001 };
  }
  const t = new Date(`${day}T${time}`).getTime() / 1000, w = 60 * Number($("l-window").value);
  return { start: t - w, end: t + w, around: t };
}

let lookupNo = 0;       // a slow answer must not replace a newer one
async function runLookup(numbers) {
  const mine = ++lookupNo;
  const show = (text, isError) => { notice(text, isError); fill("results"); $("lookupcount").textContent = ""; };
  try {
    const period = lookupPeriod();
    const r = await fetch("/api/lookup", { method: "POST", cache: "no-store", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...numbers, ...period, near: $("l-near").checked }) });
    const d = await r.json();
    if (mine !== lookupNo) return;
    if (!r.ok) return show(d.error || `HTTP ${r.status}`, true);
    if (!d.available) return show(`${d.reason}. Start the pipeline: python scripts/run_live.py.`);
    notice(d.warnings.join(" ") || null);
    const shown = d.results.length;
    $("lookupcount").textContent = !d.total ? "" :
      `${d.total} visit${d.total === 1 ? "" : "s"} found${shown < d.total ? `, showing the first ${shown}. Add a number or a time to narrow it down.` : "."}`;
    if (d.total) return fill("results", d.results.map(lookupResult));
    const none = el("div", { class: "panel" }, el("p", { text: d.by_number ?
      `No visit matches these numbers (${d.searched} searched).` : "No truck was recorded in this period." }));
    if (d.by_number && period.start !== undefined && d.searched) {
      const b = el("button", { type: "button", text: `Show all ${d.searched} visits in this period` });
      b.addEventListener("click", () => runLookup({}));
      none.append(el("p", { text: "The cameras may have misread all of them. You can look through the pictures instead." }), b);
    } else if (d.by_number) none.append(el("p", { text: "Enter the date and time of the visit to look through the pictures of that period." }));
    fill("results", none);
  } catch (e) {
    if (mine === lookupNo) show(e.message, true);
  }
}

async function lookup() { renderStatus((await getJSON("/api/cameras")).status); }

if (page === "lookup") {
  $("lookupform").addEventListener("submit", (e) => {
    e.preventDefault();
    runLookup({ codes: $("l-codes").value, plate: $("l-plate").value, trailer: $("l-trailer").value });
  });
  $("lookupform").addEventListener("reset", () => { lookupNo++; notice(null); fill("results"); $("lookupcount").textContent = ""; });
}

async function about() {
  const [cfg, cams] = await Promise.all([getJSON("/api/config"), getJSON("/api/cameras")]);
  renderStatus(cams.status);
  $("serverinfo").textContent =
    `passes database: ${cfg.passes_db} · simulator database: ${cfg.sim_db} · plates ${cfg.show_plates ? "SHOWN" : "masked"}`;
}

const PAGES = { overview, cameras, trucks, lookup, gates, about };

// --- refresh loop: one request set at a time, paused while the tab is hidden ---------
let timer = null;
async function refresh() {
  clearTimeout(timer);
  try {
    await PAGES[page]();
  } catch (e) {
    notice(`Cannot reach the UI server (${e.message}). Is scripts/serve_ui.py still running?`, true);
  }
  tick++;
  if (page !== "about" && !document.hidden) timer = setTimeout(refresh, REFRESH_MS);
}
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) refresh();
  else for (const cam of [...videos.keys()]) stopVideo(cam);      // frees the camera connections
});
if (page === "cameras") $("viewbar").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  view = b.dataset.view;
  sessionStorage.setItem("cameraview", view);
  refresh();
});

if (page === "trucks") {
  for (const id of ["search", "statusfilter", "houronly"]) $(id).addEventListener("input", renderTruckTable);
  $("ncards").addEventListener("change", refresh);
}
refresh();
