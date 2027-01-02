"""Read-only data for the HTML/CSS web UI (FR8; backend/api/server.py serves it as JSON).

The web UI (frontend/*.html, served by backend/commands/serve_ui.py) shows two things:

  * truck passes from the depot cameras — what backend/commands/run_live.py writes to
    the passes database and to frames/live (status.json, camera previews,
    per-pass thumbnails).
  * the simulated gates A/B/C — what backend/commands/run_gate_replay.py writes to
    the simulator database (events, containers, gate_throughput, sim clock).

Design decisions:

  * Everything here returns plain dicts/lists of JSON-ready values (numbers,
    strings, None), so the server only has to json.dumps them and the pages
    format them. Times stay unix seconds (simulator: simulated seconds since
    its start); the browser formats them in local time.
  * Plates are personal data. They are masked HERE, before anything leaves
    the server, unless the caller passes show_plates=True (the server only
    does so when started with --show-plates). Plate-bearing notes are
    dropped for the same reason. A screenshot of the UI is therefore safe for
    the report by default.
  * Code status is passed through unchanged (verified / recovered /
    inferred / failed) together with the frame support, and the simulator's
    raw OCR text next to its final code, so the UI never presents a
    recovered or inferred code as if it had been read cleanly.
  * Queries use SQLAlchemy Core with bound parameters.
  * Nothing here writes. The server opens both databases with
    backend.database.tables.make_readonly_engine.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.engine import Engine

from backend.plates.mask import mask_plate
from backend.records.page_files import read_status, thumbnail_path
from backend.database.tables import BYPASS_GATE, containers, events, gate_throughput
from backend.database.gate_queue import get_replay_start, get_sim_clock
from backend.database.passes import list_passes
from backend.records.visit_lookup import (ExactMatcher, LookupQuery, NearMatcher, query_warnings,
                                          rank_visits)

# Camera order and role, along the lane (556 = roof, not used).
CAMERAS: tuple[tuple[str, str], ...] = (
    ("561", "cab, barrier"), ("557", "side, entering"), ("560", "side, leaving"),
    ("558", "rear, top"), ("559", "rear, backup"),
)
CAMERA_IDS = tuple(c for c, _ in CAMERAS)
GATE_IDS = ("A", "B", "C")
PLATE_SLOTS = ("plate", "trailer")
EVIDENCE_SLOTS = ("code1", "code2") + PLATE_SLOTS   # as backend.records.evidence

STALE_STATUS_S = 15.0   # pipeline heartbeat older than this: "not reporting"
STALE_FRAME_S = 10.0    # camera preview older than this: "no new frame"
PASS_LIMIT = 500        # passes read per request (a busy day is ~200)
LOOKUP_CARDS = 20       # visits returned by one lookup, best first


def _plate(p: Optional[str], show_plates: bool) -> str:
    return (p or "—") if show_plates else mask_plate(p)


def _round(x, nd=2):
    return None if x is None else round(float(x), nd)


# --- depot cameras / truck passes ----------------------------------------------------

def pipeline_status(live_dir: Path | str, *, now: Optional[float] = None) -> dict:
    """The live pipeline's heartbeat (status.json), with how old it is.

    {"running": False} when there is no status file at all.
    """
    now = time.time() if now is None else now
    st = read_status(live_dir=live_dir)
    if st is None:
        return {"running": False}
    age = now - float(st.get("updated") or 0)
    return {
        "running": True,
        "mode": st.get("mode"),
        "source": Path(str(st.get("source") or "")).name,
        "speed": st.get("speed"),
        "video_time": st.get("video_time"),
        "lag_s": _round(st.get("lag_s"), 1),
        "ocr_pending": int(st.get("ocr_pending") or 0),
        "stalled": list(st.get("stalled") or []),
        "age_s": round(age, 1),
        "stale": age > STALE_STATUS_S,
    }


def reference_time(status: dict, passes: list[dict]) -> float:
    """'Now' for the last-hour figures: the video time when the pipeline reports one
    (a replay of an old hour is then counted in its own time), else the newest pass."""
    vt = status.get("video_time")
    if vt:
        try:
            return datetime.fromisoformat(vt).timestamp()
        except ValueError:
            pass
    return max((p["entry_time"] for p in passes), default=0.0)


def pass_summary(passes: list[dict], ref: float) -> dict:
    """Headline numbers."""
    hour = [p for p in passes if p["status"] == "final" and p["entry_time"] >= ref - 3600]
    carriers = [p for p in hour if p["vehicle_type"] in ("truck", "container_carrier") or p["codes"]]
    return {
        "in_view": sum(p["status"] == "provisional" for p in passes),
        "being_read": sum(p["status"] in ("left", "reading") for p in passes),
        "last_hour": len(hour),
        "carriers": len(carriers),
        "carriers_with_code": sum(bool(p["codes"]) for p in carriers),
        "containers": sum(len(p["codes"]) for p in hour),
        "code_status": {s: sum(p["code_status"] == s for p in carriers)
                        for s in ("verified", "recovered", "inferred", "failed")},
    }


def _notes(notes: Optional[str], show_plates: bool) -> list[str]:
    parts = [n for n in (notes or "").split("; ") if n]
    if not show_plates:
        parts = [n for n in parts if not n.startswith(("plate", "trailer"))]
    return parts


def pass_evidence(p: dict, *, show_plates: bool, live_dir: Path | str) -> list[dict]:
    """The pictures this pass's codes and plates were read from, in card order.

    The pipeline (backend.records.page_files.write_pass_evidence) stores with each
    picture the value it shows; one whose value the pass no longer reports is
    left out, so a picture never stands next to a value it does not show.
    Plate close-ups are left out while plates are masked.
    """
    try:
        saved = json.loads((Path(live_dir) / "evidence" / f"{p['pass_uid']}.json").read_text())
    except (FileNotFoundError, ValueError):
        return []
    codes = list(p["codes"])
    now = {"code1": codes, "code2": codes, "plate": [p["plate"]], "trailer": [p["trailer_plate"]]}
    return [{"slot": s, "camera": saved[s]["camera"], "frames": saved[s]["frames"],
             "value": saved[s]["value"]}
            for s in EVIDENCE_SLOTS
            if s in saved and saved[s]["value"] in now[s] and (show_plates or s not in PLATE_SLOTS)]


def pass_card(p: dict, *, show_plates: bool, live_dir: Path | str) -> dict:
    """One truck pass as a profile card."""
    thumbs = [cam for cam in CAMERA_IDS
              if thumbnail_path(p["pass_uid"], cam, live_dir=live_dir).exists()]
    return {
        "uid": p["pass_uid"],
        "status": p["status"],
        "final": p["status"] == "final",
        "source": p["source"],
        "entry_time": p["entry_time"],
        "end_time": p["end_time"],
        "cameras": p["cameras"].split(),
        "codes": list(p["codes"]),
        "code_status": p["code_status"],
        "code_support": p["code_support"],
        "size_type": p["size_type"],
        "vehicle_type": p["vehicle_type"],
        "vehicle_type_conf": _round(p["vehicle_type_conf"]),
        "make": p["make"],
        "plate": _plate(p["plate"], show_plates),
        "trailer_plate": _plate(p["trailer_plate"], show_plates),
        "notes": _notes(p["notes"], show_plates),
        "thumbs": thumbs,
        "evidence": pass_evidence(p, show_plates=show_plates, live_dir=live_dir),
    }


def passes_view(engine: Engine, live_dir: Path | str, *, show_plates: bool = False,
                n_cards: int = 6, now: Optional[float] = None) -> dict:
    """Everything the Overview and Trucks pages need, from one database read.

    cards: newest passes that have left the cameras (left / reading / final);
    in_view: provisional passes, oldest first; table: every pass read (newest
    first), each flagged whether it falls in the last hour.
    """
    status = pipeline_status(live_dir, now=now)
    passes = list_passes(engine, limit=PASS_LIMIT)
    ref = reference_time(status, passes)
    cards = [p for p in passes if p["status"] in ("left", "reading", "final")][:max(0, n_cards)]
    in_view = sorted((p for p in passes if p["status"] == "provisional"),
                     key=lambda p: p["entry_time"])
    return {
        "status": status,
        "ref_time": ref,
        "summary": pass_summary(passes, ref),
        "in_view": [{"entry_time": p["entry_time"], "cameras": p["cameras"].split(),
                     "vehicle_type": p["vehicle_type"], "make": p["make"]} for p in in_view],
        "cards": [pass_card(p, show_plates=show_plates, live_dir=live_dir) for p in cards],
        "table": [{
            "uid": p["pass_uid"], "entry_time": p["entry_time"], "status": p["status"],
            "codes": list(p["codes"]), "code_status": p["code_status"],
            "code_support": p["code_support"], "size_type": p["size_type"],
            "vehicle_type": p["vehicle_type"],
            "make": p["make"], "plate": _plate(p["plate"], show_plates),
            "trailer_plate": _plate(p["trailer_plate"], show_plates),
            "cameras": p["cameras"].split(),
            "last_hour": p["status"] == "final" and p["entry_time"] >= ref - 3600,
        } for p in passes],
        "show_plates": show_plates,
    }


def lookup_view(engine: Engine, live_dir: Path | str, query: LookupQuery, *,
                near: bool = True, show_plates: bool = False, limit: int = LOOKUP_CARDS) -> dict:
    """Visits matching the numbers staff typed (backend.records.visit_lookup), best first, as profile cards.

    Each result carries the card of that visit and, per number typed, whether
    it agrees. `entered` repeats what the user typed; the numbers the cameras
    read stay masked in the card like everywhere else.
    """
    visits = list_passes(engine, since=query.start, until=query.end, status="final", limit=None)
    found = rank_visits(query, visits, NearMatcher() if near else ExactMatcher())
    return {
        "searched": len(visits),
        "total": len(found),
        "by_number": bool(query.identifiers),
        "warnings": query_warnings(query),
        "results": [{
            "card": pass_card(m.visit, show_plates=show_plates, live_dir=live_dir),
            "matched": m.n_matched,
            "asked": len(m.matches),
            "possible_only": m.possible_only,
            "matches": [{"kind": x.kind, "entered": x.entered, "result": x.result, "edits": x.edits}
                        for x in m.matches],
        } for m in found[:limit]],
    }


def camera_tiles(live_dir: Path | str, *, now: Optional[float] = None) -> list[dict]:
    """Which camera previews exist and how fresh they are (the images are served separately)."""
    now = time.time() if now is None else now
    out = []
    for cam, role in CAMERAS:
        path = Path(live_dir) / f"cam_{cam}.jpg"
        try:
            mtime = path.stat().st_mtime
        except FileNotFoundError:
            mtime = None
        out.append({"camera": cam, "role": role, "has_frame": mtime is not None,
                    "mtime": mtime, "stale": mtime is not None and now - mtime > STALE_FRAME_S})
    return out


# --- simulated gates -------------------------------------------------------------------

def _throughput_history(rows, sim_now: float, history_min: int) -> dict[str, list[int]]:
    """Trucks served per gate and minute; index 0 is the current minute."""
    history = {g: [0] * history_min for g in GATE_IDS}
    for r in rows:
        ago = int((sim_now - r.window_start) // 60)
        if r.gate_id in history and 0 <= ago < history_min:
            history[r.gate_id][ago] += int(r.trucks_served or 0)
    return history


def _gate_cards(at_gate, throughput, sim_now: float, show_plates: bool, gate_frame_dir) -> list[dict]:
    """One card per gate: the truck in it, its picture and how the gate has been doing."""
    gates = []
    for g in GATE_IDS:
        cur = next((r for r in at_gate if r.assigned_gate == g), None)
        frame = Path(gate_frame_dir) / f"gate_{g}.png" if gate_frame_dir else None
        try:
            frame_mtime = frame.stat().st_mtime if frame else None
        except FileNotFoundError:
            frame_mtime = None
        gates.append({
            "gate": g,
            "busy": cur is not None,
            "plate": _plate(cur.plate, show_plates) if cur else None,
            "since_s": _round(sim_now - cur.assigned_at, 0) if cur else None,
            "waited_s": _round(cur.assigned_at - cur.arrived_at, 0) if cur else None,
            "reason": cur.routing_reason if cur else None,
            "served_window": int(throughput[g].trucks) if g in throughput else 0,
            "avg_service_s": _round(throughput[g].avg_service, 1) if g in throughput else None,
            "has_frame": frame_mtime is not None,
            "frame_mtime": frame_mtime,          # lets the page reload the image only when it changed
        })
    return gates


def gate_view(engine: Engine, *, show_plates: bool = False, gate_frame_dir: Path | str | None = None,
              window_s: int = 600, history_min: int = 30, n_reads: int = 20) -> dict:
    """Queue, gate occupancy, throughput and recent code reads of the gate simulator.

    Times are simulated seconds (sim clock), not wall-clock time.
    {"running": False} when the simulator has never written its clock.
    """
    sim_now = get_sim_clock(engine)
    if sim_now is None:
        return {"running": False}
    cutoff = sim_now - window_s
    with engine.connect() as conn:
        waiting = conn.execute(
            select(events.c.id, events.c.plate, events.c.arrived_at, events.c.routing_reason)
            .where(events.c.status == "waiting").order_by(events.c.arrived_at)
        ).all()
        at_gate = conn.execute(
            select(events.c.plate, events.c.assigned_gate, events.c.assigned_at,
                   events.c.arrived_at, events.c.routing_reason)
            .where(events.c.status == "at_gate").order_by(events.c.assigned_at)
        ).all()
        tp = {r.gate_id: r for r in conn.execute(
            select(gate_throughput.c.gate_id,
                   func.sum(gate_throughput.c.trucks_served).label("trucks"),
                   func.avg(gate_throughput.c.mean_service_time).label("avg_service"))
            .where(gate_throughput.c.window_start >= cutoff)
            .group_by(gate_throughput.c.gate_id)
        ).all()}
        hist = conn.execute(
            select(gate_throughput.c.gate_id, gate_throughput.c.window_start,
                   gate_throughput.c.trucks_served)
            .where(gate_throughput.c.window_start >= sim_now - history_min * 60)
            .order_by(gate_throughput.c.window_start)
        ).all()
        avg_wait = conn.execute(
            select(func.avg(events.c.assigned_at - events.c.arrived_at))
            .where(events.c.departed_at.is_not(None)).where(events.c.departed_at >= cutoff)
            .where(events.c.assigned_gate != BYPASS_GATE)
        ).scalar()
        served = conn.execute(
            select(func.count()).select_from(events).where(events.c.status == "done")
            .where(events.c.assigned_gate != BYPASS_GATE)
        ).scalar()
        bypassed = conn.execute(
            select(func.count(), func.max(events.c.arrived_at)).where(events.c.assigned_gate == BYPASS_GATE)
        ).one()
        reads = conn.execute(
            select(containers.c.recorded_at, containers.c.raw_code, containers.c.recovered_code,
                   containers.c.is_valid, containers.c.validation_status,
                   containers.c.size_type,
                   events.c.plate, events.c.assigned_gate)
            .select_from(containers.join(events, containers.c.event_id == events.c.id))
            .order_by(containers.c.recorded_at.desc()).limit(n_reads)
        ).all()

    replay_start = get_replay_start(engine)
    return {
        "running": True,
        "sim_now": sim_now,
        "window_s": window_s,
        "waiting": [{"id": r.id, "plate": _plate(r.plate, show_plates),
                     "waited_s": _round(sim_now - r.arrived_at, 0), "note": r.routing_reason}
                    for r in waiting],
        "gates": _gate_cards(at_gate, tp, sim_now, show_plates, gate_frame_dir),
        "avg_wait_s": _round(avg_wait, 1),
        "served_total": int(served or 0),
        "bypassed_total": int(bypassed[0]),
        "bypass_last_s": None if bypassed[1] is None else _round(sim_now - bypassed[1], 0),
        # Depot time being replayed; None when the trucks are made up.
        "replay_time": (None if replay_start is None else
                        datetime.fromtimestamp(replay_start + sim_now).strftime("%d %b %Y, %H:%M")),
        "history": _throughput_history(hist, sim_now, history_min),
        "reads": [{
            "recorded_at": r.recorded_at, "gate": r.assigned_gate,
            "plate": _plate(r.plate, show_plates), "raw": r.raw_code, "final": r.recovered_code,
            "valid": bool(r.is_valid), "status": r.validation_status,   # None: adapter didn't say
            "size_type": r.size_type,
        } for r in reads],
        "show_plates": show_plates,
    }
