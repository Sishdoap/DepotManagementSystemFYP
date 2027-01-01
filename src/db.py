"""Database layer for the depot simulator.

Uses SQLAlchemy Core for portability between SQLite (FYP1) and PostgreSQL (FYP2).
The connection URL determines the backend; queries are identical across both.

Schema:
    events                — every truck arrival/departure cycle
    containers            — ISO 6346 code reads (1:1 nullable with events)
    vehicle_profiles      — MMR + ALPR results (1:1 nullable with events; FYP2)
    gate_throughput       — per-gate per-minute aggregates for the router
    truck_passes          — real truck passes from the depot cameras, one
                            vehicle profile each (FYP2 M8; src/profiles.py)
    pass_containers       — the 0-2 container codes of each pass
    pass_tracks           — each pass's track on each camera, with times
                            (arrivals and time at the barrier for FR7)
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

from sqlalchemy import (
    Column,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    func,
    or_,
    select,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError


# Trucks without a container skip the inspection gates (Infinity Logistics,
# 2026-12-31). Their events carry this instead of a gate id.
BYPASS_GATE = "bypass"


# --- Schema definition ---

metadata = MetaData()

events = Table(
    "events",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("plate", String(32), nullable=True),          # may be unknown at arrival
    Column("arrived_at", Float, nullable=False),         # unix timestamp
    Column("assigned_gate", String(8), nullable=True),
    Column("assigned_at", Float, nullable=True),
    Column("departed_at", Float, nullable=True),
    Column("status", String(16), nullable=False),        # waiting | at_gate | done | error
    Column("routing_reason", String(256), nullable=True),  # why this gate was chosen
    Index("ix_events_status", "status"),
    Index("ix_events_arrived_at", "arrived_at"),
)

containers = Table(
    "containers",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("event_id", Integer, ForeignKey("events.id"), nullable=False),
    Column("raw_code", String(64), nullable=True),       # what OCR read, before fixes
    Column("recovered_code", String(16), nullable=True), # final code (also set when inferred)
    Column("is_valid", Integer, nullable=False),         # 1 if the check digit confirms it
    Column("validation_status", String(16), nullable=True),  # verified|recovered|inferred|failed
    Column("size_type", String(4), nullable=True),       # ISO size/type code, e.g. 45G1
    Column("recovery_edits", Integer, nullable=True),    # number of recovered chars
    Column("log_probability", Float, nullable=True),     # confidence proxy
    Column("recorded_at", Float, nullable=False),
    Index("ix_containers_event_id", "event_id"),
    Index("ix_containers_recovered_code", "recovered_code"),
)

vehicle_profiles = Table(
    "vehicle_profiles",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("event_id", Integer, ForeignKey("events.id"), nullable=False),
    # FYP2 fields — nullable in FYP1 so the table exists but rows omit them
    Column("vehicle_class", String(32), nullable=True),  # car|truck|forklift
    Column("make", String(64), nullable=True),
    Column("model", String(64), nullable=True),
    Column("plate_recognized", String(32), nullable=True),
    Column("plate_confidence", Float, nullable=True),
    Column("recorded_at", Float, nullable=False),
    Index("ix_vehicle_profiles_event_id", "event_id"),
)

gate_throughput = Table(
    "gate_throughput",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("gate_id", String(8), nullable=False),
    Column("window_start", Float, nullable=False),       # unix ts of minute bucket
    Column("trucks_served", Integer, nullable=False, default=0),
    Column("mean_service_time", Float, nullable=True),
    Index("ix_throughput_gate_window", "gate_id", "window_start", unique=True),
)

sim_state = Table(
    "sim_state",
    metadata,
    Column("key", String(32), primary_key=True),
    Column("value", Float, nullable=False),
)

# --- Real truck passes from the depot cameras (FYP2, M8: FR5/FR6) ---
# The tables above model the simulated gate queue; these hold what the
# cameras actually saw, one row per truck pass (src.profiles.VehicleProfile).
# A pass is written while still "provisional" (in view), as "left" once the
# truck has left every camera but more passes could still join it, as
# "reading" once the event is final and its crops are being read, and
# rewritten when "final"; pass_uid (src.live_events.event_id) is stable
# across rewrites. Plates are personal data: the database file stays out of git.

PASS_STATUSES = ("provisional", "left", "reading", "final")

truck_passes = Table(
    "truck_passes",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("pass_uid", String(64), nullable=False, unique=True),
    Column("status", String(16), nullable=False),         # provisional | left | reading | final
    Column("source", String(16), nullable=False),         # live | replay
    Column("entry_time", Float, nullable=False),          # unix ts, checkpoint time
    Column("end_time", Float, nullable=False),            # last seen on any camera
    Column("cameras", String(64), nullable=False),        # e.g. "561 557 558 560"
    Column("container_codes", String(32), nullable=True), # space-separated, main code first
    Column("code_status", String(16), nullable=True),     # verified|recovered|inferred|failed
    Column("code_support", Integer, nullable=True),
    Column("size_type", String(4), nullable=True),
    Column("vehicle_type", String(32), nullable=True),
    Column("vehicle_type_conf", Float, nullable=True),
    Column("plate", String(16), nullable=True),           # prime mover
    Column("plate_support", Integer, nullable=True),
    Column("trailer_plate", String(16), nullable=True),
    Column("trailer_plate_support", Integer, nullable=True),
    Column("make", String(32), nullable=True),
    Column("capacity_class", String(16), nullable=True),  # light | medium | heavy | unknown
    Column("notes", String(512), nullable=True),
    Column("updated_at", Float, nullable=False),
    Index("ix_truck_passes_entry_time", "entry_time"),
    Index("ix_truck_passes_plate", "plate"),
)

pass_containers = Table(
    "pass_containers",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("pass_id", Integer, ForeignKey("truck_passes.id", ondelete="CASCADE"), nullable=False),
    Column("position", Integer, nullable=False),          # 0 = main code, 1 = second container
    Column("code", String(16), nullable=False),
    Index("ix_pass_containers_code", "code"),
    Index("ix_pass_containers_pass_id", "pass_id"),
)

# One row per camera track of a pass (src.events.CameraPass): when the truck
# was in view on each camera. Gives the arrival on the first camera (waiting
# included) and the time at the barrier (camera 561) for FR7.
pass_tracks = Table(
    "pass_tracks",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("pass_id", Integer, ForeignKey("truck_passes.id", ondelete="CASCADE"), nullable=False),
    Column("camera", String(8), nullable=False),
    Column("track_id", Integer, nullable=False),
    Column("start", Float, nullable=False),               # unix ts, first detection
    Column("end", Float, nullable=False),                 # unix ts, last detection
    Index("ix_pass_tracks_pass_id", "pass_id"),
)


# --- Connection management ---

DEFAULT_URL = "sqlite:///depot.db"


def make_engine(url: str | None = None, echo: bool = False) -> Engine:
    """Create a database engine.

    Args:
        url: SQLAlchemy connection URL. Defaults to env var DEPOT_DB_URL,
            then to DEFAULT_URL. Examples:
                sqlite:///depot.db
                postgresql+psycopg://user:pw@host/dbname
        echo: log SQL to stderr (useful for debugging).

    Notes:
        For SQLite we enable WAL journal mode so a reader (dashboard) doesn't
        block a writer (simulator). check_same_thread=False allows the same
        engine to be used from multiple threads — SQLAlchemy handles pooling.
    """
    url = url or os.environ.get("DEPOT_DB_URL") or DEFAULT_URL

    connect_args: dict = {}
    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False

    engine = create_engine(
        url,
        echo=echo,
        connect_args=connect_args,
        future=True,
    )

    if url.startswith("sqlite"):
        # WAL mode for concurrent reads — set once per connection.
        with engine.begin() as conn:
            conn.exec_driver_sql("PRAGMA journal_mode=WAL")
            conn.exec_driver_sql("PRAGMA foreign_keys=ON")

    return engine


def make_readonly_engine(path: str | os.PathLike) -> Engine:
    """Open an existing SQLite file for reading only (the web UI, src/ui_server.py).

    Unlike make_engine this never writes: no journal-mode change, no schema
    creation, and SQLite itself refuses INSERT/UPDATE (mode=ro). A UI bug can
    therefore never damage the pipeline's or the simulator's database, and
    reading works while they write (both use WAL). A missing file raises
    FileNotFoundError instead of silently creating an empty database.
    """
    from pathlib import Path

    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"no database at {p}")
    return create_engine(
        f"sqlite:///file:{p.as_posix()}?mode=ro&uri=true",
        connect_args={"check_same_thread": False},
        future=True,
    )


def init_schema(engine: Engine) -> None:
    """Create all tables if they don't exist. Idempotent."""
    metadata.create_all(engine)


def drop_schema(engine: Engine) -> None:
    """Drop all tables. Useful for tests."""
    metadata.drop_all(engine)


@contextmanager
def transaction(engine: Engine) -> Iterator:
    """Context manager for a single transaction.

    Usage:
        with transaction(engine) as conn:
            conn.execute(events.insert().values(...))
    """
    with engine.begin() as conn:
        yield conn


# --- Domain operations ---

@dataclass
class EventRow:
    """Plain data class for an event record (returned by query helpers)."""
    id: int
    plate: str | None
    arrived_at: float
    assigned_gate: str | None
    assigned_at: float | None
    departed_at: float | None
    status: str
    routing_reason: str | None


def insert_event(
    engine: Engine,
    *,
    plate: str | None,
    arrived_at: float,
    status: str = "waiting",
) -> int:
    """Insert a new waiting event. Returns the event id."""
    with transaction(engine) as conn:
        result = conn.execute(
            events.insert().values(
                plate=plate,
                arrived_at=arrived_at,
                status=status,
            )
        )
        return int(result.inserted_primary_key[0])


def update_event_assignment(
    engine: Engine,
    event_id: int,
    *,
    gate: str,
    assigned_at: float,
    routing_reason: str | None = None,
) -> None:
    """Mark an event as assigned to a gate."""
    with transaction(engine) as conn:
        conn.execute(
            events.update()
            .where(events.c.id == event_id)
            .values(
                assigned_gate=gate,
                assigned_at=assigned_at,
                status="at_gate",
                routing_reason=routing_reason,
            )
        )


def set_waiting_note(engine: Engine, event_id: int, note: str) -> None:
    """Record why a waiting truck is being held (shown on the dashboard).

    Stored in `routing_reason` while the truck is still waiting; replaced by
    the actual routing decision when it is assigned to a gate. Has no
    effect once the truck has left the queue.
    """
    with transaction(engine) as conn:
        conn.execute(
            events.update()
            .where(events.c.id == event_id)
            .where(events.c.status == "waiting")
            .values(routing_reason=note)
        )


def complete_event(engine: Engine, event_id: int, departed_at: float) -> None:
    """Mark an event as completed."""
    with transaction(engine) as conn:
        conn.execute(
            events.update()
            .where(events.c.id == event_id)
            .values(departed_at=departed_at, status="done")
        )


def insert_container_reading(
    engine: Engine,
    *,
    event_id: int,
    raw_code: str | None,
    recovered_code: str | None,
    is_valid: bool,
    recovery_edits: int | None,
    log_probability: float | None,
    recorded_at: float,
    validation_status: str | None = None,
    size_type: str | None = None,
) -> int:
    """Record an ISO 6346 OCR reading (raw + final code + how it was established)."""
    with transaction(engine) as conn:
        result = conn.execute(
            containers.insert().values(
                event_id=event_id,
                raw_code=raw_code,
                recovered_code=recovered_code,
                is_valid=1 if is_valid else 0,
                validation_status=validation_status,
                size_type=size_type,
                recovery_edits=recovery_edits,
                log_probability=log_probability,
                recorded_at=recorded_at,
            )
        )
        return int(result.inserted_primary_key[0])


def insert_vehicle_profile(
    engine: Engine,
    *,
    event_id: int,
    vehicle_class: str | None = None,
    make: str | None = None,
    model: str | None = None,
    plate_recognized: str | None = None,
    plate_confidence: float | None = None,
    recorded_at: float,
) -> int:
    """Insert a profile-fusion result. All fields nullable for FYP1."""
    with transaction(engine) as conn:
        result = conn.execute(
            vehicle_profiles.insert().values(
                event_id=event_id,
                vehicle_class=vehicle_class,
                make=make,
                model=model,
                plate_recognized=plate_recognized,
                plate_confidence=plate_confidence,
                recorded_at=recorded_at,
            )
        )
        return int(result.inserted_primary_key[0])


# --- Throughput tracking (feeds the unstrict FIFO router) ---

def record_throughput_sample(
    engine: Engine,
    *,
    gate_id: str,
    completed_at: float,
    service_time: float,
) -> None:
    """Increment the per-minute throughput bucket for a gate.

    Service time is the gate-occupancy duration (assigned_at to departed_at)
    for that truck. We bucket by the wall-clock minute at completion.
    """
    bucket = int(completed_at // 60) * 60     # round down to minute boundary
    with transaction(engine) as conn:
        # Try update first; if no row exists, insert.
        existing = conn.execute(
            select(gate_throughput.c.id, gate_throughput.c.trucks_served,
                   gate_throughput.c.mean_service_time)
            .where(gate_throughput.c.gate_id == gate_id)
            .where(gate_throughput.c.window_start == bucket)
        ).first()

        if existing is None:
            conn.execute(
                gate_throughput.insert().values(
                    gate_id=gate_id,
                    window_start=bucket,
                    trucks_served=1,
                    mean_service_time=service_time,
                )
            )
        else:
            new_count = existing.trucks_served + 1
            # Running average: mean_new = mean_old + (x - mean_old) / n_new
            old_mean = existing.mean_service_time or service_time
            new_mean = old_mean + (service_time - old_mean) / new_count
            conn.execute(
                gate_throughput.update()
                .where(gate_throughput.c.id == existing.id)
                .values(trucks_served=new_count, mean_service_time=new_mean)
            )


def recent_throughput(
    engine: Engine,
    gate_id: str,
    *,
    now: float,
    window_seconds: int = 600,
) -> float:
    """Trucks-per-minute for `gate_id` over the last `window_seconds` seconds.

    Used by the unstrict FIFO router to score gates.
    Returns 0.0 if no completions in the window.
    """
    cutoff = now - window_seconds
    with transaction(engine) as conn:
        result = conn.execute(
            select(func.coalesce(func.sum(gate_throughput.c.trucks_served), 0))
            .where(gate_throughput.c.gate_id == gate_id)
            .where(gate_throughput.c.window_start >= cutoff)
        ).scalar()
    trucks = float(result or 0)
    return trucks / (window_seconds / 60.0)


def recent_arrival_rate(
    engine: Engine,
    *,
    now: float,
    window_seconds: int = 600,
) -> float:
    """Trucks joining the gate queue per minute over the last `window_seconds`.

    Bypass trucks are left out: the router plans gate capacity with this.

    Early in a run (now < window_seconds) the rate is taken over the time
    elapsed so far, so it isn't underestimated just because the window
    reaches back before the start.
    """
    span = min(float(window_seconds), now)
    if span <= 0:
        return 0.0
    with transaction(engine) as conn:
        n = conn.execute(
            select(func.count())
            .select_from(events)
            .where(events.c.arrived_at > now - span)
            .where(events.c.arrived_at <= now)
            .where(or_(events.c.assigned_gate.is_(None), events.c.assigned_gate != BYPASS_GATE))
        ).scalar()
    return float(n or 0) / (span / 60.0)


def mean_service_time(
    engine: Engine,
    gate_id: str,
    *,
    now: float,
    window_seconds: int = 600,
) -> float | None:
    """Observed mean service time (seconds) for `gate_id`.

    Uses completions in the last `window_seconds` if there are any, so the
    estimate tracks a gate whose speed drifts. Falls back to the gate's
    all-time mean when the window is empty (a routing policy may leave a
    slow gate idle for a while — that shouldn't erase what we know about
    it). Returns None only if the gate has never completed a truck.
    """
    trucks = func.sum(gate_throughput.c.trucks_served)
    weighted = func.sum(gate_throughput.c.trucks_served * gate_throughput.c.mean_service_time)
    base = (
        select(trucks, weighted)
        .where(gate_throughput.c.gate_id == gate_id)
        .where(gate_throughput.c.window_start <= now)
    )
    with transaction(engine) as conn:
        n, total = conn.execute(
            base.where(gate_throughput.c.window_start >= now - window_seconds)
        ).one()
        if not n:
            n, total = conn.execute(base).one()
    if not n:
        return None
    return float(total) / float(n)

def update_sim_clock(engine: Engine, sim_now: float) -> None:
    """Update the simulator's current time so the dashboard can compute waits."""
    _set_sim_value(engine, "sim_now", sim_now)


def get_sim_clock(engine: Engine) -> float | None:
    """Read the last-recorded simulator time. Returns None if not set."""
    return _get_sim_value(engine, "sim_now")


def set_replay_start(engine: Engine, start: float) -> None:
    """Unix time of the simulator's second 0, when it replays recorded trucks."""
    _set_sim_value(engine, "replay_start", start)


def get_replay_start(engine: Engine) -> float | None:
    """See set_replay_start. None: the trucks are made up."""
    return _get_sim_value(engine, "replay_start")


def _set_sim_value(engine: Engine, key: str, value: float) -> None:
    from sqlalchemy.dialects.sqlite import insert as sqlite_insert
    with transaction(engine) as conn:
        stmt = sqlite_insert(sim_state).values(key=key, value=value)
        stmt = stmt.on_conflict_do_update(
            index_elements=["key"], set_={"value": value}
        )
        conn.execute(stmt)


def _get_sim_value(engine: Engine, key: str) -> float | None:
    with transaction(engine) as conn:
        row = conn.execute(
            select(sim_state.c.value).where(sim_state.c.key == key)
        ).first()
    return float(row.value) if row else None


# --- Truck passes (FYP2) ---

def upsert_pass(engine: Engine, profile, *, status: str, source: str,
                updated_at: float | None = None, tracks=None) -> int:
    """Insert or rewrite one truck pass (a src.profiles.VehicleProfile). Returns its id.

    Keyed on `pass_uid`, so the live pipeline can write a provisional pass
    and overwrite it when it is final, or again when a neighbouring truck
    changes its codes (src.fusion.resolve_shared_codes). Its container rows
    are replaced in the same transaction.

    `tracks`: the pass's camera tracks (src.events.CameraPass: camera,
    track_id, start, end). When given they replace the stored ones; None
    leaves them as they are.
    """
    if status not in PASS_STATUSES:
        raise ValueError(f"status must be one of {PASS_STATUSES}, got {status!r}")
    values = dict(
        status=status, source=source,
        entry_time=profile.entry_time.timestamp(), end_time=profile.end_time.timestamp(),
        cameras=" ".join(profile.cameras), container_codes=" ".join(profile.codes) or None,
        code_status=profile.code_status, code_support=profile.code_support,
        size_type=profile.size_type, vehicle_type=profile.vehicle_type,
        vehicle_type_conf=profile.vehicle_type_conf, plate=profile.plate,
        plate_support=profile.plate_support, trailer_plate=profile.trailer_plate,
        trailer_plate_support=profile.trailer_plate_support, make=profile.make,
        capacity_class=profile.capacity_class,
        notes=("; ".join(profile.notes))[:512] or None,
        updated_at=updated_at if updated_at is not None else time.time(),
    )
    with transaction(engine) as conn:
        pid = conn.execute(
            select(truck_passes.c.id).where(truck_passes.c.pass_uid == profile.pass_uid)
        ).scalar()
        if pid is None:
            pid = conn.execute(
                truck_passes.insert().values(pass_uid=profile.pass_uid, **values)
            ).inserted_primary_key[0]
        else:
            conn.execute(truck_passes.update().where(truck_passes.c.id == pid).values(**values))
            conn.execute(pass_containers.delete().where(pass_containers.c.pass_id == pid))
        for i, code in enumerate(profile.codes):
            conn.execute(pass_containers.insert().values(pass_id=pid, position=i, code=code))
        if tracks is not None:
            conn.execute(pass_tracks.delete().where(pass_tracks.c.pass_id == pid))
            for t in tracks:
                conn.execute(pass_tracks.insert().values(
                    pass_id=pid, camera=t.camera, track_id=int(t.track_id),
                    start=t.start.timestamp(), end=t.end.timestamp()))
    return int(pid)


def delete_pass(engine: Engine, pass_uid: str) -> None:
    """Remove a pass (a provisional event that never became final, e.g. split differently)."""
    with transaction(engine) as conn:
        pid = conn.execute(
            select(truck_passes.c.id).where(truck_passes.c.pass_uid == pass_uid)
        ).scalar()
        if pid is not None:
            conn.execute(pass_containers.delete().where(pass_containers.c.pass_id == pid))
            conn.execute(pass_tracks.delete().where(pass_tracks.c.pass_id == pid))
            conn.execute(truck_passes.delete().where(truck_passes.c.id == pid))


def list_passes(engine: Engine, *, since: float | None = None, until: float | None = None,
                status: str | None = None, limit: int | None = 100) -> list[dict]:
    """Truck passes, newest first, as dicts (container_codes split into `codes`; limit None = all)."""
    q = select(truck_passes).order_by(truck_passes.c.entry_time.desc()).limit(limit)
    if since is not None:
        q = q.where(truck_passes.c.entry_time >= since)
    if until is not None:
        q = q.where(truck_passes.c.entry_time <= until)
    if status is not None:
        q = q.where(truck_passes.c.status == status)
    with transaction(engine) as conn:
        rows = conn.execute(q).all()
    out = []
    for r in rows:
        d = dict(r._mapping)
        d["codes"] = tuple((d["container_codes"] or "").split())
        out.append(d)
    return out


def list_pass_tracks(engine: Engine, *, status: str | None = "final") -> dict[str, list[dict]]:
    """{pass_uid: [{camera, track_id, start, end}, ...]} ordered by start (FR7 timings)."""
    q = (select(truck_passes.c.pass_uid, pass_tracks.c.camera, pass_tracks.c.track_id,
                pass_tracks.c.start, pass_tracks.c.end)
         .select_from(pass_tracks.join(truck_passes, pass_tracks.c.pass_id == truck_passes.c.id))
         .order_by(truck_passes.c.pass_uid, pass_tracks.c.start))
    if status is not None:
        q = q.where(truck_passes.c.status == status)
    out: dict[str, list[dict]] = {}
    with transaction(engine) as conn:
        for r in conn.execute(q).all():
            d = dict(r._mapping)
            out.setdefault(d.pop("pass_uid"), []).append(d)
    return out


def passes_with_code(engine: Engine, code: str) -> list[dict]:
    """Every pass that carried container `code` (e.g. in at the gate, out later)."""
    with transaction(engine) as conn:
        rows = conn.execute(
            select(truck_passes.c.pass_uid, truck_passes.c.entry_time, truck_passes.c.status,
                   truck_passes.c.plate, pass_containers.c.position)
            .select_from(pass_containers.join(truck_passes,
                                              pass_containers.c.pass_id == truck_passes.c.id))
            .where(pass_containers.c.code == code)
            .order_by(truck_passes.c.entry_time)
        ).all()
    return [dict(r._mapping) for r in rows]


# --- Query helpers (for the dashboard) ---

def list_waiting(engine: Engine) -> list[EventRow]:
    """All trucks currently waiting for a gate, oldest first."""
    with transaction(engine) as conn:
        rows = conn.execute(
            select(events).where(events.c.status == "waiting").order_by(events.c.arrived_at)
        ).all()
    return [_row_to_event(r) for r in rows]


def list_at_gate(engine: Engine) -> list[EventRow]:
    """All trucks currently being served at a gate."""
    with transaction(engine) as conn:
        rows = conn.execute(
            select(events).where(events.c.status == "at_gate").order_by(events.c.assigned_at)
        ).all()
    return [_row_to_event(r) for r in rows]


def list_recent_containers(engine: Engine, limit: int = 30) -> list[dict]:
    """Latest container readings with their associated event info."""
    with transaction(engine) as conn:
        rows = conn.execute(
            select(
                containers.c.recorded_at,
                containers.c.raw_code,
                containers.c.recovered_code,
                containers.c.is_valid,
                containers.c.validation_status,
                containers.c.size_type,
                events.c.plate,
                events.c.assigned_gate,
            )
            .select_from(containers.join(events, containers.c.event_id == events.c.id))
            .order_by(containers.c.recorded_at.desc())
            .limit(limit)
        ).all()
    return [dict(r._mapping) for r in rows]


def _row_to_event(row) -> EventRow:
    return EventRow(
        id=row.id,
        plate=row.plate,
        arrived_at=row.arrived_at,
        assigned_gate=row.assigned_gate,
        assigned_at=row.assigned_at,
        departed_at=row.departed_at,
        status=row.status,
        routing_reason=row.routing_reason,
    )