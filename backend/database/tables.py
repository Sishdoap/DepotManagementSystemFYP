"""Tables and connections (SQLAlchemy Core on SQLite).

Queries are in gate_queue.py (simulated gates) and passes.py (real trucks).

Schema:
    events                — every truck arrival/departure cycle
    containers            — ISO 6346 code reads (1:1 nullable with events)
    gate_throughput       — per-gate per-minute aggregates for the router
    truck_passes          — real truck passes from the depot cameras, one
                            vehicle profile each (FYP2 M8; backend/records/profiles.py)
    pass_containers       — the 0-2 container codes of each pass
    pass_tracks           — each pass's track on each camera, with times
                            (arrivals and time at the barrier for FR7)
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import (Column, Float, ForeignKey, Index, Integer, MetaData, String, Table,
                        create_engine)
from sqlalchemy.engine import Engine

# Trucks without a container skip the inspection gates (Infinity Logistics,
# 2026-12-31). Their events carry this instead of a gate id.
BYPASS_GATE = "bypass"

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
    Column("recorded_at", Float, nullable=False),
    Index("ix_containers_event_id", "event_id"),
    Index("ix_containers_recovered_code", "recovered_code"),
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

# The tables above model the simulated gate queue; these hold what the
# cameras actually saw, one row per truck pass (backend.records.profiles.VehicleProfile).
# A pass is written while still "provisional" (in view), as "left" once the
# truck has left every camera but more passes could still join it, as
# "reading" once the event is final and its crops are being read, and
# rewritten when "final"; pass_uid (backend.detection.live_events.event_id) is stable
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

# One row per camera track of a pass (backend.detection.events.CameraPass): when the truck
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
        For SQLite we enable WAL journal mode so a reader (the web pages) doesn't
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
    """Open an existing SQLite file for reading only (the web UI, backend/api/server.py).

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
