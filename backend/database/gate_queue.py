"""Queries of the simulated gates: events, waiting trucks, throughput and clock."""

from __future__ import annotations

from sqlalchemy import func, or_, select
from sqlalchemy.engine import Engine
from backend.database.tables import (BYPASS_GATE, containers, events, gate_throughput, sim_state,
                                     transaction)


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
    """Record why a waiting truck is being held (shown on the Gates page).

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
                recorded_at=recorded_at,
            )
        )
        return int(result.inserted_primary_key[0])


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
    """Update the simulator's current time so the Gates page can compute waits."""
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
