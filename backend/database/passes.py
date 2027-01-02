"""Queries of the real truck passes from the depot cameras."""

from __future__ import annotations

import time

from sqlalchemy import select
from sqlalchemy.engine import Engine
from backend.database.tables import (PASS_STATUSES, pass_containers, pass_tracks, transaction,
                                     truck_passes)


def upsert_pass(engine: Engine, profile, *, status: str, source: str,
                updated_at: float | None = None, tracks=None) -> int:
    """Insert or rewrite one truck pass (a backend.records.profiles.VehicleProfile). Returns its id.

    Keyed on `pass_uid`, so the live pipeline can write a provisional pass
    and overwrite it when it is final, or again when a neighbouring truck
    changes its codes (backend.container_codes.voting.resolve_shared_codes). Its container rows
    are replaced in the same transaction.

    `tracks`: the pass's camera tracks (backend.detection.events.CameraPass: camera,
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
