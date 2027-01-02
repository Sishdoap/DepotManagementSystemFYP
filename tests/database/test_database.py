"""Tests for the database layer.

Every test runs against a fresh in-memory SQLite database, so they're fast
(< 1s each) and fully isolated from each other.
"""

import pytest

from backend.database.gate_queue import (complete_event, insert_container_reading, insert_event,
                                         mean_service_time, recent_arrival_rate, recent_throughput,
                                         record_throughput_sample, set_waiting_note,
                                         update_event_assignment)
from backend.database.tables import drop_schema, init_schema, make_engine


def stored_tracks(engine, pass_uid):
    """[(camera, track id, start, end)] stored with a pass, by start."""
    from sqlalchemy import select
    from backend.database.tables import pass_tracks as t, truck_passes as p
    with engine.connect() as conn:
        return [tuple(r) for r in conn.execute(
            select(t.c.camera, t.c.track_id, t.c.start, t.c.end).join(p, t.c.pass_id == p.c.id)
            .where(p.c.pass_uid == pass_uid).order_by(t.c.start))]


def events_with(engine, status):
    """Gate events in a state, oldest first."""
    from sqlalchemy import select
    from backend.database.tables import events
    with engine.connect() as conn:
        return conn.execute(select(events).where(events.c.status == status).order_by(events.c.arrived_at)).all()


def readings(engine):
    from sqlalchemy import select
    from backend.database.tables import containers
    with engine.connect() as conn:
        return [dict(r._mapping) for r in conn.execute(select(containers))]


@pytest.fixture
def engine():
    """Fresh in-memory SQLite engine per test."""
    eng = make_engine("sqlite:///:memory:")
    init_schema(eng)
    yield eng
    eng.dispose()


class TestEventLifecycle:
    def test_insert_returns_id(self, engine):
        eid = insert_event(engine, plate="WX1234", arrived_at=1000.0)
        assert isinstance(eid, int)
        assert eid > 0

    def test_waiting_then_at_gate_then_done(self, engine):
        eid = insert_event(engine, plate="WX1234", arrived_at=1000.0)
        assert len(events_with(engine, "waiting")) == 1
        assert len(events_with(engine, "at_gate")) == 0

        update_event_assignment(
            engine, eid, gate="A", assigned_at=1005.0,
            routing_reason="highest score (alpha=0.7)",
        )
        assert len(events_with(engine, "waiting")) == 0
        assert len(events_with(engine, "at_gate")) == 1

        complete_event(engine, eid, departed_at=1020.0)
        assert len(events_with(engine, "waiting")) == 0
        assert len(events_with(engine, "at_gate")) == 0

    def test_routing_reason_persisted(self, engine):
        eid = insert_event(engine, plate=None, arrived_at=1000.0)
        update_event_assignment(
            engine, eid, gate="C", assigned_at=1001.0,
            routing_reason="bootstrap: shortest queue",
        )
        rows = events_with(engine, "at_gate")
        assert rows[0].routing_reason == "bootstrap: shortest queue"

    def test_waiting_ordered_by_arrival(self, engine):
        ids = []
        for t in [1003.0, 1001.0, 1002.0]:
            ids.append(insert_event(engine, plate=f"P{t}", arrived_at=t))
        waiting = events_with(engine, "waiting")
        assert [w.arrived_at for w in waiting] == [1001.0, 1002.0, 1003.0]


class TestContainerReadings:
    def test_insert_valid_reading(self, engine):
        eid = insert_event(engine, plate="WX1", arrived_at=1000.0)
        cid = insert_container_reading(
            engine,
            event_id=eid,
            raw_code="CSQU3054383",
            recovered_code="CSQU3054383",
            is_valid=True,
            recorded_at=1010.0,
        )
        assert cid > 0

    def test_insert_recovered_reading(self, engine):
        eid = insert_event(engine, plate="WX1", arrived_at=1000.0)
        insert_container_reading(
            engine,
            event_id=eid,
            raw_code="CSQU3054384",     # OCR mis-read
            recovered_code="CSQU3054383",  # corrected
            is_valid=True,
            recorded_at=1010.0,
        )
        got = readings(engine)
        assert len(got) == 1
        assert got[0]["raw_code"] == "CSQU3054384"
        assert got[0]["recovered_code"] == "CSQU3054383"

    def test_inferred_reading_stores_status_and_size_type(self, engine):
        # Check digit computed rather than read: code kept, not marked valid.
        eid = insert_event(engine, plate="WX1", arrived_at=1000.0)
        insert_container_reading(
            engine,
            event_id=eid,
            raw_code="MEDU22918445G1",
            recovered_code="MEDU2291844",
            is_valid=False,
            recorded_at=1010.0,
            validation_status="inferred",
            size_type="45G1",
        )
        reading = readings(engine)[0]
        assert reading["validation_status"] == "inferred"
        assert reading["size_type"] == "45G1"
        assert reading["is_valid"] == 0
        assert reading["raw_code"] == "MEDU22918445G1"   # longer than the old 16-char limit

    def test_insert_unrecoverable_reading(self, engine):
        # OCR failed entirely — recovered_code is None, is_valid is False.
        eid = insert_event(engine, plate="WX1", arrived_at=1000.0)
        insert_container_reading(
            engine,
            event_id=eid,
            raw_code="????1234567",
            recovered_code=None,
            is_valid=False,
            recorded_at=1010.0,
        )
        got = readings(engine)
        assert got[0]["is_valid"] == 0


class TestThroughput:
    def test_empty_window_returns_zero(self, engine):
        rate = recent_throughput(engine, "A", now=2000.0, window_seconds=600)
        assert rate == 0.0

    def test_single_completion(self, engine):
        record_throughput_sample(engine, gate_id="A", completed_at=1000.0, service_time=15.0)
        # window_seconds=600 covers 1000.0 from now=1500.0
        rate = recent_throughput(engine, "A", now=1500.0, window_seconds=600)
        # 1 truck over 10 minutes = 0.1 trucks/minute
        assert rate == pytest.approx(0.1, rel=0.01)

    def test_multiple_completions_same_bucket(self, engine):
        # Three trucks finish at 1000, 1010, 1050 — all within the same minute bucket
        for t in [1000.0, 1010.0, 1050.0]:
            record_throughput_sample(engine, gate_id="A", completed_at=t, service_time=10.0)
        rate = recent_throughput(engine, "A", now=1500.0, window_seconds=600)
        assert rate == pytest.approx(0.3, rel=0.01)

    def test_completions_outside_window_excluded(self, engine):
        # 1 truck recently, 1 truck long ago.
        record_throughput_sample(engine, gate_id="A", completed_at=500.0, service_time=10.0)
        record_throughput_sample(engine, gate_id="A", completed_at=1400.0, service_time=10.0)
        rate = recent_throughput(engine, "A", now=1500.0, window_seconds=600)
        # Only the second truck counts (500 is > 600s before now).
        assert rate == pytest.approx(0.1, rel=0.01)

    def test_per_gate_isolation(self, engine):
        record_throughput_sample(engine, gate_id="A", completed_at=1400.0, service_time=10.0)
        record_throughput_sample(engine, gate_id="B", completed_at=1400.0, service_time=10.0)
        record_throughput_sample(engine, gate_id="B", completed_at=1410.0, service_time=10.0)
        assert recent_throughput(engine, "A", now=1500.0, window_seconds=600) == pytest.approx(0.1)
        assert recent_throughput(engine, "B", now=1500.0, window_seconds=600) == pytest.approx(0.2)


class TestMeanServiceTime:
    def test_never_served_returns_none(self, engine):
        assert mean_service_time(engine, "A", now=1500.0, window_seconds=600) is None

    def test_weighted_mean_within_window(self, engine):
        # Two trucks at 10 s in one bucket, one at 40 s in another: mean 20 s.
        record_throughput_sample(engine, gate_id="A", completed_at=1000.0, service_time=10.0)
        record_throughput_sample(engine, gate_id="A", completed_at=1010.0, service_time=10.0)
        record_throughput_sample(engine, gate_id="A", completed_at=1200.0, service_time=40.0)
        assert mean_service_time(engine, "A", now=1500.0, window_seconds=600) == pytest.approx(20.0)

    def test_window_preferred_over_history(self, engine):
        record_throughput_sample(engine, gate_id="A", completed_at=100.0, service_time=90.0)
        record_throughput_sample(engine, gate_id="A", completed_at=1400.0, service_time=30.0)
        assert mean_service_time(engine, "A", now=1500.0, window_seconds=600) == pytest.approx(30.0)

    def test_falls_back_to_all_time_when_window_empty(self, engine):
        record_throughput_sample(engine, gate_id="A", completed_at=100.0, service_time=90.0)
        assert mean_service_time(engine, "A", now=5000.0, window_seconds=600) == pytest.approx(90.0)

    def test_per_gate_isolation(self, engine):
        record_throughput_sample(engine, gate_id="B", completed_at=1400.0, service_time=30.0)
        assert mean_service_time(engine, "A", now=1500.0, window_seconds=600) is None


class TestWaitingNote:
    def test_note_set_on_waiting_truck(self, engine):
        eid = insert_event(engine, plate="W1", arrived_at=100.0)
        set_waiting_note(engine, eid, "holding for gate C")
        assert events_with(engine, "waiting")[0].routing_reason == "holding for gate C"

    def test_note_ignored_once_assigned(self, engine):
        eid = insert_event(engine, plate="W1", arrived_at=100.0)
        update_event_assignment(engine, eid, gate="C", assigned_at=110.0, routing_reason="chosen")
        set_waiting_note(engine, eid, "holding for gate C")
        assert events_with(engine, "at_gate")[0].routing_reason == "chosen"


class TestArrivalRate:
    def test_no_arrivals_is_zero(self, engine):
        assert recent_arrival_rate(engine, now=1500.0, window_seconds=600) == 0.0

    def test_counts_only_window(self, engine):
        for t in (100.0, 1000.0, 1200.0, 1400.0):
            insert_event(engine, plate="W1", arrived_at=t)
        # 3 arrivals in the last 10 minutes = 0.3 per minute.
        assert recent_arrival_rate(engine, now=1500.0, window_seconds=600) == pytest.approx(0.3)

    def test_early_in_run_uses_elapsed_time(self, engine):
        insert_event(engine, plate="W1", arrived_at=30.0)
        insert_event(engine, plate="W2", arrived_at=90.0)
        # 2 arrivals in the first 2 minutes = 1 per minute, not 2/10.
        assert recent_arrival_rate(engine, now=120.0, window_seconds=600) == pytest.approx(1.0)

    def test_at_time_zero(self, engine):
        assert recent_arrival_rate(engine, now=0.0, window_seconds=600) == 0.0


class TestSchemaPortability:
    def test_drop_and_recreate_idempotent(self, engine):
        # Insert data, drop, recreate, expect empty.
        insert_event(engine, plate="WX1", arrived_at=1000.0)
        assert len(events_with(engine, "waiting")) == 1

        drop_schema(engine)
        init_schema(engine)
        assert len(events_with(engine, "waiting")) == 0

    def test_init_schema_idempotent(self, engine):
        # Calling init_schema twice should not error or duplicate.
        init_schema(engine)
        init_schema(engine)
        # If we got here, no exception.

class TestTruckPasses:
    """Real truck passes (FYP2 M8): upsert by pass_uid, containers replaced."""

    @staticmethod
    def profile(uid="20261113-113902_561_7", codes=("EMCU6461774",), plate="BQB7404"):
        from datetime import datetime, timedelta
        from backend.records.profiles import VehicleProfile
        t = datetime(2026, 11, 13, 11, 39, 2)
        return VehicleProfile(uid, t, t + timedelta(seconds=50), ("561", "557"), codes=codes,
                              code_status="verified", code_support=9, size_type="22G1",
                              vehicle_type="container_carrier", vehicle_type_conf=0.9,
                              plate=plate, plate_support=4, capacity_class="medium",
                              notes=["code: also read: X"])

    def test_insert_and_list(self, engine):
        from backend.database.passes import list_passes, upsert_pass
        pid = upsert_pass(engine, self.profile(), status="provisional", source="replay",
                          updated_at=1.0)
        rows = list_passes(engine)
        assert len(rows) == 1 and rows[0]["id"] == pid
        r = rows[0]
        assert r["status"] == "provisional" and r["source"] == "replay"
        assert r["codes"] == ("EMCU6461774",) and r["plate"] == "BQB7404"
        assert r["cameras"] == "561 557" and r["notes"] == "code: also read: X"
        assert r["end_time"] - r["entry_time"] == 50

    def test_upsert_rewrites_same_pass(self, engine):
        from backend.database.passes import list_passes, upsert_pass
        from backend.database.tables import pass_containers
        from sqlalchemy import select
        p = self.profile(codes=("EMCU6461774", "MSKU3398188"))
        pid = upsert_pass(engine, p, status="provisional", source="live")
        p.codes = ("EMCU6461774",)
        assert upsert_pass(engine, p, status="final", source="live") == pid
        rows = list_passes(engine)
        assert len(rows) == 1 and rows[0]["status"] == "final"
        assert rows[0]["codes"] == ("EMCU6461774",)
        with engine.connect() as conn:                          # the dropped container's row is gone
            assert list(conn.execute(select(pass_containers.c.code)).scalars()) == ["EMCU6461774"]

    def test_filters_and_delete(self, engine):
        from backend.database.passes import delete_pass, list_passes, upsert_pass
        a = self.profile(uid="a")
        b = self.profile(uid="b", codes=(), plate=None)
        upsert_pass(engine, a, status="final", source="live")
        upsert_pass(engine, b, status="provisional", source="live")
        assert [r["pass_uid"] for r in list_passes(engine, status="final")] == ["a"]
        assert list_passes(engine, status="provisional")[0]["codes"] == ()
        assert list_passes(engine, since=a.entry_time.timestamp() + 1) == []
        delete_pass(engine, "b")
        assert [r["pass_uid"] for r in list_passes(engine)] == ["a"]

    def test_tracks_stored_replaced_and_deleted(self, engine):
        from datetime import datetime
        from backend.database.passes import delete_pass, upsert_pass
        from backend.detection.events import CameraPass
        t = datetime(2026, 11, 13, 11, 39, 0)
        p = self.profile(uid="a")
        tracks = [CameraPass("557", 3, t.replace(second=0), t.replace(second=40)),
                  CameraPass("561", 7, t.replace(second=2), t.replace(second=30))]
        upsert_pass(engine, p, status="provisional", source="replay", tracks=tracks)
        got = stored_tracks(engine, "a")
        assert [r[:2] for r in got] == [("557", 3), ("561", 7)]
        assert got[1][3] - got[1][2] == 28
        # rewritten as final without tracks: the stored ones stay
        upsert_pass(engine, p, status="final", source="replay")
        assert len(stored_tracks(engine, "a")) == 2
        # with tracks: replaced
        upsert_pass(engine, p, status="final", source="replay", tracks=tracks[1:])
        assert [r[0] for r in stored_tracks(engine, "a")] == ["561"]
        delete_pass(engine, "a")
        assert stored_tracks(engine, "a") == []

    def test_bad_status_rejected(self, engine):
        from backend.database.passes import upsert_pass
        with pytest.raises(ValueError):
            upsert_pass(engine, self.profile(), status="done", source="live")
        upsert_pass(engine, self.profile(), status="reading", source="live")


class TestReadonlyEngine:
    def test_reads_but_never_writes(self, tmp_path):
        from sqlalchemy import select
        from sqlalchemy.exc import OperationalError
        from backend.database.tables import events, make_readonly_engine

        path = tmp_path / "sim.db"
        rw = make_engine(f"sqlite:///{path}")
        init_schema(rw)
        insert_event(rw, plate="WX1234", arrived_at=1000.0)

        ro = make_readonly_engine(path)
        with ro.connect() as conn:
            assert conn.execute(select(events.c.plate)).scalar() == "WX1234"
        with pytest.raises(OperationalError):
            insert_event(ro, plate="X", arrived_at=1.0)
        # the writer is unaffected and the row count unchanged
        insert_event(rw, plate="WX5678", arrived_at=1001.0)
        assert len(events_with(ro, "waiting")) == 2
        ro.dispose()
        rw.dispose()

    def test_missing_file_is_an_error_not_a_new_db(self, tmp_path):
        from backend.database.tables import make_readonly_engine
        with pytest.raises(FileNotFoundError):
            make_readonly_engine(tmp_path / "nope.db")
        assert not (tmp_path / "nope.db").exists()
