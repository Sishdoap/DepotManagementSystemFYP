"""Tests for recorded arrivals, the bypass gate and the December replay (FR7)."""

import random
from datetime import datetime

import pytest

from backend.commands.run_gate_replay import add_pictures
from backend.api import page_data
from backend.routing.arrival_source import Arrival, PoissonArrivals, RecordedArrivals
from backend.database.tables import init_schema, make_engine
from backend.database.gate_queue import recent_arrival_rate, set_replay_start
from backend.routing.gate_replay import (Visit, add_readings, code_rule_errors, join_days,
                                         timed_arrivals, visit_from_label)
from backend.routing.router import StrictFIFORouter, UnstrictFIFOv2Router
from backend.routing.simulation import DepotSimulation, GateConfig, SimulationConfig

GATES = tuple(GateConfig(g, s, 0.0) for g, s in (("A", 180.0), ("B", 300.0), ("C", 420.0)))


def visit(row="r1", at="2026-12-25 10:00:00", box=True, **kw):
    return Visit(row=row, entry=datetime.fromisoformat(at), has_container=box, needs_inspection=box, label=row, **kw)


def simulate(visits, *, router=None, duration=7200.0, engine=None, frame_dir=None):
    engine = engine or make_engine("sqlite:///:memory:")
    init_schema(engine)
    sim = DepotSimulation(config=SimulationConfig(duration_seconds=duration, gates=GATES),
                          router=router or StrictFIFORouter(), engine=engine, frame_dir=frame_dir,
                          arrivals=RecordedArrivals(timed_arrivals(visits, datetime(2026, 12, 25, 10))))
    return sim.run(), engine


class TestArrivalSources:
    def test_recorded_gaps_add_up_to_the_times(self):
        src = RecordedArrivals([(5.0, Arrival("a")), (5.0, Arrival("b")), (12.0, Arrival("c"))])
        assert [(g, a.label) for g, a in src.arrivals()] == [(5.0, "a"), (0.0, "b"), (7.0, "c")]

    @pytest.mark.parametrize("times", [(-1.0,), (5.0, 2.0)])
    def test_recorded_rejects_bad_times(self, times):
        with pytest.raises(ValueError):
            RecordedArrivals([(t, Arrival("x")) for t in times])

    def test_poisson_rate_and_everyone_inspected(self):
        rngs = dict(rng_gaps=random.Random(0), rng_plates=random.Random(1))
        it = PoissonArrivals(2.0, **rngs).arrivals()
        got = [next(it) for _ in range(4000)]
        assert sum(g for g, _ in got) / len(got) == pytest.approx(30.0, rel=0.05)
        assert all(a.has_container for _, a in got)


class TestBypass:
    def test_never_waits_and_is_not_counted_as_inspected(self):
        trucks = [visit(f"c{i}", f"2026-12-25 10:00:0{i}") for i in range(5)]
        r, eng = simulate(trucks + [visit("empty", "2026-12-25 10:00:06", box=False)])
        assert (r.n_arrivals, r.n_completed, r.n_bypassed) == (5, 5, 1)
        assert sum(r.per_gate_throughput.values()) == 5 and set(r.per_gate_throughput) == {"A", "B", "C"}
        with eng.connect() as c:
            row = c.exec_driver_sql("select assigned_gate, assigned_at-arrived_at, departed_at-arrived_at, status "
                                    "from events where plate='empty'").one()
        assert tuple(row) == ("bypass", 0.0, 0.0, "done")

    def test_does_not_change_what_the_router_does(self):
        trucks = [visit(f"c{i}", f"2026-12-25 10:{4 * i:02d}:00") for i in range(12)]
        empties = [visit(f"e{i}", f"2026-12-25 10:{3 * i:02d}:30", box=False) for i in range(15)]
        a, _ = simulate(trucks, router=UnstrictFIFOv2Router())
        b, eng = simulate(trucks + empties, router=UnstrictFIFOv2Router())
        assert a.sojourn_times == b.sojourn_times and a.per_gate_throughput == b.per_gate_throughput
        assert recent_arrival_rate(eng, now=2640.0, window_seconds=2640) == pytest.approx(11 / 44)


class TestVisits:
    ROW = {"row": "2026-12-25_1000-01", "real_pass": "yes", "entry_time": "2026-12-25 10:00:00",
           "container_code": "", "code_legible": "n/a"}

    @pytest.mark.parametrize("change, container, inspect", [
        ({}, False, False),
        ({"container_code": "TGCU5320032"}, True, True),
        ({"code_legible": "no"}, True, True),                       # container seen, code not readable
        ({"row": "2026-12-25_1100-13"}, True, True),                # settled by the note
        ({"row": "2026-12-24_1100-06"}, False, True),               # cannot tell: inspect
    ])
    def test_who_is_inspected(self, change, container, inspect):
        v = visit_from_label({**self.ROW, **change})
        assert (v.has_container, v.needs_inspection) == (container, inspect)

    def test_not_a_real_entry(self):
        assert visit_from_label({**self.ROW, "real_pass": "duplicate of another row"}) is None

    def test_readings_matched_on_time(self):
        p = {"entry_time": datetime(2026, 12, 25, 10, 0, 0, 700000).timestamp(), "plate": "BQB1", "size_type": "45G1",
             "container_codes": "TGCU5320032", "code_status": "verified"}
        a, b = add_readings([visit("r1"), visit("r2", "2026-12-25 10:00:09")], [p])
        assert (a.label, a.codes, a.code_status) == ("BQB1", "TGCU5320032", "verified")
        assert (b.label, b.codes) == ("r2", None)

    def test_join_days(self):
        timed, length = join_days([visit("b", "2026-12-26 09:00:10"), visit("a", "2026-12-24 09:00:05")],
                                  day_seconds=100.0)
        assert [(t, a.label) for t, a in timed] == [(5.0, "a"), (110.0, "b")] and length == 200.0

    def test_code_rule_errors(self):
        got = code_rule_errors([visit("a", codes="X"), visit("b"), visit("c", box=False, codes="Y"),
                                visit("d", box=False)])
        assert got == {"with_container": 2, "container_skips_inspection": 1,
                       "without_container": 2, "inspected_for_nothing": 1}


class TestGatesPage:
    def test_side_view_picture_first(self, tmp_path):
        (tmp_path / "thumbs").mkdir()
        for cam in ("561", "560"):
            (tmp_path / "thumbs" / f"uid1_{cam}.jpg").write_bytes(b"x")
        a, b = add_pictures([visit("a"), visit("b", "2026-12-25 11:00:00")],
                            [{"entry_time": datetime(2026, 12, 25, 10).timestamp(), "pass_uid": "uid1"}], tmp_path)
        assert a.picture.name == "uid1_560.jpg" and b.picture is None

    def test_each_truck_keeps_its_own_reading(self):
        trucks = [visit(f"c{i}", f"2026-12-25 10:00:0{i}", codes=f"CODE{i}, OTHER", code_status="verified")
                  for i in range(5)]
        _, eng = simulate(trucks)
        with eng.connect() as c:
            rows = c.exec_driver_sql("select e.plate, c.recovered_code from events e join containers c "
                                     "on c.event_id=e.id order by e.id").all()
        assert [tuple(r) for r in rows] == [(f"c{i}", f"CODE{i}") for i in range(5)]

    def test_bypass_and_depot_time(self):
        eng = make_engine("sqlite:///:memory:")
        init_schema(eng)
        set_replay_start(eng, datetime(2026, 12, 25, 10).timestamp())
        simulate([visit("a"), visit("b", "2026-12-25 10:01:00", box=False)], engine=eng, duration=600.0)
        v = page_data.gate_view(eng)
        assert (v["served_total"], v["bypassed_total"], v["replay_time"]) == (1, 1, "25 Dec 2026, 10:09")
        assert v["avg_wait_s"] == 0.0 and v["bypass_last_s"] == pytest.approx(539, abs=1)

    def test_made_up_trucks_have_no_depot_time(self):
        _, eng = simulate([visit("a")], duration=60.0)
        assert page_data.gate_view(eng)["replay_time"] is None

    def test_picture_shown_at_the_gate(self, tmp_path):
        _, eng = simulate([visit("a")], frame_dir=tmp_path)
        assert [p.name for p in tmp_path.iterdir()] == ["gate_A.png"]
        r = page_data.gate_view(eng, gate_frame_dir=tmp_path)["reads"][0]
        assert (r["final"], r["valid"], r["status"]) == (None, False, "failed")
