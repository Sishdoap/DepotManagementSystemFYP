"""Tests for backend/api/page_data.py: the read-only data behind the web UI."""

import json
import time
from datetime import timedelta

import pytest

from backend.api import page_data
from backend.database.gate_queue import (complete_event, insert_container_reading, insert_event,
                                         record_throughput_sample, set_waiting_note,
                                         update_event_assignment, update_sim_clock)
from backend.database.tables import init_schema, make_engine
from backend.database.passes import upsert_pass
from tests.pass_samples import T0, profile


class TestPipelineStatus:
    def test_no_status_file(self, tmp_path):
        assert page_data.pipeline_status(tmp_path) == {"running": False}

    def test_fields_and_staleness(self, filled):
        _, live = filled
        s = page_data.pipeline_status(live, now=1010.0)
        assert s["running"] and s["mode"] == "replay" and s["source"] == "1000"
        assert s["stalled"] == ["559"] and s["ocr_pending"] == 3 and s["lag_s"] == 2.3
        assert s["age_s"] == 10.0 and not s["stale"]
        assert page_data.pipeline_status(live, now=1100.0)["stale"]


class TestPassesView:
    def test_last_hour_counts_in_video_time(self, filled):
        eng, live = filled
        v = page_data.passes_view(eng, live, now=1010.0)
        s = v["summary"]
        # video time 10:59 -> only the 10:50 final pass is in the last hour
        assert s["last_hour"] == 1 and s["in_view"] == 1 and s["being_read"] == 1
        assert s["carriers"] == 1 and s["carriers_with_code"] == 1 and s["containers"] == 1
        assert s["code_status"]["verified"] == 1
        assert [r["uid"] for r in v["table"] if r["last_hour"]] == ["a"]

    def test_reference_falls_back_to_newest_pass(self, passes_engine, tmp_path):
        upsert_pass(passes_engine, profile("a", 50), status="final", source="live")
        v = page_data.passes_view(passes_engine, tmp_path)
        assert v["status"] == {"running": False}
        assert v["ref_time"] == (T0 + timedelta(minutes=50)).timestamp()
        assert v["summary"]["last_hour"] == 1

    def test_cards_skip_provisional_and_respect_limit(self, filled):
        eng, live = filled
        v = page_data.passes_view(eng, live, n_cards=2)
        assert [c["uid"] for c in v["cards"]] == ["b", "a"]
        assert [p["cameras"] for p in v["in_view"]] == [["561", "557"]]
        card = v["cards"][1]
        assert card["final"] and card["codes"] == ["TGCU5320032"] and card["code_support"] == 7
        assert card["thumbs"] == ["557"] and card["vehicle_type_conf"] == 0.88

    def test_plates_masked_by_default(self, filled):
        eng, live = filled
        v = page_data.passes_view(eng, live)
        blob = json.dumps(v)
        assert "BQB7404" not in blob and "BQB7401" not in blob
        card = v["cards"][1]
        assert card["plate"] == "BQB•••4" and card["notes"] == ["code: 2nd read"]
        assert card["trailer_plate"] == "—"

    def test_plates_shown_when_asked(self, filled):
        eng, live = filled
        v = page_data.passes_view(eng, live, show_plates=True)
        assert v["cards"][1]["plate"] == "BQB7404"
        assert "plate: also read BQB7401" in v["cards"][1]["notes"]

    def test_json_ready(self, filled):
        eng, live = filled
        json.dumps(page_data.passes_view(eng, live))   # no tuples/datetimes that break json


class TestCameraTiles:
    def test_missing_fresh_and_stale(self, tmp_path):
        (tmp_path / "cam_561.jpg").write_bytes(b"x")
        now = time.time()
        tiles = {t["camera"]: t for t in page_data.camera_tiles(tmp_path, now=now)}
        assert list(tiles) == list(page_data.CAMERA_IDS)
        assert tiles["561"]["has_frame"] and not tiles["561"]["stale"]
        assert not tiles["557"]["has_frame"] and not tiles["557"]["stale"]
        assert page_data.camera_tiles(tmp_path, now=now + 60)[0]["stale"]


@pytest.fixture
def sim_engine():
    eng = make_engine("sqlite:///:memory:")
    init_schema(eng)
    # done at A, now at B, one waiting with a hold note
    e1 = insert_event(eng, plate="WXA1111", arrived_at=100.0)
    update_event_assignment(eng, e1, gate="A", assigned_at=130.0, routing_reason="fastest gate")
    insert_container_reading(eng, event_id=e1, raw_code="TGCU532OO32", recovered_code="TGCU5320032",
                             is_valid=True, validation_status="recovered", recorded_at=101.0)
    complete_event(eng, e1, departed_at=310.0)
    record_throughput_sample(eng, gate_id="A", completed_at=310.0, service_time=180.0)
    e2 = insert_event(eng, plate="WXB2222", arrived_at=400.0)
    update_event_assignment(eng, e2, gate="B", assigned_at=420.0, routing_reason="B free, A busy")
    e3 = insert_event(eng, plate="WXC3333", arrived_at=450.0)
    set_waiting_note(eng, e3, "held: C reserved for light trucks")
    update_sim_clock(eng, 500.0)
    yield eng
    eng.dispose()


class TestGateView:
    def test_not_running_without_clock(self, passes_engine):
        assert page_data.gate_view(passes_engine) == {"running": False}

    def test_queue_gates_and_reads(self, sim_engine, tmp_path):
        (tmp_path / "gate_B.png").write_bytes(b"png")
        v = page_data.gate_view(sim_engine, gate_frame_dir=tmp_path)
        assert v["running"] and v["sim_now"] == 500.0 and v["served_total"] == 1
        assert v["waiting"] == [{"id": 3, "plate": "WXC•••3", "waited_s": 50.0,
                                 "note": "held: C reserved for light trucks"}]
        g = {x["gate"]: x for x in v["gates"]}
        assert not g["A"]["busy"] and g["A"]["served_window"] == 1 and g["A"]["avg_service_s"] == 180.0
        assert g["B"]["busy"] and g["B"]["reason"] == "B free, A busy"
        assert g["B"]["since_s"] == 80.0 and g["B"]["waited_s"] == 20.0 and g["B"]["has_frame"]
        assert not g["C"]["busy"] and not g["C"]["has_frame"] and g["C"]["frame_mtime"] is None
        assert g["B"]["frame_mtime"] == (tmp_path / "gate_B.png").stat().st_mtime
        assert v["avg_wait_s"] == 30.0
        r = v["reads"][0]   # raw OCR and recovered code are reported separately
        assert r["raw"] == "TGCU532OO32" and r["final"] == "TGCU5320032"
        assert r["status"] == "recovered" and r["gate"] == "A"

    def test_history_buckets_by_minutes_ago(self, sim_engine):
        v = page_data.gate_view(sim_engine, history_min=10)
        assert set(v["history"]) == {"A", "B", "C"} and len(v["history"]["A"]) == 10
        assert sum(v["history"]["A"]) == 1 and sum(v["history"]["B"]) == 0

    def test_window_excludes_old_throughput(self, sim_engine):
        v = page_data.gate_view(sim_engine, window_s=60)
        assert {x["gate"]: x["served_window"] for x in v["gates"]}["A"] == 0

    def test_plates_masked_and_json_ready(self, sim_engine):
        blob = json.dumps(page_data.gate_view(sim_engine))
        assert "WXA1111" not in blob and "WXB2222" not in blob and "WXC3333" not in blob
        assert "WXB2222" in json.dumps(page_data.gate_view(sim_engine, show_plates=True))


class TestEvidence:
    def write(self, live, uid, saved):
        folder = live / "evidence"
        folder.mkdir(exist_ok=True)
        (folder / f"{uid}.json").write_text(json.dumps(saved))

    def card(self, filled, show):
        eng, live = filled
        cards = page_data.passes_view(eng, live, show_plates=show, n_cards=5)["cards"]
        return next(c for c in cards if c["uid"] == "a")

    def test_only_pictures_of_values_still_reported(self, filled):
        read = lambda v: {"value": v, "camera": "558", "frames": 4}
        self.write(filled[1], "a", {"code1": read("TGCU5320032"), "code2": read("DROPPED"),
                                    "plate": read("BQB7404")})
        assert [e["slot"] for e in self.card(filled, True)["evidence"]] == ["code1", "plate"]

    def test_plate_pictures_hidden_while_masked(self, filled):
        self.write(filled[1], "a", {"plate": {"value": "BQB7404", "camera": "561", "frames": 4}})
        card = self.card(filled, False)
        assert card["evidence"] == [] and "BQB7404" not in json.dumps(card)

    def test_none_or_broken_file(self, filled):
        assert self.card(filled, True)["evidence"] == []
        self.write(filled[1], "a", {})
        (filled[1] / "evidence" / "a.json").write_text("{")
        assert self.card(filled, True)["evidence"] == []
