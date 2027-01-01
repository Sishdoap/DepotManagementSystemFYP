"""Tests for src/visit_lookup.py, its view, its endpoint and the demo builder."""

import http.client
import json
import sys
from pathlib import Path

import pytest

root_dir = Path(__file__).resolve().parent.parent
for p in (root_dir, root_dir / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src import ui_data
from src.db import init_schema, list_passes, make_engine, upsert_pass
from src.visit_lookup import (ExactMatcher, clean_plate, make_query, query_warnings, rank_visits,
                              split_codes)

from test_ui_data import T0, filled, passes_engine, profile  # noqa: F401 (fixtures)
from test_ui_server import site  # noqa: F401 (fixture)

A, B = "TGCU5320032", "CSNU1740176"      # both pass the check digit
PLATE = profile("x", 0).plate     # the shared fixture's plate


def visit(uid, t=0.0, codes=(), plate=None, trailer=None):
    return {"pass_uid": uid, "entry_time": t, "codes": codes, "plate": plate, "trailer_plate": trailer}


def uids(found):
    return [m.visit["pass_uid"] for m in found]


class TestQuery:
    @pytest.mark.parametrize("text,codes", [
        ("tgcu 532003 2", (A,)), (f"{A}, {B}", (A, B)), (f"{A} {B}", (A, B)),
        (f"{A}+{A}", (A,)), ("  ", ()), (None, ()), ("TGCU532", ("TGCU532",)),
    ])
    def test_codes_as_people_type_them(self, text, codes):
        assert split_codes(text) == codes

    def test_trailer_prefix_and_spaces_ignored(self):
        assert clean_plate("T/BB 1234") == clean_plate("bb1234") == "BB1234"
        assert clean_plate("TBB1234") == "TBB1234"      # a plate that starts with T is kept

    def test_refused(self):
        with pytest.raises(ValueError, match="at most 2"):
            make_query(f"{A},{B},MSKU5604966")
        with pytest.raises(ValueError, match="before"):
            make_query(A, start=10, end=5)

    def test_warns_about_a_wrong_check_digit(self):
        assert query_warnings(make_query(A)) == []
        assert "check digit" in query_warnings(make_query("TGCU5320033"))[0]


class TestRanking:
    def test_more_agreeing_numbers_first(self):
        vs = [visit("plate_only", 1, plate="ABC1234"), visit("all", 2, (A,), "ABC1234", "T/BB1234"),
              visit("none", 3, (B,), "XYZ9999")]
        found = rank_visits(make_query(A, "abc 1234", "BB1234"), vs)
        assert uids(found) == ["all", "plate_only"]
        assert found[0].n_matched == 3 and not found[0].possible_only
        assert [m.result for m in found[1].matches] == ["not_read", "exact", "not_read"]

    def test_found_by_one_number_when_the_others_were_misread(self):
        m, = rank_visits(make_query(A, "ABC1234", "BB1234"), [visit("v", 1, (B,), "QQQ1111", "T/BB1234")])
        assert [x.result for x in m.matches] == ["differs", "differs", "exact"]

    def test_near_match_counts_less_and_is_only_possible(self):
        vs = [visit("near", 9, ("TGCU5320082",)), visit("exact", 1, (A,))]
        near = rank_visits(make_query(A), vs)
        assert uids(near) == ["exact", "near"] and near[1].possible_only and near[1].matches[0].edits == 1
        assert uids(rank_visits(make_query(A), vs, ExactMatcher())) == ["exact"]

    def test_limits_of_a_near_match(self):
        assert not rank_visits(make_query(A), [visit("v", 1, ("TGCU5321132"[:8] + "999",))])
        assert not rank_visits(make_query(plate="ABC1234"), [visit("v", 1, plate="ABD1235")])
        assert not rank_visits(make_query(plate="AB12"), [visit("v", 1, plate="AB13")])   # too short

    def test_plate_kinds_are_not_mixed(self):
        assert not rank_visits(make_query(plate="BB1234"), [visit("v", 1, trailer="T/BB1234")])

    def test_two_containers_each_need_their_own(self):
        both, one = visit("both", 1, (B, A)), visit("one", 2, (A,))
        found = rank_visits(make_query(f"{A},{B}"), [one, both])
        assert uids(found) == ["both", "one"] and [m.n_matched for m in found] == [2, 1]
        assert [x.result for x in found[1].matches] == ["exact", "not_read"]
        close = "TGCU5320048"                    # near A: one stored code cannot answer for both
        m, = rank_visits(make_query(f"{A},{close}"), [one])
        assert [x.result for x in m.matches] == ["exact", "not_read"]

    def test_returning_truck_newest_or_closest_first(self):
        vs = [visit("mon", 100, plate="ABC1234"), visit("tue", 200, plate="ABC1234"),
              visit("wed", 300, plate="ABC1234")]
        assert uids(rank_visits(make_query(plate="ABC1234"), vs)) == ["wed", "tue", "mon"]
        assert uids(rank_visits(make_query(plate="ABC1234", around=110), vs))[0] == "mon"
        assert uids(rank_visits(make_query(plate="ABC1234", start=150, end=250), vs)) == ["tue"]

    def test_period_alone_lists_every_visit(self):
        vs = [visit("a", 100), visit("b", 200, (A,)), visit("c", 900)]
        found = rank_visits(make_query(start=0, end=300, around=190), vs)
        assert uids(found) == ["b", "a"] and not found[0].possible_only
        assert rank_visits(make_query(), vs) == []


class TestView:
    def test_finals_only_masked_and_limited(self, filled):
        eng, live = filled
        v = ui_data.lookup_view(eng, live, make_query(A, PLATE))
        assert v["searched"] == 2 and v["total"] == 2 and v["by_number"]
        first = v["results"][0]
        assert first["card"]["uid"] == "a" and first["card"]["thumbs"] == ["557"]
        assert (first["matched"], first["asked"]) == (2, 2)
        assert first["card"]["plate"] == "BQB•••4"
        assert len(ui_data.lookup_view(eng, live, make_query(A), limit=1)["results"]) == 1

    def test_a_masked_plate_is_not_given_away_by_a_near_match(self, filled):
        eng, live = filled
        assert PLATE not in json.dumps(ui_data.lookup_view(eng, live, make_query(plate="BQB7401")))

    def test_period_reaches_beyond_the_newest_500(self, passes_engine, tmp_path):
        for i in range(505):
            upsert_pass(passes_engine, profile(f"p{i:03d}", i), status="final", source="live")
        t = T0.timestamp()
        v = ui_data.lookup_view(passes_engine, tmp_path, make_query(start=t, end=t + 60))
        assert [r["card"]["uid"] for r in v["results"]] == ["p001", "p000"]
        assert len(list_passes(passes_engine, limit=None)) == 505


def post(port, body, path="/api/lookup", ctype="application/json", host=None, method="POST"):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {"Content-Type": ctype, **({"Host": host} if host else {})}
    conn.request(method, path, body=body if isinstance(body, bytes) else json.dumps(body), headers=headers)
    r = conn.getresponse()
    out = r.status, json.loads(r.read())
    conn.close()
    return out


class TestEndpoint:
    def test_finds_a_visit(self, site):
        _, port, _ = site
        status, d = post(port, {"codes": A, "plate": f"{PLATE[:3]} {PLATE[3:]}"})
        assert status == 200 and d["available"] and d["results"][0]["matched"] == 2

    def test_near_can_be_switched_off(self, site):
        _, port, _ = site
        assert post(port, {"plate": "BQB7401"})[1]["total"] == 1
        assert post(port, {"plate": "BQB7401", "near": False})[1]["total"] == 0

    @pytest.mark.parametrize("body", [
        {}, {"codes": " "}, {"codes": 5}, {"start": "today"}, {"start": True}, [1], b"{not json", b"\xff",
        b'{"start": NaN}', {"codes": A, "start": 9, "end": 1},
    ])
    def test_bad_requests(self, site, body):
        _, port, _ = site
        status, d = post(port, body)
        assert status == 400 and d["error"]

    def test_guards(self, site):
        cfg, port, _ = site
        assert post(port, {"codes": A}, host="evil.example")[0] == 403
        assert post(port, {"codes": A}, ctype="text/plain")[0] == 415
        assert post(port, {"codes": "A" * 5000})[0] == 413
        assert post(port, {"codes": A}, path="/api/gates")[0] == 405

    def test_missing_database_is_reported(self, site):
        cfg, port, tmp = site
        cfg.close()
        cfg.passes_db = tmp / "none.db"
        status, d = post(port, {"codes": A})
        assert status == 200 and not d["available"] and "none.db" in d["reason"]


def test_demo_builder_joins_hours_once(tmp_path):
    from build_lookup_demo import copy_passes, copy_pictures
    engines = [make_engine(f"sqlite:///{tmp_path / n}.db") for n in ("h1", "h2", "all")]
    for e in engines:
        init_schema(e)
    upsert_pass(engines[0], profile("a", 0, codes=(A, B)), status="final", source="replay")
    upsert_pass(engines[0], profile("open", 1), status="provisional", source="replay")
    upsert_pass(engines[1], profile("b", 60), status="final", source="replay")
    assert [copy_passes(e, engines[2]) for e in (engines[0], engines[1], engines[0])] == [1, 1, 0]
    got = list_passes(engines[2])
    assert [p["pass_uid"] for p in got] == ["b", "a"] and got[1]["codes"] == (A, B)
    (tmp_path / "live" / "thumbs").mkdir(parents=True)
    (tmp_path / "live" / "thumbs" / "a_557.jpg").write_bytes(b"x")
    assert copy_pictures(tmp_path / "live", tmp_path / "out") == 1
    assert (tmp_path / "out" / "thumbs" / "a_557.jpg").exists()
    for e in engines:
        e.dispose()
