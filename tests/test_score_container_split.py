"""Tests for scripts/score_container_split.py."""

import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
for p in (root_dir, root_dir / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from make_container_label_sheet import by_movement, file_at, page, started_at, view_times
from score_container_split import (PRESENT, SPLIT, adopt, compare, fully_labelled, gives_wrong_code,
                                   hour_set, section)
from src.fusion import FusedRead

A, B, C = "EGSU3416507", "MSKU3398188", "TGCU5320032"


def label(row, codes=""):
    return {"row": row, "container_code": codes, "code_legible": "yes"}


def read(*codes, status="verified"):
    return FusedRead(codes[0], status, codes=tuple(codes)) if codes else FusedRead(None, "failed")


def test_hour_set():
    assert [hour_set(h) for h in ("2026-12-22_0900", "2026-12-22_1500", "2026-12-22_1600")] == \
        ["day", "day", "evening"]


def test_wrong_code_depends_on_the_level():
    assert gives_wrong_code(label("r", A), read(A, B), "raw")
    assert not gives_wrong_code(label("r", f"{A} {B}"), read(A), "raw")
    assert not gives_wrong_code(label("r", A), read(B, status="inferred"), "raw")
    assert gives_wrong_code(label("r", A), read(B, status="inferred"), "inferred")


def test_compare_counts_pairs_and_sizes():
    labels = [label("two", f"{A} {B}"), label("one", C), label("empty")]
    preds = {PRESENT: {"two": read(A), "one": read(C), "empty": read()},
             SPLIT: {"two": read(B, A), "one": read(C), "empty": read()}}
    res = compare(labels, preds, "raw")
    a, b = res["rules"][PRESENT], res["rules"][SPLIT]
    assert (a["correct"], a["partial"], a["scored"]) == (1, 1, 2)
    assert (b["correct"], b["correct2"], b["scored2"], b["correct1"]) == (2, 1, 1, 1)
    assert res["only"][SPLIT] == 1 and res["only"][PRESENT] == 0 and res["p"] == 1.0
    assert adopt(res)


def test_not_adopted_when_it_adds_a_wrong_code():
    labels = [label("two", f"{A} {B}"), label("one", C)]
    preds = {PRESENT: {"two": read(A), "one": read(C)}, SPLIT: {"two": read(A, B), "one": read(C, B)}}
    assert not adopt(compare(labels, preds, "raw"))           # one gained, one lost
    more = labels + [label("two2", f"{A} {B}")]
    preds[PRESENT]["two2"], preds[SPLIT]["two2"] = read(A), read(A, B)
    res = compare(more, preds, "raw")
    assert res["rules"][SPLIT]["correct"] > res["rules"][PRESENT]["correct"] and not adopt(res)


def test_a_code_without_a_container_is_counted():
    res = compare([label("x")], {PRESENT: {"x": read()}, SPLIT: {"x": read(A)}}, "raw")
    assert res["rules"][SPLIT]["code_without_container"] == 1
    assert res["rules"][SPLIT]["wrong_code"] == 1


def test_trucks_with_an_unread_container_are_left_out():
    rows = [dict(label("a", A), containers="1"), dict(label("b", A), containers="2"),
            dict(label("c"), containers="0"), dict(label("d"), containers="1"), dict(label("e"), containers="?")]
    assert [fully_labelled(r) for r in rows] == [True, False, True, False, False]
    preds = {rule: {r["row"]: read(A) if r["row"] in "ab" else read() for r in rows} for rule in (PRESENT, SPLIT)}
    text = "\n".join(section("x", rows, preds))
    assert "5 real vehicles; 3 left out" in text and "1/1" in text


def test_pictures_follow_the_truck_not_the_clock():
    # 20 frames standing still, then 5 moving
    crops = [{"t": i, "box": (0, 0, 100, 100)} for i in range(20)]
    crops += [{"t": 20 + i, "box": (100 * (i + 1), 0, 100 * (i + 2), 100)} for i in range(5)]
    picked = [c["t"] for c in by_movement(crops, 6)]
    assert picked == [0, 20, 21, 22, 23, 24]
    assert len(by_movement(crops[:20], 4)) == 4 and by_movement(crops[:3], 6) == crops[:3]


def test_page_cannot_be_broken_by_its_data():
    html = page([{"row": "r", "notes": "</script><b>"}], {"r": []})
    assert "</script><b>" not in html and "/*DATA*/null" not in html


def test_whole_views_never_come_before_the_entry():
    assert view_times(100.0, 101.0) == [100.0, 105.0, 111.0, 117.0]
    assert view_times(100.0, 200.0) == [100.0, 192.0, 198.0, 204.0, 210.0, 216.0]


def test_the_file_after_a_recorder_restart_is_used():
    a, b = Path("cam557_2026-12-22_18-00-02.mkv"), Path("cam557_2026-12-22_18-07-51.mkv")
    t = started_at(b)
    assert [file_at([a, b], x) for x in (t - 500, t - 1, t, t + 60)] == [a, a, b, b]
