"""Tests for reading events from spooled crops (backend/text_reading/truck_reads.py), with a fake OCR."""

import os
import sys
import types

import numpy as np
import pytest

from backend.text_reading.truck_reads import (EventReads, ReadCache, fuse_event, read_crop,
                                              read_event)
from backend.text_reading.ocr_service import OcrService
from backend.text_reading.crops import SpooledCrop, select_frames
from backend.text_reading.text_reader import TextBox, TextReader, start_paddle_ocr

CODE = "EMCU6461774"          # valid check digit


class FakeReader(TextReader):
    """Reads a code on landscape images only (rotation 0/180), plus a plate low in the box."""

    def __init__(self):
        self.calls = 0

    def read(self, image_rgb):
        self.calls += 1
        h, w = image_rgb.shape[:2]
        if w < h:
            return []
        return [TextBox("EMCU", 0.9, ((10, 10), (60, 10), (60, 20), (10, 20))),
                TextBox("646177 4", 0.9, ((70, 10), (150, 10), (150, 20), (70, 20))),
                TextBox("22G1", 0.8, ((10, 25), (50, 25), (50, 35), (10, 35))),
                # plate in the lower part of the truck box (fleet numbers sit high)
                TextBox("BQB 7404", 0.95, ((400, 250), (560, 250), (560, 280), (400, 280)))]


def crop(camera="557", frame=0, t=0.0, size=(1000, 300), track=1):
    w, h = size
    return SpooledCrop(camera, track, frame, t, (10.0, 10.0, 10.0 + w, 10.0 + h),
                       (0, 0), f"/x/{camera}_{frame}.jpg")


def img(_path=None):
    return np.zeros((330, 1100, 3), dtype=np.uint8)   # box 1000x300 + padding


ROLES = {"561": "cab", "557": "side", "558": "codes", "559": "backup", "556": "ignore"}


def test_select_frames_evenly_spaced_and_keeps_ends():
    cs = [crop(frame=i, t=i) for i in range(10)]
    sel = select_frames(cs, 4)
    assert [c.frame for c in sel] == [0, 3, 6, 9]
    assert select_frames(cs, None) == cs
    assert select_frames(cs, 20) == cs
    assert [c.frame for c in select_frames(cs, 1)] == [5]
    assert select_frames(cs, 0) == []


def test_read_crop_codes_and_plates_share_rotation_zero():
    reader = FakeReader()
    frs, prs = read_crop(reader, img(), crop(), codes=True, plates=True)
    assert reader.calls == 4                                    # one OCR call per rotation
    assert [f.rotation for f in frs] == [0, 90, 180, 270]
    assert frs[0].code == CODE and frs[0].status == "verified" and frs[0].size_type == "22G1"
    assert frs[1].code is None                                  # portrait: nothing read
    assert [p.plate for p in prs] == ["BQB7404"]


def test_read_crop_plate_only_camera_reads_once():
    reader = FakeReader()
    frs, prs = read_crop(reader, img(), crop("561"), codes=False, plates=True)
    assert reader.calls == 1 and frs == [] and len(prs) == 1


def test_read_event_roles_size_and_budget():
    crops = ([crop("557", i, i) for i in range(30)]               # side: codes + plates
             + [crop("561", i, i) for i in range(3)]              # cab: plates only
             + [crop("559", 0, 0, size=(400, 200))]               # too small
             + [crop("556", 0, 0)])                               # ignored camera
    reader = FakeReader()
    out = read_event(reader, crops, ROLES, max_frames_per_camera=5, load=img)
    assert out.frames_read == 5 + 3
    assert {cam for cam, _ in out.code_reads} == {"557"}
    assert reader.calls == 5 * 4 + 3
    code, vehicle, trailer = fuse_event(out)
    assert code.code == CODE and code.support == 5
    assert vehicle.plate == "BQB7404" and vehicle.support == 8
    assert trailer.plate is None


def test_fuse_event_empty():
    code, vehicle, trailer = fuse_event(EventReads())
    assert code.code is None and vehicle.plate is None and trailer.plate is None


def test_unreadable_crop_is_skipped():
    out = read_event(FakeReader(), [crop()], ROLES, load=lambda p: None)
    assert out.frames_read == 0 and out.code_reads == {}


def test_ocr_service_reads_ahead_and_final_result_is_unchanged():
    from backend.records.pass_recorder import OcrJob
    early = [crop("557", i, i) for i in range(4)] + [crop("561", 0, 0)]
    late = early + [crop("557", i, i) for i in range(4, 8)]
    svc = OcrService(FakeReader(), ROLES, max_frames_per_camera=5, load=img)
    svc.add_prefetch("u1", early)
    while not svc.idle:                                  # the truck is still assembling
        assert svc.step() is None
    assert svc.prefetched == 5 and len(svc.cache) == 5
    svc.reader.calls = 0
    svc.add_final(OcrJob("u1", late))
    job, reads, err = svc.step()
    # budget 5 of 8 on 557 (evenly spaced: 0, 2, 4, 5, 7): 0 and 2 come from the cache
    assert err is None and job.pass_uid == "u1" and reads.from_cache == 3   # 557 x2 + 561
    assert svc.reader.calls == 3 * 4                                        # three new side crops
    fresh = read_event(FakeReader(), late, ROLES, max_frames_per_camera=5, load=img)
    assert reads.code_reads == fresh.code_reads and reads.plate_reads == fresh.plate_reads
    assert reads.frames_read == fresh.frames_read
    assert len(svc.cache) == 0                                              # dropped with the job


def test_ocr_service_final_jobs_first_and_newer_prefetch_replaces_older():
    from backend.records.pass_recorder import OcrJob
    svc = OcrService(FakeReader(), ROLES, load=img)
    svc.add_prefetch("a", [crop("557", 0, 0), crop("557", 1, 1)])
    svc.add_prefetch("b", [crop("558", 0, 0)])
    svc.add_final(OcrJob("c", [crop("561", 0, 0)]))
    assert svc.step()[0].pass_uid == "c"                 # final before any prefetch
    svc.add_prefetch("a", [crop("557", 0, 0)])           # re-assembled: smaller plan, now last
    assert list(svc.todo) == ["b", "a"] and len(svc.todo["a"]) == 1
    svc.add_final(OcrJob("b", [crop("558", 0, 0)]))
    assert "b" not in svc.todo                           # its final job reads it
    svc.step()                                           # final b
    assert not svc.idle and svc.step() is None and svc.idle


def test_plate_cameras_limit_plates_not_codes():
    crops = [crop("557", i, i) for i in range(3)] + [crop("561", i, i) for i in range(3)]
    out = read_event(FakeReader(), crops, ROLES, load=img, plate_cameras={"561"})
    assert {r.camera for r in out.plate_reads} == {"561"}             # 557 plates not read
    assert {cam for cam, _ in out.code_reads} == {"557"}               # 557 codes still read
    only_557 = read_event(FakeReader(), crops, ROLES, load=img, plate_cameras={"557"})
    assert {r.camera for r in only_557.plate_reads} == {"557"}
    assert only_557.frames_read == 3                                    # 561 crops not read at all


def test_read_cache_keeps_the_newest():
    c = ReadCache(max_items=2)
    for p in "abc":
        c.put(p, ([], []))
    assert "a" not in c and "b" in c and "c" in c
    c.drop(["b", "zzz"])
    assert len(c) == 1


class TestPaddleStart:
    """`start_paddle_ocr` passes the detection-size and GPU-memory caps through.

    A fake `paddleocr` module stands in for the real one, so the test
    checks the settings without loading Paddle or a GPU.
    """

    @pytest.fixture
    def fake_paddleocr(self, monkeypatch):
        calls = []
        module = types.ModuleType("paddleocr")
        module.PaddleOCR = lambda **kwargs: calls.append(kwargs) or "paddle"
        monkeypatch.setitem(sys.modules, "paddleocr", module)
        # setenv first so teardown restores the variable the code under test sets.
        monkeypatch.setenv("FLAGS_gpu_memory_limit_mb", "unset")
        monkeypatch.delenv("FLAGS_gpu_memory_limit_mb")
        return calls

    def test_defaults_leave_full_resolution(self, fake_paddleocr):
        assert start_paddle_ocr(use_gpu=False) == "paddle"
        kwargs = fake_paddleocr[0]
        assert kwargs["device"] == "cpu"
        assert "text_det_limit_side_len" not in kwargs
        assert "FLAGS_gpu_memory_limit_mb" not in os.environ

    def test_caps_are_applied(self, fake_paddleocr, monkeypatch):
        monkeypatch.delitem(sys.modules, "paddle", raising=False)
        start_paddle_ocr(use_gpu=True, det_max_side=1920, gpu_mem_mb=4096)
        kwargs = fake_paddleocr[0]
        assert kwargs["device"] == "gpu"
        assert kwargs["text_det_limit_type"] == "max"
        assert kwargs["text_det_limit_side_len"] == 1920
        assert os.environ["FLAGS_gpu_memory_limit_mb"] == "4096"

    def test_warns_when_paddle_already_imported(self, fake_paddleocr, monkeypatch):
        monkeypatch.setitem(sys.modules, "paddle", types.ModuleType("paddle"))
        with pytest.warns(UserWarning, match="gpu_mem_mb not applied"):
            start_paddle_ocr(use_gpu=True, gpu_mem_mb=4096)
