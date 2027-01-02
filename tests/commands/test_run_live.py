"""Tests for the steps of the live run that need no camera, model or GPU."""

import threading
import time
from datetime import datetime
from types import SimpleNamespace

import pytest

from backend.cameras.camera_config import CameraConfig
from backend.cameras.recording_names import RecordingInfo
from backend.commands.run_live import LiveRun, Setup, build_parser, choose_source

SQUARE = ((0, 0), (1000, 0), (1000, 1000), (0, 1000))


class Follower:
    def __init__(self, connected=True):
        self.reference = RecordingInfo("x", datetime(2026, 12, 26, 12)) if connected else None
        self.stalled, self.last_error, self.stopped = False, None, False

    def stop(self):
        self.stopped = True


class Merger:
    finished = False

    def __init__(self, frames=()):
        self.frames, self.dropped = list(frames), []

    def next_batch(self):
        return self.frames

    def drop(self, camera):
        self.dropped.append(camera)


def live_run(followers, *, options=(), frames=(), replay=False, urls=None):
    configs = {c: CameraConfig(c, role="side", lane=SQUARE) for c in followers}
    setup = Setup(list(followers), configs, {c: 5 for c in followers}, replay, "test", {}, urls or {})
    return LiveRun(build_parser().parse_args(list(options)), setup, followers=followers,
                   merger=Merger(frames), tracker=None, classifier=None, make_model=None, spool=None,
                   recorder=SimpleNamespace(pending={}), results=None, stop=threading.Event())


def frame(camera, t):
    return SimpleNamespace(camera=camera, t=t)


def test_no_recordings_is_an_error_message(tmp_path):
    with pytest.raises(SystemExit, match="No recordings under"):
        choose_source(build_parser().parse_args(["--replay", str(tmp_path)]))


def test_frames_after_max_minutes_stop_that_camera():
    followers = {"557": Follower(), "560": Follower()}
    run = live_run(followers, options=["--max-minutes", "1"], frames=[frame("557", 59), frame("560", 61)])
    assert [f.camera for f in run.next_batch()] == ["557"]
    assert followers["560"].stopped and not followers["557"].stopped


def test_assembler_waits_for_every_camera():
    followers = {"557": Follower(), "560": Follower(connected=False)}
    run = live_run(followers, urls={"557": "a", "560": "b"})
    run.prepare_assembler()
    assert run.assembler is None
    followers["560"].reference = followers["557"].reference
    run.prepare_assembler()
    assert set(run.assembler.configs) == {"557", "560"}


def test_camera_that_never_connects_is_given_up():
    followers = {"557": Follower(), "560": Follower(connected=False)}
    run = live_run(followers, urls={"557": "a", "560": "b"})
    run.started = time.time() - run.args.connect_wait_s - 1
    run.prepare_assembler()
    assert run.cameras == ["557"] and run.merger.dropped == ["560"] and followers["560"].stopped
    assert set(run.assembler.configs) == {"557"}


def test_pace_waits_only_when_ahead(monkeypatch):
    slept = []
    monkeypatch.setattr("backend.commands.run_live.time",
                        SimpleNamespace(time=lambda: 100.0, sleep=slept.append))
    run = live_run({"557": Follower()}, options=["--speed", "2"], replay=True)
    run.keep_pace([frame("557", 10.0)])               # first frame sets the start
    run.keep_pace([frame("557", 11.0)])               # 1 s of video = 0.5 s at double speed
    assert slept == [0.5]
