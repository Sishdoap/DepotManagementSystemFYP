"""Frames from the recorder's hourly files while they are being written (live mode).

Live mode does not open its own connection to the cameras: the NVR may
refuse extra viewers, and the user's snapshot recorder already holds one.
Instead it follows the files scripts/record_streams.py writes
(`<root>/<date>/<HH>00/cam<port>_<date>_<HH-MM-SS>.mkv`), the way
`tail -f` follows a log:

- `GrowingFile` is a read-only, non-seekable file object for PyAV. At the
  end of the data it waits for more instead of reporting end-of-file,
  until `finished()` says the file is complete. Being non-seekable, the
  Matroska demuxer reads it front to back like a network stream and never
  looks for the index that only exists once the file is closed.
- A file is complete when a newer file of the same camera exists: the
  recorder closes a segment before opening the next (src/recording.py),
  so by then every byte is on disk.
- `CameraFollower` walks a camera's files in time order and yields every
  `sample_every`-th decoded frame (20 fps / 5 = the 4 fps the batch
  tracker samples) with a time `t` in seconds since the first file's
  start, continuous across hourly files. The batch pipeline's `t` is the
  frame index / fps within one file; the same is used here within each
  file, plus the file's start offset from its name (1 s resolution — well
  inside the 2 s clock tolerance of event assembly).

Replaying finished recordings (`live=False`) uses the same code path, so
a recorded hour can stand in for the live streams (demo fallback, tests).

When a camera stops delivering (stream down), `stalled` turns true after
`stall_s` without new data, so the caller can stop waiting for that camera.

`skip_s` starts the first file that many seconds in (at the next keyframe,
packets before it are not decoded): live mode starts near "now" instead of
first catching up on the hour so far.

`StreamFollower` is the other source: it reads a camera's RTSP stream
directly (no recorder, nothing written to disk) and yields the same
`SampledFrame`s. Added 2026-11-20 when recording stopped (the disk WSL
lives on hung twice under 24/7 recording). It holds one camera connection
per camera — the NVR has so far accepted it next to the user's snapshot
recorder. Times come from the stream's packet timestamps, anchored to the
wall clock when the connection opened, so cameras share one clock (no
per-recording clock offsets) and decoding delay does not stretch time. On
a dropped connection it reconnects with a back-off; the time jumps over
the gap like a gap between recorded files.
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator, Optional

from .footage import RecordingInfo, VIDEO_SUFFIXES, parse_recording_name


class GrowingFile(io.RawIOBase):
    """A file that may still be growing; reads block until data or `finished()`.

    `stop()` (from another thread) makes the next wait return end-of-file.
    """

    def __init__(self, path, finished: Callable[[], bool], poll_s: float = 0.5,
                 on_wait: Optional[Callable[[float], None]] = None):
        super().__init__()
        self._f = open(path, "rb")
        self._finished = finished
        self._poll_s = poll_s
        self._on_wait = on_wait
        self._stopped = False
        self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def stop(self) -> None:
        self._stopped = True

    def readinto(self, b) -> int:
        waited = 0.0
        while True:
            n = self._f.readinto(b)
            if n:
                self.bytes_read += n
                return n
            if self._stopped:
                return 0
            if self._finished():
                n = self._f.readinto(b)          # anything written just before it was closed
                self.bytes_read += n or 0
                return n or 0
            time.sleep(self._poll_s)
            waited += self._poll_s
            if self._on_wait:
                self._on_wait(waited)

    def close(self) -> None:
        self._f.close()
        super().close()


def camera_files(root, camera: str) -> list[tuple[RecordingInfo, Path]]:
    """Every recording of `camera` under `root` (any depth), oldest first."""
    out = []
    for p in Path(root).rglob(f"cam{camera}_*"):
        info = parse_recording_name(p.name)
        if info and info.camera == camera and p.suffix.lower() in VIDEO_SUFFIXES:
            out.append((info, p))
    return sorted(out, key=lambda ip: ip[0].started_at)


def replay_files(folders) -> dict[str, list[Path]]:
    """{camera: files oldest first} under hour and/or day folders, for a multi-hour replay.

    Unlike src.footage.find_recordings (one file per camera per folder), a
    camera may have several files per folder: the hours of a day folder, or
    two files in one hour after a reconnect. A file listed under two of the
    folders counts once. Gaps between files (PC off) stay gaps: the
    follower's time jumps with the next file's start. Both our own names
    (cam558_…mkv) and the collaborator's VLC names (the 12 Aug hour) count.
    """
    found: dict[str, dict[Path, RecordingInfo]] = {}
    for folder in folders:
        for p in Path(folder).expanduser().rglob("*"):
            if p.suffix.lower() not in VIDEO_SUFFIXES or not p.is_file():
                continue
            info = parse_recording_name(p.name)
            if info:
                found.setdefault(info.camera, {})[p.resolve()] = info
    return {cam: [p for p, _ in sorted(ps.items(), key=lambda pi: pi[1].started_at)]
            for cam, ps in sorted(found.items())}


@dataclass
class SampledFrame:
    camera: str
    t: float                      # seconds since the follower's reference start
    frame: int                    # running frame index across files
    image: object                 # BGR numpy array
    file: Path


class CameraFollower:
    """Sampled frames of one camera, across its files, as they are written."""

    def __init__(self, root, camera: str, *, live: bool = True, sample_every: int = 5,
                 fps: float = 20.0, start_after: Optional[datetime] = None,
                 files: Optional[list[Path]] = None, poll_s: float = 0.5, stall_s: float = 30.0,
                 decode_threads: int = 4, skip_s: float = 0.0):
        self.root, self.camera, self.live = Path(root), camera, live
        self.skip_s = skip_s
        self.sample_every, self.fps = sample_every, fps
        self.start_after = start_after
        self.files = files
        self.poll_s, self.stall_s = poll_s, stall_s
        self.decode_threads = decode_threads
        self.reference: Optional[RecordingInfo] = None
        self.stalled = False
        self._current: Optional[GrowingFile] = None
        self._stopped = False

    def stop(self) -> None:
        self._stopped = True
        if self._current is not None:
            self._current.stop()

    def _list(self) -> list[tuple[RecordingInfo, Path]]:
        if self.files is not None:
            return sorted(((parse_recording_name(p.name), Path(p)) for p in self.files),
                          key=lambda ip: ip[0].started_at)
        return camera_files(self.root, self.camera)

    def _first(self) -> Optional[tuple[RecordingInfo, Path]]:
        files = self._list()
        if not files:
            return None
        if self.live and self.start_after is None:
            return files[-1]                     # the file being written now
        if self.start_after is not None:
            later = [ip for ip in files if ip[0].started_at >= self.start_after]
            earlier = [ip for ip in files if ip[0].started_at < self.start_after]
            return (earlier[-1] if earlier else None) or (later[0] if later else None)
        return files[0]

    def _newer_exists(self, info: RecordingInfo) -> bool:
        return any(i.started_at > info.started_at for i, _ in self._list())

    def _on_wait(self, waited: float) -> None:
        self.stalled = waited >= self.stall_s

    def frames(self) -> Iterator[SampledFrame]:
        """Yield sampled frames until stopped (live) or the last file ends (replay)."""
        import av

        while not self._stopped:
            first = self._first()
            if first is not None:
                break
            if not self.live:
                return
            time.sleep(self.poll_s)
        else:
            return
        info, path = first
        self.reference = info
        running = 0
        skip_s = self.skip_s                     # first file only
        while not self._stopped:
            finished = (lambda: True) if not self.live else (lambda i=info: self._newer_exists(i))
            gf = GrowingFile(path, finished, poll_s=self.poll_s, on_wait=self._on_wait)
            self._current = gf
            offset = (info.started_at - self.reference.started_at).total_seconds()
            try:
                with av.open(gf, mode="r", format="matroska" if path.suffix == ".mkv" else None) as c:
                    stream = c.streams.video[0]
                    stream.thread_type = "AUTO"
                    stream.codec_context.thread_count = self.decode_threads
                    idx = 0
                    for packet in c.demux(stream):
                        if self._stopped:
                            break
                        if skip_s > 0:
                            # Jump in without decoding: start at the first keyframe
                            # at or after skip_s, numbering frames by their time.
                            ts = packet.pts if packet.pts is not None else packet.dts
                            t_pkt = float(ts * stream.time_base) if ts is not None else 0.0
                            if t_pkt < skip_s or not packet.is_keyframe:
                                continue
                            idx = round(t_pkt * self.fps)
                            running += idx
                            skip_s = 0.0
                        for frame in packet.decode():
                            self.stalled = False
                            if idx % self.sample_every == 0:
                                yield SampledFrame(self.camera, offset + idx / self.fps, running,
                                                   frame.to_ndarray(format="bgr24"), path)
                            idx += 1
                            running += 1
            except (av.error.InvalidDataError, av.error.EOFError):
                pass                              # truncated file (recorder killed): next file
            finally:
                gf.close()
                self._current = None
            # next file of this camera
            while not self._stopped:
                later = [ip for ip in self._list() if ip[0].started_at > info.started_at]
                if later:
                    info, path = later[0]
                    break
                if not self.live:
                    return
                time.sleep(self.poll_s)


class StreamFollower:
    """Sampled frames of one camera straight from its RTSP stream (or any FFmpeg source).

    Same interface as CameraFollower (`frames()`, `reference`, `stalled`,
    `stop()`), so run_live.py treats both alike. `reference.started_at` is
    the wall-clock time the first connection opened; `t` is seconds since
    then. The URL holds the camera login: it is never printed or logged
    (`label` names the source in `SampledFrame.file`).
    """

    def __init__(self, camera: str, source: str, *, sample_every: int = 5, fps: float = 20.0,
                 stall_s: float = 30.0, read_timeout_s: float = 10.0, retry_s: float = 5.0,
                 max_retry_s: float = 60.0, decode_threads: int = 4,
                 clock: Callable[[], datetime] = datetime.now,
                 opener: Optional[Callable] = None, sleep: Callable[[float], None] = time.sleep):
        self.camera, self.source = camera, source
        self.sample_every, self.fps = sample_every, fps
        self.stall_s, self.read_timeout_s = stall_s, read_timeout_s
        self.retry_s, self.max_retry_s = retry_s, max_retry_s
        self.decode_threads = decode_threads
        self.clock, self.sleep = clock, sleep
        self._opener = opener
        self.reference: Optional[RecordingInfo] = None
        self.stalled = False
        self.reconnects = 0
        self.last_error: Optional[str] = None     # exception type only (messages may hold the URL)
        self._stopped = False
        self.label = Path(f"stream-{camera}")

    def stop(self) -> None:
        self._stopped = True

    def _open(self):
        if self._opener is not None:
            return self._opener(self.source)
        import av
        options = {}
        if self.source.startswith("rtsp://"):
            options = {"rtsp_transport": "tcp", "timeout": str(int(self.read_timeout_s * 1e6))}
        return av.open(self.source, options=options, timeout=self.read_timeout_s)

    def frames(self) -> Iterator[SampledFrame]:
        """Yield sampled frames until stopped, reconnecting when the stream drops."""
        running = 0
        wait = self.retry_s
        last_frame = self.clock()
        while not self._stopped:
            try:
                container = self._open()
            except Exception as e:                    # noqa: BLE001 — any open failure: retry
                self.last_error = type(e).__name__
                self.stalled = (self.clock() - last_frame).total_seconds() >= self.stall_s
                self.sleep(wait)
                wait = min(self.max_retry_s, wait * 2)
                continue
            opened = self.clock()
            if self.reference is None:
                self.reference = RecordingInfo(self.camera, opened)
            base = (opened - self.reference.started_at).total_seconds()
            try:
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                stream.codec_context.thread_count = self.decode_threads
                pts0, idx = None, 0
                for packet in container.demux(stream):
                    if self._stopped:
                        break
                    for frame in packet.decode():
                        ts = frame.pts if frame.pts is not None else packet.dts
                        if ts is not None and pts0 is None:
                            pts0 = ts
                        rel = (float((ts - pts0) * stream.time_base)
                               if ts is not None and pts0 is not None else idx / self.fps)
                        self.stalled = False
                        last_frame = self.clock()
                        wait = self.retry_s
                        if idx % self.sample_every == 0:
                            yield SampledFrame(self.camera, base + rel, running,
                                               frame.to_ndarray(format="bgr24"), self.label)
                        idx += 1
                        running += 1
            except Exception as e:                    # noqa: BLE001 — dropped stream: reconnect
                self.last_error = type(e).__name__
            finally:
                container.close()
            if not self._stopped:
                self.reconnects += 1
                self.stalled = (self.clock() - last_frame).total_seconds() >= self.stall_s
                self.sleep(wait)
                wait = min(self.max_retry_s, wait * 2)


class FrameMerger:
    """Takes the next frames of several cameras in video-time order.

    The main loop used to take one frame per camera per turn, which keeps the
    cameras together only while all are sampled at the same rate: a camera at
    10 fps would fall behind the others by 1.5 s every second of a replay.
    Here the earliest waiting frame goes first, together with the frames of
    other cameras less than half a 4 fps step (0.125 s) later, so cameras at
    one rate still go through the detector as one batch.

    Replaying, every open camera must have a frame waiting before one is
    taken. Live, a camera without a frame is not waited for (it may have
    stalled), so frames already here are never held up.
    """

    def __init__(self, queues: dict, done, *, wait_for_all: bool, window_s: float = 0.125):
        self.queues, self.done = queues, done
        self.wait_for_all, self.window_s = wait_for_all, window_s
        self.open = set(queues)
        self.heads: dict[str, SampledFrame] = {}

    def drop(self, camera: str) -> None:
        self.open.discard(camera)
        self.heads.pop(camera, None)

    def next_batch(self, timeout_s: float = 0.02) -> list[SampledFrame]:
        """At most one frame per camera; [] if none is ready within about `timeout_s`."""
        import queue

        deadline = time.monotonic() + timeout_s
        while True:
            for cam in sorted(self.open - set(self.heads)):
                try:
                    sf = self.queues[cam].get_nowait()
                except queue.Empty:
                    continue
                if sf is self.done:
                    self.open.discard(cam)
                else:
                    self.heads[cam] = sf
            if self.heads and (not self.wait_for_all or self.open <= set(self.heads)):
                break
            if not self.open or time.monotonic() >= deadline:
                return []
            time.sleep(0.002)
        limit = min(sf.t for sf in self.heads.values()) + self.window_s
        return [self.heads.pop(c) for c in sorted(self.heads) if self.heads[c].t < limit]

    @property
    def finished(self) -> bool:
        return not self.open and not self.heads
