"""Per-camera frame rates without changing what the rules mean (FR1, FR4).

Every rule of the pipeline was chosen at 4 sampled frames per second (every
5th frame of the 20 fps streams). On 23 Dec a truck's front plate was
readable on camera 561 for about one second only, so whether two of the 4
frames per second caught it was luck; a faster 561 catches it. But rules
that count frames would become laxer on a faster camera: "read on 2 frames"
would be met by two nearly identical frames 50 ms apart, which repeat the
same misread. So

- counts that stand for a duration are scaled (`scaled_count`): "3
  detections" spans 0.5 s at 4 fps and is 6 detections at 10 fps;
- votes are counted at most once per 0.25 s and value
  (`independent_reads`): two frames confirm each other only when they are
  as far apart as two sampled frames at 4 fps.

A camera at 4 fps or slower keeps every vote, and at exactly 4 fps every
count too, so the default pipeline is unchanged.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Hashable, Iterable, Mapping, Optional, Sequence, TypeVar

BASE_SAMPLE_EVERY = 5      # the rules' own rate: every 5th frame of 20 fps = 4 fps

R = TypeVar("R")           # a reading with .camera and .frame (FrameRead, PlateRead)


def rate_of(sample_every: int) -> float:
    """Sampling rate relative to the rules' 4 fps (2.5 for every 2nd frame)."""
    return BASE_SAMPLE_EVERY / sample_every


def scaled_count(n: int, rate: float) -> int:
    """How many frames at `rate` span the time that `n` frames span at 4 fps."""
    return max(1, round((n - 1) * rate) + 1)


def parse_camera_rates(items: Optional[Sequence[str]], cameras: Iterable[str],
                       default: int = BASE_SAMPLE_EVERY) -> dict[str, int]:
    """{camera: every Nth frame} from "CAM=N" items; the others get `default`."""
    if default < 1:
        raise ValueError("every Nth frame: N must be at least 1")
    out = {c: default for c in cameras}
    for item in items or ():
        cam, sep, n = item.partition("=")
        if not sep or not n.isdigit() or int(n) < 1:
            raise ValueError(f"expected CAMERA=N with N >= 1, got {item!r}")
        if cam not in out:
            raise ValueError(f"unknown camera {cam!r} in {item!r}")
        out[cam] = int(n)
    return out


def vote_gaps(sample_every: Mapping[str, int]) -> dict[str, int]:
    """{camera: smallest distance in frames between two votes}, faster cameras only."""
    return {c: BASE_SAMPLE_EVERY for c, n in sample_every.items() if n < BASE_SAMPLE_EVERY}


def independent_reads(reads: Iterable[R], gaps: Mapping[str, int], *,
                      value: Callable[[R], Hashable], strength: Callable[[R], object]) -> list[R]:
    """At most one reading per camera, value and `gaps[camera]` frames.

    Readings of the same value closer together than the gap form one group,
    counted from the group's first frame; its strongest reading stands for
    it, so a verified read is not lost to a weaker one just before it.
    Cameras without a gap keep every reading.
    """
    reads = list(reads)
    groups: dict[tuple, list[tuple[int, R]]] = defaultdict(list)
    for i, r in enumerate(reads):
        if r.camera in gaps:
            groups[(r.camera, value(r))].append((i, r))
    drop = set()
    for (camera, _), items in groups.items():
        items.sort(key=lambda ir: ir[1].frame)
        start, best = None, None
        for i, r in items:
            if start is None or r.frame - start >= gaps[camera]:
                start, best = r.frame, (i, r)
            elif strength(r) > strength(best[1]):
                drop.add(best[0])
                best = (i, r)
            else:
                drop.add(i)
    return [r for i, r in enumerate(reads) if i not in drop]
