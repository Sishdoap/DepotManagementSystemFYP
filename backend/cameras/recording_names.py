"""Recording files: camera and start time from the file name, and video time to clock time.

The footage is a set of simultaneous recordings, one file per camera. Two
naming schemes exist:

    vlc-record-2026-08-12-09h15m42s-rtsp___175.138.143.18_558_Streaming_Channels_101-.mp4
        the 12 Aug hour, recorded by the collaborator with VLC; the number
        before "_Streaming" is the camera's RTSP port
    cam558_2026-11-13_09-00-02.mkv
        our own recordings of the live streams (backend/commands/record_streams.py),
        one folder per hour

Either way the date/time in the name is when the recording started and the
RTSP port is used as the camera id.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

_VLC_NAME_RE = re.compile(
    r"vlc-record-(\d{4})-(\d{2})-(\d{2})-(\d{2})h(\d{2})m(\d{2})s-rtsp_+[\d.]+_(\d+)_"
)
_CAM_NAME_RE = re.compile(r"^cam(\d+)_(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})\.\w+$")
VIDEO_SUFFIXES = (".mp4", ".mkv")


@dataclass(frozen=True)
class RecordingInfo:
    """Camera id and recording start time parsed from a recording filename."""
    camera: str               # RTSP port, e.g. "558"
    started_at: datetime      # wall-clock time of the first frame


def parse_recording_name(name: str) -> Optional[RecordingInfo]:
    """Parse a VLC or own recording filename; None if it matches neither."""
    name = Path(name).name
    if m := _VLC_NAME_RE.search(name):
        y, mo, d, h, mi, s, port = m.groups()
    elif m := _CAM_NAME_RE.match(name):
        port, y, mo, d, h, mi, s = m.groups()
    else:
        return None
    return RecordingInfo(port, datetime(int(y), int(mo), int(d), int(h), int(mi), int(s)))


def wall_clock(info: RecordingInfo, seconds: float, offset_seconds: float = 0.0) -> datetime:
    """Wall-clock time of a moment `seconds` into the recording.

    `offset_seconds` corrects the filename start time (when VLC began
    recording) to the time actually shown in the video; see
    CameraConfig.clock_offsets.
    """
    return info.started_at + timedelta(seconds=seconds + offset_seconds)
