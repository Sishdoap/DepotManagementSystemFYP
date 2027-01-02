"""Tests for src/live_video.py: smaller stream, login kept out of the settings, local only."""

import json
import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.live_video import mediamtx_settings, source_env, substream_url

URLS = {"561": "rtsp://user:s3cret@10.0.0.9:561/Streaming/Channels/101"}


def test_substream_url():
    assert substream_url(URLS["561"]).endswith(":561/Streaming/Channels/102")
    assert substream_url("rtsp://h:1/Streaming/channels/1201?x=1").endswith("/channels/1202?x=1")
    assert substream_url("rtsp://h:1/other/101") == "rtsp://h:1/other/101"


def test_login_only_in_environment():
    env = source_env(URLS)
    assert env == {"MTX_PATHS_CAM561_SOURCE": "rtsp://user:s3cret@10.0.0.9:561/Streaming/Channels/102"}
    text = json.dumps(mediamtx_settings(URLS))
    assert "s3cret" not in text and "10.0.0.9" not in text and "rtsp://" not in text


def test_local_and_read_only():
    s = mediamtx_settings(URLS, ui_port=8510, port=8889, media_port=8189)
    assert s["webrtcAddress"] == "127.0.0.1:8889" and s["webrtcLocalTCPAddress"] == "127.0.0.1:8189"
    assert s["webrtcLocalUDPAddress"] == "" and s["webrtcIPsFromInterfaces"] is False
    assert s["webrtcAllowOrigins"] == ["http://127.0.0.1:8510", "http://localhost:8510"]
    assert [p["action"] for u in s["authInternalUsers"] for p in u["permissions"]] == ["read"]
    assert not any(s[k] for k in ("rtsp", "rtmp", "hls", "srt", "moq", "api", "playback"))
    assert s["paths"] == {"cam561": {"sourceOnDemand": True, "rtspTransport": "tcp"}}
