"""Settings for the live camera video on the Cameras page (FR8).

The page's normal pictures come from the recognition pipeline: stills with the
tracked vehicles boxed. Smooth video comes straight from the cameras through
MediaMTX (github.com/bluenviron/mediamtx), a separate program that passes a
camera's stream to the browser over WebRTC. backend/commands/serve_live_video.py starts
it with the settings built here; the recognition pipeline is not involved.

Design decisions:

  * The cameras' smaller stream (Hikvision channel 102, 1920x536 at 20 fps) is
    passed on as it is: no re-encoding, so almost no load on the PC. Four of
    the six cameras send H.264 and two H.265; the browser must support both.
  * The stream links hold the camera login. They go to MediaMTX as environment
    variables (`source_env`), never in its settings file, on its command line,
    or in anything sent to the page. The page only knows names like "cam561".
  * Everything listens on 127.0.0.1, and viewers may only read. Media goes over
    TCP because WSL forwards only TCP from Windows' localhost.
  * A camera is connected only while somebody is watching it (sourceOnDemand).
"""

from __future__ import annotations

import re

DEFAULT_PORT = 8889          # WebRTC handshake (HTTP)
DEFAULT_MEDIA_PORT = 8189    # WebRTC media (ICE over TCP)
OFF = ("rtsp", "rtmp", "hls", "srt", "moq", "api", "metrics", "pprof", "playback")


def substream_url(url: str) -> str:
    """The camera's smaller stream: /Streaming/Channels/101 -> 102. Other links are kept."""
    return re.sub(r"(/channels/\d+)01(?=$|[/?])", r"\g<1>02", url, flags=re.IGNORECASE)


def path_name(camera: str) -> str:
    return f"cam{camera}"


def source_env(urls: dict[str, str]) -> dict[str, str]:
    """Environment variables giving MediaMTX each camera's link (contains the login)."""
    return {f"MTX_PATHS_{path_name(c).upper()}_SOURCE": substream_url(u) for c, u in urls.items()}


def mediamtx_settings(cameras, *, ui_port: int = 8510, port: int = DEFAULT_PORT,
                      media_port: int = DEFAULT_MEDIA_PORT) -> dict:
    """MediaMTX settings without any camera link, so the file is safe to keep."""
    return {
        "logLevel": "info", "logDestinations": ["stdout"],
        **{name: False for name in OFF},
        "authInternalUsers": [{"user": "any", "pass": "", "ips": ["127.0.0.1", "::1"],
                               "permissions": [{"action": "read", "path": ""}]}],
        "webrtc": True,
        "webrtcAddress": f"127.0.0.1:{port}",
        "webrtcAllowOrigins": [f"http://{h}:{ui_port}" for h in ("127.0.0.1", "localhost")],
        "webrtcLocalUDPAddress": "",
        "webrtcLocalTCPAddress": f"127.0.0.1:{media_port}",
        "webrtcIPsFromInterfaces": False,
        "webrtcAdditionalHosts": ["127.0.0.1"],
        "paths": {path_name(c): {"sourceOnDemand": True, "rtspTransport": "tcp"} for c in cameras},
    }
