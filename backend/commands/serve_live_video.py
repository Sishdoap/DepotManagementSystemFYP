"""Live camera video for the web UI's Cameras page (this machine only).

Starts MediaMTX, which passes the depot cameras' smaller streams to the browser
(settings and reasons: backend/cameras/live_video.py). Camera links come from .env; the
login is never printed or written to disk.

    python -m backend.commands.serve_live_video --mediamtx ~/tools/mediamtx_v1.23.0/mediamtx
    python -m backend.commands.serve_ui --live-video-port 8889

MediaMTX is not part of this repository: download it from
https://github.com/bluenviron/mediamtx/releases (v1.23.0 was used).
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from backend.cameras.live_video import (DEFAULT_MEDIA_PORT, DEFAULT_PORT, mediamtx_settings,
                                        source_env)
from backend.cameras.recording import load_stream_urls, mask_url
from backend.api.page_data import CAMERA_IDS

root_dir = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mediamtx", required=True, help="path of the MediaMTX program")
    p.add_argument("--env", default=str(root_dir / ".env"), help="file with RTSP_CAM_<n>=rtsp://... lines")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--media-port", type=int, default=DEFAULT_MEDIA_PORT)
    p.add_argument("--ui-port", type=int, default=8510, help="port of backend/commands/serve_ui.py")
    args = p.parse_args()

    urls = {c: u for c, u in load_stream_urls(args.env).items() if c in CAMERA_IDS}
    if not urls:
        sys.exit(f"No camera links in {args.env}")
    settings = mediamtx_settings(urls, ui_port=args.ui_port, port=args.port, media_port=args.media_port)
    with tempfile.TemporaryDirectory(prefix="depot_video_") as tmp:
        conf = Path(tmp) / "mediamtx.yml"
        conf.write_text(json.dumps(settings, indent=2))          # JSON is valid YAML
        proc = subprocess.Popen([str(Path(args.mediamtx).expanduser()), str(conf)], cwd=tmp,
                                env={**os.environ, **source_env(urls)}, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for s in (signal.SIGINT, signal.SIGTERM):
            signal.signal(s, lambda *_: proc.terminate())
        print(f"Live video for cameras {', '.join(sorted(urls))} on 127.0.0.1:{args.port}", flush=True)
        for line in proc.stdout:
            print(mask_url(line), end="", flush=True)
        return proc.wait()


if __name__ == "__main__":
    sys.exit(main())
