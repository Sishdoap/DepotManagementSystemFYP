"""Serve the HTML/CSS web UI (FR8) on http://127.0.0.1:8510 (this machine only).

Shows what the live pipeline and the gate simulator write, in one place:
Overview, Cameras, Trucks, Gates and About pages (web/). Read-only: it
never writes to either database or connects to the cameras.

Run alongside whichever of these you want to see:
    python scripts/run_live.py                 # depot cameras (or --replay <hour folder> --speed 1)
    python scripts/run_realtime_sim.py         # simulated gates A/B/C
    python scripts/serve_ui.py                 # then open http://127.0.0.1:8510

Plates are masked unless --show-plates is given (keep it off for
screenshots in the report). The Streamlit dashboards (depot_dashboard.py,
dashboard.py) still work as before.
"""

import argparse
import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.ui_server import UIConfig, make_server


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--passes-db", default="depot_passes.db", help="live pipeline database (SQLite file)")
    p.add_argument("--sim-db", default="depot_live.db", help="gate simulator database (SQLite file)")
    p.add_argument("--live-dir", default="frames/live", help="pipeline status, previews and thumbnails")
    p.add_argument("--gate-frames", default="frames", help="simulated gate frames (gate_A.png ...)")
    p.add_argument("--port", type=int, default=8510)
    p.add_argument("--show-plates", action="store_true", help="show plates unmasked (personal data)")
    p.add_argument("--live-video-port", type=int, default=None,
                   help="port of scripts/serve_live_video.py; adds live video to the Cameras page")
    args = p.parse_args()

    cfg = UIConfig(web_dir=root_dir / "web", live_dir=Path(args.live_dir),
                   gate_frame_dir=Path(args.gate_frames), passes_db=Path(args.passes_db),
                   sim_db=Path(args.sim_db), show_plates=args.show_plates,
                   live_video_port=args.live_video_port)
    server = make_server(cfg, port=args.port)
    print(f"Depot UI on http://127.0.0.1:{server.server_port}  "
          f"(passes: {args.passes_db}, simulator: {args.sim_db}, plates "
          f"{'SHOWN' if args.show_plates else 'masked'}). Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        cfg.close()


if __name__ == "__main__":
    main()
