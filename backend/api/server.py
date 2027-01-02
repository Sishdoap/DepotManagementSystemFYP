"""Local web server for the HTML/CSS UI (FR8): static pages + read-only JSON.

Serves frontend/*.html|css|js and a few JSON endpoints built by backend/api/page_data.py,
plus the camera previews, truck thumbnails and simulated-gate frames that
the pipeline and the simulator already write to disk. Start it with
backend/commands/serve_ui.py.

    GET /                       frontend/index.html (also /cameras.html, ...)
    GET /api/passes?cards=N     pipeline status, headline numbers, trucks in
                                view, N profile cards, table of passes
    GET /api/cameras            which camera previews exist and how fresh
    GET /api/gates              simulated gates: queue, occupancy + routing
                                reason, throughput, recent code reads
    GET /api/config             what the server reads (file names only)
    POST /api/lookup            visits matching a container number, plates, a time
    GET /img/cam/<cam>.jpg      latest preview of a depot camera
    GET /img/thumb/<uid>/<cam>.jpg   a truck pass's picture from one camera
    GET /img/gate/<A|B|C>.png   latest simulated gate frame

Design decisions:

  * Python's standard library only (http.server, ThreadingHTTPServer): no
    web framework to install, and the load is a handful of requests every
    two seconds from one browser.
  * Read-only by construction: nothing is ever written, both databases opened with
    backend.database.tables.make_readonly_engine, files served only from fixed folders with
    fixed name patterns (no client-supplied paths are joined blindly;
    resolved paths must stay inside their folder).
  * The lookup is the one POST. It writes nothing either; the numbers travel in
    the request body because plates in a URL would stay in the browser history.
    It must be JSON, which a form on another website cannot send unasked.
  * Local only: backend/commands/serve_ui.py binds 127.0.0.1, and requests whose Host
    header isn't a loopback name are refused (guards against DNS rebinding
    from a web page in the same browser).
  * Plates are masked in backend/api/page_data.py unless the server itself was started
    with show_plates; there is deliberately no URL switch for it, so a page
    or a link can't reveal them.
  * The databases may not exist yet when the server starts (the pipeline
    creates them); each request retries, and the JSON says what is missing
    instead of failing.
  * Strict Content-Security-Policy ('self' only): the pages load nothing
    from the internet, which also keeps the viva demo working offline. With
    live_video_port set they may also reach that port on this machine.
"""

from __future__ import annotations

import json
import math
import mimetypes
import re
import threading
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, unquote, urlsplit

from sqlalchemy.engine import Engine

from backend.api import page_data
from backend.records.page_files import thumbnail_path
from backend.database.tables import make_readonly_engine
from backend.records.visit_lookup import make_query

STATIC_NAME = re.compile(r"^[a-z0-9_-]+\.(html|css|js|svg|ico)$")
PASS_UID = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,63}$")
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
MAX_CARDS = 20
MAX_BODY = 4096

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": ("default-src 'self'; img-src 'self'; style-src 'self'; "
                                "script-src 'self'; connect-src 'self'; frame-ancestors 'none'; "
                                "base-uri 'none'; form-action 'none'"),
}


def security_headers(live_video_port: Optional[int] = None) -> dict[str, str]:
    """SECURITY_HEADERS, letting the pages also reach the local video program if there is one."""
    if live_video_port is None:
        return SECURITY_HEADERS
    video = " ".join(f"http://{h}:{int(live_video_port)}" for h in ("127.0.0.1", "localhost"))
    csp = SECURITY_HEADERS["Content-Security-Policy"].replace("connect-src 'self'", f"connect-src 'self' {video}")
    return {**SECURITY_HEADERS, "Content-Security-Policy": csp}


@dataclass
class UIConfig:
    web_dir: Path
    live_dir: Path
    gate_frame_dir: Path
    passes_db: Path
    sim_db: Path
    show_plates: bool = False
    live_video_port: Optional[int] = None       # backend/commands/serve_live_video.py, if running
    _engines: dict = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def engine(self, which: str) -> Optional[Engine]:
        """Read-only engine for 'passes' or 'sim', or None while the file doesn't exist."""
        with self._lock:
            if which not in self._engines:
                path = self.passes_db if which == "passes" else self.sim_db
                try:
                    self._engines[which] = make_readonly_engine(path)
                except FileNotFoundError:
                    return None
            return self._engines[which]

    def close(self) -> None:
        with self._lock:
            for e in self._engines.values():
                e.dispose()
            self._engines.clear()


def _host_name(host_header: str) -> str:
    h = host_header.strip()
    if h.startswith("["):                       # [::1]:8510
        return h[1:h.find("]")] if "]" in h else h
    return h.rsplit(":", 1)[0] if h.count(":") == 1 else h


def _lookup_query(asked):
    """(LookupQuery, near) from the posted JSON; ValueError with a message for the user."""
    if not isinstance(asked, dict):
        raise ValueError("Bad Request")
    text, times = {}, {}
    for k in ("codes", "plate", "trailer"):
        text[k] = asked.get(k) or ""
        if not isinstance(text[k], str):
            raise ValueError(f"{k} must be text.")
    for k in ("start", "end", "around"):
        v = asked.get(k)
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)):
            raise ValueError(f"{k} must be a time.")
        times[k] = v
    query = make_query(**text, **times)
    if query.empty:
        raise ValueError("Enter a container number, a plate or a date.")
    return query, asked.get("near", True) is not False


def make_handler(cfg: UIConfig) -> type[BaseHTTPRequestHandler]:
    headers = security_headers(cfg.live_video_port)

    class Handler(BaseHTTPRequestHandler):
        server_version = "DepotUI/1.0"
        sys_version = ""

        # -- plumbing ------------------------------------------------------------
        def log_message(self, fmt, *args):      # quiet: only errors reach stderr
            pass

        def _send(self, status: int, body: bytes, ctype: str, head_only: bool = False):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            if not head_only:
                self.wfile.write(body)

        def _json(self, obj, status=200, head_only=False):
            self._send(status, json.dumps(obj).encode(), "application/json; charset=utf-8", head_only)

        def _error(self, status: HTTPStatus, head_only=False):
            self._json({"error": status.phrase}, status=status.value, head_only=head_only)

        def _file(self, path: Path, folder: Path, head_only: bool):
            try:
                path = path.resolve()
                if not path.is_relative_to(folder.resolve()) or not path.is_file():
                    return self._error(HTTPStatus.NOT_FOUND, head_only)
                data = path.read_bytes()
            except OSError:
                return self._error(HTTPStatus.NOT_FOUND, head_only)
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype.endswith("javascript"):
                ctype += "; charset=utf-8"
            self._send(200, data, ctype, head_only)

        # -- methods -------------------------------------------------------------
        def do_GET(self):
            self._route(head_only=False)

        def do_HEAD(self):
            self._route(head_only=True)

        def _refuse(self):
            self._error(HTTPStatus.METHOD_NOT_ALLOWED)

        def do_POST(self):
            if _host_name(self.headers.get("Host", "")) not in LOOPBACK_HOSTS:
                return self._error(HTTPStatus.FORBIDDEN)
            if urlsplit(self.path).path != "/api/lookup":
                return self._refuse()
            if self.headers.get_content_type() != "application/json":
                return self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            try:
                size = int(self.headers.get("Content-Length", ""))
            except ValueError:
                return self._error(HTTPStatus.LENGTH_REQUIRED)
            if not 0 <= size <= MAX_BODY:
                self.close_connection = True          # the body was not read
                return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            try:
                asked = json.loads(self.rfile.read(size))
                query, near = _lookup_query(asked)
            except ValueError as e:                   # includes malformed JSON
                known = not isinstance(e, (json.JSONDecodeError, UnicodeDecodeError))
                return self._json({"error": str(e) if known else "Bad Request"}, status=400)
            try:
                engine = cfg.engine("passes")
                if engine is None:
                    return self._json({"available": False,
                                       "reason": f"no passes database ({cfg.passes_db.name}) yet"})
                return self._json({"available": True, **page_data.lookup_view(
                    engine, cfg.live_dir, query, near=near, show_plates=cfg.show_plates)})
            except Exception as e:                    # never leak a traceback to the page
                self.log_error("error in lookup: %s", type(e).__name__)
                return self._json({"error": "server error", "detail": type(e).__name__}, status=500)

        do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _refuse

        # -- routing -------------------------------------------------------------
        def _route(self, head_only: bool):
            if _host_name(self.headers.get("Host", "")) not in LOOPBACK_HOSTS:
                return self._error(HTTPStatus.FORBIDDEN, head_only)
            url = urlsplit(self.path)
            parts = [unquote(p) for p in url.path.split("/") if p]
            query = parse_qs(url.query)
            try:
                if not parts:
                    return self._file(cfg.web_dir / "index.html", cfg.web_dir, head_only)
                if len(parts) == 1 and STATIC_NAME.match(parts[0]):
                    return self._file(cfg.web_dir / parts[0], cfg.web_dir, head_only)
                if parts[0] == "api" and len(parts) == 2:
                    return self._api(parts[1], query, head_only)
                if parts[0] == "img":
                    return self._image(parts[1:], head_only)
            except Exception as e:                       # never leak a traceback to the page
                self.log_error("error serving %s: %r", self.path, e)
                return self._json({"error": "server error", "detail": type(e).__name__},
                                  status=500, head_only=head_only)
            return self._error(HTTPStatus.NOT_FOUND, head_only)

        def _api(self, name: str, query: dict, head_only: bool):
            if name == "passes":
                engine = cfg.engine("passes")
                if engine is None:
                    return self._json({"available": False,
                                       "reason": f"no passes database ({cfg.passes_db.name}) yet",
                                       "status": page_data.pipeline_status(cfg.live_dir)}, head_only=head_only)
                try:
                    n = int(query.get("cards", ["6"])[0])
                except ValueError:
                    n = 6
                view = page_data.passes_view(engine, cfg.live_dir, show_plates=cfg.show_plates,
                                           n_cards=max(0, min(MAX_CARDS, n)))
                return self._json({"available": True, **view}, head_only=head_only)
            if name == "cameras":
                return self._json({"cameras": page_data.camera_tiles(cfg.live_dir),
                                   "live_video_port": cfg.live_video_port,
                                   "status": page_data.pipeline_status(cfg.live_dir)}, head_only=head_only)
            if name == "gates":
                engine = cfg.engine("sim")
                if engine is None:
                    return self._json({"available": False,
                                       "reason": f"no simulator database ({cfg.sim_db.name}) yet"},
                                      head_only=head_only)
                view = page_data.gate_view(engine, show_plates=cfg.show_plates,
                                         gate_frame_dir=cfg.gate_frame_dir)
                return self._json({"available": True, **view}, head_only=head_only)
            if name == "config":
                return self._json({"passes_db": cfg.passes_db.name, "sim_db": cfg.sim_db.name,
                                   "show_plates": cfg.show_plates,
                                   "cameras": [{"camera": c, "role": r} for c, r in page_data.CAMERAS]},
                                  head_only=head_only)
            return self._error(HTTPStatus.NOT_FOUND, head_only)

        def _image(self, parts: list[str], head_only: bool):
            if len(parts) == 2 and parts[0] == "cam":
                cam = parts[1].removesuffix(".jpg")
                if parts[1].endswith(".jpg") and cam in page_data.CAMERA_IDS:
                    return self._file(cfg.live_dir / f"cam_{cam}.jpg", cfg.live_dir, head_only)
            if len(parts) == 3 and parts[0] == "thumb":
                uid, cam = parts[1], parts[2].removesuffix(".jpg")
                if parts[2].endswith(".jpg") and cam in page_data.CAMERA_IDS and PASS_UID.match(uid):
                    thumbs = cfg.live_dir / "thumbs"
                    return self._file(thumbnail_path(uid, cam, live_dir=cfg.live_dir), thumbs, head_only)
            if len(parts) == 3 and parts[0] in ("read", "readwhole"):     # what a value was read from
                uid, slot = parts[1], parts[2].removesuffix(".jpg")
                if (parts[2].endswith(".jpg") and slot in page_data.EVIDENCE_SLOTS and PASS_UID.match(uid)
                        and (cfg.show_plates or slot not in page_data.PLATE_SLOTS)):
                    folder = cfg.live_dir / "evidence"
                    whole = "_whole" if parts[0] == "readwhole" else ""
                    return self._file(folder / f"{uid}_{slot}{whole}.jpg", folder, head_only)
            if len(parts) == 2 and parts[0] == "gate":
                gate = parts[1].removesuffix(".png")
                if parts[1].endswith(".png") and gate in page_data.GATE_IDS:
                    return self._file(cfg.gate_frame_dir / f"gate_{gate}.png", cfg.gate_frame_dir,
                                      head_only)
            return self._error(HTTPStatus.NOT_FOUND, head_only)

    return Handler


def make_server(cfg: UIConfig, port: int = 8510) -> ThreadingHTTPServer:
    """A server bound to 127.0.0.1 only (port 0 = any free port, for tests)."""
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(cfg))
    server.daemon_threads = True
    return server
