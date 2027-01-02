"""Fixtures shared by several test files."""

import threading
from datetime import timedelta

import pytest

from backend.api.server import UIConfig, make_server
from backend.database.tables import init_schema, make_engine
from backend.database.passes import upsert_pass
from backend.records.page_files import thumbnail_path, write_status
from tests.pass_samples import T0, profile


@pytest.fixture
def passes_engine():
    eng = make_engine("sqlite:///:memory:")
    init_schema(eng)
    yield eng
    eng.dispose()


@pytest.fixture
def filled(passes_engine, tmp_path):
    """Passes at 09:50 (final, over an hour before 10:59), 10:50 (final), 10:55 (reading),
    10:58 (in view); pipeline video time 10:59."""
    upsert_pass(passes_engine, profile("old", -10), status="final", source="live")
    upsert_pass(passes_engine, profile("a", 50), status="final", source="live")
    upsert_pass(passes_engine, profile("b", 55, codes=(), code_status="failed"),
                status="reading", source="live")
    upsert_pass(passes_engine, profile("c", 58, codes=(), code_status="failed"),
                status="provisional", source="live")
    live = tmp_path / "live"
    write_status({"mode": "replay", "source": "/x/2026-12-10/1000", "speed": 1.0,
                  "video_time": (T0 + timedelta(minutes=59)).isoformat(), "lag_s": 2.345,
                  "stalled": ["559"], "ocr_pending": 3, "updated": 1000.0}, live_dir=live)
    thumb = thumbnail_path("a", "557", live_dir=live)
    thumb.parent.mkdir(parents=True)
    thumb.write_bytes(b"jpg")
    return passes_engine, live


@pytest.fixture
def site(tmp_path):
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<h1>overview</h1>")
    (web / "style.css").write_text("body{}")
    live = tmp_path / "live"
    live.mkdir()
    (live / "cam_561.jpg").write_bytes(b"\xff\xd8jpeg")
    thumb = thumbnail_path("20261210-101050_561_6", "557", live_dir=live)
    thumb.parent.mkdir()
    thumb.write_bytes(b"\xff\xd8thumb")
    frames = tmp_path / "frames"
    frames.mkdir()
    (frames / "gate_A.png").write_bytes(b"\x89PNG")
    (tmp_path / "secret.txt").write_text("outside")

    passes_db = tmp_path / "passes.db"
    eng = make_engine(f"sqlite:///{passes_db}")
    init_schema(eng)
    upsert_pass(eng, profile("20261210-101050_561_6", 50), status="final", source="live")
    eng.dispose()

    cfg = UIConfig(web_dir=web, live_dir=live, gate_frame_dir=frames, passes_db=passes_db,
                   sim_db=tmp_path / "sim.db")
    server = make_server(cfg, port=0)
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    yield cfg, server.server_port, tmp_path
    server.shutdown()
    server.server_close()
    cfg.close()
