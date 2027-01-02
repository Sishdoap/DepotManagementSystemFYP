"""Tests for src/ui_server.py: routes, read-only behaviour, path safety, plate masking."""

import http.client
import json
import sys
import threading
from pathlib import Path

import pytest

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.dashboard_io import thumbnail_path
from src.db import init_schema, make_engine, update_sim_clock, upsert_pass
from src.ui_server import UIConfig, make_server, security_headers

from test_ui_data import profile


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


def get(port, path, method="GET", host=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {"Host": host} if host else {}
    conn.request(method, path, headers=headers)
    r = conn.getresponse()
    body = r.read()
    conn.close()
    return r.status, dict(r.getheaders()), body


class TestStatic:
    def test_index_and_css(self, site):
        _, port, _ = site
        status, headers, body = get(port, "/")
        assert status == 200 and body == b"<h1>overview</h1>"
        assert headers["Content-Type"].startswith("text/html")
        assert "default-src 'self'" in headers["Content-Security-Policy"]
        assert headers["Cache-Control"] == "no-store"
        assert get(port, "/style.css")[1]["Content-Type"].startswith("text/css")

    @pytest.mark.parametrize("path", [
        "/../secret.txt", "/%2e%2e/secret.txt", "/..%2Fsecret.txt", "/secret.txt",
        "/web/index.html", "/nope.html", "/INDEX.HTML",
    ])
    def test_nothing_outside_web_dir(self, site, path):
        _, port, _ = site
        status, _, body = get(port, path)
        assert status == 404 and b"outside" not in body


class TestReadOnly:
    @pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "PATCH"])
    def test_writes_refused(self, site, method):
        _, port, _ = site
        assert get(port, "/api/passes", method=method)[0] == 405

    def test_head_has_no_body(self, site):
        _, port, _ = site
        status, headers, body = get(port, "/api/passes", method="HEAD")
        assert status == 200 and body == b"" and int(headers["Content-Length"]) > 0

    def test_foreign_host_refused(self, site):
        _, port, _ = site
        assert get(port, "/api/passes", host="evil.example:8510")[0] == 403
        assert get(port, "/", host=f"localhost:{port}")[0] == 200
        assert get(port, "/", host=f"[::1]:{port}")[0] == 200


class TestApi:
    def test_passes_masked(self, site):
        _, port, _ = site
        status, headers, body = get(port, "/api/passes?cards=3")
        assert status == 200 and headers["Content-Type"].startswith("application/json")
        data = json.loads(body)
        assert data["available"] and data["cards"][0]["plate"] == "BQB•••4"
        assert b"BQB7404" not in body
        assert data["cards"][0]["thumbs"] == ["557"]

    def test_plates_only_by_server_flag(self, site):
        cfg, port, _ = site
        assert b"BQB7404" not in get(port, "/api/passes?show_plates=1&plates=1")[2]
        cfg.show_plates = True
        assert b"BQB7404" in get(port, "/api/passes")[2]

    def test_card_count_clamped(self, site):
        _, port, _ = site
        assert json.loads(get(port, "/api/passes?cards=abc")[2])["available"]
        assert len(json.loads(get(port, "/api/passes?cards=999")[2])["cards"]) == 1

    def test_missing_sim_db_reported_then_picked_up(self, site):
        cfg, port, _ = site
        data = json.loads(get(port, "/api/gates")[2])
        assert data == {"available": False, "reason": "no simulator database (sim.db) yet"}
        assert not cfg.sim_db.exists()            # the server did not create it
        eng = make_engine(f"sqlite:///{cfg.sim_db}")
        init_schema(eng)
        update_sim_clock(eng, 60.0)
        eng.dispose()
        data = json.loads(get(port, "/api/gates")[2])
        assert data["available"] and data["running"] and data["sim_now"] == 60.0

    def test_cameras_and_config(self, site):
        _, port, _ = site
        cams = json.loads(get(port, "/api/cameras")[2])["cameras"]
        assert [c["camera"] for c in cams if c["has_frame"]] == ["561"]
        cfg = json.loads(get(port, "/api/config")[2])
        assert cfg["passes_db"] == "passes.db" and not cfg["show_plates"]

    def test_unknown_api(self, site):
        _, port, _ = site
        assert get(port, "/api/nope")[0] == 404


class TestImages:
    def test_served(self, site):
        _, port, _ = site
        status, headers, body = get(port, "/img/cam/561.jpg")
        assert status == 200 and headers["Content-Type"] == "image/jpeg" and body.startswith(b"\xff\xd8")
        assert get(port, "/img/thumb/20261210-101050_561_6/557.jpg")[2] == b"\xff\xd8thumb"
        assert get(port, "/img/gate/A.png")[0] == 200

    @pytest.mark.parametrize("path", [
        "/img/cam/999.jpg", "/img/cam/561.png", "/img/cam/..%2F..%2Fsecret.txt",
        "/img/thumb/..%2F..%2Fsecret/557.jpg", "/img/thumb/../557.jpg",
        "/img/thumb/20261210-101050_561_6/999.jpg", "/img/gate/D.png", "/img/gate/B.png",
        "/img/cam/557.jpg",
    ])
    def test_refused_or_missing(self, site, path):
        _, port, _ = site
        status, _, body = get(port, path)
        assert status == 404 and b"outside" not in body


def test_evidence_pictures_and_masking(site):
    cfg, port, _ = site
    folder = cfg.live_dir / "evidence"
    folder.mkdir()
    for name in ("u1_code1", "u1_code1_whole", "u1_trailer", "u1_trailer_whole"):
        (folder / f"{name}.jpg").write_bytes(name.encode())
    assert get(port, "/img/read/u1/code1.jpg")[2] == b"u1_code1"
    assert get(port, "/img/readwhole/u1/code1.jpg")[2] == b"u1_code1_whole"
    for path in ("/img/read/u1/trailer.jpg", "/img/readwhole/u1/trailer.jpg",
                 "/img/read/u1/other.jpg", "/img/read/..%2Fu1/code1.jpg"):
        assert get(port, path)[0] == 404
    cfg.show_plates = True
    assert get(port, "/img/read/u1/trailer.jpg")[2] == b"u1_trailer"


class TestLiveVideo:
    def test_off_by_default(self, site):
        _, port, _ = site
        _, headers, body = get(port, "/api/cameras")
        assert json.loads(body)["live_video_port"] is None
        assert "connect-src 'self';" in headers["Content-Security-Policy"]

    def test_port_allowed_only_for_connections(self):
        csp = security_headers(8889)["Content-Security-Policy"]
        assert "connect-src 'self' http://127.0.0.1:8889 http://localhost:8889;" in csp
        assert csp.count("8889") == 2 and "script-src 'self';" in csp
