"""Tests for src/label_rows.py."""

import sys
from datetime import datetime, timedelta
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.db import init_schema, make_engine, upsert_pass
from src.events import CameraPass
from src.label_rows import LABEL_COLUMNS, PRED, load_passes, predictions, read_csv
from src.profiles import VehicleProfile

T0 = datetime(2026, 12, 10, 10)


def test_predictions_of_stored_passes(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'check.db'}")
    init_schema(engine)
    full = VehicleProfile("b", T0 + timedelta(minutes=5), T0 + timedelta(minutes=6), ("561",), codes=("CSQU3054383",),
                          code_status="verified", code_support=5, size_type="22G1", vehicle_type="truck",
                          vehicle_type_conf=0.876, plate="ABC1234", plate_support=3, make="volvo")
    empty = VehicleProfile("a", T0, T0, ("561",))
    for p in (full, empty):
        upsert_pass(engine, p, status="final", source="replay", tracks=[CameraPass("561", 1, T0, T0)])
    upsert_pass(engine, VehicleProfile("open", T0, T0, ("561",)), status="provisional", source="replay")
    engine.dispose()

    a, b = load_passes(tmp_path / "check.db")               # entry order, finals only
    assert (a["pass_uid"], b["pass_uid"]) == ("a", "b") and b["tracks"][0]["camera"] == "561"
    got = predictions(b)
    assert tuple(sorted(got)) == tuple(sorted(PRED)) and set(PRED) < set(LABEL_COLUMNS)
    assert got["pred_code"] == "CSQU3054383" and got["pred_code_support"] == "5"
    assert got["pred_vehicle_type_conf"] == "0.88" and got["pred_trailer_plate"] == ""
    assert predictions(a)["pred_plate"] == ""


def test_read_csv(tmp_path):
    (tmp_path / "x.csv").write_text("row,notes\n1,caf\u00e9\n", encoding="utf-8")
    assert read_csv(tmp_path / "x.csv") == [{"row": "1", "notes": "caf\u00e9"}]
