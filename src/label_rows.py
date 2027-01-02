"""The labelled vehicles of a test session, next to what the system stored of them.

A labels file is the labelling sheet's CSV export: one row per entry the
system made, with the labeller's answers and the system's own (`pred_*`).
Scripts that score a newer version take the labels from the file and the
predictions from that version's database (`load_passes`, `predictions`).
"""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

LABEL_COLUMNS = (
    "row", "hour", "pass_uid", "entry_time", "cameras", "added", "checked",
    "real_pass", "vehicle_type", "container_code", "size_type", "cargo_config", "code_legible",
    "make", "plate", "plate_legible", "trailer_plate", "notes",
    "pred_code", "pred_code_status", "pred_code_support", "pred_size_type",
    "pred_vehicle_type", "pred_vehicle_type_conf", "pred_make",
    "pred_plate", "pred_plate_support", "pred_trailer_plate", "pred_trailer_plate_support",
    "pred_notes", "suggested",
)
PRED = tuple(c for c in LABEL_COLUMNS if c.startswith("pred_"))


def read_csv(path: Path | str) -> list[dict]:
    """A CSV file as one dict per row."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_passes(db_path: Path | str) -> list[dict]:
    """Final passes of one replayed hour, in entry order, with their tracks."""
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    passes = [dict(r) for r in con.execute(
        "SELECT * FROM truck_passes WHERE status = ? ORDER BY entry_time", ("final",))]
    for p in passes:
        p["tracks"] = [dict(r) for r in con.execute(
            'SELECT camera, track_id, start, "end" FROM pass_tracks WHERE pass_id = ? ORDER BY start',
            (p["id"],))]
    con.close()
    return passes


def predictions(p: dict) -> dict[str, str]:
    """The `pred_*` columns of one stored pass, as text; "" where nothing was stored."""
    def text(value) -> str:
        return "" if value is None else str(value)

    conf = p["vehicle_type_conf"]
    return {
        "pred_code": text(p["container_codes"]), "pred_code_status": text(p["code_status"]),
        "pred_code_support": text(p["code_support"]), "pred_size_type": text(p["size_type"]),
        "pred_vehicle_type": text(p["vehicle_type"]),
        "pred_vehicle_type_conf": "" if conf is None else f"{conf:.2f}",
        "pred_make": text(p["make"]), "pred_plate": text(p["plate"]),
        "pred_plate_support": text(p["plate_support"]), "pred_trailer_plate": text(p["trailer_plate"]),
        "pred_trailer_plate_support": text(p["trailer_plate_support"]), "pred_notes": text(p["notes"]),
    }
