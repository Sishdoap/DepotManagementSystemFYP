"""Hide part of a plate for display (plates are personal data)."""

from __future__ import annotations

from typing import Optional



def mask_plate(plate: Optional[str]) -> str:
    """Plates are personal data: keep the prefix and last digit, e.g. BQB7404 -> BQB•••4."""
    if not plate:
        return "—"
    prefix = plate[:2] if plate.startswith("T/") else ""
    body = plate[len(prefix):]
    letters = len(body) - len(body.lstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    keep = body[:letters]
    return prefix + keep + "•" * max(0, len(body) - letters - 1) + body[-1:]
