"""Replays the vehicles the depot cameras really saw at the simulated gates (FR7, FR8).

The arrivals, and which trucks carry a container, are the hand-checked
labels of the 24-26 Dec 2026 test. The gates, their service times and the
router's decisions stay simulated; the depot has no gate camera.

Container or not comes from the labels, not from the recognition system:
"a container code was read" is not a safe rule for skipping an inspection
(`code_rule_errors` counts how often it is wrong).

Nothing here stores plates or codes; they stay in the passes database.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

from backend.routing.arrival_source import Arrival, TruckReading

# Labels without a code whose notes settle the question (read on 2026-12-31).
NOTE_CONTAINER = {"2026-12-25_1100-13"}     # three trucks in one pass, all with containers
NOTE_UNKNOWN = {"2026-12-24_1100-06"}       # only the front seen: inspected, to be safe


@dataclass(frozen=True)
class Visit:
    """One labelled vehicle entering the depot, with what the system read of it."""
    row: str
    entry: datetime
    has_container: bool
    needs_inspection: bool              # has a container, or it could not be told
    label: str = ""                     # plate the system read, else the row
    codes: Optional[str] = None         # container code(s) the system read
    code_status: str = "failed"
    size_type: Optional[str] = None
    picture: Optional[Path] = None


def visit_from_label(row: Mapping[str, str]) -> Optional[Visit]:
    """A label row as a visit; None if it is not a real entering vehicle."""
    if row["real_pass"] != "yes":
        return None
    has = bool(row["container_code"].strip()) or row["code_legible"] == "no" or row["row"] in NOTE_CONTAINER
    return Visit(row=row["row"], entry=datetime.strptime(row["entry_time"], "%Y-%m-%d %H:%M:%S"),
                 has_container=has, needs_inspection=has or row["row"] in NOTE_UNKNOWN, label=row["row"])


def add_readings(visits: Iterable[Visit], passes: Iterable[Mapping]) -> list[Visit]:
    """Fill in what the system read, matching passes on their entry time (to the second)."""
    by_time = {datetime.fromtimestamp(p["entry_time"]).replace(microsecond=0): p for p in passes}
    out = []
    for v in visits:
        p = by_time.get(v.entry)
        out.append(v if p is None else replace(
            v, label=p["plate"] or v.row, codes=p["container_codes"] or None,
            code_status=p["code_status"] or "failed", size_type=p["size_type"]))
    return out


def reading_of(v: Visit) -> TruckReading:
    """What the Gates page shows of a visit.

    One code per truck; a second container's code stays on the Trucks page.
    """
    return TruckReading(code=v.codes.replace(",", " ").split()[0] if v.codes else None,
                        status=v.code_status, size_type=v.size_type, picture=v.picture)


def timed_arrivals(visits: Sequence[Visit], start: datetime) -> list[tuple[float, Arrival]]:
    """Visits from `start` on, as RecordedArrivals wants them."""
    return [((v.entry - start).total_seconds(),
             Arrival(label=v.label, has_container=v.needs_inspection, reading=reading_of(v)))
            for v in sorted(visits, key=lambda v: v.entry) if v.entry >= start]


def join_days(visits: Sequence[Visit], *, first_hour: int = 9, day_seconds: float = 9 * 3600.0
              ) -> tuple[list[tuple[float, Arrival]], float]:
    """Recorded days one after another without the unrecorded nights.

    Each day takes `day_seconds` from `first_hour`; the recorded 7 hours
    leave 2 h for the gates to empty, so no queue carries over to the next
    day while the routers keep what they learned about the gates.
    Returns the arrivals and the total length in seconds.
    """
    days = sorted({v.entry.date() for v in visits})
    timed: list[tuple[float, Arrival]] = []
    for i, day in enumerate(days):
        start = datetime(day.year, day.month, day.day) + timedelta(hours=first_hour)
        todays = [v for v in visits if v.entry.date() == day]
        timed += [(i * day_seconds + t, a) for t, a in timed_arrivals(todays, start)]
    return timed, len(days) * day_seconds


def code_rule_errors(visits: Iterable[Visit]) -> dict[str, int]:
    """What would happen if "a container code was read" decided who is inspected."""
    known = [v for v in visits if v.has_container or not v.needs_inspection]
    return {
        "with_container": sum(v.has_container for v in known),
        "container_skips_inspection": sum(v.has_container and not v.codes for v in known),
        "without_container": sum(not v.has_container for v in known),
        "inspected_for_nothing": sum(not v.has_container and bool(v.codes) for v in known),
    }
