"""Where the gate simulation's trucks come from (FR7).

`DepotSimulation` asks an `ArrivalSource` for trucks:

    PoissonArrivals   random arrivals at a fixed rate; every truck needs an
                      inspection.
    RecordedArrivals  a fixed list, e.g. the vehicles the depot cameras saw
                      on 24-26 Dec 2026 (backend/routing/gate_replay.py).

An arrival says whether it carries a container. Infinity Logistics
(2026-12-31): only trucks with a container are inspected; the others go
straight through a separate bypass gate. The simulation applies that rule,
the routers never see bypass trucks.

Sources yield (gap, arrival), the gap being the seconds since the previous
truck, not an absolute time: SimPy adds delays to its clock, and feeding it
the drawn gap keeps old seeds byte-identical (t + gap - t != gap in floats).
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence


@dataclass(frozen=True)
class TruckReading:
    """What the recognition system read of a recorded truck, for the Gates page."""
    code: Optional[str] = None          # main container code
    status: str = "failed"              # verified | recovered | inferred | failed
    size_type: Optional[str] = None
    picture: Optional[Path] = None

    @property
    def is_confirmed(self) -> bool:
        """The check digit was read and agrees with the code."""
        return self.status in ("verified", "recovered")


@dataclass(frozen=True)
class Arrival:
    """One truck reaching the depot."""
    label: str                          # what the Gates page shows as its plate
    has_container: bool = True          # False: bypass gate, no inspection
    reading: Optional[TruckReading] = None   # None: a made-up truck


class ArrivalSource(ABC):
    """Anything that decides which trucks arrive and when."""

    @abstractmethod
    def arrivals(self) -> Iterator[tuple[float, Arrival]]:
        """Yield (seconds since the previous arrival, arrival), in order."""


class PoissonArrivals(ArrivalSource):
    """Endless random arrivals with exponential gaps.

    Gaps and plates have their own random streams, so neither disturbs the other.
    """

    def __init__(self, rate_per_minute: float, *, rng_gaps: random.Random, rng_plates: random.Random):
        self._mean_gap_s = 60.0 / rate_per_minute
        self._rng_gaps, self._rng_plates = rng_gaps, rng_plates

    def arrivals(self) -> Iterator[tuple[float, Arrival]]:
        while True:
            gap = self._rng_gaps.expovariate(1.0 / self._mean_gap_s)
            yield gap, Arrival(label=f"W{self._rng_plates.randint(1000, 9999)}")


class RecordedArrivals(ArrivalSource):
    """A fixed list of (seconds from the start, arrival)."""

    def __init__(self, timed: Sequence[tuple[float, Arrival]]):
        times = [t for t, _ in timed]
        if any(t < 0 for t in times) or times != sorted(times):
            raise ValueError("recorded arrivals need non-negative times in order")
        self._timed = list(timed)

    def arrivals(self) -> Iterator[tuple[float, Arrival]]:
        previous = 0.0
        for t, arrival in self._timed:
            yield t - previous, arrival
            previous = t
