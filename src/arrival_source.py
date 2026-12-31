"""Where the gate simulation's trucks come from (FR7).

`DepotSimulation` asks an `ArrivalSource` for trucks:

    PoissonArrivals   random arrivals at a fixed rate (all evaluations up to
                      Dec 2026); every truck needs an inspection.
    RecordedArrivals  a fixed list, e.g. the vehicles the depot cameras saw
                      on 24-26 Dec 2026 (src/gate_replay.py).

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
from typing import Iterator, Optional, Sequence


@dataclass(frozen=True)
class Arrival:
    """One truck reaching the depot."""
    label: str                          # what the dashboard shows as its plate
    capacity_class: str = "unknown"
    has_container: bool = True          # False: bypass gate, no inspection


class ArrivalSource(ABC):
    """Anything that decides which trucks arrive and when."""

    @abstractmethod
    def arrivals(self) -> Iterator[tuple[float, Arrival]]:
        """Yield (seconds since the previous arrival, arrival), in order."""


class PoissonArrivals(ArrivalSource):
    """Endless random arrivals with exponential gaps.

    Each random quantity has its own stream, so switching the class mix on
    leaves the arrival times of the same seed unchanged.
    """

    def __init__(self, rate_per_minute: float, *, rng_gaps: random.Random, rng_plates: random.Random,
                 rng_class: random.Random, class_mix: Optional[Sequence[tuple[str, float]]] = None):
        self._mean_gap_s = 60.0 / rate_per_minute
        self._rng_gaps, self._rng_plates, self._rng_class = rng_gaps, rng_plates, rng_class
        self._names, self._shares = None, None
        if class_mix:
            names, shares = zip(*class_mix)
            if any(s < 0 for s in shares) or sum(shares) <= 0:
                raise ValueError(f"class_mix needs non-negative shares with a positive sum, got {class_mix}")
            self._names, self._shares = list(names), list(shares)

    def arrivals(self) -> Iterator[tuple[float, Arrival]]:
        while True:
            gap = self._rng_gaps.expovariate(1.0 / self._mean_gap_s)
            yield gap, Arrival(
                label=f"W{self._rng_plates.randint(1000, 9999)}",
                capacity_class=(self._rng_class.choices(self._names, weights=self._shares)[0]
                                if self._names else "unknown"),
            )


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
