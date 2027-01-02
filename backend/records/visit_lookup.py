"""Find a truck's visit from the numbers the depot already knows (FR6, FR8).

The depot's own system holds the correct container number, vehicle plate and
trailer plate of every truck. Staff type any of them, and this module ranks the
stored passes (backend.database.tables truck_passes) by how well they agree, so the pictures of
that visit can be opened (frontend/lookup.html, POST /api/lookup).

Design decisions:

  * All numbers are used together. One misread rarely matters, because a pass
    is found when any one of its numbers agrees.
  * Near matches count, but less. A pass scores 3 for each number that agrees
    exactly and loses 1 for every character that differs (at most 2 in an
    11-character container code, 1 in a plate). Ties go to the visit closest to
    the time asked for, or else to the newest. Short plates must agree exactly:
    one character is too large a part of them.
  * A near match is never presented as a certain one. Every result says for
    each number whether it agrees, nearly agrees, differs or was not read, and
    `possible_only` marks a result with no exact match at all.
  * A time without any number lists every visit in that period. That is the way
    to find a truck whose numbers were all misread.
  * Only final passes are searched: the values of the others can still change.
  * What counts as a match sits behind IdentifierMatcher, so another rule can
    be used without touching the ranking.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterable, Mapping, Optional

from backend.container_codes.recovery import is_valid_container_code
from backend.container_codes.edit_distance import edit_distance

CODE, PLATE, TRAILER = "code", "plate", "trailer"
MAX_CODES = 2                 # a trailer carries at most two containers
EXACT_SCORE = 3
AGREES, NEARLY, DIFFERS, NOT_READ = "exact", "near", "differs", "not_read"


@dataclass(frozen=True)
class LookupQuery:
    """What staff typed, cleaned. Times are unix seconds; `around` only breaks ties."""
    codes: tuple[str, ...] = ()
    plate: str = ""
    trailer: str = ""
    start: Optional[float] = None
    end: Optional[float] = None
    around: Optional[float] = None

    @property
    def identifiers(self) -> tuple[tuple[str, str], ...]:
        out = [(CODE, c) for c in self.codes]
        out += [(k, v) for k, v in ((PLATE, self.plate), (TRAILER, self.trailer)) if v]
        return tuple(out)

    @property
    def empty(self) -> bool:
        return not self.identifiers and self.start is None and self.end is None


@dataclass(frozen=True)
class IdentifierMatch:
    kind: str                 # code | plate | trailer
    entered: str
    result: str               # exact | near | differs | not_read
    edits: Optional[int] = None


@dataclass(frozen=True)
class VisitMatch:
    visit: Mapping            # a row of backend.database.passes.list_passes
    matches: tuple[IdentifierMatch, ...]
    score: int

    @property
    def n_matched(self) -> int:
        return sum(m.result in (AGREES, NEARLY) for m in self.matches)

    @property
    def possible_only(self) -> bool:
        """True when numbers were given and none of them agrees exactly."""
        return bool(self.matches) and all(m.result != AGREES for m in self.matches)


def clean_code(text: Optional[str]) -> str:
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


def clean_plate(text: Optional[str]) -> str:
    """A plate without spaces, punctuation or the trailer prefix "T/"."""
    return clean_code(re.sub(r"^\s*T\s*/", "", (text or "").upper()))


def split_codes(text: Optional[str]) -> tuple[str, ...]:
    """Container codes typed in one box, separated by commas, "+", ";" or a new line.

    A code is often written with spaces ("EGSU 341650 7"), so a space only
    separates codes when a complete code stands before it.
    """
    out: list[str] = []
    for part in re.split(r"[,;+\n]", (text or "").upper()):
        whole = clean_code(part)
        found = re.findall(r"[A-Z]{4}\d{7}", whole)
        out += found if len(found) > 1 and "".join(found) == whole else [whole]
    return tuple(dict.fromkeys(c for c in out if c))


def make_query(codes: Optional[str] = "", plate: Optional[str] = "", trailer: Optional[str] = "",
               start: Optional[float] = None, end: Optional[float] = None,
               around: Optional[float] = None) -> LookupQuery:
    """A query from raw text. Raises ValueError with a message for the user."""
    cs = split_codes(codes)
    if len(cs) > MAX_CODES:
        raise ValueError(f"Enter at most {MAX_CODES} container numbers.")
    if start is not None and end is not None and end < start:
        raise ValueError("The end time is before the start time.")
    return LookupQuery(cs, clean_plate(plate), clean_plate(trailer), start, end, around)


def query_warnings(query: LookupQuery) -> list[str]:
    """Likely typing mistakes. The search still runs: a near match may find the truck."""
    return [f"{c} is not a valid container number (its check digit does not fit). "
            "Check it for a typing mistake."
            for c in query.codes if not is_valid_container_code(c)]


class IdentifierMatcher(ABC):
    """Decides whether a number read by the cameras is the number asked for."""

    @abstractmethod
    def edits(self, kind: str, entered: str, stored: str) -> Optional[int]:
        """Characters that differ, 0 = identical; None = not a match."""


class ExactMatcher(IdentifierMatcher):
    def edits(self, kind: str, entered: str, stored: str) -> Optional[int]:
        return 0 if entered == stored else None


class NearMatcher(IdentifierMatcher):
    """Allows a few misread characters; short texts must be identical."""

    def __init__(self, limits: Optional[Mapping[str, int]] = None, min_length: int = 5):
        self.limits = dict(limits or {CODE: 2, PLATE: 1, TRAILER: 1})
        self.min_length = min_length

    def edits(self, kind: str, entered: str, stored: str) -> Optional[int]:
        if entered == stored:
            return 0
        limit = self.limits.get(kind, 0)
        if min(len(entered), len(stored)) < self.min_length or abs(len(entered) - len(stored)) > limit:
            return None
        d = edit_distance(entered, stored)
        return d if d <= limit else None


def match_visit(query: LookupQuery, visit: Mapping, matcher: IdentifierMatcher) -> VisitMatch:
    stored = {CODE: [clean_code(c) for c in visit["codes"]],
              PLATE: [p for p in [clean_plate(visit["plate"])] if p],
              TRAILER: [p for p in [clean_plate(visit["trailer_plate"])] if p]}
    free = list(stored[CODE])                 # one stored code answers for one entered code
    matches: dict[int, IdentifierMatch] = {}
    ids = query.identifiers
    candidates = sorted((d, i, s) for i, (kind, entered) in enumerate(ids) for s in set(stored[kind])
                        if (d := matcher.edits(kind, entered, s)) is not None)
    for d, i, s in candidates:                # closest pairs first
        kind, entered = ids[i]
        if i in matches or (kind == CODE and s not in free):
            continue
        if kind == CODE:
            free.remove(s)
        matches[i] = IdentifierMatch(kind, entered, AGREES if d == 0 else NEARLY, d)
    # A second container whose code was never read is "not read", not "differs": the one
    # code that was read already belongs to the other container.
    left = {**stored, CODE: free}
    full = tuple(matches.get(i) or IdentifierMatch(k, e, DIFFERS if left[k] else NOT_READ)
                 for i, (k, e) in enumerate(ids))
    return VisitMatch(visit, full, sum(EXACT_SCORE - m.edits for m in matches.values()))


def rank_visits(query: LookupQuery, visits: Iterable[Mapping],
                matcher: Optional[IdentifierMatcher] = None) -> list[VisitMatch]:
    """Visits that agree with the query, best first (module docstring)."""
    if query.empty:
        return []
    matcher = matcher or NearMatcher()
    found = [match_visit(query, v, matcher) for v in visits
             if (query.start is None or v["entry_time"] >= query.start)
             and (query.end is None or v["entry_time"] <= query.end)]
    if query.identifiers:
        found = [m for m in found if m.n_matched]

    def order(m: VisitMatch):
        t = m.visit["entry_time"]
        return -m.score, (abs(t - query.around) if query.around is not None else -t), m.visit["pass_uid"]
    return sorted(found, key=order)
