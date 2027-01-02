"""The picture each code and plate was read from, for the truck's card (FR8).

The card's camera pictures (`backend.records.pass_recorder.thumbnails`) are the frames
where the truck looks largest, which are mostly not the frames a value was
read on: a trailer plate is read as the truck leaves, a code when the door is
in full view. A person checking a card needs the frame the reader used, so for
every reported value this module picks one supporting frame and cuts out the
text:

- `choose_evidence`: only frames that read exactly the reported value count,
  so the picture always belongs to the value next to it. Among them the most
  trusted reading wins (status, then fewer corrections), then the one with the
  largest text, provided its confidence is close to the best.
- `code_region`: where the code is in the picture. The code reader works on
  text alone, so its lines are matched back to the code afterwards. The result
  is only used for the picture, never for reading.
- `render`: a close-up of the text, upright (codes are also read on pictures
  turned by 90/180/270 degrees), and the whole truck picture with the text
  boxed. Enlarging is plain interpolation: nothing is sharpened or redrawn, so
  the picture shows no more than the reader had.

A value that was not read has no evidence, and none is made up for it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np

from backend.container_codes.voting import FAILED, STATUS_RANK
from backend.plates.plate_reading import TRAILER, VEHICLE

CODE_SLOTS = ("code1", "code2")
PLATE_SLOTS = ("plate", "trailer")

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Evidence:
    """One reported value and the frame it is shown from."""
    slot: str                        # code1 | code2 | plate | trailer
    value: str
    camera: str
    frame: int
    path: str                        # the truck crop
    box: Optional[Box]               # the text, pixels of the crop after turning it by `rotation`
    rotation: int = 0                # degrees counter-clockwise, as the reader turned it
    frames: int = 1                  # frames that read this value


def _clean(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def _mismatches(part: str, code: str) -> int:
    """Fewest differing characters of `part` against any stretch of `code` of its length."""
    if len(part) > len(code):
        part, code = code, part
    return min(sum(a != b for a, b in zip(part, code[i:]))
               for i in range(len(code) - len(part) + 1))


def code_region(boxes: Sequence, code: str) -> Optional[Box]:
    """Box around the text lines (`backend.text_reading.text_reader.TextBox`) that spell `code`, or None.

    A line belongs to the code if at least three characters match a stretch of
    it with at most one in four wrong. The longest match is the start; other
    matching lines join it when they are near (a code is often split into
    owner, number and check digit), so a second copy of the code elsewhere on
    the container does not stretch the close-up over the whole truck.
    """
    found = []
    for b in boxes:
        t = _clean(b.text)
        if len(t) < 3 or len(t) > len(code) + 6:
            continue
        bad = _mismatches(t, code)
        if bad <= min(len(t), len(code)) // 4:
            xs, ys = [p[0] for p in b.poly], [p[1] for p in b.poly]
            found.append((min(len(t), len(code)) - bad, b.conf, (min(xs), min(ys), max(xs), max(ys))))
    if not found:
        return None
    found.sort(key=lambda m: (-m[0], -m[1]))
    region = found[0][2]
    reach = 2.5 * min(region[2] - region[0], region[3] - region[1])
    rest = [m[2] for m in found[1:]]
    while True:
        near = [r for r in rest if _gap(region, r) <= reach]
        if not near:
            return region
        rest = [r for r in rest if r not in near]
        for r in near:
            region = (min(region[0], r[0]), min(region[1], r[1]),
                      max(region[2], r[2]), max(region[3], r[3]))


def _gap(a: Box, b: Box) -> float:
    return max(a[0] - b[2], b[0] - a[2], a[1] - b[3], b[1] - a[3], 0.0)


def _short_side(box: Optional[Box]) -> float:
    return min(box[2] - box[0], box[3] - box[1]) if box else 0.0


def _clearest(options: list) -> tuple:
    """Of (conf, box, ...) options: the largest text among those nearly as confident as the best."""
    top = max(o[0] for o in options)
    good = [o for o in options if o[0] >= top - 0.05]
    return max(good, key=lambda o: (_short_side(o[1]), o[0]))


def choose_evidence(codes: Sequence[str], plate: Optional[str], trailer: Optional[str],
                    reads, crops: Iterable) -> list[Evidence]:
    """The frame to show for each reported value.

    `reads` is the event's `backend.text_reading.truck_reads.EventReads`, `crops` its `SpooledCrop`s.
    """
    by_frame = {(c.camera, c.frame): c for c in crops}
    out = []
    for slot, code in zip(CODE_SLOTS, codes):
        hits = [r for rs in reads.code_reads.values() for r in rs
                if r.code == code and r.status != FAILED and (r.camera, r.frame) in by_frame]
        if not hits:
            continue
        placed = [r for r in hits if r.text_box] or hits
        rank = max((STATUS_RANK[r.status], -r.edits) for r in placed)
        _, box, r = _clearest([(r.conf, r.text_box, r) for r in placed
                               if (STATUS_RANK[r.status], -r.edits) == rank])
        out.append(Evidence(slot, code, r.camera, r.frame, by_frame[(r.camera, r.frame)].path, box,
                            r.rotation, len({(h.camera, h.frame) for h in hits})))
    for slot, kind, value in (("plate", VEHICLE, plate), ("trailer", TRAILER, trailer)):
        hits = [(p.conf, _plate_box(p, by_frame[(p.camera, p.frame)]), p) for p in reads.plate_reads
                if value and p.plate == value and p.kind == kind and (p.camera, p.frame) in by_frame]
        if not hits:
            continue
        _, box, p = _clearest(hits)
        out.append(Evidence(slot, value, p.camera, p.frame, by_frame[(p.camera, p.frame)].path, box,
                            0, len({(h[2].camera, h[2].frame) for h in hits})))
    return out


def _plate_box(p, crop) -> Optional[Box]:
    """A plate's box (fractions of the truck box) in pixels of the crop."""
    if p.box[2] <= p.box[0] or p.box[3] <= p.box[1]:
        return None
    x1, y1, x2, y2 = crop.box
    ox, oy = crop.origin
    w, h = x2 - x1, y2 - y1
    return (x1 + p.box[0] * w - ox, y1 + p.box[1] * h - oy, x1 + p.box[2] * w - ox, y1 + p.box[3] * h - oy)


def render(image_bgr: np.ndarray, ev: Evidence, *, min_width: int = 640
           ) -> tuple[np.ndarray, np.ndarray]:
    """(close-up of the text, whole picture with the text boxed), both upright."""
    import cv2
    img = np.ascontiguousarray(np.rot90(image_bgr, ev.rotation // 90))   # counter-clockwise, as PIL
    if ev.box is None:
        return img, img
    H, W = img.shape[:2]
    x1, y1, x2, y2 = ev.box
    pad = 0.6 * _short_side(ev.box) + 6
    a, b = max(0, int(x1 - pad)), max(0, int(y1 - pad))
    c, d = min(W, int(x2 + pad) + 1), min(H, int(y2 + pad) + 1)
    if c <= a or d <= b:
        return img, img
    close = img[b:d, a:c]
    if close.shape[1] < min_width:
        s = min(min_width / close.shape[1], 6.0)
        close = cv2.resize(close, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    whole = img.copy()
    t = max(2, max(H, W) // 500)
    cv2.rectangle(whole, (a, b), (c - 1, d - 1), (0, 220, 0), t)
    return close, whole
