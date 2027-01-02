"""Truck make per truck (FR3, stretch): cab-front crop classifier + averaging.

The classifier is trained in the separate repository
(truck_vision_pipeline_claude, `scripts/`, report
`reports/make_evaluation.md`). Hand-off: `models/truck_make.pt`
(Ultralytics 8.4.192, yolo11s-cls, imgsz 320) and
`models/truck_make_card.json` (classes, calibration, unknown threshold,
sha256 of the weights), both gitignored like the other weights.

Classes (the card's order): scania, volvo, hino, other_make,
make_not_visible. Makes with fewer than 50 training visits were merged into
other_make; make_not_visible means the make cannot be told from the crop
(no cab front, or too dark or blurred at night).

Design decisions, from the card and the other repo's predict.py:

- **Camera 561 only** (the card's "camera 161", head-on at the barrier):
  the model was never trained or tested on other views, so other cameras'
  crops are not classified (`MAKE_CAMERAS`).
- Input is the detector box padded by 10% per side, RGB — the same crop as
  backend.detection.footage.crop_box, so it matches the training crops. The card's
  `letterbox` flag says whether to pad to a grey square first (false for
  the shipped model: Ultralytics' own short-side resize + centre crop).
- Probabilities are mapped by class name (model.names is alphabetical),
  then **temperature-calibrated** with the card's T: softmax(log(p) / T).
- Decide per truck: average the calibrated probabilities over the truck's
  561 **front frames**; "unknown" when the top mean is below the card's
  `unknown_threshold` (0.5, chosen by the user, not fitted).
- **Front frames** (added 2026-11-20, after a live truck whose 561 frames
  were mostly the passing container): a frame counts when its box does not
  touch the image edge and the model does not rank `make_not_visible`
  first. Close to the camera the truck fills the frame, its box touches
  the bottom edge and the crop shows the container or the cab roof, not
  the grille. The edge rule mirrors the other repo's choice of training
  crops (stream_visits.py down-weights edge-touching boxes 0.3x when
  picking a visit's crops). If no frame is a front frame, all 561 frames
  are used, as before. Checked on the 12 Aug hour (development data).
- Only for vehicle types the card lists (`applies_to_types`: container
  carrier, tanker, box truck) — and for "unknown" type, since most unknowns
  on the footage are container trucks, and for the reported class "truck"
  (backend.vehicles.vehicle_type.truck_or_light). A light vehicle or "other" gets no
  make (None), not a guess.
- The weights are checked against the card's sha256 on load.

**Scoring:** the model was trained on 12–15 and 17 Nov and validated and
calibrated on 16 Nov — this repo's test days. Make is therefore scored on
the other repo's locked test days (18–19 Nov, camera-161 snapshots), not
on 16–17 Nov (decision 2026-11-20). On 16–17 Nov the pipeline still
predicts make, but those predictions are not a result.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from backend.vehicles.vehicle_type import TRUCK, UNKNOWN, sha256_of

MAKE_CAMERAS = ("561",)
NOT_VISIBLE = "make_not_visible"
DEFAULT_APPLIES_TO = ("container_carrier", "tanker", "box_truck")


class TruckMakeClassifier(ABC):
    """Calibrated make probabilities for cab-front crops."""

    classes: tuple[str, ...]
    unknown_threshold: float = 0.5
    applies_to_types: tuple[str, ...] = DEFAULT_APPLIES_TO

    @abstractmethod
    def predict_batch(self, crops_rgb: Sequence[np.ndarray]) -> list[dict[str, float]]:
        """{make: probability} per RGB uint8 crop (H, W, 3), each summing to 1."""


def calibrate(p: np.ndarray, temperature: float) -> np.ndarray:
    """softmax(log(p) / T): T > 1 softens an overconfident model."""
    z = np.log(np.clip(p / p.sum(), 1e-12, 1.0)) / float(temperature)
    e = np.exp(z - z.max())
    return e / e.sum()


def touches_edge(box, width: int, height: int, tol: float = 0.01) -> bool:
    """True when a box reaches within `tol` of the image border (the other repo's rule)."""
    x1, y1, x2, y2 = box
    return x1 < tol * width or y1 < tol * height or x2 > (1 - tol) * width or y2 > (1 - tol) * height


def letterbox(img: np.ndarray, fill: int = 114) -> np.ndarray:
    """Pad to a centred grey square (training preprocessing when the card says letterbox)."""
    h, w = img.shape[:2]
    s = max(h, w)
    sq = np.full((s, s, 3), fill, dtype=img.dtype)
    sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return sq


class UltralyticsTruckMakeClassifier(TruckMakeClassifier):
    """The other repo's make model, called the way its predict_make does.

    ultralytics is imported here, not at module level, so tests and the
    rest of the pipeline do not pay for it.
    """

    def __init__(self, weights="models/truck_make.pt", card="models/truck_make_card.json",
                 device: Optional[str] = None):
        card = json.loads(Path(card).read_text())
        digest = sha256_of(weights)
        if digest != card["weights_sha256"]:
            raise RuntimeError(f"{weights} sha256 {digest[:8]}… does not match the make card "
                               f"({card['weights_sha256'][:8]}…)")
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.device = device
        self.classes = tuple(card["classes"])
        inv = {name: idx for idx, name in self.model.names.items()}
        missing = set(self.classes) - set(inv)
        if missing:
            raise RuntimeError(f"{weights} lacks classes {missing}")
        self.order = [inv[c] for c in self.classes]
        self.temperature = float(card["calibration"]["temperature"])
        self.unknown_threshold = float(card["unknown_threshold"])
        self.applies_to_types = tuple(card.get("applies_to_types", DEFAULT_APPLIES_TO))
        self.letterbox = bool(card.get("letterbox", False))
        self.card = card

    def predict_batch(self, crops_rgb: Sequence[np.ndarray]) -> list[dict[str, float]]:
        imgs = []
        for c in crops_rgb:
            if c.ndim != 3 or c.shape[2] != 3 or c.size == 0:
                raise ValueError(f"expected an RGB image (H, W, 3), got shape {c.shape}")
            img = letterbox(c) if self.letterbox else c
            imgs.append(np.ascontiguousarray(img[:, :, ::-1]))     # Ultralytics treats numpy as BGR
        out = []
        for r in self.model.predict(imgs, verbose=False, device=self.device):
            p = r.probs.data.cpu().numpy()[self.order].astype(float)
            out.append(dict(zip(self.classes, calibrate(p, self.temperature).tolist())))
        return out


@dataclass(frozen=True)
class FrameMake:
    """Calibrated make probabilities of one frame of a truck."""
    camera: str
    frame: int
    probs: dict
    at_edge: bool = False        # box touches the image border (truck too close: no grille)

    @property
    def is_front(self) -> bool:
        return not self.at_edge and max(self.probs, key=self.probs.get) != NOT_VISIBLE


@dataclass
class FusedMake:
    make: Optional[str]          # a class, UNKNOWN, or None when make does not apply
    conf: float = 0.0            # mean probability of the top class
    top: Optional[str] = None    # top class even when below the threshold
    frames: int = 0              # frames averaged
    mean: dict = field(default_factory=dict)
    total: int = 0               # 561 frames of the truck (front or not)
    front: bool = False          # averaged over front frames only
    best_frame: Optional[int] = None   # averaged frame with the highest p(top): the card's picture

    @property
    def note(self) -> Optional[str]:
        if not self.total:
            return None
        which = "front frames" if self.front else "frames (no front frame)"
        return f"{self.frames} of {self.total} 561 {which}, p={self.conf:.2f}"


def fuse_make(frames: Iterable[FrameMake], vehicle_type: str, *, threshold: float = 0.5,
              applies_to: Iterable[str] = DEFAULT_APPLIES_TO,
              cameras: Iterable[str] = MAKE_CAMERAS) -> FusedMake:
    """Average a truck's make probabilities over its front frames; UNKNOWN below `threshold`.

    None when the vehicle type has no make in the model's sense (light
    vehicle, other); a truck of applicable or unknown type that 561 never
    classified is UNKNOWN. Without any front frame all frames are averaged.
    """
    if vehicle_type not in (UNKNOWN, TRUCK) and vehicle_type not in set(applies_to):
        return FusedMake(None)
    keep = set(cameras)
    frames = sorted((f for f in frames if f.camera in keep), key=lambda f: f.frame)
    if not frames:
        return FusedMake(UNKNOWN)
    front = [f for f in frames if f.is_front]
    used = front or frames
    classes = list(used[0].probs)
    mean = {c: float(np.mean([f.probs.get(c, 0.0) for f in used])) for c in classes}
    top = max(classes, key=mean.get)
    best = max(used, key=lambda f: f.probs.get(top, 0.0)).frame
    return FusedMake(top if mean[top] >= threshold else UNKNOWN, mean[top], top, len(used), mean,
                     total=len(frames), front=bool(front), best_frame=best)
