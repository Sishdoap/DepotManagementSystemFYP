"""Licence-plate detector (FR4): data preparation helpers and the detector seam.

The plate reader used so far (backend/text_reading/truck_reads.py + backend/plates/plate_reading.py) runs
PaddleOCR on the whole truck crop and keeps text lines that look like a
Malaysian plate and sit low on the truck. That finds fleet numbers and
misses small or blurred plates. FR4 asks for a trained plate detector
(supervisor: external training data), so a detector is trained on

- the Roboflow "License Plate (Malaysia)" dataset (CC BY 4.0, cite: "License
  Plate (Malaysia) Dataset", FYP, Roboflow Universe, 2024; v2, 1 class), and
- depot frames from camera 561 (the other repo's "161"), boxed by the user
  in truck_vision_pipeline_claude (scripts/plate_frames.py → plate_tool.py).

**Day split (this repo's rules, not the other repo's):** 12–14 Nov train,
15 Nov validation, 16–17 Nov depot *test* — scored once after the model is
frozen, never used to train or tune (they are this repo's FR4 test days;
in the other repo 16 Nov is validation and 17 Nov training, so its
`plate_yolo` export is not used here). See backend/plates/training/build_plate_dataset.py.

The depot images are the other repo's "region images": the COCO truck box
padded by 10% per side plus 15% of the box height below it (the front plate
often sits at the bottom edge of the box). Boxes are stored in full-frame
pixels; `region_yolo_lines` converts them to YOLO labels of the region.

**Reading** (`read_detected_plates`): the detector runs on the truck crop
the pipeline already saves (box + 10%; backend.detection.live_tracking.CropSpool), each
plate box is cut out with a margin, enlarged so the plate is at least
`min_plate_h` pixels high, and read by PaddleOCR on its own. The text then
goes through the unchanged backend.plates.plate_reading rules (format, look-alike fixes,
two-line joining, 4-digit vehicle plates) and per-truck voting. The
position rule of the OCR-only reader (text in the lower 60% of the truck)
is dropped: the detector decides what is a plate.

`PlateDetector` is the seam: `UltralyticsPlateDetector` in production, a
fake in tests.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class PlateBox:
    """A detected plate, pixels of the image given to the detector."""
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float


class PlateDetector(ABC):
    """Finds licence plates in an RGB truck crop."""

    conf_threshold: float = 0.25

    @abstractmethod
    def detect(self, image_rgb: np.ndarray) -> list[PlateBox]:
        ...


class UltralyticsPlateDetector(PlateDetector):
    """The trained YOLO plate detector (models/plate_detector.pt + its card).

    The card (models/plate_detector_card.json) holds the sha256 of the
    weights, imgsz and the confidence threshold chosen on the validation
    split. ultralytics is imported here, not at module level.
    """

    def __init__(self, weights="models/plate_detector.pt", card="models/plate_detector_card.json",
                 device: Optional[str] = None):
        from backend.vehicles.vehicle_type import sha256_of
        card = json.loads(Path(card).read_text())
        digest = sha256_of(weights)
        if digest != card["weights_sha256"]:
            raise RuntimeError(f"{weights} sha256 {digest[:8]}… does not match the plate card "
                               f"({card['weights_sha256'][:8]}…)")
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.imgsz = int(card["imgsz"])
        self.conf_threshold = float(card["conf_threshold"])
        self.device = device
        self.card = card

    def detect(self, image_rgb: np.ndarray) -> list[PlateBox]:
        bgr = np.ascontiguousarray(image_rgb[:, :, ::-1])      # Ultralytics treats numpy as BGR
        r = self.model.predict(bgr, imgsz=self.imgsz, conf=self.conf_threshold, verbose=False,
                               device=self.device)[0]
        return [PlateBox(*map(float, b), float(c))
                for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]


def plate_patch(image_rgb: np.ndarray, box: PlateBox, *, margin: float = 0.15,
                min_plate_h: int = 96, max_scale: float = 4.0):
    """The plate cut out with `margin` of its size per side and enlarged so the plate is at
    least `min_plate_h` px high; returns (patch, (ox, oy) of the cut in the image, scale)."""
    h, w = image_rgb.shape[:2]
    bw, bh = box.x2 - box.x1, box.y2 - box.y1
    x1 = max(0, int(box.x1 - margin * bw))
    y1 = max(0, int(box.y1 - margin * bh))
    x2 = min(w, int(np.ceil(box.x2 + margin * bw)))
    y2 = min(h, int(np.ceil(box.y2 + margin * bh)))
    cut = image_rgb[y1:y2, x1:x2]
    scale = min(max_scale, max(1.0, min_plate_h / max(bh, 1.0)))
    if scale > 1.0 and cut.size:
        import cv2
        cut = cv2.resize(cut, (round(cut.shape[1] * scale), round(cut.shape[0] * scale)),
                         interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(cut), (x1, y1), scale


def read_detected_plates(reader, detector: PlateDetector, crop_rgb: np.ndarray, *,
                         truck_box, origin, camera: str = "", frame: int = 0):
    """Plate candidates (backend.plates.plate_reading.PlateRead) of one truck crop via the detector.

    `truck_box` is the detection box in frame pixels and `origin` the crop's
    top-left corner in the frame (backend.text_reading.crops.SpooledCrop), so the
    candidates' boxes are fractions of the truck box like the OCR-only reader's.
    """
    from backend.plates.plate_reading import Fragment, plates_in_frame
    tx1, ty1, tx2, ty2 = truck_box
    bw, bh = max(tx2 - tx1, 1e-6), max(ty2 - ty1, 1e-6)
    ox, oy = origin
    out, seen = [], set()
    for pb in detector.detect(crop_rgb):
        patch, (px, py), s = plate_patch(crop_rgb, pb)
        if patch.size == 0:
            continue
        frags = []
        for t in reader.read(patch):
            xs = [p[0] / s + px + ox for p in t.poly]
            ys = [p[1] / s + py + oy for p in t.poly]
            frags.append(Fragment(t.text, t.conf, (min(xs) - tx1) / bw, (min(ys) - ty1) / bh,
                                  (max(xs) - tx1) / bw, (max(ys) - ty1) / bh))
        for r in plates_in_frame(frags, min_y=float("-inf"), camera=camera, frame=frame):
            if r.plate not in seen:                  # one vote per plate per frame
                seen.add(r.plate)
                out.append(r)
    return out


def parse_boxes(text: str) -> list[tuple[float, float, float, float]]:
    """'x1 y1 x2 y2;x1 y1 x2 y2' -> boxes (empty string -> no box)."""
    out = []
    for part in (text or "").split(";"):
        vals = part.split()
        if len(vals) == 4:
            out.append(tuple(float(v) for v in vals))
    return out


def region_yolo_lines(boxes: Sequence[tuple[float, float, float, float]],
                      region: tuple[float, float, float, float], cls: int = 0) -> list[str]:
    """YOLO label lines ('cls cx cy w h', normalised) of full-frame boxes inside a region
    image whose top-left is (x0, y0) in the frame. Boxes are clipped to the region;
    a box with nothing left inside it is dropped."""
    x0, y0, x1, y1 = region
    rw, rh = x1 - x0, y1 - y0
    lines = []
    for bx1, by1, bx2, by2 in boxes:
        a, b = max(bx1, x0) - x0, max(by1, y0) - y0
        c, d = min(bx2, x1) - x0, min(by2, y1) - y0
        if c <= a or d <= b:
            continue
        lines.append(f"{cls} {(a + c) / 2 / rw:.6f} {(b + d) / 2 / rh:.6f} "
                     f"{(c - a) / rw:.6f} {(d - b) / rh:.6f}")
    return lines
