"""Text lines in a picture: the OCR seam (`TextReader`) and PaddleOCR behind it."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np



@dataclass(frozen=True)
class TextBox:
    """One OCR text line: text, confidence, polygon in image pixels."""
    text: str
    conf: float
    poly: tuple[tuple[float, float], ...]


class TextReader(ABC):
    """Finds and reads text lines in an RGB image."""

    @abstractmethod
    def read(self, image_rgb: np.ndarray) -> list[TextBox]:
        ...


def start_paddle_ocr(use_gpu: bool, det_max_side: Optional[int] = None,
                     gpu_mem_mb: Optional[int] = None):
    """PaddleOCR with this project's settings.

    `det_max_side` caps the image size used for *text detection* (the
    found text lines are still recognised from the full-resolution
    image). By default PP-OCRv5 detects at full resolution, so a
    4000-px side-camera crop at four rotations is a long, memory-hungry
    GPU job; on a GPU that also drives the display and another
    program, the PC ran out of memory, the screen blinked black and
    Paddle died with CUDA error 999 (2026-11-13). Footage readers
    pass 1920.

    `gpu_mem_mb` caps the GPU memory Paddle's allocator may take
    (FLAGS_gpu_memory_limit_mb). Over the cap Paddle raises an
    out-of-memory error instead of growing until Windows starts
    spilling GPU memory into system RAM. It is read when paddle is
    first imported, so it only applies if paddle is not imported yet.
    """
    import os
    import sys
    for flag in ("FLAGS_use_mkldnn", "FLAGS_enable_pir_in_executor", "FLAGS_enable_pir_api"):
        os.environ.setdefault(flag, "0")     # Paddle 3.x crashes with the new executor + oneDNN
    if gpu_mem_mb is not None:
        if "paddle" in sys.modules:
            import warnings
            warnings.warn("paddle already imported; gpu_mem_mb not applied")
        os.environ["FLAGS_gpu_memory_limit_mb"] = str(int(gpu_mem_mb))
    from paddleocr import PaddleOCR
    limits = ({} if det_max_side is None
              else {"text_det_limit_type": "max", "text_det_limit_side_len": det_max_side})
    return PaddleOCR(
        lang="en",
        use_textline_orientation=True,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        device="gpu" if use_gpu else "cpu",
        enable_mkldnn=False,
        text_recognition_model_name="PP-OCRv5_server_rec",
        text_det_thresh=0.2,
        text_det_box_thresh=0.4,
        text_det_unclip_ratio=2.0,
        **limits,
    )


class PaddleTextReader(TextReader):
    """PaddleOCR with the project's settings and the footage memory caps."""

    def __init__(self, use_gpu: bool = True, det_max_side: Optional[int] = 1920,
                 gpu_mem_mb: Optional[int] = 6144):
        self._paddle = start_paddle_ocr(use_gpu, det_max_side=det_max_side, gpu_mem_mb=gpu_mem_mb)

    def read(self, image_rgb: np.ndarray) -> list[TextBox]:
        res = self._paddle.predict(np.ascontiguousarray(image_rgb))[0]
        return [TextBox(t, float(c), tuple((float(x), float(y)) for x, y in poly))
                for t, c, poly in zip(res["rec_texts"], res["rec_scores"], res["rec_polys"])
                if t.strip()]
