from __future__ import annotations

import os
import sys
from pathlib import Path

from .native_ocr import LocalOCR, SWIFT, _recognize
from .vision import VisionError
from .visual_context import MAX_BYTES

HELPER = Path(__file__).resolve().parent / "native" / "macos_image_vision.swift"
MODEL = "macos-vision-image-observation"
LIMITATION = ("Unverified macOS Vision category predictions and recognized text. Labels may be wrong; "
              "they do not establish identity, authenticity, exact counts, or spatial relationships. "
              "The text model receives only this observation, not the image pixels.")


def _observe(image):
    return _recognize(image, helper=HELPER)


class LocalImageVision(LocalOCR):
    frames_enabled = False

    def __init__(self, runner=_observe):
        super().__init__(runner)

    @classmethod
    def from_environment(cls):
        if os.environ.get("KEYE_NATIVE_IMAGE_VISION") != "1" or sys.platform != "darwin":
            return None
        if not SWIFT.is_file() or not HELPER.is_file():
            return None
        return cls()

    def analyze(self, payload):
        result = super().analyze(payload)
        text = result["observation"]
        if len(text.encode("utf-8")) > MAX_BYTES:
            raise VisionError("Visual observation exceeds the local attachment limit", 422)
        return {**result, "model": MODEL, "limitation": LIMITATION, "verified": False}
