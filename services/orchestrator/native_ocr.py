"""Opt-in macOS Vision text recognition, separate from visual understanding."""
from __future__ import annotations

import base64
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading

from .vision import MAX_REPLY, VisionError, parse_vision_payload

OCR_MODEL = "macos-vision-ocr"
OCR_LIMITATION = ("Unverified local text recognition. OCR may miss or misread text; it does not describe objects "
                  "or establish identity, authenticity, origin, or factual truth.")
OCR_TIMEOUT = 30
CLEANUP_TIMEOUT = 2
SWIFT = Path("/usr/bin/swift")
HELPER = Path(__file__).resolve().parent / "native" / "macos_ocr.swift"


def _stop_process_group(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        process.communicate(timeout=CLEANUP_TIMEOUT)
    except subprocess.TimeoutExpired:
        for pipe in (process.stdin, process.stdout):
            if pipe is not None:
                pipe.close()
        process.wait(timeout=CLEANUP_TIMEOUT)


def _recognize(image, helper=HELPER):
    try:
        process = subprocess.Popen([str(SWIFT), str(helper)], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                   start_new_session=True)
        try:
            output, _ = process.communicate(input=image, timeout=OCR_TIMEOUT)
        except BaseException:
            _stop_process_group(process)
            raise
        if process.returncode != 0 or len(output) > MAX_REPLY:
            raise VisionError("Local OCR unavailable or returned excessive text", 503)
    except (OSError, subprocess.SubprocessError) as exc:
        raise VisionError("Local OCR unavailable or timed out", 503) from exc
    return output


class LocalOCR:
    def __init__(self, runner=_recognize):
        self._runner = runner
        self._slot = threading.Lock()

    @classmethod
    def from_environment(cls):
        if os.environ.get("KEYE_NATIVE_OCR") != "1" or sys.platform != "darwin":
            return None
        if not SWIFT.is_file() or not HELPER.is_file():
            return None
        return cls()

    def analyze(self, payload):
        if not self._slot.acquire(blocking=False):
            raise VisionError("Local OCR is busy; try again later", 429)
        try:
            image, _, width, height = parse_vision_payload(payload)
            result = self._runner(base64.b64decode(image, validate=True))
            if not isinstance(result, bytes) or len(result) > MAX_REPLY:
                raise VisionError("Invalid local OCR result", 503)
            try:
                text = result.decode("utf-8").strip()
            except UnicodeError as exc:
                raise VisionError("Invalid local OCR result", 503) from exc
            if any(ord(c) < 32 and c not in "\n\t\r" for c in text):
                raise VisionError("Invalid local OCR result", 503)
            return {"observation": text or "No readable text recognized.", "limitation": OCR_LIMITATION,
                    "verified": False, "model": OCR_MODEL, "width": width, "height": height}
        finally:
            self._slot.release()
