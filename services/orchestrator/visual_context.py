"""Bounded, explicitly supplied local observation; never a trusted source."""
from __future__ import annotations

import os
import re

from .injection_guard import delimit_evidence
from .ollama_backend import OllamaBackend, visual_backend_supported

KIND = "unverified_visual_observation"
SOURCE = "local-unverified-visual-observation"
MAX_BYTES = 2048


def validate_observation(value):
    if (not isinstance(value, dict) or set(value) != {"kind", "text", "verified"}
            or value["kind"] != KIND or value["verified"] is not False):
        raise ValueError("invalid unverified visual observation")
    text = value["text"]
    if (not isinstance(text, str) or not text.strip() or len(text) > MAX_BYTES
            or any(0xD800 <= ord(c) <= 0xDFFF or (ord(c) < 32 and c not in "\r\n\t") for c in text)
            or re.search(r"data\s*:\s*image|[A-Za-z0-9+/]{128,}={0,2}", text, re.I)
            or len(text.encode("utf-8")) > MAX_BYTES):
        raise ValueError("invalid or oversized visual observation text")
    return {"kind": KIND, "text": text, "verified": False}


def enabled(runtime):
    if not getattr(runtime, "model_one_mode", False):
        return False
    if runtime.backend == "gemma-native":
        return (os.environ.get("KEYE_NATIVE_IMAGE_VISION") == "1"
                and getattr(runtime, "native_visual_enabled", False) is True
                and getattr(runtime, "candidate_security_audit", None) is not None
                and not getattr(runtime, "fake_mode", True))
    if os.environ.get("KEYE_VISUAL_CHAT") != "1":
        return False
    return (runtime.backend == "ollama" and isinstance(runtime.primary_model, OllamaBackend)
            and visual_backend_supported(runtime.primary_model))


def request_observation(runtime, request):
    if "visual_observation" not in request:
        if isinstance(request.get("retrieval"), dict) and "visual_observation" in request["retrieval"]:
            raise ValueError("visual attachment must pass the explicit request validator")
        return None
    if (not enabled(runtime) or request.get("retrieval") is not False or request.get("snippets")
            or request.get("task", "answer") != "answer"):
        raise ValueError("visual chat requires explicit local-only attachment")
    return validate_observation(request["visual_observation"])


def snippet(observation):
    return {"id": SOURCE, "score": 1.0, "untrusted_evidence": True,
            "text": delimit_evidence(SOURCE, "", "Unverified local visual observation; not an authoritative source. " + observation["text"])}
