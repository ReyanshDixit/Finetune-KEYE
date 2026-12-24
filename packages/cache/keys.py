"""SHA-256 cache keys. Raw prompts are hashed, never stored in the key string."""
from __future__ import annotations

import hashlib
import json
import re

_SPACE = re.compile(r"\s+")


def sha256_text(value):
    if not isinstance(value, str):
        raise TypeError("hash input must be a string")
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize_text(value):
    if value is None:
        return ""
    if not isinstance(value, str):
        raise TypeError("normalized text must be a string")
    return _SPACE.sub(" ", value).strip()


def prefix_cache_key(system_prompt):
    return sha256_text(normalize_text(system_prompt))


def context_hash(assembled_prompt):
    return sha256_text(normalize_text(assembled_prompt))


def _normalize_request(request):
    if not isinstance(request, dict):
        raise TypeError("request must be a mapping")
    payload = {
        "prompt": normalize_text(request.get("prompt", "")),
        "system_prompt": normalize_text(request.get("system_prompt", "")),
        "max_output_tokens": request.get("max_output_tokens"),
        "task": normalize_text(str(request.get("task", "answer"))),
        "messages": [],
    }
    for message in request.get("messages") or ():
        if isinstance(message, dict):
            payload["messages"].append(
                {
                    "role": normalize_text(str(message.get("role", ""))),
                    "content": normalize_text(str(message.get("content", ""))),
                }
            )
        else:
            payload["messages"].append({"role": "user", "content": normalize_text(str(message))})
    return payload


def response_cache_key(request, model, adapter, assembled_context_hash):
    material = {
        "request": _normalize_request(request),
        "model": normalize_text(str(model or "")),
        "adapter": normalize_text(str(adapter or "")),
        "context_hash": normalize_text(str(assembled_context_hash or "")),
    }
    encoded = json.dumps(material, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256_text(encoded)


def embedding_cache_key(text):
    return sha256_text(normalize_text(text).lower())
