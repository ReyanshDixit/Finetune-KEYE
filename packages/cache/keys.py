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
    """Collapse whitespace for prefix and embedding keys."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise TypeError("normalized text must be a string")
    return _SPACE.sub(" ", value).strip()


def exact_text(value):
    """Keep newlines, indentation, and internal spacing for response keys."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise TypeError("exact text must be a string")
    return value


def prefix_cache_key(system_prompt):
    return sha256_text(normalize_text(system_prompt))


def context_hash(assembled_prompt):
    # Response lookups must distinguish code indentation and line breaks.
    return sha256_text(exact_text(assembled_prompt))


def _exact_request(request):
    if not isinstance(request, dict):
        raise TypeError("request must be a mapping")
    payload = {
        "prompt": exact_text(request.get("prompt", "")),
        "prefix": exact_text(request.get("prefix", "")),
        "search_status": request.get("search_status"),
        "system_prompt": exact_text(request.get("system_prompt", "")),
        "max_output_tokens": request.get("max_output_tokens"),
        "task": normalize_text(str(request.get("task", "answer"))),
        "messages": [],
    }
    for message in request.get("messages") or ():
        if isinstance(message, dict):
            content = message.get("content", "")
            if content is None:
                content = ""
            if not isinstance(content, str):
                content = str(content)
            payload["messages"].append(
                {
                    "role": normalize_text(str(message.get("role", ""))),
                    "content": exact_text(content),
                }
            )
        else:
            payload["messages"].append({"role": "user", "content": exact_text(str(message))})
    return payload


def response_cache_key(request, model, adapter, assembled_context_hash):
    material = {
        "request": _exact_request(request),
        "model": normalize_text(str(model or "")),
        "adapter": normalize_text(str(adapter or "")),
        "context_hash": exact_text(str(assembled_context_hash or "")),
    }
    encoded = json.dumps(material, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256_text(encoded)


def embedding_cache_key(text):
    return sha256_text(normalize_text(text).lower())
