"""Select the Model One generation backend from the process environment."""
from __future__ import annotations

import os

from .models import load_catalog

ALLOWED_BACKENDS = frozenset({"ollama", "fake", "gemma-native"})
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_TIMEOUT = 60.0


class BackendConfigError(ValueError):
    """Raised when MODEL_ONE_BACKEND is set to an unsupported value."""

    def __init__(self, message):
        super().__init__(message)
        self.code = "invalid_backend"
        self.message = message
        self.retryable = False


def resolve_backend(*, cli=False, default=None):
    """Return an explicitly configured generation backend.

    The streaming CLI defaults to ``gemma-native`` when ``MODEL_ONE_BACKEND`` is unset.
    Library callers and automated tests default to ``fake`` so they stay offline.
    """
    raw = os.environ.get("MODEL_ONE_BACKEND")
    if raw is None or not str(raw).strip():
        if default in ALLOWED_BACKENDS:
            return default
        return "gemma-native" if cli else "fake"
    value = str(raw).strip().casefold()
    if value == "ollama":
        raise BackendConfigError("Only the managed Gemma runtime is supported; external model selection is retired")
    if value not in ALLOWED_BACKENDS:
        raise BackendConfigError("MODEL_ONE_BACKEND must be fake or gemma-native")
    return value


def ollama_host():
    raw = os.environ.get("OLLAMA_HOST", "").strip()
    return raw.rstrip("/") if raw else DEFAULT_OLLAMA_HOST


def ollama_model(catalog=None):
    raw = os.environ.get("OLLAMA_MODEL", "").strip()
    if raw:
        return raw
    catalog = catalog or load_catalog(legacy=True)
    record = catalog["by_id"]["model-one"]
    tagged = record.get("ollama_model")
    if isinstance(tagged, str) and tagged.strip():
        return tagged.strip()
    return "model-one"


def ollama_timeout_seconds():
    raw = os.environ.get("OLLAMA_TIMEOUT", "").strip()
    if not raw:
        return DEFAULT_OLLAMA_TIMEOUT
    try:
        value = float(raw)
    except ValueError as exc:
        raise BackendConfigError("OLLAMA_TIMEOUT must be a positive number") from exc
    if value <= 0:
        raise BackendConfigError("OLLAMA_TIMEOUT must be a positive number")
    return value
