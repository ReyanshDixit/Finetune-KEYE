"""Internal completion chunks and contracted SSE binding."""
from __future__ import annotations

from dataclasses import dataclass

from .sse import completed_event, delta_event, usage_event

INTERNAL_DELTA = "internal.delta"
INTERNAL_USAGE = "internal.usage"
INTERNAL_COMPLETE = "internal.complete"
INTERNAL_ERROR = "internal.error"


@dataclass(frozen=True)
class InternalStreamEvent:
    kind: str
    text: str = ""
    usage: dict | None = None
    error: str | None = None


def iter_internal_stream(text, usage, chunk_tokens=4):
    """Yield internal completion chunks for tests and the API binder."""
    words = (text or "").split()
    if chunk_tokens < 1:
        chunk_tokens = 1
    if not words:
        yield InternalStreamEvent(kind=INTERNAL_DELTA, text="")
    for index in range(0, len(words), chunk_tokens):
        piece = " ".join(words[index : index + chunk_tokens])
        yield InternalStreamEvent(kind=INTERNAL_DELTA, text=piece)
    yield InternalStreamEvent(kind=INTERNAL_USAGE, usage=dict(usage or {}))
    yield InternalStreamEvent(kind=INTERNAL_COMPLETE, text=text or "", usage=dict(usage or {}))


def iter_contract_sse(message_id, text, usage, finish_reason="stop", chunk_tokens=4):
    """Yield contracted SSE frames for deltas, usage, and completion."""
    for event in iter_internal_stream(text, usage, chunk_tokens=chunk_tokens):
        if event.kind == INTERNAL_DELTA:
            yield delta_event(message_id, event.text)
        elif event.kind == INTERNAL_USAGE:
            yield usage_event(message_id, event.usage or {})
        elif event.kind == INTERNAL_COMPLETE:
            yield completed_event(message_id, finish_reason)
