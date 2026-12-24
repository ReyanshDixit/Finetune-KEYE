"""Internal streaming generator. Not an SSE wire protocol.

api/** will bind these internal events to Dots's merged
contracts/chat-stream.schema.json after issue #36 lands. This module does
not invent SSE event names or serialize text/event-stream frames.
"""
from __future__ import annotations

from dataclasses import dataclass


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
    """Yield internal completion chunks for a later API binder."""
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
