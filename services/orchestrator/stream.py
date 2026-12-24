"""Internal completion chunks and contracted SSE binding."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .sse import completed_event, delta_event, usage_event

INTERNAL_DELTA = "internal.delta"
INTERNAL_USAGE = "internal.usage"
INTERNAL_COMPLETE = "internal.complete"
INTERNAL_ERROR = "internal.error"

_WORD = re.compile(r"\S+")


@dataclass(frozen=True)
class InternalStreamEvent:
    kind: str
    text: str = ""
    usage: dict | None = None
    error: str | None = None


def iter_text_chunks(text, chunk_tokens=4):
    """Yield contiguous slices whose concatenation equals the original text.

    Chunks stay near ``chunk_tokens`` words, but every original character is
    kept, including newlines, tabs, repeated spaces, and leading or trailing
    whitespace. Clients reconstruct the completion with ``"".join(deltas)``.
    """
    source = "" if text is None else text
    if type(chunk_tokens) is not int or chunk_tokens < 1:
        chunk_tokens = 1
    if source == "":
        yield ""
        return
    matches = list(_WORD.finditer(source))
    if not matches:
        yield source
        return
    start = 0
    words_in_chunk = 0
    last_index = len(matches) - 1
    for index, _match in enumerate(matches):
        words_in_chunk += 1
        at_chunk_end = words_in_chunk >= chunk_tokens or index == last_index
        if not at_chunk_end:
            continue
        end = len(source) if index == last_index else matches[index + 1].start()
        yield source[start:end]
        start = end
        words_in_chunk = 0


def iter_internal_stream(text, usage, chunk_tokens=4):
    """Yield internal completion chunks for tests and the API binder."""
    source = "" if text is None else text
    for piece in iter_text_chunks(source, chunk_tokens=chunk_tokens):
        yield InternalStreamEvent(kind=INTERNAL_DELTA, text=piece)
    yield InternalStreamEvent(kind=INTERNAL_USAGE, usage=dict(usage or {}))
    yield InternalStreamEvent(kind=INTERNAL_COMPLETE, text=source, usage=dict(usage or {}))


def iter_contract_sse(message_id, text, usage, finish_reason="stop", chunk_tokens=4):
    """Yield contracted SSE frames for deltas, usage, and completion."""
    for event in iter_internal_stream(text, usage, chunk_tokens=chunk_tokens):
        if event.kind == INTERNAL_DELTA:
            yield delta_event(message_id, event.text)
        elif event.kind == INTERNAL_USAGE:
            yield usage_event(message_id, event.usage or {})
        elif event.kind == INTERNAL_COMPLETE:
            yield completed_event(message_id, finish_reason)
