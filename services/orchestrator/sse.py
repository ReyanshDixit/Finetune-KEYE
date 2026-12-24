"""Encode contracted SSE frames for POST /v1/chat/stream."""
from __future__ import annotations

import json

CONTRACT_EVENTS = (
    "message.start",
    "message.delta",
    "message.usage",
    "message.completed",
    "error",
    "tool.status",
)


def encode_sse(event, data):
    if event not in CONTRACT_EVENTS:
        raise ValueError("undeclared stream event")
    if not isinstance(data, dict):
        raise TypeError("SSE data must be an object")
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=True)
    return f"event: {event}\ndata: {payload}\n\n"


def start_event(request_id, message_id, role, model):
    return encode_sse(
        "message.start",
        {
            "request_id": request_id,
            "message_id": message_id,
            "role": role,
            "model": model,
        },
    )


def delta_event(message_id, delta):
    return encode_sse("message.delta", {"message_id": message_id, "delta": delta})


def usage_event(message_id, usage):
    return encode_sse("message.usage", {"message_id": message_id, "usage": dict(usage)})


def completed_event(message_id, finish_reason):
    return encode_sse(
        "message.completed",
        {"message_id": message_id, "finish_reason": finish_reason},
    )


def error_event(code, message, retryable):
    return encode_sse(
        "error",
        {"code": code, "message": message, "retryable": bool(retryable)},
    )


def tool_status_event(name, state):
    return encode_sse("tool.status", {"name": name, "state": state})
