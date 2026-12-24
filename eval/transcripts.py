"""Fail-closed loader and scorer for redacted runtime transcripts."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USAGE_SCHEMA_PATH = ROOT / "contracts" / "usage.schema.json"
STREAM_SCHEMA_PATH = ROOT / "contracts" / "chat-stream.schema.json"

CONTRACT_EVENTS = (
    "message.start", "message.delta", "message.usage", "message.completed", "error", "tool.status",
)
ALLOWED_ROLES = {"system", "user", "assistant", "tool"}
ALLOWED_RECORD_KEYS = {"messages", "usage", "events", "language", "category", "prompt_id"}
ALLOWED_MESSAGE_KEYS = {"role", "content"}
FORBIDDEN_KEYS = {
    "user_id", "userid", "email", "e-mail", "ip", "ip_address", "session_token", "session_id",
    "account_id", "account", "api_key", "apikey", "authorization", "bearer", "password",
    "passwd", "secret", "token", "access_token", "env", "environment", "openai_api_key",
    "hf_token", "OPENAI_API_KEY", "HF_TOKEN",
}
SECRET_VALUE = re.compile(
    r"(?i)(?:-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|"
    r"\b(?:sk-|ghp_|gho_|github_pat_|xox[baprs]-)[A-Za-z0-9_-]{12,}|"
    r"\bAKIA[0-9A-Z]{16}\b|"
    r"\bbearer\s+[A-Za-z0-9._\-]+|"
    r"\b(?:api[_-]?key|access[_-]?token|secret|password|hf_token|openai_api_key)\b\s*[:=]\s*\S+)"
)
EMAIL_VALUE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
ENV_VALUE = re.compile(r"\b(?:OPENAI_API_KEY|HF_TOKEN|AWS_SECRET_ACCESS_KEY|DATABASE_URL)\b")

EVENT_FIELDS = {
    "message.start": {"request_id", "message_id", "role", "model"},
    "message.delta": {"message_id", "delta"},
    "message.usage": {"message_id", "usage"},
    "message.completed": {"message_id", "finish_reason"},
    "error": {"code", "message", "retryable"},
    "tool.status": {"name", "state"},
}

class TranscriptError(ValueError):
    """Raised when a transcript record fails privacy or contract checks."""

def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def load_jsonl(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _walk_keys(value, path="$"):
    if isinstance(value, dict):
        for key, child in value.items():
            yield path, key
            yield from _walk_keys(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk_keys(child, f"{path}[{index}]")

def _walk_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _walk_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_strings(child)

def _forbidden_key(key):
    folded = str(key).casefold()
    return folded in {item.casefold() for item in FORBIDDEN_KEYS} or str(key) in FORBIDDEN_KEYS

def validate_usage(usage, path="usage"):
    errors = []
    schema = _load_json(USAGE_SCHEMA_PATH)
    if not isinstance(usage, dict):
        return [f"{path}: usage must be an object"]
    extra = set(usage) - set(schema.get("properties", {}))
    missing = [key for key in schema.get("required", []) if key not in usage]
    if extra:
        errors.append(f"{path}: extra usage fields {sorted(extra)}")
    if missing:
        errors.append(f"{path}: missing usage fields {missing}")
    for key in ("prompt_tokens", "completion_tokens", "cached_tokens", "retrieval_tokens"):
        if key in usage and (type(usage[key]) is not int or usage[key] < 0):
            errors.append(f"{path}.{key} must be an integer >= 0")
    ratio = usage.get("compression_ratio")
    if "compression_ratio" in usage and (type(ratio) not in (int, float) or not 0 <= float(ratio) <= 1):
        errors.append(f"{path}.compression_ratio must be in [0, 1]")
    return errors

def validate_event(frame, path="event"):
    errors = []
    if not isinstance(frame, dict):
        return [f"{path}: event frame must be an object"]
    extra = set(frame) - {"event", "data"}
    if extra:
        errors.append(f"{path}: extra event fields {sorted(extra)}")
    event = frame.get("event")
    data = frame.get("data")
    if event not in CONTRACT_EVENTS:
        errors.append(f"{path}: unknown event type {event!r}")
        return errors
    if not isinstance(data, dict):
        errors.append(f"{path}.data must be an object")
        return errors
    required = EVENT_FIELDS[event]
    missing = [key for key in required if key not in data]
    extra_data = set(data) - required
    if missing:
        errors.append(f"{path}.data missing {missing}")
    if extra_data:
        errors.append(f"{path}.data extra fields {sorted(extra_data)}")
    if event == "message.usage":
        errors.extend(validate_usage(data.get("usage"), f"{path}.data.usage"))
    if event == "error" and "retryable" in data and type(data.get("retryable")) is not bool:
        errors.append(f"{path}.data.retryable must be a boolean")
    return errors

def privacy_errors(record, path="$"):
    errors = []
    for location, key in _walk_keys(record, path):
        if _forbidden_key(key):
            errors.append(f"{location}.{key}: forbidden identifier, secret, or environment key")
    for text in _walk_strings(record):
        if SECRET_VALUE.search(text) or EMAIL_VALUE.search(text) or ENV_VALUE.search(text):
            errors.append(f"{path}: secret, email, or environment value present")
            break
    return errors

def validate_record(record, index=0):
    path = f"transcript[{index}]"
    errors = []
    if not isinstance(record, dict):
        return [f"{path}: record must be an object"]
    extra = set(record) - ALLOWED_RECORD_KEYS
    if extra:
        errors.append(f"{path}: extra fields {sorted(extra)}")
    errors.extend(privacy_errors(record, path))
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        errors.append(f"{path}.messages must be a non-empty array")
    else:
        roles = []
        for msg_index, message in enumerate(messages):
            msg_path = f"{path}.messages[{msg_index}]"
            if not isinstance(message, dict):
                errors.append(f"{msg_path} must be an object")
                continue
            extra_msg = set(message) - ALLOWED_MESSAGE_KEYS
            if extra_msg:
                errors.append(f"{msg_path} extra fields {sorted(extra_msg)}")
            role, content = message.get("role"), message.get("content")
            if role not in ALLOWED_ROLES:
                errors.append(f"{msg_path}.role is not a supported message role")
            if not isinstance(content, str):
                errors.append(f"{msg_path}.content must be a string")
            roles.append(role)
        if "user" not in roles or "assistant" not in roles:
            errors.append(f"{path}.messages must include user and assistant turns")
    errors.extend(validate_usage(record.get("usage"), f"{path}.usage"))
    events = record.get("events")
    if not isinstance(events, list) or not events:
        errors.append(f"{path}.events must be a non-empty array of contract events")
    else:
        for event_index, frame in enumerate(events):
            errors.extend(validate_event(frame, f"{path}.events[{event_index}]"))
    for key in ("language", "category", "prompt_id"):
        if key in record and (not isinstance(record[key], str) or not record[key].strip()):
            errors.append(f"{path}.{key} must be a non-empty string when present")
    return errors

def validate_transcripts(records):
    errors = []
    if not records:
        return ["transcript file is empty; fail closed"]
    for index, record in enumerate(records):
        errors.extend(validate_record(record, index))
    return errors

def last_content(messages, role):
    for message in reversed(messages or []):
        if message.get("role") == role and str(message.get("content") or "").strip():
            return str(message["content"])
    return ""

def records_to_rows(records):
    rows = []
    for index, record in enumerate(records):
        messages = record.get("messages") or []
        prompt_id = record.get("prompt_id") or f"t{index}"
        rows.append({
            "id": prompt_id,
            "prompt": last_content(messages, "user"),
            "answer": last_content(messages, "assistant"),
            "language": record.get("language") or "und",
            "category": record.get("category") or "conversation",
            "usage": dict(record.get("usage") or {}),
            "events": list(record.get("events") or []),
        })
    return rows

def aggregate_usage(rows):
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "retrieval_tokens": 0}
    ratios = []
    for row in rows:
        usage = row.get("usage") or {}
        for key in totals:
            totals[key] += int(usage.get(key) or 0)
        ratios.append(float(usage.get("compression_ratio", 1.0)))
    totals["compression_ratio"] = min(ratios) if ratios else 1.0
    return totals

def load_and_validate(path):
    records = load_jsonl(path)
    errors = validate_transcripts(records)
    if errors:
        raise TranscriptError("; ".join(errors))
    return records
