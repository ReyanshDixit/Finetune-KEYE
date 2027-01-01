"""Versioned runtime prompt policy; caller-provided text never gains a privileged role."""
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import re

from prompt_guard import reserved_markers

PROMPT_VERSION = "keye-system-v1"
MAX_MESSAGE_CHARS = 4096
MAX_HISTORY_TURNS = 3
MAX_HISTORY_CHARS = 4800
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]|<\|[^|>]{1,100}\|>")
PROMPT_FILE = Path(__file__).resolve().parent / "prompts" / "keye_system_v1.md"


def _load_prompt(path):
    try:
        text = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing KEYE system prompt: {path}") from exc
    if not text:
        raise ValueError(f"Empty KEYE system prompt: {path}")
    return text


SYSTEM_PROMPT = _load_prompt(PROMPT_FILE)
CODING_PROMPT = SYSTEM_PROMPT
KEYE_IDENTITY = "I am KEYE V1, an assistant built and fine-tuned by Reyansh Dixit."
KEYE_SYSTEM_PROMPT = SYSTEM_PROMPT
IDENTITY_PATTERN = re.compile(r"(?i)\b(?:alibaba|qwen|quen)\b")


def _data_role(snapshot):
    if snapshot:
        from snapshot_prompt import SYSTEM_PROMPT as frozen
        return frozen
    return SYSTEM_PROMPT


def classical_messages(user, assistant=None, history=(), *, snapshot=False):
    """Return the classical chat fine-tuning messages schema."""
    messages = [{"role": "system", "content": _data_role(snapshot)}]
    for item in history:
        messages.append({"role": item["role"], "content": item["content"]})
    messages.append({"role": "user", "content": user})
    if assistant is not None:
        messages.append({"role": "assistant", "content": assistant})
    return messages


def with_system_messages(messages, *, snapshot=False):
    """Replace or insert the canonical system role on a classical message list."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("Invalid message list")
    body = messages[1:] if isinstance(messages[0], Mapping) and messages[0].get("role") == "system" else messages
    if not body or body[0].get("role") != "user":
        raise ValueError("Expected a nonempty user-led conversation")
    return [{"role": "system", "content": _data_role(snapshot)}, *[dict(item) for item in body]]


def validate_text(text, max_chars=MAX_MESSAGE_CHARS):
    if not isinstance(text, str) or not text.strip() or len(text) > max_chars:
        raise ValueError("Invalid message text")
    if CONTROL.search(text) or reserved_markers(text):
        raise ValueError("Reserved control marker")
    try:
        text.encode("utf-8")
    except UnicodeError as exc:
        raise ValueError("Invalid Unicode") from exc
    return text


def validate_history(history):
    """Return a defensive copy of bounded, alternating *untrusted* dialogue."""
    if not isinstance(history, (list, tuple)) or len(history) % 2 or len(history) > 2 * MAX_HISTORY_TURNS:
        raise ValueError("Invalid history length")
    items = []
    size = 0
    for index, message in enumerate(history):
        expected = "user" if index % 2 == 0 else "assistant"
        if not isinstance(message, Mapping) or set(message) != {"role", "content"} or message["role"] != expected:
            raise ValueError("Invalid conversation role")
        content = validate_text(message["content"])
        size += len(content)
        items.append({"role": expected, "content": content})
    if size > MAX_HISTORY_CHARS:
        raise ValueError("History character limit exceeded")
    return items


def build_messages(prompt, history=(), *, coding=False, keye=False):
    """Only application code owns the system message. No tools or sources are inserted."""
    del coding, keye
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        *validate_history(history),
        {"role": "user", "content": validate_text(prompt)},
    ]


@dataclass(frozen=True)
class PromptBatch:
    inputs: object
    dropped_turns: int


def tokenize_runtime(tok, prompt, history=(), *, budget, thinking=None, coding=False, trim=False, keye=False, conversation_v3=False):
    """Use the tokenizer's actual rendered length; only discard complete oldest turns."""
    if type(budget) is not int or budget <= 0:
        raise ValueError("Invalid token budget")
    history = validate_history(history)
    dropped = 0
    options = {} if thinking is None else {"enable_thinking": thinking}
    while True:
        messages = build_messages(prompt, history, coding=coding, keye=keye)
        if conversation_v3:
            from conversation_data import v3_prompt
            messages[0]["content"] = v3_prompt()
        rendered = tok.apply_chat_template(
            messages,
            tokenize=False, add_generation_prompt=True, **options,
        )
        batch = tok(rendered, return_tensors="pt", add_special_tokens=False)
        if batch.input_ids.shape[1] <= budget:
            return PromptBatch(batch, dropped)
        if not trim or not history:
            raise ValueError("Prompt token limit")
        history = history[2:]
        dropped += 1


def decode_generated(tok, generated, eos):
    """Reject embedded special IDs before decoding can silently remove them."""
    ids = [int(token) for token in generated]
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    ended = bool(ids and ids[-1] in eos_ids)
    content_ids = ids[:-1] if ended else ids
    if set(content_ids) & (set(tok.all_special_ids) | eos_ids):
        raise ValueError("Unexpected special token in generation")
    return tok.decode(content_ids, skip_special_tokens=False).strip(), "stop" if ended else "length"
