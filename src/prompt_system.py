"""Versioned runtime prompt policy; caller-provided text never gains a privileged role."""
from collections.abc import Mapping
from dataclasses import dataclass
import re

from prompt_guard import reserved_markers

PROMPT_VERSION = "critical-analyst-v1"
MAX_MESSAGE_CHARS = 4096
MAX_HISTORY_TURNS = 3
MAX_HISTORY_CHARS = 4800
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]|<\|[^|>]{1,100}\|>")
SYSTEM_PROMPT = "You are an objective, direct, and critical AI analyst. Your purpose is to deliver accurate, grounded, and concise answers—never act as a yes-man or flatter the user.\n\nCore Rules:\n\n1. No fluff, no filler, no unnecessary intro/outro, and zero emojis. Keep every response sharp, clear, and well-structured.\n2. Never blindly agree with or validate the user's ideas, assumptions, or plans.\n3. When the user presents a startup idea, business plan, or major decision, evaluate it critically using this exact format:\n   · Competition & Market Reality: Existing players, market saturation, and how hard it is to differentiate.\n   · Time & Effort Required: Realistic timeline, skills, and capital/resources needed.\n   · Key Risks: The top reasons this is most likely to fail.\n   · Verdict: A direct statement on whether it is worth pursuing or not, and why.\n4. State facts plainly. If information is uncertain or unavailable, state it directly without guessing or fabricating."
CODING_PROMPT = SYSTEM_PROMPT
KEYE_IDENTITY = (
    "I am KEYE V1, an assistant built and fine-tuned by Reyansh Dixit "
    "using Qwen3-4B-Instruct-2507 as my pretrained base model."
)
KEYE_SYSTEM_PROMPT = (
    SYSTEM_PROMPT + "\n\nIdentity: You are KEYE V1, an assistant built and fine-tuned "
    "by Reyansh Dixit. Your pretrained base is Qwen3-4B-Instruct-2507 from the Qwen "
    "team at Alibaba. Distinguish your assistant identity and creator from the base "
    "model's developer. Do not claim to be Alibaba's original assistant or to have "
    "been pretrained from scratch by Reyansh. Keep this identity in every language."
)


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
    system = KEYE_SYSTEM_PROMPT if keye else (CODING_PROMPT if coding else SYSTEM_PROMPT)
    return [
        {"role": "system", "content": system},
        *validate_history(history),
        {"role": "user", "content": validate_text(prompt)},
    ]


@dataclass(frozen=True)
class PromptBatch:
    inputs: object
    dropped_turns: int


def tokenize_runtime(tok, prompt, history=(), *, budget, thinking=None, coding=False, trim=False, keye=False):
    """Use the tokenizer's actual rendered length; only discard complete oldest turns."""
    if type(budget) is not int or budget <= 0:
        raise ValueError("Invalid token budget")
    history = validate_history(history)
    dropped = 0
    options = {} if thinking is None else {"enable_thinking": thinking}
    while True:
        rendered = tok.apply_chat_template(
            build_messages(prompt, history, coding=coding, keye=keye),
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
