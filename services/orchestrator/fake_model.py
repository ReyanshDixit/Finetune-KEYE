"""Deterministic offline fake model. Never opens network sockets."""
from __future__ import annotations

import hashlib
import time

from .paths import PACKAGES  # noqa: F401
from context.tokens import count_tokens


class TransientModelError(RuntimeError):
    """Retryable fake-model failure."""


class FakeModel:
    def __init__(
        self,
        model_id,
        *,
        fail_times=0,
        delay_seconds=0.0,
        fail_with=None,
        clock=None,
    ):
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("model_id is required")
        self.model_id = model_id
        self.fail_times = int(fail_times)
        self.delay_seconds = float(delay_seconds)
        self.fail_with = fail_with or TransientModelError
        self.clock = clock or time.sleep
        self.calls = []
        self.network_calls = 0

    def generate(self, prompt, max_output_tokens, task="answer"):
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if type(max_output_tokens) is not int or max_output_tokens < 0:
            raise ValueError("max_output_tokens must be a non-negative integer")
        # Keep the prompt in-process so tests can inspect what the model received.
        # Runtime logs must still omit prompt text.
        self.calls.append(
            {
                "task": task,
                "prompt": prompt,
                "prompt_tokens": count_tokens(prompt),
                "model_id": self.model_id,
            }
        )
        if self.delay_seconds:
            self.clock(self.delay_seconds)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise self.fail_with(f"{self.model_id} transient failure")
        digest = hashlib.sha256(f"{self.model_id}\n{task}\n{prompt}".encode("utf-8")).hexdigest()[:12]
        if task == "summarize":
            text = f"summary {digest}"
        elif task == "classify":
            text = f"class-{digest[:4]}"
        else:
            text = f"{self.model_id} reply {digest}"
        tokens = text.split()
        if max_output_tokens == 0:
            text = ""
        elif len(tokens) > max_output_tokens:
            text = " ".join(tokens[:max_output_tokens])
        return {
            "text": text,
            "completion_tokens": count_tokens(text),
            "model_id": self.model_id,
            "task": task,
        }
