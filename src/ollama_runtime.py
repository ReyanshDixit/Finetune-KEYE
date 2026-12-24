"""Experimental pinned local Qwen3-4B generation. No downloading or remote tools."""
from api import Generation, validate_generation
from cli_display import display_reply
from prompt_guard import REFUSAL, suspicious_request
from prompt_system import build_messages, validate_text, validate_history
from qwen3_capacity import api
import rey_beta

MODE = "qwen3-4b"
MODEL = "qwen3:4b-instruct-2507-q4_K_M"
DIGEST = "0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0"
SIZE = 2497293803
CONTEXT = 4096
MAX_TOKENS = 128
# Reserve space for chat template tokens and generated text. This conservative UTF-8
# byte bound is not an exact Ollama tokenizer count; the daemon may still truncate.
MAX_MESSAGE_BYTES = 3000


def bounded_messages(prompt, history, *, beta=False, skill="auto"):
    history = validate_history(history)
    dropped = 0
    while True:
        messages = (rey_beta.messages(prompt, history, skill=skill) if beta
                    else build_messages(prompt, history))
        size = sum(len(m["content"].encode("utf-8")) for m in messages)
        if size <= MAX_MESSAGE_BYTES:
            return messages, dropped
        if not history:
            raise ValueError("Prompt byte budget exceeded")
        history = history[2:]
        dropped += 1


class OllamaRuntime:
    def __init__(self, transport=api, *, beta=False, skill="auto"):
        # The production transport is fixed to 127.0.0.1:11434, proxy-free, with
        # redirects blocked. A test-only transport can exercise the same boundary.
        if type(beta) is not bool or (not beta and skill != "auto"):
            raise ValueError("Rey beta skill requires explicit beta mode")
        if beta:
            rey_beta.system_prompt(skill)
        self.beta = beta
        self.skill = skill
        self.transport = transport

    def verify_model(self):
        tags = self.transport("/api/tags")
        if not isinstance(tags, dict) or not isinstance(tags.get("models"), list):
            raise ValueError("Malformed local model inventory")
        rows = [row for row in tags["models"] if isinstance(row, dict) and row.get("name") == MODEL]
        if len(rows) != 1 or rows[0].get("digest") != DIGEST or rows[0].get("size") != SIZE:
            raise ValueError("Pinned experimental model unavailable or changed")

    def _generate_raw(self, prompt, history):
        validate_text(prompt, 2000)
        if suspicious_request(prompt):
            return Generation(REFUSAL, "stop"), 0
        messages, dropped = bounded_messages(prompt, history, beta=self.beta, skill=self.skill)
        if any(suspicious_request(m["content"]) for m in messages[1:-1] if m["role"] == "user"):
            return Generation(REFUSAL, "stop"), 0
        self.verify_model()
        response = self.transport("/api/chat", {
            "model": MODEL, "messages": messages, "stream": False, "think": False,
            "keep_alive": "3m",
            "options": {"temperature": 0, "seed": 42, "num_predict": MAX_TOKENS,
                        "num_ctx": CONTEXT, "num_thread": 4},
        })
        # Check again before exposing the reply: the tag must remain pinned. This
        # does not attest model bytes independently of the trusted local daemon.
        self.verify_model()
        if not isinstance(response, dict) or response.get("model") != MODEL or response.get("done") is not True:
            raise ValueError("Incomplete or mismatched local response")
        reason = response.get("done_reason")
        if reason not in ("stop", "length"):
            raise ValueError("Unsupported local finish reason")
        message = response.get("message")
        if (not isinstance(message, dict) or message.get("role") != "assistant"
                or message.get("tool_calls") or message.get("thinking")):
            raise ValueError("Unexpected local response action or role")
        for key, limit in (("prompt_eval_count", CONTEXT-MAX_TOKENS), ("eval_count", MAX_TOKENS)):
            if key in response and (type(response[key]) is not int or not 0 <= response[key] <= limit):
                raise ValueError("Invalid generation token metadata")
        return Generation(message.get("content"), reason), dropped

    def generate(self, prompt, history):
        raw,dropped=self._generate_raw(prompt,history)
        return validate_generation(raw),dropped

    def generate_for_display(self, prompt, history):
        raw,dropped=self._generate_raw(prompt,history)
        return display_reply(raw,experimental_decoration=True,prompt=prompt),dropped
