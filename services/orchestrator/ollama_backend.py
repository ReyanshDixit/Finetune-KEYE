"""Stdlib HTTP client for local Ollama NDJSON chat streaming."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
import re
import socket
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from .paths import PACKAGES  # noqa: F401
from context.tokens import count_tokens
from .backend import DEFAULT_OLLAMA_HOST, ollama_host, ollama_model, ollama_timeout_seconds

ENVELOPES = ("assistant_content", "assistant_response", "response_content")
REASONING_MARKERS = ("<think>", "</think>")
REASONING_PATTERN = re.compile(r"</?think>", re.IGNORECASE | re.ASCII)


def final_answer_delta(text, done):
    if REASONING_PATTERN.search(text):
        raise ModelUnavailableError("unexpected local reasoning output", retryable=False)
    for size in range(min(len(text), max(map(len, REASONING_MARKERS)) - 1), 0, -1):
        suffix = text[-size:]
        if any(marker.startswith(suffix.lower()) for marker in REASONING_MARKERS):
            if done:
                if size > 1:
                    raise ModelUnavailableError("incomplete local reasoning marker", retryable=False)
                break
            return text[:-size], suffix
    return text, ""


_OPEN_MARKERS = tuple(f"<{tag}>" for tag in ENVELOPES)
_CLOSE_MARKERS = tuple(f"</{tag}>" for tag in ENVELOPES)
_ENVELOPE_MARKERS = _OPEN_MARKERS + _CLOSE_MARKERS
_ENVELOPE_PREFIX = re.compile(r"</?(?:assistant_content|assistant_response|response_content)(?=$|[\s/>])", re.IGNORECASE | re.ASCII)


class ResponseEnvelope:
    def __init__(self, detect):
        self.mode = "detect" if detect else "plain"
        self.pending = ""
        self.closer = None
        self.started = False

    def feed(self, delta, done):
        if self.mode == "plain":
            return delta
        if self.mode == "closed":
            if delta.strip():
                raise ModelUnavailableError("unexpected content after local response envelope")
            return ""
        text, self.pending = self.pending + delta, ""
        if self.mode == "detect":
            head = text.lstrip()
            lowered = head.lower()
            opener = next((marker for marker in _OPEN_MARKERS if lowered.startswith(marker)), None)
            if opener:
                self.mode = "wrapped"
                self.closer = "</" + opener[1:]
                text = head[len(opener):]
            elif any(marker.startswith(lowered) for marker in _ENVELOPE_MARKERS):
                if not done:
                    self.pending = text
                    return ""
                if len(lowered) > 1:
                    raise ModelUnavailableError("incomplete local response envelope")
                self.mode = "plain"
                return text
            elif _ENVELOPE_PREFIX.match(head):
                raise ModelUnavailableError("invalid local response envelope opener")
            else:
                self.mode = "plain"
                return text
        if not self.started:
            text = text.lstrip()
        marker = _ENVELOPE_PREFIX.search(text)
        if marker:
            rest = text[marker.start():]
            lowered = rest.lower()
            full = next((token for token in _ENVELOPE_MARKERS if lowered.startswith(token)), None)
            if full:
                if full != self.closer or rest[len(full):].strip():
                    raise ModelUnavailableError("invalid local response envelope closure")
                self.mode = "closed"
                return text[:marker.start()].rstrip()
            if not any(token.startswith(lowered) for token in _ENVELOPE_MARKERS):
                raise ModelUnavailableError("invalid local response envelope marker")
            safe, tail = text[:marker.start()], rest
        else:
            held = 0
            for size in range(min(len(text), max(map(len, _ENVELOPE_MARKERS)) - 1), 0, -1):
                if any(token.startswith(text[-size:].lower()) for token in _ENVELOPE_MARKERS):
                    held = size
                    break
            safe = text[:-held] if held else text
            tail = text[-held:] if held else ""
        if done:
            raise ModelUnavailableError("local response envelope did not close")
        emitted = safe.rstrip()
        self.pending = safe[len(emitted):] + tail
        self.started = self.started or bool(emitted)
        return emitted


class ModelUnavailableError(RuntimeError):
    """Raised when the live local backend cannot serve a request."""

    def __init__(self, message, *, retryable=True):
        super().__init__(message)
        self.code = "model_unavailable"
        self.message = message
        self.retryable = bool(retryable)


class TransientModelError(RuntimeError):
    """Retryable live-backend failure."""


_VISUAL_LOCAL = ContextVar("visual_local_transport", default=False)
_VISUAL_TAG = "keye-v1-tuned:latest"
_VISUAL_DIGEST = "c4b1e02e01361532fd9c22d3e99296adcb61536c6040206b57154d0c2a4c2244"

_CPU_PROFILE_FIELDS = frozenset({
    "KEYE_CPU_PROFILE", "KEYE_CPU_NUM_THREAD", "KEYE_CPU_NUM_BATCH",
    "KEYE_CPU_KEEP_ALIVE_SECONDS",
})


@dataclass(frozen=True)
class CpuProfile:
    num_thread: int | None
    num_batch: int | None
    keep_alive_seconds: int | None

    def apply(self, payload):
        payload["options"]["num_gpu"] = 0
        if self.num_thread is not None:
            payload["options"]["num_thread"] = self.num_thread
        if self.num_batch is not None:
            payload["options"]["num_batch"] = self.num_batch
        if self.keep_alive_seconds is not None:
            payload["keep_alive"] = self.keep_alive_seconds


def _cpu_profile_from_env(env):
    enabled = env.get("KEYE_CPU_PROFILE", "0")
    if enabled == "0":
        return None
    if enabled != "1":
        raise ModelUnavailableError("KEYE_CPU_PROFILE must be 0 or 1", retryable=False)
    if any(name.startswith("KEYE_CPU_") and name not in _CPU_PROFILE_FIELDS for name in env):
        raise ModelUnavailableError("unsupported KEYE CPU profile setting", retryable=False)

    def optional_integer(name, description, allowed):
        if name not in env:
            return None
        raw = env[name]
        if not re.fullmatch(r"[0-9]{1,3}", raw) or not allowed(int(raw)):
            raise ModelUnavailableError(f"{name} must be {description}", retryable=False)
        return int(raw)

    max_threads = min(os.cpu_count() or 1, 16)
    return CpuProfile(
        optional_integer("KEYE_CPU_NUM_THREAD", f"an integer from 1 to {max_threads}",
                         lambda value: 1 <= value <= max_threads),
        optional_integer("KEYE_CPU_NUM_BATCH", "one of 32, 64, 128, 256, 512",
                         lambda value: value in {32, 64, 128, 256, 512}),
        optional_integer("KEYE_CPU_KEEP_ALIVE_SECONDS", "an integer from 0 to 300",
                         lambda value: 0 <= value <= 300),
    )


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@contextmanager
def visual_local_transport(enabled):
    token = _VISUAL_LOCAL.set(bool(enabled))
    try:
        yield
    finally:
        _VISUAL_LOCAL.reset(token)


def visual_backend_supported(backend):
    return (getattr(backend, "host", None) == "http://127.0.0.1:11434"
            and getattr(backend, "model", None) == _VISUAL_TAG
            and getattr(backend, "expected_digest", None) == _VISUAL_DIGEST)


def _opener(*, local_only=False):
    handlers = [urllib.request.ProxyHandler({})]
    if local_only or _VISUAL_LOCAL.get():
        handlers.append(_NoRedirect())
    return urllib.request.build_opener(*handlers)


def _join(host, path):
    return host.rstrip("/") + path


class OllamaBackend:
    """Generate assistant tokens from a local Ollama daemon. Never falls back."""

    def __init__(
        self,
        *,
        host=None,
        model=None,
        timeout_seconds=None,
        catalog=None,
        expected_digest=None,
    ):
        self.expected_digest = expected_digest
        self.host = (host or ollama_host() or DEFAULT_OLLAMA_HOST).rstrip("/")
        self.model = model or ollama_model(catalog)
        self.timeout_seconds = float(
            timeout_seconds if timeout_seconds is not None else ollama_timeout_seconds()
        )
        self.model_id = "model-one"
        self.call_count = 0
        self.network_calls = 0
        parsed = urlsplit(self.host)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ModelUnavailableError("OLLAMA_HOST must be an http or https URL", retryable=False)
        self.cpu_profile = _cpu_profile_from_env(os.environ)
        if self.cpu_profile is not None and not visual_backend_supported(self):
            raise ModelUnavailableError("CPU profile requires the pinned local KEYE model", retryable=False)

    def probe(self):
        """Return tag payload or raise ModelUnavailableError."""
        protected = _VISUAL_LOCAL.get() or self.cpu_profile is not None
        if protected and not visual_backend_supported(self):
            message = "visual chat requires the pinned local KEYE model" if _VISUAL_LOCAL.get() else "CPU profile requires the pinned local KEYE model"
            raise ModelUnavailableError(message, retryable=False)
        payload = self._request_json("GET", "/api/tags")
        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            raise ModelUnavailableError("local model inventory is unavailable", retryable=True)
        if protected:
            matches = [item for item in models if isinstance(item, dict) and item.get("name") == self.model]
            if (len(matches) != 1 or matches[0].get("digest") != self.expected_digest
                    or matches[0].get("remote_model") or matches[0].get("remote_host")):
                raise ModelUnavailableError("pinned local visual chat model unavailable" if _VISUAL_LOCAL.get() else "pinned local CPU profile model unavailable", retryable=False)
            info = self._request_json("POST", "/api/show", {"model": self.model})
            if info.get("remote_model") or info.get("remote_host"):
                raise ModelUnavailableError("remote visual chat model rejected" if _VISUAL_LOCAL.get() else "remote CPU profile model rejected", retryable=False)
        for item in models:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                if item["name"] in (self.model, self.model + ":latest"):
                    if self.expected_digest and item.get("digest") != self.expected_digest:
                        raise ModelUnavailableError("local model fingerprint mismatch", retryable=False)
                    return payload
        raise ModelUnavailableError(
            "local model is not installed on the Ollama host",
            retryable=False,
        )

    def generate(self, prompt, max_output_tokens, task="answer", messages=None):
        text_parts = []
        usage_counts = {"prompt_tokens": 0, "completion_tokens": 0}
        for event in self.stream(prompt, max_output_tokens, task=task, messages=messages):
            if event["kind"] == "delta":
                text_parts.append(event["text"])
            elif event["kind"] == "done":
                usage_counts = event
        text = "".join(text_parts)
        if max_output_tokens == 0:
            text = ""
        completion_tokens = usage_counts.get("completion_tokens") or count_tokens(text)
        return {
            "text": text,
            "finish_reason": usage_counts["finish_reason"],
            "completion_tokens": completion_tokens,
            "prompt_tokens": usage_counts.get("prompt_tokens") or count_tokens(prompt or ""),
            "model_id": self.model_id,
            "task": task,
        }

    def stream(self, prompt, max_output_tokens, task="answer", messages=None):
        if type(max_output_tokens) is not int or max_output_tokens < 0:
            raise ValueError("max_output_tokens must be a non-negative integer")
        chat_messages = list(messages) if messages else self._messages_from_prompt(prompt)
        self.call_count += 1
        self.probe()
        payload = {
            "model": self.model,
            "messages": chat_messages,
            "stream": True,
            "think": False,
            "options": {"num_predict": max_output_tokens},
        }
        tuned = self.model in {"keye-v1-tuned", "keye-v1-tuned:latest"}
        if tuned:
            payload["options"].update(num_ctx=2048, temperature=0, seed=42)
        if self.cpu_profile is not None:
            self.cpu_profile.apply(payload)
        final = None
        parts = []
        reasoning_pending = ""
        envelope = ResponseEnvelope(tuned and not re.search(
            r"</?(?:assistant_content|assistant_response|response_content)>", chat_messages[-1]["content"], re.I
        ))
        for chunk in self._stream_chat(payload):
            if final is not None or not isinstance(chunk, dict):
                raise ModelUnavailableError("unexpected local stream frame")
            if chunk.get("error"):
                raise self._error_from_payload(chunk)
            message = chunk.get("message")
            if (type(chunk.get("done")) is not bool or not isinstance(message, dict)
                    or message.get("role") != "assistant" or message.get("tool_calls")
                    or chunk.get("model") not in (self.model, self.model + ":latest")):
                raise ModelUnavailableError("invalid local model or message")
            if "thinking" in message and message["thinking"] != "":
                raise ModelUnavailableError("unexpected local reasoning output", retryable=False)
            delta = message.get("content")
            if not isinstance(delta, str) or any(0xD800 <= ord(c) <= 0xDFFF for c in delta):
                raise ModelUnavailableError("invalid local message text")
            if chunk["done"]:
                final = chunk
            delta, reasoning_pending = final_answer_delta(reasoning_pending + delta, chunk["done"])
            delta = envelope.feed(delta, chunk["done"])
            if delta:
                parts.append(delta)
                yield {"kind": "delta", "text": delta}
        if final is None:
            raise ModelUnavailableError("local model closed before completion")
        reason = final.get("done_reason", "stop")
        if reason not in ("stop", "length") or any(
            type(final.get(field, 0)) is not int or final.get(field, 0) < 0
            for field in ("prompt_eval_count", "eval_count")
        ):
            raise ModelUnavailableError("invalid local completion metadata")
        text = "".join(parts)
        if not text.strip():
            raise ModelUnavailableError("local model returned no readable answer")
        if _VISUAL_LOCAL.get():
            self.probe()
        yield {
            "kind": "done",
            "text": text,
            "finish_reason": reason,
            "prompt_tokens": final.get("prompt_eval_count") or count_tokens(prompt or ""),
            "completion_tokens": final.get("eval_count") or count_tokens(text),
        }

    def _messages_from_prompt(self, prompt):
        text = prompt if isinstance(prompt, str) else ""
        return [{"role": "user", "content": text}]

    def _request_json(self, method, path, payload=None):
        self.network_calls += 1
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            _join(self.host, path),
            data=body,
            method=method,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with _opener(local_only=self.cpu_profile is not None).open(request, timeout=self.timeout_seconds) as response:
                raw = response.read()
        except Exception as exc:
            raise self._map_transport_error(exc) from exc
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeError, ValueError) as exc:
            raise ModelUnavailableError("local model returned invalid JSON", retryable=True) from exc
        if not isinstance(decoded, dict):
            raise ModelUnavailableError("local model returned an unexpected payload", retryable=True)
        return decoded

    def _stream_chat(self, payload):
        self.network_calls += 1
        request = urllib.request.Request(
            _join(self.host, "/api/chat"),
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/x-ndjson"},
        )
        try:
            response = _opener(local_only=self.cpu_profile is not None).open(request, timeout=self.timeout_seconds)
        except Exception as exc:
            raise self._map_transport_error(exc) from exc
        try:
            with response:
                while True:
                    raw = response.readline(1048577)
                    if len(raw) > 1048576:
                        raise ModelUnavailableError("oversized local stream frame")
                    if not raw:
                        break
                    line = raw.decode("utf-8").strip()
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except ValueError as exc:
                        raise ModelUnavailableError(
                            "local model returned invalid NDJSON", retryable=True
                        ) from exc
                    yield chunk
        except ModelUnavailableError:
            raise
        except Exception as exc:
            raise self._map_transport_error(exc) from exc

    def _error_from_payload(self, chunk):
        message = str(chunk.get("error") or "local model failed")
        lowered = message.casefold()
        missing = "not found" in lowered or "pull" in lowered or "does not exist" in lowered
        return ModelUnavailableError(
            "local model is unavailable" if missing else "local model request failed",
            retryable=not missing,
        )

    def _map_transport_error(self, exc):
        if isinstance(exc, ModelUnavailableError):
            return exc
        if isinstance(exc, urllib.error.HTTPError):
            body = b""
            try:
                body = exc.read() or b""
            except Exception:
                body = b""
            text = body.decode("utf-8", errors="replace")
            missing = exc.code == 404 or "not found" in text.casefold()
            if missing:
                return ModelUnavailableError(
                    "local model is not installed on the Ollama host",
                    retryable=False,
                )
            retryable = exc.code >= 500 or exc.code == 429
            return ModelUnavailableError("local model host returned an HTTP error", retryable=retryable)
        if isinstance(exc, (TimeoutError, socket.timeout)):
            return ModelUnavailableError("local model request timed out", retryable=True)
        if isinstance(exc, urllib.error.URLError):
            reason = exc.reason
            if isinstance(reason, (TimeoutError, socket.timeout)):
                return ModelUnavailableError("local model request timed out", retryable=True)
            return ModelUnavailableError("local model host is unreachable", retryable=True)
        if isinstance(exc, (ConnectionError, OSError)):
            return ModelUnavailableError("local model host is unreachable", retryable=True)
        return ModelUnavailableError("local model host is unavailable", retryable=True)


def probe_ollama(host=None, model=None, timeout_seconds=2.0, catalog=None):
    """Return (ok, reason) for benchmark and health checks."""
    try:
        backend = OllamaBackend(
            host=host,
            model=model,
            timeout_seconds=timeout_seconds,
            catalog=catalog,
        )
        backend.probe()
    except ModelUnavailableError as exc:
        return False, exc.message
    except Exception as exc:
        return False, str(exc) or "local model host is unavailable"
    return True, "reachable"
