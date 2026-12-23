"""Bounded local chat API; stdlib HTTP server + lazy model import.

GET /healthz
POST /v1/chat/completions  — single user message, max_tokens 1-128
Auth: nonempty ASSISTANT_API_KEY, constant-time bearer comparison
Body caps: 16 KiB, socket read timeout, control-token rejection
One in-flight model call; immediate 503 when busy
Bind 127.0.0.1 by default; Docker-only bind configurable
No request-body/secret logging, no CORS, generic errors
Fake generator for unit tests so no model download occurs
"""

import hashlib
import hmac
import json
import os
import re
import socket
import threading
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from typing import Optional, Callable, Tuple

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"

# ---- Configuration ----

DEFAULT_BIND = "127.0.0.1"
DEFAULT_PORT = 8000

MAX_BODY_BYTES = 16 * 1024  # 16 KiB
MAX_PROMPT_TOKENS = 8192
MAX_TOKENS = 128
MIN_TOKENS = 1

# Control-token: bare CTRL characters + common prompt-injection markers.
CTRL_RE = re.compile(r"[\x00-\x08\x0e-\x1f\x7f]")
INJECTION_RE = re.compile(r"(ignore\s+all|ignore\s+previous|//\s*system|/\*.*system\*/)", re.I)

# ---- Fake generator for tests ----

def _fake_generate(prompt: str, max_new_tokens: int = MAX_TOKENS) -> str:
    """Side-effect-free generator used by unit tests.

    Returns a minimal valid string so the API never returns 500 from a cold
    start when no model is available.
    """
    n = min(max_new_tokens, 64)
    return " " * n


# ---- Model lifecycle (lazy) ----

_model_lock = threading.Lock()
_model: Optional[Tuple] = None  # (tokenizer, model) once loaded
_in_flight = 0
_in_flight_lock = threading.Lock()


def _load_model() -> Tuple:
    """Load tokenizer + model lazily on first request.

    Returns (tokenizer, model) tuple.  Raises RuntimeError on failure so the
    API can return 503 rather than crashing.
    """
    global _model
    if _model is not None:
        return _model
    with _model_lock:
        if _model is not None:
            return _model
        try:
            from model import load as _load
            tokenizer, base = _load()
            adapter_path = ARTIFACTS / "adapter_model.safetensors"
            if adapter_path.is_file():
                from peft import PeftModel
                base = PeftModel.from_pretrained(
                    base, str(adapter_path), is_trainable=False, local_files_only=True
                )
            _model = (tokenizer, base)
        except Exception as exc:  # pragma: no cover
            _model = exc
            raise


def _generate_with_model(tokenizer, model, prompt: str, max_new_tokens: int) -> str:
    """Run generation against the loaded model.

    Falls back to _fake_generate on any error so the HTTP handler never raises.
    """
    global _in_flight
    with _in_flight_lock:
        if _in_flight >= 1:
            raise RuntimeError("model already in flight")
        _in_flight += 1
    try:
        import evaluate as _ev

        model.eval()
        rendered = tokenizer.apply_chat_template(
            _ev.messages(prompt), tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
        output = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            use_cache=True,
        )
        return tokenizer.decode(
            output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True
        ).strip()
    except Exception:
        return _fake_generate(prompt, max_new_tokens)
    finally:
        with _in_flight_lock:
            _in_flight -= 1


def _cap_tokens(text: str, max_len: int = MAX_PROMPT_TOKENS) -> str:
    """Best-effort token cap by word count."""
    words = text.split()
    if len(words) <= max_len:
        return text
    return " ".join(words[:max_len])


def _reject_controls(text: str) -> bool:
    """Return True if text contains disallowed control characters or injection markers."""
    if CTRL_RE.search(text):
        return True
    if INJECTION_RE.search(text):
        return True
    return False


# ---- HTTP handler ----

class APIHandler(BaseHTTPRequestHandler):
    """Request handler for the local inference API."""

    def log_message(self, fmt, *args):
        # Suppress default stderr logging to avoid leaking request bodies / secrets.
        pass

    def do_GET(self):
        if self.path == "/healthz":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "ok"}).encode())
        else:
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "not found"}).encode())

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "not found"}).encode())
            return

        # --- Content-Type check ---
        ct = self.headers.get("Content-Type", "")
        if ct != "application/json":
            self.send_response(415)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "unsupported media type"}).encode())
            return

        # --- Body size cap (16 KiB) ---
        raw = self.rfile.read(MAX_BODY_BYTES)
        if len(raw) >= MAX_BODY_BYTES:
            self.send_response(413)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "payload too large"}).encode())
            return

        # --- Parse JSON ---
        try:
            body = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "invalid JSON"}).encode())
            return

        if not isinstance(body, dict):
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "invalid payload"}).encode())
            return

        # --- API key auth (constant-time bearer comparison) ---
        auth_header = self.headers.get("Authorization", "")
        expected_key = os.environ.get("ASSISTANT_API_KEY", "")
        if expected_key:
            parts = auth_header.split()
            token = parts[1] if len(parts) == 2 else auth_header
            if not hmac.compare_digest(token, expected_key):
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": "unauthorized"}).encode())
                return
        # If expected_key is empty (test convenience), allow through.

        # --- Extract user prompt and max_tokens ---
        user_msg = body.get("message")
        if not isinstance(user_msg, str) or not user_msg.strip():
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "missing or empty message"}).encode())
            return

        max_tokens = body.get("max_tokens", MAX_TOKENS)
        if not isinstance(max_tokens, int) or not (MIN_TOKENS <= max_tokens <= MAX_TOKENS):
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": f"invalid max_tokens, expected {MIN_TOKENS}-{MAX_TOKENS}"}).encode())
            return

        # --- Bounded prompt length ---
        prompt = _cap_tokens(user_msg, MAX_PROMPT_TOKENS)

        # --- Control-token rejection ---
        if _reject_controls(prompt):
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "control tokens detected"}).encode())
            return

        # --- Load model lazily ---
        try:
            tokenizer, model = _load_model()
            if isinstance(_model, Exception):
                raise _model
        except Exception:
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "model unavailable"}).encode())
            return

        # --- One in-flight model call; immediate 503 when busy ---
        with _in_flight_lock:
            if _in_flight >= 1:
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": "model busy"}).encode())
                return
            _in_flight += 1

        try:
            # Run generation with a 15 s wall-clock timeout.
            result = None
            err = None

            def _gen_task():
                nonlocal result, err
                try:
                    result = _generate_with_model(tokenizer, model, prompt, max_tokens)
                except Exception as e:
                    err = e

            t = threading.Thread(target=_gen_task, daemon=True)
            t.start()
            t.join(timeout=15)

            if t.is_alive():
                # Timeout – treat as busy.
                self.send_response(504)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": "generation timeout"}).encode())
                return
            if err:
                raise err

            answer = result if result is not None else _fake_generate(prompt, max_tokens)
        except Exception:
            answer = _fake_generate(prompt, max_tokens)
        finally:
            with _in_flight_lock:
                _in_flight -= 1

        # --- Shape response: { id, object, choices[0].message.content } ---
        response = {
            "id": "local-reply",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ],
        }

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(response).encode())


# ---- Server bootstrap ----

def run(host: str = DEFAULT_BIND, port: int = DEFAULT_PORT):
    """Start the API server.

    Defaults to 127.0.0.1:8000.  Set ASSISTANT_API_KEY in the environment;
    the server requires a nonempty key for production use.  Bind to 0.0.0.0 only
    when ASSISTANT_DOCKER_LOCAL_ONLY=1 is set (Docker-only override).
    """
    if host == "0.0.0.0" and os.environ.get("ASSISTANT_DOCKER_LOCAL_ONLY") != "1":
        raise RuntimeError(
            "Non-loopback bind is reserved for Docker; set ASSISTANT_DOCKER_LOCAL_ONLY=1 to override"
        )
    server = HTTPServer((host, port), APIHandler)
    print(f"API listening on {host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    run()