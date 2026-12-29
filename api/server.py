"""Loopback HTTP server for the streaming runtime. Stdlib only."""
from __future__ import annotations

import errno
import json
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "packages", ROOT / "services", ROOT):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from orchestrator.vision import LocalVision, VisionError, MAX_BODY_BYTES as MAX_VISION_BODY_BYTES, local_request
from orchestrator.adapters import AdapterRegistry
from orchestrator.backend import BackendConfigError, resolve_backend
from orchestrator.models import (
    ModelSelectionError,
    expose_developer_metadata,
    list_public_models,
    resolve_model_id,
)
from orchestrator.ollama_backend import ModelUnavailableError
from orchestrator.runtime import Runtime
from orchestrator.safety import CircuitOpenError, TimeoutExceeded
from orchestrator.sse import delta_event, error_event
from orchestrator.stream import iter_text_chunks
from src.output_format import InvalidResponseFormat, markdown_to_text, normalize_response_format
from context.builder import ContextBudgetExceeded, ContextBuilder
from context.budget import BudgetError
from urllib.parse import parse_qs, urlsplit

MAX_BODY_BYTES = 32 * 1024
CHAT_BODY_SECONDS = 10.0
VISION_BODY_SECONDS = 10.0
ALLOWED_FIELDS = frozenset(
    {"messages", "model", "adapter", "max_output_tokens", "retrieval", "response_format"}
)
FIXTURE_ROOT = ROOT / "services" / "orchestrator" / "fixtures"
CLIENT_DISCONNECT = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)
DISCONNECT_ERRNOS = frozenset(
    {
        errno.EPIPE,
        errno.ECONNRESET,
        errno.ECONNABORTED,
        getattr(errno, "ESHUTDOWN", errno.ECONNRESET),
    }
)


def is_client_disconnect(exc):
    if isinstance(exc, CLIENT_DISCONNECT):
        return True
    return isinstance(exc, OSError) and exc.errno in DISCONNECT_ERRNOS


class RequestError(ValueError):
    def __init__(self, code, message, retryable=False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise RequestError("invalid_json", "duplicate JSON key")
        result[key] = value
    return result


def reject_constant(_value):
    raise RequestError("invalid_json", "non-finite JSON constant")


def parse_json_body(raw, allowed_fields=ALLOWED_FIELDS):
    try:
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=unique_pairs,
            parse_constant=reject_constant,
        )
    except RequestError:
        raise
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise RequestError("invalid_json", "invalid JSON") from exc
    if not isinstance(payload, dict):
        raise RequestError("invalid_request", "JSON body must be an object")
    extra = sorted(set(payload) - allowed_fields)
    if extra:
        raise RequestError("invalid_request", "unexpected fields")
    return payload


def valid_text(content):
    return isinstance(content, str) and bool(content.strip()) and not any(
        0xD800 <= ord(c) <= 0xDFFF or (ord(c) < 32 and c not in "\r\n\t") for c in content
    )


def validate_chat_request(payload):
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError("invalid_request", "messages is required")
    cleaned = []
    for item in messages:
        if not isinstance(item, dict):
            raise RequestError("invalid_request", "each message must be an object")
        if set(item) - {"role", "content"}:
            raise RequestError("invalid_request", "message has unexpected fields")
        role = item.get("role")
        content = item.get("content")
        if not isinstance(role, str) or role not in {"system", "user", "assistant"}:
            raise RequestError("invalid_request", "unsupported message role")
        if not valid_text(content):
            raise RequestError("invalid_request", "message content is required")
        cleaned.append({"role": role, "content": content})
    if cleaned[-1]["role"] != "user":
        raise RequestError("invalid_request", "last message must be a user turn")
    model = payload.get("model", "primary")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise RequestError("invalid_request", "model must be a non-empty string")
    try:
        resolve_model_id(model or "primary")
    except ModelSelectionError as exc:
        raise RequestError(exc.code, exc.message, False) from exc
    adapter = payload.get("adapter")
    if adapter is not None and (not isinstance(adapter, str) or not adapter.strip()):
        raise RequestError("invalid_request", "adapter must be a non-empty string")
    max_output_tokens = payload.get("max_output_tokens")
    if max_output_tokens is not None and (
        type(max_output_tokens) is not int or max_output_tokens < 0
    ):
        raise RequestError("invalid_request", "max_output_tokens must be a non-negative integer")
    retrieval = payload.get("retrieval")
    if retrieval is not None and type(retrieval) not in (bool, dict, list):
        raise RequestError("invalid_request", "retrieval must be a boolean, object, or list")
    if isinstance(retrieval, dict):
        if not isinstance(retrieval.get("snippets", []), list):
            raise RequestError("invalid_request", "retrieval snippets must be a list")
        limit = retrieval.get("top_k", 4)
        if type(limit) is not int or not 1 <= limit <= 4:
            raise RequestError("invalid_request", "top_k must be between 1 and 4")
    supplied = retrieval.get("snippets", []) if isinstance(retrieval, dict) else retrieval
    if isinstance(supplied, list):
        if len(supplied) > 4 or any(
            not isinstance(item, dict) or not valid_text(item.get("text")) for item in supplied
        ):
            raise RequestError("invalid_request", "expected up to four text snippets")
        retrieval = [{"id": f"client-{i}", "text": item["text"]} for i, item in enumerate(supplied)] or retrieval
    request = {"messages": cleaned, "model": model or "primary"}
    if adapter:
        request["adapter"] = adapter
    if max_output_tokens is not None:
        request["max_output_tokens"] = max_output_tokens
    if retrieval is not None:
        request["retrieval"] = retrieval
    system_messages = [item["content"] for item in cleaned if item["role"] == "system"]
    if system_messages:
        request["system_prompt"] = system_messages[-1]
        request["messages"] = [item for item in cleaned if item["role"] != "system"]
        if not request["messages"] or request["messages"][-1]["role"] != "user":
            raise RequestError("invalid_request", "last message must be a user turn")
    return request


def load_default_registry(trusted_root=None):
    root = Path(trusted_root) if trusted_root is not None else FIXTURE_ROOT
    registry = AdapterRegistry(root, default_adapter_id="runtime-default")
    registry.load_manifest("runtime-default.manifest.json")
    record = registry.get("runtime-default")
    record["approval_status"] = "approved"
    return registry


def build_runtime(adapters=None, *, cli=False, **kwargs):
    registry = adapters if adapters is not None else load_default_registry()
    kwargs.setdefault("model_one_mode", True)
    kwargs.setdefault("builder", ContextBuilder(retrieval_token_cap=256, top_k=4))
    backend = kwargs.pop("backend", None) or resolve_backend(cli=cli)
    fake_mode = kwargs.pop("fake_mode", backend == "fake")
    if backend == "ollama":
        kwargs.setdefault("timeout_seconds", 60.0)
        kwargs.setdefault("retries", 0)
    runtime = Runtime(
        adapters=registry,
        fake_mode=fake_mode,
        backend=backend,
        **kwargs,
    )
    runtime.default_adapter_id = registry.default_adapter_id or "runtime-default"
    return runtime


class RuntimeAPI:
    def __init__(self, runtime=None, vision=None):
        self.runtime = runtime or build_runtime()
        self.vision = vision if vision is not None else LocalVision.from_environment()
        self.vision_admission = threading.Lock()

    def health(self):
        mode = getattr(self.runtime, "backend", None) or (
            "fake" if self.runtime.fake_mode else "live"
        )
        health = {"status": "ok", "mode": mode}
        provider = getattr(self.runtime, "primary_model", None)
        if mode == "ollama" and getattr(provider, "expected_digest", None):
            health["model_digest"] = provider.expected_digest
        if self.vision is not None:
            health["vision_enabled"] = True
        return health

    def adapters(self):
        if self.runtime.adapters is None:
            return {
                "adapter_id": self.runtime.default_adapter_id,
                "checksum": None,
                "approval_status": "unloaded",
                "is_default": True,
            }
        return self.runtime.adapters.current_status()

    def metrics(self):
        return self.runtime.metrics()

    def write_metrics_snapshot(self, path):
        return self.runtime.write_metrics_snapshot(path)

    def iter_chat_stream(self, payload):
        request_id = uuid.uuid4().hex
        message_id = uuid.uuid4().hex
        try:
            try:
                output = normalize_response_format(payload.get("response_format", "markdown"))
            except InvalidResponseFormat as exc:
                raise RequestError("invalid_response_format", "Expected markdown or text") from exc
            if output == "html":
                raise RequestError("unsupported_response_format", "HTML cannot be streamed")
            request = validate_chat_request(payload)
        except RequestError as exc:
            self.runtime.note_request(error=True)
            yield error_event(exc.code, exc.message, exc.retryable)
            return
        failed = False
        try:
            pending = []
            for frame in self.runtime.stream_sse(request, request_id, message_id):
                if output == "text":
                    if frame.startswith("event: message.delta\n"):
                        pending.append(json.loads(frame.split("data: ", 1)[1])["delta"])
                        continue
                    if frame.startswith("event: message.usage\n"):
                        text = markdown_to_text("".join(pending))
                        if not text.strip():
                            raise RequestError("empty_response", "Empty formatted output")
                        for piece in iter_text_chunks(text):
                            yield delta_event(message_id, piece)
                if isinstance(frame, str) and frame.startswith("event: error"):
                    failed = True
                yield frame
        except RequestError as exc:
            failed = True
            yield error_event(exc.code, exc.message, exc.retryable)
        except (ContextBudgetExceeded, BudgetError):
            failed = True
            yield error_event("budget_overflow", "assembled context exceeds the hard budget", False)
        except TimeoutExceeded:
            failed = True
            yield error_event("timeout", "model call exceeded the request timeout", True)
        except CircuitOpenError:
            failed = True
            yield error_event("circuit_open", "model provider circuit breaker is open", True)
        except ModelSelectionError as exc:
            failed = True
            yield error_event(exc.code, exc.message, False)
        except ModelUnavailableError as exc:
            failed = True
            yield error_event(exc.code, exc.message, exc.retryable)
        except BackendConfigError as exc:
            failed = True
            yield error_event(exc.code, exc.message, False)
        except ValueError as exc:
            failed = True
            yield error_event("invalid_request", str(exc), False)
        except Exception:
            failed = True
            yield error_event("provider_error", "model provider failed", True)
        finally:
            self.runtime.note_request(error=failed)


def make_handler(api):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, _format, *_args):
            return

        def handle(self):
            try:
                super().handle()
            except Exception as exc:
                if is_client_disconnect(exc):
                    self.close_connection = True
                    return
                raise

        def _disable_nagle(self):
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                return

        def _write_chunk(self, payload):
            if not payload:
                return
            self.wfile.write(f"{len(payload):X}\r\n".encode("ascii") + payload + b"\r\n")
            self.wfile.flush()

        def _end_chunks(self):
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

        def _close_frames(self, frames):
            closer = getattr(frames, "close", None)
            if closer is None:
                return
            try:
                closer()
            except Exception:
                return

        def _write_sse(self, frames):
            self._disable_nagle()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Transfer-Encoding", "chunked")
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.flush()
            try:
                for frame in frames:
                    payload = frame.encode("utf-8") if isinstance(frame, str) else frame
                    self._write_chunk(payload)
                self._end_chunks()
            except Exception as exc:
                self.close_connection = True
                self._close_frames(frames)
                if is_client_disconnect(exc):
                    return
                raise

        def _send_json(self, status, payload):
            body = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlsplit(self.path)
            path = parsed.path
            query = {key: values[-1] for key, values in parse_qs(parsed.query).items()}
            if path == "/healthz":
                self._send_json(200, api.health())
                return
            if path == "/v1/models":
                include_developer = expose_developer_metadata(query)
                payload = list_public_models(include_developer=include_developer)
                encoded = json.dumps(payload)
                if not include_developer and ("Qwen" in encoded or "Qwen3-4B-Instruct-2507" in encoded):
                    self._send_json(500, {"error": "model_metadata_blocked"})
                    return
                self._send_json(200, payload)
                return
            if path == "/v1/adapters":
                self._send_json(200, api.adapters())
                return
            if path == "/v1/metrics":
                self._send_json(200, api.metrics())
                return
            self._send_json(404, {"error": "not_found"})

        def _vision(self):
            self.close_connection = True
            if api.vision is None:
                self._send_json(404, {"error": "vision_disabled"})
                return
            if not local_request(self):
                self._send_json(403, {"error": "Local same-origin requests only"})
                return
            if (self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json"
                    or self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1):
                self._send_json(400, {"error": "Expected bounded JSON body"})
                return
            try:
                length_header = self.headers["Content-Length"]
                if not length_header.isascii() or not length_header.isdecimal():
                    raise ValueError("invalid length")
                length = int(length_header)
            except ValueError:
                self._send_json(400, {"error": "Invalid image request length"})
                return
            if not 1 <= length <= MAX_VISION_BODY_BYTES:
                self._send_json(413, {"error": "Image request body is too large or empty"})
                return
            if not api.vision_admission.acquire(blocking=False):
                self._send_json(429, {"error": "Local vision is busy; try again later"})
                return
            try:
                try:
                    deadline = time.monotonic() + VISION_BODY_SECONDS
                    raw = bytearray()
                    while len(raw) < length:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise VisionError("Image request body deadline exceeded", 408)
                        self.connection.settimeout(remaining)
                        part = self.rfile.read1(min(64 * 1024, length - len(raw)))
                        if not part:
                            raise VisionError("Incomplete request")
                        raw.extend(part)
                    if time.monotonic() >= deadline:
                        raise VisionError("Image request body deadline exceeded", 408)
                    payload = parse_json_body(raw, {"image", "question"})
                    body = api.vision.analyze(payload)
                    status = 200
                except TimeoutError:
                    status, body = 408, {"error": "Image request body deadline exceeded"}
                except VisionError as exc:
                    status, body = exc.status, {"error": str(exc)}
                except (RequestError, ValueError, OSError):
                    status, body = 400, {"error": "Invalid image request"}
                except Exception:
                    status, body = 503, {"error": "Local vision unavailable"}
                self.connection.settimeout(2)
                self._send_json(status, body)
            finally:
                api.vision_admission.release()

        def do_POST(self):
            if urlsplit(self.path).path == "/v1/vision/analyze":
                self._vision()
                return
            if urlsplit(self.path).path != "/v1/chat/stream":
                self._send_json(404, {"error": "not_found"})
                return
            try:
                raw = self._read_chat_body()
                payload = parse_json_body(raw)
                frames = api.iter_chat_stream(payload)
            except RequestError as exc:
                api.runtime.note_request(error=True)
                frames = [error_event(exc.code, exc.message, exc.retryable)]
            self._write_sse(frames)

        def _read_chat_body(self):
            lengths = self.headers.get_all("Content-Length", [])
            if (self.headers.get_all("Transfer-Encoding") is not None or len(lengths) != 1
                    or not lengths[0].isascii() or not lengths[0].isdecimal()
                    or len(lengths[0]) > 10):
                self.close_connection = True
                raise RequestError("invalid_request", "expected a single Content-Length without Transfer-Encoding")
            length = int(lengths[0])
            if not 1 <= length <= MAX_BODY_BYTES:
                self.close_connection = True
                raise RequestError("invalid_request", "request body is too large or empty")
            previous_timeout = self.connection.gettimeout()
            deadline = time.monotonic() + CHAT_BODY_SECONDS
            raw = bytearray()
            try:
                while len(raw) < length:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError
                    self.connection.settimeout(remaining)
                    part = self.rfile.read1(min(64 * 1024, length - len(raw)))
                    if not part:
                        raise RequestError("invalid_request", "incomplete request body")
                    raw.extend(part)
                if time.monotonic() >= deadline:
                    raise TimeoutError
                return raw
            except TimeoutError as exc:
                self.close_connection = True
                raise RequestError("timeout", "request body deadline exceeded", True) from exc
            except RequestError:
                self.close_connection = True
                raise
            except OSError as exc:
                self.close_connection = True
                raise RequestError("invalid_request", "incomplete request body") from exc
            finally:
                self.connection.settimeout(previous_timeout)

    return Handler


def make_server(host="127.0.0.1", port=0, runtime=None, *, cli=False, vision=None):
    api = RuntimeAPI(runtime=runtime or build_runtime(cli=cli), vision=vision)
    server = ThreadingHTTPServer((host, port), make_handler(api))
    server.api = api
    return server


def main():
    try:
        resolve_backend(cli=True)
    except BackendConfigError as exc:
        print(exc.message, flush=True)
        raise SystemExit(2) from exc
    server = make_server(port=8091, cli=True)
    print(f"runtime api: http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
