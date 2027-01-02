"""Loopback HTTP server for the streaming runtime. Stdlib only."""
from __future__ import annotations

import errno
import io
import json
import os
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

from orchestrator.vision import (LocalVision, VisionError, MAX_BODY_BYTES as MAX_VISION_BODY_BYTES,
                                 MAX_FRAMES_BODY_BYTES, local_request)
from orchestrator.native_ocr import LocalOCR
from orchestrator.native_image_vision import LocalImageVision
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
from orchestrator.effort import available_efforts, validate_effort
from orchestrator.visual_context import enabled as visual_chat_enabled, validate_observation
from orchestrator.document_context import enabled as document_chat_enabled, validate_document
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
HEADER_SECONDS = 5.0
WRITE_SECONDS = 10.0
MAX_CONNECTIONS = 16
REQUESTS_PER_SECOND = 2.0
REQUEST_BURST = 32
ALLOWED_FIELDS = frozenset(
    {"messages", "model", "adapter", "max_output_tokens", "retrieval", "response_format", "effort", "use_web"}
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
    effort = None
    if "effort" in payload:
        try:
            effort = validate_effort(payload["effort"])
        except ValueError as exc:
            raise RequestError("invalid_request", str(exc)) from exc
        if "max_output_tokens" in payload:
            raise RequestError("invalid_request", "effort cannot be combined with an explicit output budget")
    if "use_web" in payload and type(payload["use_web"]) is not bool:
        raise RequestError("invalid_request", "use_web must be a boolean")
    retrieval = payload.get("retrieval")
    if retrieval is not None and type(retrieval) not in (bool, dict, list):
        raise RequestError("invalid_request", "retrieval must be a boolean, object, or list")
    visual = None
    document = None
    if isinstance(retrieval, dict) and "document_attachment" in retrieval:
        if os.environ.get("KEYE_DOCUMENT_CHAT") != "1":
            raise RequestError("invalid_request", "document chat is disabled")
        if set(retrieval) != {"document_attachment"}:
            raise RequestError("invalid_request", "document attachment cannot be combined with other retrieval fields")
        try:
            document = validate_document(retrieval["document_attachment"])
        except ValueError as exc:
            raise RequestError("invalid_request", str(exc)) from exc
        retrieval = False
    if isinstance(retrieval, dict) and "visual_observation" in retrieval:
        if os.environ.get("KEYE_VISUAL_CHAT") != "1" and os.environ.get("KEYE_NATIVE_IMAGE_VISION") != "1":
            raise RequestError("invalid_request", "visual chat is disabled")
        if set(retrieval) != {"visual_observation"}:
            raise RequestError("invalid_request", "visual attachment cannot be combined with other retrieval fields")
        try:
            visual = validate_observation(retrieval["visual_observation"])
        except ValueError as exc:
            raise RequestError("invalid_request", str(exc)) from exc
        retrieval = False
    if payload.get("use_web") is True and (visual is not None or document is not None):
        raise RequestError("invalid_request", "web search is unavailable with local attachments")
    if effort is not None and (visual is not None or document is not None):
        raise RequestError("invalid_request", "effort is unavailable with attachments")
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
    if effort is not None:
        request["effort"] = effort
    if adapter:
        request["adapter"] = adapter
    if max_output_tokens is not None:
        request["max_output_tokens"] = max_output_tokens
    if retrieval is not None:
        request["retrieval"] = retrieval
    if "use_web" in payload:
        request["use_web"] = payload["use_web"]
    if visual is not None:
        request["visual_observation"] = visual
    if document is not None:
        request["document_attachment"] = document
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
    kwargs.setdefault("model_one_mode", True)
    backend = kwargs.pop("backend", None) or resolve_backend(cli=cli)
    kwargs.setdefault("builder", ContextBuilder(last_n_turns=24 if backend == "gemma-native" else 6,
                                                 retrieval_token_cap=256, top_k=4, relevant_history=backend == "gemma-native"))
    fake_mode = kwargs.pop("fake_mode", backend == "fake")
    if backend == "gemma-native":
        if adapters is not None:
            raise ValueError("Native Gemma has no detachable runtime adapter")
        registry = None
    else:
        registry = adapters if adapters is not None else load_default_registry()
    if backend in {"ollama", "gemma-native"}:
        kwargs.setdefault("timeout_seconds", 100.0 if backend == "gemma-native" else 60.0)
        kwargs.setdefault("retries", 0)
    runtime = Runtime(
        adapters=registry,
        fake_mode=fake_mode,
        backend=backend,
        **kwargs,
    )
    if registry is not None:
        runtime.default_adapter_id = registry.default_adapter_id or "runtime-default"
    return runtime


class BoundedServer(ThreadingHTTPServer):
    request_queue_size = MAX_CONNECTIONS

    def __init__(self, address, handler):
        self.connection_slots = threading.BoundedSemaphore(MAX_CONNECTIONS)
        super().__init__(address, handler)

    def process_request(self, request, address):
        if not self.connection_slots.acquire(blocking=False):
            try:
                request.settimeout(0.05)
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\n"
                                b"Content-Length: 0\r\nRetry-After: 1\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self.connection_slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.connection_slots.release()


class HeaderDeadlineReader(io.RawIOBase):
    def __init__(self, raw, connection):
        self.raw = raw
        self.connection = connection
        self.deadline = None

    def readable(self):
        return True

    def readinto(self, buffer):
        if self.deadline is not None:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("request header deadline exceeded")
            self.connection.settimeout(remaining)
        return self.raw.readinto(buffer)

    def close(self):
        try:
            self.raw.close()
        finally:
            super().close()


class RequestBucket:
    def __init__(self, rate, burst, clock=None):
        self.rate = rate
        self.burst = burst
        self.clock = clock or time.monotonic
        self.tokens = float(burst)
        self.updated = self.clock()
        self.lock = threading.Lock()

    def take(self):
        with self.lock:
            now = self.clock()
            self.tokens = min(self.burst, self.tokens + max(0, now - self.updated) * self.rate)
            self.updated = max(self.updated, now)
            if self.tokens < 1:
                return False
            self.tokens -= 1
            return True


class RuntimeAPI:
    def __init__(self, runtime=None, vision=None, ocr=None, refinement=None, profiles=None):
        self.runtime = runtime or build_runtime()
        if getattr(self.runtime, "backend", None) == "gemma-native":
            if (vision is not None and type(vision) is not LocalImageVision) or ocr is not None:
                raise ValueError("Native Gemma accepts only the scoped macOS image observer")
            self.vision = vision if vision is not None else LocalImageVision.from_environment()
            self.ocr = None
            self.runtime.native_visual_enabled = self.vision is not None
        else:
            self.vision = vision if vision is not None else LocalVision.from_environment()
            self.ocr = ocr if ocr is not None else LocalOCR.from_environment()
        self.refinement = refinement
        self.refinement_failures = 0
        self.inference_admission = threading.Lock()
        self.vision_admission = self.inference_admission
        self.request_bucket = RequestBucket(REQUESTS_PER_SECOND, REQUEST_BURST)
        self.profiles = profiles
        self.profile_bucket = RequestBucket(0.2, 2)

    def admit_inference(self, *, switch=False):
        if not self.inference_admission.acquire(blocking=False):
            return "model_busy"
        try:
            if not switch and self.profiles is not None and self.profiles.snapshot()["switch_state"] != "ready":
                self.inference_admission.release()
                return "model_unavailable"
            if self.request_bucket.take() and (not switch or self.profile_bucket.take()):
                return None
        except BaseException:
            self.inference_admission.release()
            raise
        self.inference_admission.release()
        return "rate_limited"

    def health(self):
        profile = self.profiles.snapshot() if self.profiles is not None else None
        runtime = self.runtime
        mode = getattr(runtime, "backend", None) or (
            "fake" if runtime.fake_mode else "live"
        )
        health = {"status": "ok", "mode": mode}
        provider = getattr(runtime, "primary_model", None)
        if mode in {"ollama", "gemma-native"} and getattr(provider, "expected_digest", None):
            health["model_digest"] = provider.expected_digest
        if mode == "gemma-native":
            try:
                if profile is not None and profile["switch_state"] != "ready":
                    health["status"] = "unavailable"
                else:
                    provider.probe()
            except (ModelUnavailableError, OSError):
                health["status"] = "unavailable"
            health["model"] = "Gemma 4 E2B (unpromoted)"
            health["release_ready"] = False
            health["model_context_window"] = getattr(runtime, "model_context_window", 2048)
            from orchestrator.retrieval import candidate_public_search_configured
            health["web_search_configured"] = candidate_public_search_configured()
        if self.vision is not None:
            health["vision_enabled"] = True
            if type(self.vision) is LocalImageVision:
                health["vision_mode"] = "local-categories-and-ocr"
        if self.ocr is not None:
            health["ocr_enabled"] = True
        health["vision_frames_enabled"] = bool(self.vision is not None and getattr(self.vision, "frames_enabled", False))
        health["visual_chat_enabled"] = visual_chat_enabled(runtime)
        health["document_chat_enabled"] = document_chat_enabled(runtime)
        health["effort_levels"] = available_efforts(runtime)
        if profile is not None:
            latest = self.profiles.snapshot()
            if latest != profile or profile["switch_state"] != "ready" or health["status"] != "ok":
                health["status"] = "unavailable"
                health.pop("model_digest", None)
                latest = {**latest, "model_profile": None}
            elif health.get("model_digest") != next((item["digest"] for item in profile["model_profiles"]
                                                     if item["profile"] == profile["model_profile"]), None):
                health["status"] = "unavailable"
                health.pop("model_digest", None)
                latest = {**latest, "model_profile": None}
            health.update(latest)
        return health

    def switch_profile(self, profile):
        if self.profiles is None:
            return 404, {"error": "model_switch_disabled"}
        if not isinstance(profile, str) or profile not in self.profiles.paths:
            return 400, {"error": "invalid_profile"}
        denied = self.admit_inference(switch=True)
        if denied:
            return 429, {"error": denied}
        try:
            try:
                self.runtime = self.profiles.switch(profile)
                self.runtime.native_visual_enabled = type(self.vision) is LocalImageVision
            except Exception:
                return 503, {**self.health(), "error": "model_switch_failed"}
            health = self.health()
            if health.get("status") != "ok" or health.get("model_profile") != profile:
                return 503, {**health, "error": "model_switch_failed"}
            return 200, health
        finally:
            self.inference_admission.release()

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

    def iter_chat_stream(self, payload, *, refinement_consent=False):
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
            if "visual_observation" in request and not visual_chat_enabled(self.runtime):
                raise RequestError("invalid_request", "visual chat is not enabled for this local runtime")
            if "document_attachment" in request and not document_chat_enabled(self.runtime):
                raise RequestError("invalid_request", "document chat is not enabled for this local runtime")
        except RequestError as exc:
            self.runtime.note_request(error=True)
            yield error_event(exc.code, exc.message, exc.retryable)
            return
        failed = False
        track = (self.refinement is not None and refinement_consent is True
                 and getattr(self.runtime, "backend", None) != "fake"
                 and not getattr(self.runtime, "fake_mode", False)) and not (
            "visual_observation" in request or "document_attachment" in request)
        started = time.monotonic() if track else None
        prompt_tokens = None
        seen_delta = False
        completed = False
        invalid_usage = False
        try:
            pending = []
            for frame in self.runtime.stream_sse(request, request_id, message_id):
                if track and isinstance(frame, str):
                    if completed:
                        invalid_usage = True
                    if frame.startswith("event: message.delta\n"):
                        seen_delta = True
                    elif frame.startswith(("event: message.usage\n", "event: message.completed\n")):
                        try:
                            data = json.loads(frame.split("data: ", 1)[1])
                            if data.get("message_id") != message_id:
                                raise ValueError("invalid metadata")
                            if frame.startswith("event: message.usage\n"):
                                usage = data["usage"]
                                count = usage["prompt_tokens"]
                                generated = usage["completion_tokens"]
                                if (prompt_tokens is not None or not seen_delta
                                        or type(count) is not int or count <= 0
                                        or type(generated) is not int or generated <= 0):
                                    raise ValueError("invalid usage")
                                prompt_tokens = count
                            else:
                                if prompt_tokens is None or data.get("finish_reason") != "stop":
                                    raise ValueError("incomplete inference")
                                completed = True
                        except (IndexError, KeyError, TypeError, ValueError, AttributeError):
                            invalid_usage = True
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
            if track and completed and not failed and not invalid_usage:
                try:
                    self.refinement.observe(request_id, consent=True,
                                            latency_seconds=time.monotonic() - started,
                                            context_tokens=prompt_tokens)
                except Exception:
                    self.refinement_failures += 1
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

        def setup(self):
            super().setup()
            self.header_reader = HeaderDeadlineReader(self.rfile.detach(), self.connection)
            self.rfile = io.BufferedReader(self.header_reader)

        def handle_one_request(self):
            self.header_reader.deadline = time.monotonic() + HEADER_SECONDS
            self.connection.settimeout(HEADER_SECONDS)
            try:
                super().handle_one_request()
            finally:
                self.header_reader.deadline = None

        def parse_request(self):
            try:
                accepted = super().parse_request()
                if time.monotonic() >= self.header_reader.deadline:
                    raise TimeoutError("request header deadline exceeded")
                return accepted
            finally:
                self.header_reader.deadline = None
                self.connection.settimeout(WRITE_SECONDS)

        def log_message(self, _format, *_args):
            return

        def handle(self):
            try:
                super().handle()
            except Exception as exc:
                if is_client_disconnect(exc) or isinstance(exc, TimeoutError):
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

        def _write_sse(self, frames, *, private_attachment=False):
            self._disable_nagle()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store" if private_attachment else "no-cache")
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
                if is_client_disconnect(exc) or isinstance(exc, TimeoutError):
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

        def _model_metadata(self, path, query):
            managed = api.profiles is not None
            if managed and not api.inference_admission.acquire(blocking=False):
                self._send_json(503, {"error": "model_busy"})
                return
            try:
                if managed and (api.profiles.snapshot()["switch_state"] != "ready"
                                or api.health().get("status") != "ok"):
                    self._send_json(503, {"error": "model_unavailable"})
                    return
                if path == "/v1/adapters":
                    self._send_json(200, api.adapters())
                    return
                include_developer = expose_developer_metadata(query)
                payload = list_public_models(catalog=getattr(api.runtime, "catalog", None), include_developer=include_developer)
                encoded = json.dumps(payload)
                if not include_developer and ("base_model" in encoded or '"adapter"' in encoded):
                    self._send_json(500, {"error": "model_metadata_blocked"})
                    return
                self._send_json(200, payload)
            finally:
                if managed:
                    api.inference_admission.release()

        def do_GET(self):
            parsed = urlsplit(self.path)
            path = parsed.path
            query = {key: values[-1] for key, values in parse_qs(parsed.query).items()}
            if path == "/healthz":
                self._send_json(200, api.health())
                return
            if path in {"/v1/models", "/v1/adapters"}:
                self._model_metadata(path, query)
                return
            if path == "/v1/metrics":
                self._send_json(200, api.metrics())
                return
            self._send_json(404, {"error": "not_found"})

        def _vision(self, *, frames=False, ocr=False):
            self.close_connection = True
            adapter = api.ocr if ocr else api.vision
            if adapter is None or (frames and not adapter.frames_enabled):
                self._send_json(404, {"error": "ocr_disabled" if ocr else "vision_disabled"})
                return
            if not local_request(self):
                self._send_json(403, {"error": "Local same-origin requests only"})
                return
            transfer_encoding = (self.headers.get_all("Transfer-Encoding") is not None
                                 if (frames or ocr) else bool(self.headers.get("Transfer-Encoding")))
            if (self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json"
                    or transfer_encoding or len(self.headers.get_all("Content-Length", [])) != 1):
                self._send_json(400, {"error": "Expected bounded JSON body"})
                return
            try:
                length_header = self.headers["Content-Length"]
                if not length_header.isascii() or not length_header.isdecimal() or ((frames or ocr) and len(length_header) > 10):
                    raise ValueError("invalid length")
                length = int(length_header)
            except ValueError:
                self._send_json(400, {"error": "Invalid image request length"})
                return
            if not 1 <= length <= (MAX_FRAMES_BODY_BYTES if frames else MAX_VISION_BODY_BYTES):
                self._send_json(413, {"error": "Image request body is too large or empty"})
                return
            denied = api.admit_inference()
            if denied:
                message = ("Local vision is busy; try again later" if denied == "model_busy"
                           else "Local inference rate limit reached; try again later")
                self._send_json(429, {"error": message})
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
                    payload = parse_json_body(raw, {"frames", "question"} if frames else {"image", "question"})
                    body = adapter.analyze_frames(payload) if frames else adapter.analyze(payload)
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
                api.inference_admission.release()

        def _switch_profile(self):
            self.close_connection = True
            if api.profiles is None:
                self._send_json(404, {"error": "model_switch_disabled"})
                return
            if (not local_request(self) or self.headers.get_all("Origin", []) != ["http://" + self.headers.get("Host", "")]
                    or any(self.headers.get_all(name) for name in ("Forwarded", "X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Proto", "X-Real-IP"))):
                self._send_json(403, {"error": "Local same-origin requests only"})
                return
            lengths = self.headers.get_all("Content-Length", [])
            if (self.headers.get_all("Content-Type", []) != ["application/json"] or len(lengths) != 1
                    or not lengths[0].isascii() or not lengths[0].isdecimal() or len(lengths[0]) > 3
                    or not 1 <= int(lengths[0]) <= 128):
                self._send_json(400, {"error": "expected bounded JSON profile"})
                return
            try:
                payload = parse_json_body(self._read_chat_body(), {"profile"})
            except RequestError:
                self._send_json(400, {"error": "invalid_profile_request"})
                return
            status, response = api.switch_profile(payload.get("profile"))
            self._send_json(status, response)

        def do_POST(self):
            vision_path = urlsplit(self.path).path
            if vision_path == "/v1/model-profile":
                self._switch_profile()
                return
            if vision_path in {"/v1/vision/analyze", "/v1/vision/frames", "/v1/vision/ocr"}:
                self._vision(frames=vision_path == "/v1/vision/frames", ocr=vision_path == "/v1/vision/ocr")
                return
            if urlsplit(self.path).path != "/v1/chat/stream":
                self._send_json(404, {"error": "not_found"})
                return
            private_attachment = True
            try:
                raw = self._read_chat_body()
                payload = parse_json_body(raw)
                retrieval = payload.get("retrieval")
                private_attachment = isinstance(retrieval, dict) and bool(
                    {"visual_observation", "document_attachment"} & retrieval.keys())
                if private_attachment and not local_request(self):
                    if "visual_observation" in payload["retrieval"]:
                        raise RequestError("invalid_request", "visual chat requires a local same-origin request")
                    if "document_attachment" in payload["retrieval"]:
                        raise RequestError("invalid_request", "document chat requires a local same-origin request")
            except RequestError as exc:
                api.runtime.note_request(error=True)
                self._write_sse([error_event(exc.code, exc.message, exc.retryable)], private_attachment=private_attachment)
                return
            denied = api.admit_inference()
            if denied:
                api.runtime.note_request(error=True)
                message = ("Local model is busy; try again later" if denied == "model_busy"
                           else "Select a ready KeyE model before sending" if denied == "model_unavailable"
                           else "Local inference rate limit reached; try again later")
                self._write_sse([error_event(denied, message, True)], private_attachment=private_attachment)
                return
            try:
                if (api.profiles is not None and payload.get("adapter") is not None
                        and payload["adapter"] != api.runtime.default_adapter_id):
                    self._write_sse([error_event("model_changed", "The active KeyE model changed. Select your model again.", True)],
                                    private_attachment=private_attachment)
                    return
                consent = (api.refinement is not None and not private_attachment
                           and self.headers.get_all("X-KeyE-Refinement-Consent", []) == ["1"]
                           and self.headers.get_all("Origin", []) == ["http://" + self.headers.get("Host", "")]
                           and not any(self.headers.get_all(name) for name in (
                               "Forwarded", "X-Forwarded-For", "X-Forwarded-Host",
                               "X-Forwarded-Proto", "X-Real-IP"))
                           and local_request(self))
                self._write_sse(api.iter_chat_stream(payload, refinement_consent=consent),
                                private_attachment=private_attachment)
            finally:
                api.inference_admission.release()

        def _read_chat_body(self):
            lengths = self.headers.get_all("Content-Length", [])
            if (self.headers.get_all("Transfer-Encoding") is not None or len(lengths) != 1
                    or not lengths[0].isascii() or not lengths[0].isdecimal()
                    or len(lengths[0]) > 10):
                self.close_connection = True
                raise RequestError("invalid_request", "expected a single Content-Length without Transfer-Encoding")
            length = int(lengths[0])
            limit = MAX_BODY_BYTES
            if getattr(api.runtime, "backend", None) == "gemma-native" and local_request(self):
                from orchestrator.gemma_backend import native_body_limit
                limit = native_body_limit(getattr(api.runtime, "model_context_window", 2048))
            if not 1 <= length <= limit:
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


def make_server(host="127.0.0.1", port=0, runtime=None, *, cli=False, vision=None, ocr=None,
                refinement=None, profiles=None):
    if cli and refinement is None and os.environ.get("KEYE_OPTIMIZE_REFINEMENT") == "1":
        directory = os.environ.get("KEYE_REFINEMENT_STATE_DIR", "")
        if not directory or not Path(directory).expanduser().is_absolute():
            raise ValueError("Refinement requires an explicit absolute private state directory")
        from src.optimize_refinement import RefinementCoordinator
        refinement = RefinementCoordinator(directory, enabled=True)
    configured = runtime or build_runtime(cli=cli)
    if profiles is not None and getattr(configured, "backend", None) != "gemma-native":
        raise ValueError("Model switching requires the native Gemma runtime")
    if getattr(configured, "backend", None) == "gemma-native" and host != "127.0.0.1":
        raise ValueError("Native Gemma API must bind numeric loopback")
    api = RuntimeAPI(runtime=configured, vision=vision, ocr=ocr,
                     refinement=refinement, profiles=profiles)
    server = BoundedServer((host, port), make_handler(api))
    server.api = api
    return server


def main():
    try:
        if resolve_backend(cli=True) == "gemma-native":
            raise BackendConfigError("Use python3 -m api.keye_chat for the managed Gemma candidate")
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
