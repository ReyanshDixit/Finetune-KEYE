"""Live Ollama delta fidelity for citation suffixes and search-unavailable rewrites."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import threading
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages"))
sys.path.insert(0, str(ROOT / "services"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from ollama_stub import StubOllama
from context.builder import ContextBuilder
from orchestrator.ollama_backend import OllamaBackend
from orchestrator.runtime import SEARCH_UNAVAILABLE_COMPLETION, Runtime

_SERVER_PATH = ROOT / "api" / "server.py"
_SPEC = importlib.util.spec_from_file_location("runtime_api_server_delta_fidelity", _SERVER_PATH)
_SERVER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SERVER)
make_server = _SERVER.make_server

CITED_PROMPT = "What is the latest OpenTelemetry news?"
PLAIN_PROMPT = "Explain a cache hit in one sentence."


def parse_sse(payload):
    frames = []
    text = payload.decode("utf-8") if isinstance(payload, (bytes, bytearray)) else payload
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        lines = block.splitlines()
        frames.append({"event": lines[0][7:], "data": json.loads(lines[1][6:])})
    return frames


def sse_deltas(frames):
    return [frame["data"]["delta"] for frame in frames if frame["event"] == "message.delta"]


class FinalizeUnitTests(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime(model_one_mode=True, fake_mode=True, backend="fake")

    def test_citation_append_keeps_trailing_whitespace(self):
        req = {
            "search_status": "ok",
            "plan": {"search": True},
            "sources": [
                {"url": "https://example.com/opentelemetry", "retrieved_at": "2026-12-24T00:00:00Z"}
            ],
        }
        streamed = "Answer. \n"
        finalized = self.runtime._finalize_model_one_text(streamed, req)
        self.assertTrue(finalized.startswith(streamed))
        self.assertEqual(
            finalized,
            "Answer. \nSources: https://example.com/opentelemetry (retrieved 2026-12-24T00:00:00Z).",
        )
        self.assertEqual(finalized[len(streamed) :], "Sources: https://example.com/opentelemetry (retrieved 2026-12-24T00:00:00Z).")

    def test_citation_append_inserts_space_when_text_has_no_trailing_whitespace(self):
        req = {
            "sources": [
                {"url": "https://example.com/cache-hit", "retrieved_at": "2026-12-24T00:00:00Z"}
            ]
        }
        finalized = self.runtime._finalize_model_one_text("Cache hits reuse work.", req)
        self.assertEqual(
            finalized,
            "Cache hits reuse work. Sources: https://example.com/cache-hit (retrieved 2026-12-24T00:00:00Z).",
        )

    def test_already_present_citations_are_left_unchanged(self):
        clause = "Sources: https://example.com/opentelemetry (retrieved 2026-12-24T00:00:00Z)."
        streamed = "OpenTelemetry collects traces. " + clause
        req = {
            "sources": [
                {"url": "https://example.com/opentelemetry", "retrieved_at": "2026-12-24T00:00:00Z"}
            ]
        }
        self.assertEqual(self.runtime._finalize_model_one_text(streamed, req), streamed)

    def test_search_unavailable_rewrite_is_the_fail_closed_sentence(self):
        req = {"search_status": "search_unavailable", "plan": {"search": True}, "sources": []}
        self.assertEqual(
            self.runtime._finalize_model_one_text("The latest news is X.", req),
            SEARCH_UNAVAILABLE_COMPLETION,
        )


class LiveOllamaDeltaFidelityTests(unittest.TestCase):
    def _start(self, chunks, *, fake_mode=True):
        stub = StubOllama(chunks=chunks).start()
        runtime = Runtime(
            model_one_mode=True,
            backend="ollama",
            fake_mode=fake_mode,
            retries=0,
            timeout_seconds=5.0,
            ollama_backend=OllamaBackend(
                host=stub.host_url, model="model-one", timeout_seconds=5.0
            ),
            builder=ContextBuilder(retrieval_token_cap=256, top_k=4),
            model_context_window=8192,
            max_output_tokens=64,
        )
        server = make_server(port=0, runtime=runtime)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self._stop, server, thread, stub)
        return stub, runtime, f"http://127.0.0.1:{server.server_port}"

    def _stop(self, server, thread, stub):
        server.shutdown()
        thread.join(timeout=3)
        server.server_close()
        stub.stop()

    def _post_stream(self, base, payload):
        body = json.dumps(payload).encode("utf-8")
        request = Request(
            base + "/v1/chat/stream",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=8) as response:
            self.assertEqual(response.status, 200)
            return parse_sse(response.read())

    def _cached_text(self, runtime, request):
        req, _prefix, context = runtime.assemble(request)
        cached = runtime.caches.response.get(req, req["model"], req["adapter"], context.prompt)
        self.assertIsNotNone(cached)
        return cached["text"]

    def test_trailing_whitespace_appends_only_the_citation_suffix(self):
        chunks = ["Answer. ", "\n"]
        _stub, runtime, base = self._start(chunks, fake_mode=True)
        payload = {
            "messages": [{"role": "user", "content": CITED_PROMPT}],
            "model": "model-one",
            "retrieval": True,
            "max_output_tokens": 32,
        }
        frames = self._post_stream(base, payload)
        deltas = sse_deltas(frames)
        streamed = "".join(chunks)
        self.assertEqual(deltas[:2], chunks)
        self.assertEqual(len(deltas), 3)
        suffix = deltas[2]
        self.assertTrue(suffix.startswith("Sources: "))
        self.assertNotIn("Answer.", suffix)
        joined = "".join(deltas)
        self.assertTrue(joined.startswith(streamed))
        self.assertEqual(joined, streamed + suffix)
        self.assertEqual(joined.count("Answer."), 1)
        cached = self._cached_text(runtime, payload)
        self.assertEqual(joined, cached)

        replay = sse_deltas(self._post_stream(base, payload))
        self.assertEqual("".join(replay), cached)
        self.assertEqual("".join(replay), joined)

    def test_search_unavailable_emits_rewrite_without_duplicating_model_text(self):
        previous_provider = os.environ.pop("WEB_SEARCH_PROVIDER", None)
        previous_key = os.environ.pop("WEB_SEARCH_API_KEY", None)
        try:
            chunks = ["The latest news is X."]
            _stub, runtime, base = self._start(chunks, fake_mode=False)
            payload = {
                "messages": [{"role": "user", "content": CITED_PROMPT}],
                "model": "model-one",
                "retrieval": True,
                "max_output_tokens": 32,
            }
            frames = self._post_stream(base, payload)
            deltas = sse_deltas(frames)
            joined = "".join(deltas)
            self.assertEqual(runtime.last_search_status, "search_unavailable")
            self.assertNotIn(chunks[0], deltas)
            self.assertNotIn(chunks[0], joined)
            self.assertEqual(joined, SEARCH_UNAVAILABLE_COMPLETION)
            self.assertEqual(joined.count("I don't know."), 1)
            req, _prefix, context = runtime.assemble(payload)
            cached = runtime.caches.response.get(
                req, req["model"], req["adapter"], context.prompt
            )
            self.assertIsNone(cached)

            replay = sse_deltas(self._post_stream(base, payload))
            self.assertEqual("".join(replay), SEARCH_UNAVAILABLE_COMPLETION)
        finally:
            if previous_provider is not None:
                os.environ["WEB_SEARCH_PROVIDER"] = previous_provider
            if previous_key is not None:
                os.environ["WEB_SEARCH_API_KEY"] = previous_key

    def test_already_present_citations_emit_zero_extra_deltas(self):
        payload = {
            "messages": [{"role": "user", "content": CITED_PROMPT}],
            "model": "model-one",
            "retrieval": True,
            "max_output_tokens": 32,
        }
        stub, runtime, base = self._start(["placeholder"], fake_mode=True)
        req, _prefix, _context = runtime.assemble(payload)
        clause = runtime._citation_clause(req)
        self.assertTrue(clause.startswith("Sources: "))
        chunks = ["Cache hits reuse work. ", clause]
        stub.chunks = chunks
        frames = self._post_stream(base, payload)
        deltas = sse_deltas(frames)
        self.assertEqual(deltas, chunks)
        joined = "".join(deltas)
        self.assertEqual(joined.count("Sources:"), 1)
        cached = self._cached_text(runtime, payload)
        self.assertEqual(joined, cached)

        replay = sse_deltas(self._post_stream(base, payload))
        self.assertEqual("".join(replay), cached)

    def test_plain_stream_without_search_keeps_backend_pieces(self):
        chunks = ["Cache", " hits", " reuse work."]
        _stub, runtime, base = self._start(chunks, fake_mode=True)
        payload = {
            "messages": [{"role": "user", "content": PLAIN_PROMPT}],
            "model": "model-one",
            "max_output_tokens": 32,
        }
        frames = self._post_stream(base, payload)
        deltas = sse_deltas(frames)
        self.assertEqual(deltas, chunks)
        cached = self._cached_text(runtime, payload)
        self.assertEqual("".join(deltas), cached)


if __name__ == "__main__":
    unittest.main()
