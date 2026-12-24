"""Response-cache keys keep exact prompt whitespace and skip search failures."""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages"))
sys.path.insert(0, str(ROOT / "services"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from cache.keys import context_hash, prefix_cache_key, response_cache_key
from context.builder import ContextBuilder
from ollama_stub import StubOllama
from orchestrator.ollama_backend import OllamaBackend
from orchestrator.runtime import SEARCH_UNAVAILABLE_COMPLETION, Runtime

SYSTEM = "You are a concise assistant."
INDENTED = "Review this snippet:\ndef add(a, b):\n    return a + b"
FLAT = "Review this snippet:\ndef add(a, b):\nreturn a + b"
MULTILINE = "Summarize these lines:\nalpha\nbeta"
COLLAPSED = "Summarize these lines:\nalpha beta"
CITED_PROMPT = "What is the latest OpenTelemetry news?"
PLAIN_PROMPT = "Explain a cache hit in one sentence."


def sse_delta_text(frames):
    deltas = []
    for frame in frames:
        if not frame.startswith("event: message.delta"):
            continue
        payload = frame.split("\n", 1)[1]
        deltas.append(json.loads(payload[6:])["delta"])
    return "".join(deltas)


class ResponseCacheKeyTests(unittest.TestCase):
    def test_newline_and_indent_prompts_do_not_share_response_keys(self):
        indented_key = response_cache_key(
            {"prompt": INDENTED, "system_prompt": SYSTEM, "messages": []},
            "primary",
            "default",
            context_hash(INDENTED),
        )
        flat_key = response_cache_key(
            {"prompt": FLAT, "system_prompt": SYSTEM, "messages": []},
            "primary",
            "default",
            context_hash(FLAT),
        )
        multiline_key = response_cache_key(
            {"prompt": MULTILINE, "system_prompt": SYSTEM, "messages": []},
            "primary",
            "default",
            context_hash(MULTILINE),
        )
        collapsed_key = response_cache_key(
            {"prompt": COLLAPSED, "system_prompt": SYSTEM, "messages": []},
            "primary",
            "default",
            context_hash(COLLAPSED),
        )
        self.assertNotEqual(indented_key, flat_key)
        self.assertNotEqual(multiline_key, collapsed_key)
        self.assertNotEqual(context_hash(INDENTED), context_hash(FLAT))
        self.assertNotEqual(context_hash(MULTILINE), context_hash(COLLAPSED))

    def test_prefix_keys_still_collapse_surrounding_whitespace(self):
        self.assertEqual(prefix_cache_key(SYSTEM), prefix_cache_key("  " + SYSTEM + "  "))

    def test_identical_response_keys_still_match(self):
        request = {"prompt": INDENTED, "system_prompt": SYSTEM, "messages": []}
        assembled = "system: cached\nuser: " + INDENTED
        self.assertEqual(
            response_cache_key(request, "primary", "default", context_hash(assembled)),
            response_cache_key(dict(request), "primary", "default", context_hash(assembled)),
        )


class ResponseCacheRuntimeTests(unittest.TestCase):
    def _runtime(self):
        return Runtime(
            fake_mode=True,
            backend="fake",
            model_one_mode=False,
            system_prompt=SYSTEM,
            model_context_window=512,
            max_output_tokens=32,
            safety_margin=16,
        )

    def _cached(self, runtime, request):
        req, _prefix, context = runtime.assemble(request)
        return runtime.caches.response.get(req, req["model"], req["adapter"], context.prompt)

    def test_prompts_differing_only_in_indent_or_newlines_miss_each_other(self):
        runtime = self._runtime()
        first = runtime.complete({"prompt": INDENTED, "system_prompt": SYSTEM})
        second = runtime.complete({"prompt": FLAT, "system_prompt": SYSTEM})
        self.assertFalse(first.cache_hit)
        self.assertFalse(second.cache_hit)
        self.assertNotEqual(first.text, second.text)
        self.assertEqual(len(runtime.primary_model.calls), 2)

        multiline = runtime.complete({"prompt": MULTILINE, "system_prompt": SYSTEM})
        collapsed = runtime.complete({"prompt": COLLAPSED, "system_prompt": SYSTEM})
        self.assertFalse(multiline.cache_hit)
        self.assertFalse(collapsed.cache_hit)
        self.assertNotEqual(multiline.text, collapsed.text)
        self.assertEqual(len(runtime.primary_model.calls), 4)

    def test_identical_repeated_prompts_hit_the_response_cache(self):
        runtime = self._runtime()
        request = {"prompt": INDENTED, "system_prompt": SYSTEM}
        first = runtime.complete(request)
        calls_after_miss = len(runtime.primary_model.calls)
        second = runtime.complete(request)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(second.text, first.text)
        self.assertEqual(len(runtime.primary_model.calls), calls_after_miss)
        self.assertIsNotNone(self._cached(runtime, request))

        plain = {"prompt": PLAIN_PROMPT, "system_prompt": SYSTEM}
        miss = runtime.complete(plain)
        hit = runtime.complete(plain)
        self.assertFalse(miss.cache_hit)
        self.assertTrue(hit.cache_hit)
        self.assertEqual(hit.text, miss.text)


class SearchUnavailableCacheTests(unittest.TestCase):
    def _start(self, *, fake_mode):
        stub = StubOllama(chunks=["Live answer."]).start()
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
        self.addCleanup(stub.stop)
        return stub, runtime

    def _without_search_provider(self):
        previous_provider = os.environ.pop("WEB_SEARCH_PROVIDER", None)
        previous_key = os.environ.pop("WEB_SEARCH_API_KEY", None)

        def restore():
            if previous_provider is not None:
                os.environ["WEB_SEARCH_PROVIDER"] = previous_provider
            if previous_key is not None:
                os.environ["WEB_SEARCH_API_KEY"] = previous_key

        self.addCleanup(restore)

    def _cached(self, runtime, request):
        req, _prefix, context = runtime.assemble(request)
        return runtime.caches.response.get(req, req["model"], req["adapter"], context.prompt)

    def test_complete_does_not_cache_search_unavailable_and_recovers(self):
        self._without_search_provider()
        _stub, runtime = self._start(fake_mode=False)
        request = {
            "prompt": CITED_PROMPT,
            "model": "model-one",
            "retrieval": True,
            "max_output_tokens": 64,
        }
        first = runtime.complete(request)
        self.assertEqual(runtime.last_search_status, "search_unavailable")
        self.assertEqual(first.text, SEARCH_UNAVAILABLE_COMPLETION)
        self.assertFalse(first.cache_hit)
        self.assertIsNone(self._cached(runtime, request))

        runtime.fake_mode = True
        recovered = runtime.complete(request)
        self.assertEqual(runtime.last_search_status, "ok")
        self.assertFalse(recovered.cache_hit)
        self.assertNotEqual(recovered.text, SEARCH_UNAVAILABLE_COMPLETION)
        self.assertIn("https://", recovered.text)
        self.assertIn("retrieved", recovered.text.casefold())
        self.assertIsNotNone(self._cached(runtime, request))

        replay = runtime.complete(request)
        self.assertTrue(replay.cache_hit)
        self.assertEqual(replay.text, recovered.text)

    def test_stream_does_not_cache_search_unavailable_and_recovers(self):
        self._without_search_provider()
        _stub, runtime = self._start(fake_mode=False)
        request = {
            "messages": [{"role": "user", "content": CITED_PROMPT}],
            "model": "model-one",
            "retrieval": True,
            "max_output_tokens": 64,
        }
        frames = list(runtime.stream_sse(request, "req-miss", "msg-miss"))
        joined = sse_delta_text(frames)
        self.assertEqual(runtime.last_search_status, "search_unavailable")
        self.assertEqual(joined, SEARCH_UNAVAILABLE_COMPLETION)
        self.assertIsNone(self._cached(runtime, request))

        runtime.fake_mode = True
        recovered_frames = list(runtime.stream_sse(request, "req-ok", "msg-ok"))
        recovered_text = sse_delta_text(recovered_frames)
        self.assertEqual(runtime.last_search_status, "ok")
        self.assertNotEqual(recovered_text, SEARCH_UNAVAILABLE_COMPLETION)
        self.assertIn("https://", recovered_text)
        self.assertIsNotNone(self._cached(runtime, request))

        replay_frames = list(runtime.stream_sse(request, "req-hit", "msg-hit"))
        self.assertEqual(sse_delta_text(replay_frames), recovered_text)


if __name__ == "__main__":
    unittest.main()
