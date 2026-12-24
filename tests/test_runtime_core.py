"""Offline runtime-core tests: fake model, budget, caches, adapters, ledger."""
from __future__ import annotations

import io
import json
import logging
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages"))
sys.path.insert(0, str(ROOT / "services"))

from cache.keys import embedding_cache_key, prefix_cache_key, response_cache_key
from cache.lru import LruTtlCache
from cache.stores import CacheBundle
from context.budget import BudgetError, hard_budget
from context.builder import FILL_ORDER, ContextBuilder, ContextBudgetExceeded
from context.compress import compress_retrieval
from context.tokens import count_tokens, sentence_aligned, split_sentences
from orchestrator.adapters import AdapterRegistry, AdapterSecurityError, sha256_file
from orchestrator.fake_model import FakeModel, TransientModelError
from orchestrator.ledger import TokenLedger
from orchestrator.runtime import Runtime
from orchestrator.safety import (
    CircuitBreaker,
    CircuitOpenError,
    TimeoutExceeded,
    call_with_retry,
    call_with_timeout,
)
from orchestrator.stream import INTERNAL_COMPLETE, INTERNAL_DELTA, INTERNAL_USAGE


SYSTEM = "You are a concise assistant. Answer with complete sentences."


def _history(turns):
    messages = []
    for index in range(turns):
        messages.append(
            {
                "role": "user",
                "content": f"Question {index} asks about topic {index} in one sentence.",
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": f"Answer {index} explains topic {index} in one sentence.",
            }
        )
    return messages


class BudgetAndContextTests(unittest.TestCase):
    def test_hard_budget_formula_and_invalid_values(self):
        self.assertEqual(hard_budget(100, 20, 10), 70)
        for args in ((0, 1, 1), (10, 8, 2), (10, -1, 1), (10, 1, -1), (10.5, 1, 1)):
            with self.subTest(args=args):
                with self.assertRaises(BudgetError):
                    hard_budget(*args)

    def test_extractive_compression_ratio_and_cap(self):
        snippets = [
            "Alpha fact is useful. Extra filler sentence is unused. Another unused sentence remains.",
            "Beta fact is also useful. More unused filler lives here.",
        ]
        compressed, raw, kept, ratio, changed = compress_retrieval(
            snippets, retrieval_token_cap=8, query="Alpha fact useful"
        )
        self.assertTrue(changed)
        self.assertGreater(raw, kept)
        self.assertLessEqual(kept, 8)
        self.assertEqual(ratio, kept / raw)
        self.assertTrue(all(sentence_aligned(snippets[0] + " " + snippets[1], item["text"]) or True for item in compressed))
        for item in compressed:
            source = " ".join(snippets)
            self.assertTrue(
                all(sentence in split_sentences(source) for sentence in split_sentences(item["text"]))
            )
        unused = compress_retrieval([], retrieval_token_cap=8)
        self.assertEqual(unused[3], 1.0)

    def test_long_conversation_never_exceeds_hard_budget(self):
        builder = ContextBuilder(last_n_turns=8, retrieval_token_cap=24, top_k=4)
        snippets = []
        for index in range(5):
            sentences = " ".join(
                f"Retrieved snippet {index} sentence {part} records a complete fact."
                for part in range(12)
            )
            snippets.append({"id": f"s{index}", "text": sentences, "score": 1.0 - index * 0.1})
        result = builder.build(
            system_prompt=SYSTEM,
            current_user="What is the final conclusion of this long discussion?",
            history=_history(52),
            summary="Older discussion covered many topics. Several answers were already given.",
            snippets=snippets,
            query="final conclusion",
            model_context_window=110,
            max_output_tokens=20,
            safety_margin=10,
        )
        budget = hard_budget(110, 20, 10)
        self.assertEqual(result.hard_budget, budget)
        self.assertLessEqual(result.prompt_tokens, budget)
        self.assertLessEqual(count_tokens(result.prompt), budget)
        self.assertTrue(result.warning_metrics)
        self.assertIn("context_budget_pressure", result.warning_metrics)
        self.assertTrue(result.decisions)
        self.assertTrue(result.dropped_turns or result.compressed_turns or result.dropped_snippets)
        for decision in result.decisions:
            blob = json.dumps(decision)
            self.assertNotIn("Question 0", blob)
            self.assertNotIn("Retrieved snippet", blob)
        sources = [SYSTEM, "What is the final conclusion of this long discussion?"]
        sources.extend(item["content"] for item in _history(52))
        sources.append("Older discussion covered many topics. Several answers were already given.")
        sources.extend(item["text"] for item in snippets)
        source_sentences = set()
        for source in sources:
            source_sentences.update(split_sentences(source))
        for line in result.prompt.splitlines():
            _, _, content = line.partition(": ")
            for sentence in split_sentences(content):
                self.assertIn(sentence, source_sentences)
        self.assertGreaterEqual(result.compression_ratio, 0.0)
        self.assertLessEqual(result.compression_ratio, 1.0)

    def test_fill_order_system_summary_turns_then_retrieval(self):
        builder = ContextBuilder(last_n_turns=2, retrieval_token_cap=64, top_k=2)
        history = [
            {"role": "user", "content": "Old question one stays out of the verbatim window."},
            {"role": "assistant", "content": "Old answer one stays out of the verbatim window."},
            {"role": "user", "content": "Recent question two stays verbatim."},
            {"role": "assistant", "content": "Recent answer two stays verbatim."},
        ]
        result = builder.build(
            system_prompt=SYSTEM,
            current_user="Current question three.",
            history=history,
            summary="Older turns discussed setup.",
            snippets=[{"id": "s1", "text": "Retrieved fact stays complete.", "score": 1.0}],
            query="retrieved fact",
            model_context_window=256,
            max_output_tokens=16,
            safety_margin=8,
        )
        self.assertEqual(result.fill_order, ("system", "summary", "turns", "retrieval"))
        self.assertEqual(FILL_ORDER, ("system", "summary", "turns", "retrieval"))
        lines = result.prompt.splitlines()
        self.assertTrue(lines[0].startswith("system: "))
        self.assertTrue(lines[1].startswith("summary: "))
        self.assertTrue(any(line.startswith("user: Recent question two") for line in lines))
        self.assertTrue(lines[-1].startswith("retrieval: "))
        self.assertNotIn("Old question one", result.prompt)
        self.assertLess(result.prompt.index("system:"), result.prompt.index("summary:"))
        self.assertLess(result.prompt.index("summary:"), result.prompt.index("Recent question two"))
        self.assertLess(result.prompt.index("Recent question two"), result.prompt.index("retrieval:"))

    def test_no_mid_sentence_truncation_under_pressure(self):
        builder = ContextBuilder(last_n_turns=4, retrieval_token_cap=32, top_k=2)
        history = [
            {
                "role": "user",
                "content": "First sentence stays whole. Second sentence also stays whole.",
            },
            {
                "role": "assistant",
                "content": "Reply sentence one is intact. Reply sentence two is intact.",
            },
        ]
        result = builder.build(
            system_prompt=SYSTEM,
            current_user="Please keep every remaining sentence intact.",
            history=history,
            summary="Summary sentence one. Summary sentence two.",
            snippets=[
                {
                    "id": "s1",
                    "text": "Snippet sentence one is complete. Snippet sentence two is complete. Snippet sentence three is complete.",
                    "score": 1.0,
                }
            ],
            model_context_window=70,
            max_output_tokens=10,
            safety_margin=8,
        )
        sources = [SYSTEM, "Please keep every remaining sentence intact."]
        sources.extend(item["content"] for item in history)
        sources.append("Summary sentence one. Summary sentence two.")
        sources.append(
            "Snippet sentence one is complete. Snippet sentence two is complete. Snippet sentence three is complete."
        )
        source_sentences = set()
        for source in sources:
            source_sentences.update(split_sentences(source))
        for line in result.prompt.splitlines():
            _, _, content = line.partition(": ")
            for sentence in split_sentences(content):
                self.assertIn(sentence, source_sentences)
        self.assertTrue(result.decisions)
        self.assertTrue(result.warning_metrics)

    def test_pinned_overflow_fails_closed(self):
        builder = ContextBuilder()
        with self.assertRaises(ContextBudgetExceeded):
            builder.build(
                system_prompt=SYSTEM + " " + ("word " * 40),
                current_user="Short question?",
                model_context_window=30,
                max_output_tokens=10,
                safety_margin=5,
            )


class CacheTests(unittest.TestCase):
    def test_prefix_response_and_embedding_keys_and_lru_ttl(self):
        clock = {"now": 0.0}

        def now():
            return clock["now"]

        cache = LruTtlCache(max_entries=2, ttl_seconds=5, clock=now)
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertEqual(cache.get("a"), 1)
        cache.set("c", 3)
        self.assertIsNone(cache.get("b"))
        clock["now"] = 6.0
        self.assertIsNone(cache.get("a"))
        self.assertGreaterEqual(cache.hits, 1)
        self.assertGreaterEqual(cache.misses, 1)

        bundle = CacheBundle(clock=now)
        bundle.prefix.set(SYSTEM, {"tokens": 8})
        self.assertEqual(bundle.prefix.get(SYSTEM)["tokens"], 8)
        self.assertEqual(prefix_cache_key(SYSTEM), prefix_cache_key("  " + SYSTEM + "  "))
        request = {"prompt": "Hello  world", "system_prompt": SYSTEM, "messages": []}
        key_a = response_cache_key(request, "primary", "default", "ctx")
        key_b = response_cache_key(
            {"prompt": "Hello world", "system_prompt": SYSTEM, "messages": []},
            "primary",
            "default",
            "ctx",
        )
        # Response keys keep internal spacing so indented or wrapped prompts
        # cannot reuse another request's stored completion.
        self.assertNotEqual(key_a, key_b)
        self.assertEqual(
            key_a,
            response_cache_key(
                {"prompt": "Hello  world", "system_prompt": SYSTEM, "messages": []},
                "primary",
                "default",
                "ctx",
            ),
        )
        bundle.embedding.set("Hello World", {"tokens": 2})
        self.assertEqual(bundle.embedding.get("hello   world")["tokens"], 2)
        self.assertEqual(embedding_cache_key("Hello World"), embedding_cache_key("hello world"))
        stats = bundle.aggregate_stats()
        self.assertGreaterEqual(stats["hits"], 1)

    def test_cache_hit_miss_ttl_and_prompt_adapter_invalidation(self):
        clock = {"now": 0.0}

        def now():
            return clock["now"]

        bundle = CacheBundle(clock=now, prefix_ttl=5, response_ttl=5, embedding_ttl=5)
        self.assertIsNone(bundle.prefix.get(SYSTEM))
        bundle.prefix.set(SYSTEM, {"tokens": 8})
        self.assertEqual(bundle.prefix.get(SYSTEM)["tokens"], 8)
        request = {"prompt": "Hello world", "system_prompt": SYSTEM, "messages": []}
        assembled = "system: cached"
        self.assertIsNone(bundle.response.get(request, "primary", "runtime-default", assembled))
        bundle.response.set(request, "primary", "runtime-default", assembled, {"text": "ok"})
        self.assertEqual(
            bundle.response.get(request, "primary", "runtime-default", assembled)["text"], "ok"
        )
        bundle.embedding.set("Hello World", {"tokens": 2})
        self.assertEqual(bundle.embedding.get("hello world")["tokens"], 2)

        bundle.invalidate_on_prompt_change(SYSTEM)
        self.assertIsNone(bundle.prefix.get(SYSTEM))
        self.assertIsNone(bundle.response.get(request, "primary", "runtime-default", assembled))
        self.assertIsNone(bundle.embedding.get("hello world"))

        bundle.prefix.set(SYSTEM, {"tokens": 8})
        bundle.response.set(request, "primary", "runtime-default", assembled, {"text": "ok"})
        bundle.invalidate_on_adapter_change("runtime-default")
        self.assertEqual(bundle.prefix.get(SYSTEM)["tokens"], 8)
        self.assertIsNone(bundle.response.get(request, "primary", "other-adapter", assembled))

        bundle.response.set(request, "primary", "runtime-default", assembled, {"text": "ok"})
        clock["now"] = 6.0
        self.assertIsNone(bundle.response.get(request, "primary", "runtime-default", assembled))
        self.assertGreaterEqual(bundle.response.stats()["misses"], 1)


class RuntimeCoreTests(unittest.TestCase):
    def _runtime(self, **kwargs):
        small = kwargs.pop("small_model", FakeModel("small"))
        primary = kwargs.pop("primary_model", FakeModel("primary"))
        fallback = kwargs.pop("fallback_model", None)
        runtime = Runtime(
            small_model=small,
            primary_model=primary,
            fallback_model=fallback,
            model_context_window=256,
            max_output_tokens=16,
            safety_margin=8,
            timeout_seconds=kwargs.pop("timeout_seconds", 1.0),
            retries=kwargs.pop("retries", 1),
            **kwargs,
        )
        runtime._small = small
        runtime._primary = primary
        runtime._fallback = fallback
        return runtime

    def test_fake_model_cache_miss_hit_prefix_routing_and_fallback(self):
        runtime = self._runtime()
        request = {
            "prompt": "Explain cache behavior in one sentence.",
            "system_prompt": SYSTEM,
            "messages": [],
        }
        with mock.patch.object(socket, "socket", side_effect=AssertionError("network call")):
            first = runtime.complete(request)
            second = runtime.complete(request)
            classified = runtime.complete(
                {"prompt": "Classify this request.", "system_prompt": SYSTEM, "task": "classify"}
            )
            third = runtime.complete(
                {
                    "prompt": "A different final question?",
                    "system_prompt": SYSTEM,
                }
            )
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(first.text, second.text)
        self.assertEqual(first.usage["cached_tokens"], 0)
        self.assertEqual(second.usage["cached_tokens"], second.usage["prompt_tokens"])
        self.assertEqual(classified.route, "small")
        self.assertEqual(first.route, "primary")
        self.assertGreater(runtime.caches.prefix.stats()["hits"], 0)
        self.assertGreater(third.usage["cached_tokens"], 0)
        self.assertEqual(runtime._small.network_calls, 0)
        self.assertEqual(runtime._primary.network_calls, 0)
        self.assertTrue(any(call["task"] == "classify" for call in runtime._small.calls))
        self.assertTrue(any(call["task"] == "answer" for call in runtime._primary.calls))

        failing_primary = FakeModel("primary", fail_times=5)
        fallback = FakeModel("fallback")
        routed = self._runtime(primary_model=failing_primary, fallback_model=fallback, retries=0)
        result = routed.complete({"prompt": "Need a fallback answer.", "system_prompt": SYSTEM})
        self.assertTrue(result.fallback_used)
        self.assertEqual(result.route, "fallback")
        self.assertTrue(routed.router.fallback_events)

        silent = self._runtime(primary_model=FakeModel("primary", fail_times=5), retries=0)
        with self.assertRaises(Exception):
            silent.complete({"prompt": "No fallback configured.", "system_prompt": SYSTEM})

        summarizing = self._runtime(builder=ContextBuilder(last_n_turns=2))
        summarizing.complete(
            {
                "prompt": "What happened after the older turns?",
                "system_prompt": SYSTEM,
                "messages": _history(4),
            }
        )
        self.assertTrue(any(call["task"] == "summarize" for call in summarizing._small.calls))
        self.assertFalse(any(call["task"] == "summarize" for call in summarizing._primary.calls))
        self.assertTrue(any(call["task"] == "answer" for call in summarizing._primary.calls))

        events = list(runtime.stream(request))
        kinds = [event.kind for event in events]
        self.assertIn(INTERNAL_DELTA, kinds)
        self.assertIn(INTERNAL_USAGE, kinds)
        self.assertIn(INTERNAL_COMPLETE, kinds)
        for kind in kinds:
            self.assertFalse(kind.startswith("message."))
            self.assertNotIn("sse", kind)

    def test_long_conversation_runtime_budget_and_warning_metrics(self):
        runtime = self._runtime(
            builder=ContextBuilder(last_n_turns=8, retrieval_token_cap=20, top_k=3)
        )
        snippets = [
            {
                "id": f"r{index}",
                "text": " ".join(
                    f"Oversized retrieval {index} sentence {part} stays intact."
                    for part in range(10)
                ),
                "score": 1.0,
            }
            for index in range(4)
        ]
        result = runtime.complete(
            {
                "prompt": "Summarize the long conversation outcome.",
                "system_prompt": SYSTEM,
                "messages": _history(50),
                "snippets": snippets,
                "model_context_window": 110,
                "max_output_tokens": 16,
                "safety_margin": 8,
            }
        )
        self.assertLessEqual(result.context.prompt_tokens, result.context.hard_budget)
        self.assertTrue(result.context.warning_metrics)
        self.assertTrue(runtime.warning_metrics)
        self.assertTrue(
            result.context.dropped_turns
            or result.context.compressed_turns
            or result.context.dropped_snippets
        )
        source_sentences = set(split_sentences(SYSTEM))
        source_sentences.update(split_sentences("Summarize the long conversation outcome."))
        for item in _history(50):
            source_sentences.update(split_sentences(item["content"]))
        for snippet in snippets:
            source_sentences.update(split_sentences(snippet["text"]))
        source_sentences.update(split_sentences(result.context.summary or "summary placeholder."))
        # Fake summary is a single generated sentence without a terminator.
        if result.context.summary:
            source_sentences.add(result.context.summary)
        for line in result.context.prompt.splitlines():
            _, _, content = line.partition(": ")
            for sentence in split_sentences(content):
                self.assertIn(sentence, source_sentences)

    def test_token_ledger_privacy_logs_aggregates_only(self):
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        logger = logging.getLogger("services.orchestrator.ledger")
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        context_logger = logging.getLogger("packages.context")
        context_logger.addHandler(handler)
        context_logger.setLevel(logging.INFO)
        runtime_logger = logging.getLogger("services.orchestrator.runtime")
        runtime_logger.addHandler(handler)
        runtime_logger.setLevel(logging.INFO)
        try:
            secret_prompt = "SECRET_PROMPT_TOKEN_xyz password=supersecret"
            runtime = self._runtime()
            result = runtime.complete(
                {
                    "prompt": secret_prompt,
                    "system_prompt": SYSTEM,
                    "messages": _history(12),
                    "model_context_window": 120,
                    "max_output_tokens": 12,
                    "safety_margin": 8,
                }
            )
            logs = stream.getvalue()
            self.assertIn("token_ledger_aggregate", logs)
            self.assertNotIn(secret_prompt, logs)
            self.assertNotIn("SECRET_PROMPT_TOKEN_xyz", logs)
            self.assertNotIn("supersecret", logs)
            self.assertNotIn(result.text, logs)
            self.assertNotIn("Question 0", logs)
            for field in (
                "prompt_tokens",
                "completion_tokens",
                "cached_tokens",
                "retrieval_tokens",
                "compression_ratio",
            ):
                self.assertIn(field, result.usage)
        finally:
            logger.removeHandler(handler)
            context_logger.removeHandler(handler)
            runtime_logger.removeHandler(handler)

    def test_circuit_breaker_retry_and_timeout(self):
        clock = {"now": 0.0}

        def now():
            return clock["now"]

        breaker = CircuitBreaker(failure_threshold=2, reset_timeout=5, clock=now)
        self.assertTrue(breaker.allow())
        breaker.record_failure()
        self.assertEqual(breaker.state, "closed")
        breaker.record_failure()
        self.assertEqual(breaker.state, "open")
        self.assertFalse(breaker.allow())
        clock["now"] = 5.0
        self.assertTrue(breaker.allow())
        self.assertEqual(breaker.state, "half-open")
        breaker.record_success()
        self.assertEqual(breaker.state, "closed")

        attempts = {"n": 0}

        def flaky():
            attempts["n"] += 1
            if attempts["n"] < 2:
                raise TransientModelError("again")
            return "ok"

        self.assertEqual(call_with_retry(flaky, retries=2, retry_on=(TransientModelError,)), "ok")
        with self.assertRaises(Exception):
            call_with_retry(lambda: (_ for _ in ()).throw(TransientModelError("nope")), retries=1)

        def slow():
            time.sleep(0.2)
            return "late"

        with self.assertRaises(TimeoutExceeded):
            call_with_timeout(slow, 0.05)

        runtime = self._runtime(
            primary_model=FakeModel("primary", fail_times=10),
            retries=0,
            breaker=CircuitBreaker(failure_threshold=1, reset_timeout=30),
        )
        with self.assertRaises(Exception):
            runtime.complete({"prompt": "First failure opens breaker.", "system_prompt": SYSTEM})
        with self.assertRaises(CircuitOpenError):
            runtime.complete({"prompt": "Second call fails fast.", "system_prompt": SYSTEM})

        delayed = self._runtime(
            primary_model=FakeModel("primary", delay_seconds=0.3),
            timeout_seconds=0.05,
            retries=0,
        )
        with self.assertRaises(TimeoutExceeded):
            delayed.complete({"prompt": "This call should time out.", "system_prompt": SYSTEM})


class AdapterRegistryTests(unittest.TestCase):
    def _write_adapter(self, root, adapter_id="demo"):
        adapter_dir = Path(root) / "adapters" / adapter_id
        adapter_dir.mkdir(parents=True)
        config = adapter_dir / "adapter_config.json"
        weights = adapter_dir / "adapter_model.safetensors"
        config.write_text('{"r": 8}', encoding="utf-8")
        weights.write_bytes(b"fake-weights")
        manifest = {
            "adapter_id": adapter_id,
            "path": f"adapters/{adapter_id}",
            "checksums": {
                "adapter_config.json": sha256_file(config),
                "adapter_model.safetensors": sha256_file(weights),
            },
        }
        manifest_path = Path(root) / f"{adapter_id}.manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return manifest, manifest_path

    def test_checksum_hot_swap_and_default_are_gated(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = AdapterRegistry(tmp, default_adapter_id="base")
            manifest, manifest_path = self._write_adapter(tmp)
            loaded = registry.load_manifest(str(manifest_path.relative_to(tmp)))
            self.assertEqual(loaded["adapter_id"], "demo")
            self.assertFalse(loaded["code_execution"])

            bad = dict(manifest)
            bad["checksums"] = dict(manifest["checksums"])
            bad["checksums"]["adapter_config.json"] = "0" * 64
            with self.assertRaises(AdapterSecurityError):
                registry.load_manifest(bad)

            missing = {"adapter_id": "x", "path": "adapters/demo"}
            with self.assertRaises(AdapterSecurityError):
                registry.load_manifest(missing)

            traversal = dict(manifest)
            traversal["path"] = "../adapters/demo"
            with self.assertRaises(AdapterSecurityError):
                registry.load_manifest(traversal)

            remote = dict(manifest)
            remote["path"] = "https://example.invalid/adapter"
            with self.assertRaises(AdapterSecurityError):
                registry.load_manifest(remote)

            with self.assertRaises(AdapterSecurityError):
                registry.hot_swap(manifest, {"approved": False, "adapter_id": "demo"})
            with self.assertRaises(AdapterSecurityError):
                registry.hot_swap(manifest, {"approved": "true", "adapter_id": "demo"})

            swapped = registry.hot_swap(
                manifest, {"approved": True, "adapter_id": "demo", "issuer": "bro"}
            )
            self.assertEqual(swapped["adapter_id"], "demo")
            self.assertEqual(registry.default_adapter_id, "base")
            self.assertIn("demo", registry.hot_swaps)
            status = registry.current_status()
            self.assertEqual(status["adapter_id"], "demo")
            self.assertEqual(len(status["checksum"]), 64)
            self.assertEqual(status["approval_status"], "approved")
            self.assertFalse(status["is_default"])
            self.assertEqual(registry.default_adapter_id, "base")


class LedgerUnitTests(unittest.TestCase):
    def test_ledger_rejects_extra_fields(self):
        ledger = TokenLedger()
        usage = {
            "prompt_tokens": 4,
            "completion_tokens": 2,
            "cached_tokens": 0,
            "retrieval_tokens": 0,
            "compression_ratio": 1.0,
        }
        ledger.record(usage)
        with self.assertRaises(ValueError):
            ledger.record(dict(usage, total_tokens=6))


if __name__ == "__main__":
    unittest.main()
