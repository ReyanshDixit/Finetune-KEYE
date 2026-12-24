"""Phase 2 offline verification: budget, retrieval, cache, routing, privacy."""
from __future__ import annotations

import io
import json
import logging
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages"))
sys.path.insert(0, str(ROOT / "services"))

from context.budget import hard_budget
from context.builder import ContextBuilder
from context.tokens import count_tokens, split_sentences
from orchestrator.fake_model import FakeModel
from orchestrator.runtime import Runtime
from orchestrator.sse import usage_event

SYSTEM = "You are a concise assistant. Answer with complete sentences."
LONG_TURNS = 55
LONG_WINDOW = 90
LONG_MAX_OUTPUT = 16
LONG_MARGIN = 8
RETRIEVAL_CAP = 24
SECRET_CANARY = "sk-secret-canary-987654"
EMAIL_CANARY = "canary.user@example.test"
PHONE_CANARY = "+1-555-0142-canary"
USER_CANARY = "USER_PROMPT_CANARY_phase2_never_log"
SYSTEM_CANARY = "SYSTEM_PROMPT_CANARY_phase2_never_log"


def _runtime(**kwargs):
    small = kwargs.pop("small_model", FakeModel("small"))
    primary = kwargs.pop("primary_model", FakeModel("primary"))
    fallback = kwargs.pop("fallback_model", None)
    runtime = Runtime(
        small_model=small,
        primary_model=primary,
        fallback_model=fallback,
        timeout_seconds=kwargs.pop("timeout_seconds", 1.0),
        retries=kwargs.pop("retries", 1),
        **kwargs,
    )
    runtime._small = small
    runtime._primary = primary
    runtime._fallback = fallback
    return runtime


def _source_sentences(texts):
    sentences = set()
    for text in texts:
        stripped = (text or "").strip()
        if not stripped:
            continue
        sentences.add(stripped)
        sentences.update(split_sentences(stripped))
    return sentences


def _mid_sentence_truncations(result, originals):
    """Count retained user/assistant messages that are not sentence-aligned."""
    sources = _source_sentences(originals)
    truncations = 0
    for message in result.context.messages:
        if message.get("role") not in {"user", "assistant"}:
            continue
        content = (message.get("content") or "").strip()
        if not content:
            continue
        if content in sources:
            continue
        assembled = split_sentences(content)
        if assembled and all(sentence in sources for sentence in assembled):
            if any(
                source.startswith(sentence) and source != sentence
                for sentence in assembled
                for source in sources
            ):
                truncations += 1
            continue
        truncations += 1
    if result.context.summary:
        summary = result.context.summary.strip()
        if summary not in sources and not all(
            sentence in sources for sentence in split_sentences(summary)
        ):
            truncations += 1
    for snippet in result.context.snippets:
        text = (snippet.get("text") or "").strip()
        if not text:
            continue
        if text in sources:
            continue
        assembled = split_sentences(text)
        if not assembled or not all(sentence in sources for sentence in assembled):
            truncations += 1
    return truncations


def run_long_conversation(turns=LONG_TURNS):
    """Drive a multi-turn fake-model chat and return the per-turn evidence."""
    runtime = _runtime(
        builder=ContextBuilder(last_n_turns=6, retrieval_token_cap=RETRIEVAL_CAP, top_k=3),
        model_context_window=LONG_WINDOW,
        max_output_tokens=LONG_MAX_OUTPUT,
        safety_margin=LONG_MARGIN,
    )
    budget = hard_budget(LONG_WINDOW, LONG_MAX_OUTPUT, LONG_MARGIN)
    messages = []
    originals = [SYSTEM]
    max_prompt = 0
    truncations = 0
    last = None
    for turn in range(turns):
        user = f"Turn {turn} asks about cache budget topic {turn} in one complete sentence."
        messages.append({"role": "user", "content": user})
        originals.append(user)
        result = runtime.complete(
            {
                "messages": list(messages),
                "system_prompt": SYSTEM,
                "model_context_window": LONG_WINDOW,
                "max_output_tokens": LONG_MAX_OUTPUT,
                "safety_margin": LONG_MARGIN,
            }
        )
        if result.context.summary:
            originals.append(result.context.summary)
        originals.append(result.text)
        max_prompt = max(max_prompt, result.usage["prompt_tokens"])
        truncations += _mid_sentence_truncations(result, originals)
        messages.append({"role": "assistant", "content": result.text})
        last = result
        if result.usage["prompt_tokens"] > budget:
            raise AssertionError(
                f"turn {turn + 1} prompt_tokens {result.usage['prompt_tokens']} exceeded {budget}"
            )
        if result.context.prompt_tokens > result.context.hard_budget:
            raise AssertionError("assembled context exceeded hard_budget")
    breakdown = {
        "hard_budget": last.context.hard_budget,
        "prompt_tokens": last.usage["prompt_tokens"],
        "completion_tokens": last.usage["completion_tokens"],
        "cached_tokens": last.usage["cached_tokens"],
        "retrieval_tokens": last.usage["retrieval_tokens"],
        "compression_ratio": last.usage["compression_ratio"],
        "dropped_turns": last.context.dropped_turns,
        "compressed_turns": last.context.compressed_turns,
    }
    return {
        "runtime": runtime,
        "turns": turns,
        "hard_budget": budget,
        "max_prompt_tokens_observed": max_prompt,
        "budget_never_exceeded": max_prompt <= budget,
        "mid_sentence_truncations": truncations,
        "final_token_breakdown": breakdown,
        "last": last,
    }


def oversized_snippets():
    snippets = []
    for index in range(5):
        text = " ".join(
            f"Retrieved snippet {index} sentence {part} records a complete fact about the hard budget."
            for part in range(8)
        )
        snippets.append({"id": f"s{index}", "text": text, "score": 1.0 - index * 0.1})
    return snippets


def parse_sse_frames(frames):
    parsed = []
    for frame in frames:
        lines = frame.strip().splitlines()
        parsed.append({"event": lines[0][7:], "data": json.loads(lines[1][6:])})
    return parsed


class LongConversationTests(unittest.TestCase):
    def test_fifty_plus_turns_never_exceed_budget_or_cut_mid_sentence(self):
        report = run_long_conversation(LONG_TURNS)
        self.assertGreaterEqual(report["turns"], 50)
        self.assertTrue(report["budget_never_exceeded"])
        self.assertEqual(report["mid_sentence_truncations"], 0)
        self.assertLessEqual(
            report["max_prompt_tokens_observed"], report["hard_budget"]
        )
        breakdown = report["final_token_breakdown"]
        print("long_conversation_token_breakdown " + json.dumps(breakdown, sort_keys=True))
        self.assertEqual(breakdown["hard_budget"], report["hard_budget"])
        self.assertLessEqual(breakdown["prompt_tokens"], breakdown["hard_budget"])
        self.assertGreater(breakdown["dropped_turns"] + breakdown["compressed_turns"], 0)
        last = report["last"]
        originals = [SYSTEM, last.context.summary or ""]
        originals.extend(message["content"] for message in last.context.messages)
        self.assertEqual(_mid_sentence_truncations(last, originals + [last.text]), 0)
        for message in last.context.messages:
            if message["role"] not in {"user", "assistant"}:
                continue
            content = message["content"].strip()
            self.assertTrue(content)
            self.assertFalse(content.endswith(" cache budget topic"))


class RetrievalCapTests(unittest.TestCase):
    def test_retrieval_tokens_capped_and_usage_records_compression(self):
        snippets = oversized_snippets()
        top_k = 4
        raw_tokens = sum(count_tokens(item["text"]) for item in snippets[:top_k])
        self.assertGreater(raw_tokens, RETRIEVAL_CAP)
        runtime = _runtime(
            builder=ContextBuilder(last_n_turns=6, retrieval_token_cap=RETRIEVAL_CAP, top_k=top_k),
            model_context_window=256,
            max_output_tokens=16,
            safety_margin=8,
        )
        request = {
            "prompt": "How is the hard context budget computed from retrieved notes?",
            "system_prompt": SYSTEM,
            "snippets": snippets,
            "retrieval": True,
            "query": "hard context budget retrieved notes",
        }
        frames = parse_sse_frames(runtime.stream_sse(request, "req-retrieval", "msg-retrieval"))
        usage_frame = next(frame for frame in frames if frame["event"] == "message.usage")
        usage = usage_frame["data"]["usage"]
        self.assertLessEqual(usage["retrieval_tokens"], RETRIEVAL_CAP)
        self.assertGreater(usage["retrieval_tokens"], 0)
        expected_ratio = usage["retrieval_tokens"] / float(raw_tokens)
        self.assertAlmostEqual(usage["compression_ratio"], expected_ratio)
        self.assertLess(usage["compression_ratio"], 1.0)
        assembled = runtime.complete(request)
        self.assertEqual(assembled.context.raw_retrieval_tokens, raw_tokens)
        self.assertEqual(assembled.usage["compression_ratio"], usage["compression_ratio"])
        encoded = usage_event("msg-retrieval", usage)
        self.assertIn("compression_ratio", encoded)

        answer_calls = [call for call in runtime._primary.calls if call["task"] == "answer"]
        self.assertTrue(answer_calls)
        model_prompt = answer_calls[-1]["prompt"]
        retrieval_lines = [
            line[len("retrieval: ") :]
            for line in model_prompt.splitlines()
            if line.startswith("retrieval: ")
        ]
        model_retrieval_tokens = sum(count_tokens(text) for text in retrieval_lines)
        self.assertLessEqual(model_retrieval_tokens, RETRIEVAL_CAP)
        self.assertEqual(model_retrieval_tokens, usage["retrieval_tokens"])
        for snippet in snippets:
            self.assertGreater(count_tokens(snippet["text"]), RETRIEVAL_CAP)
            self.assertNotIn(snippet["text"], model_prompt)
        source_sentences = _source_sentences(item["text"] for item in snippets)
        for text in retrieval_lines:
            for sentence in split_sentences(text):
                self.assertIn(sentence, source_sentences)


class CachingBehaviorTests(unittest.TestCase):
    def test_warm_response_cache_skips_model_and_invalidation_misses(self):
        runtime = _runtime(
            model_context_window=256,
            max_output_tokens=16,
            safety_margin=8,
        )
        request = {
            "prompt": "Explain cache behavior in one sentence.",
            "system_prompt": SYSTEM,
            "adapter": "runtime-default",
        }
        first = runtime.complete(request)
        calls_after_miss = len(runtime._primary.calls)
        self.assertFalse(first.cache_hit)
        self.assertGreaterEqual(calls_after_miss, 1)

        warm = runtime.complete(request)
        self.assertTrue(warm.cache_hit)
        self.assertEqual(warm.text, first.text)
        self.assertEqual(len(runtime._primary.calls), calls_after_miss)
        self.assertEqual(warm.usage["cached_tokens"], warm.usage["prompt_tokens"])

        prompt_changed = runtime.complete(
            {
                "prompt": "Explain cache behavior in one sentence.",
                "system_prompt": SYSTEM + " Stay brief.",
                "adapter": "runtime-default",
            }
        )
        self.assertFalse(prompt_changed.cache_hit)
        self.assertEqual(len(runtime._primary.calls), calls_after_miss + 1)

        restored = runtime.complete(request)
        self.assertFalse(restored.cache_hit)
        calls_after_restore = len(runtime._primary.calls)
        warm_again = runtime.complete(request)
        self.assertTrue(warm_again.cache_hit)
        self.assertEqual(len(runtime._primary.calls), calls_after_restore)

        adapter_changed = runtime.complete(
            {
                "prompt": "Explain cache behavior in one sentence.",
                "system_prompt": SYSTEM,
                "adapter": "runtime-alt",
            }
        )
        self.assertFalse(adapter_changed.cache_hit)
        self.assertEqual(len(runtime._primary.calls), calls_after_restore + 1)

    def test_prefix_cache_reused_across_requests_with_same_system_prompt(self):
        runtime = _runtime(
            model_context_window=256,
            max_output_tokens=16,
            safety_margin=8,
        )
        first = runtime.complete(
            {"prompt": "First distinct question about prefixes?", "system_prompt": SYSTEM}
        )
        hits_after_first = runtime.caches.prefix.stats()["hits"]
        second = runtime.complete(
            {"prompt": "Second distinct question about prefixes?", "system_prompt": SYSTEM}
        )
        hits_after_second = runtime.caches.prefix.stats()["hits"]
        self.assertFalse(first.cache_hit)
        self.assertFalse(second.cache_hit)
        self.assertGreater(hits_after_second, hits_after_first)
        self.assertGreater(second.usage["cached_tokens"], 0)
        self.assertEqual(len(runtime._primary.calls), 2)


class RoutingTests(unittest.TestCase):
    def test_summarize_uses_small_model_answer_uses_primary(self):
        runtime = _runtime(
            builder=ContextBuilder(last_n_turns=2),
            model_context_window=256,
            max_output_tokens=16,
            safety_margin=8,
        )
        history = []
        for index in range(4):
            history.append(
                {
                    "role": "user",
                    "content": f"Older question {index} stays outside the last-n window.",
                }
            )
            history.append(
                {
                    "role": "assistant",
                    "content": f"Older answer {index} stays outside the last-n window.",
                }
            )
        result = runtime.complete(
            {
                "prompt": "What happened after the older turns?",
                "system_prompt": SYSTEM,
                "messages": history,
            }
        )
        self.assertEqual(result.route, "primary")
        self.assertTrue(any(call["task"] == "summarize" for call in runtime._small.calls))
        self.assertFalse(any(call["task"] == "summarize" for call in runtime._primary.calls))
        self.assertTrue(any(call["task"] == "answer" for call in runtime._primary.calls))
        self.assertFalse(any(call["task"] == "answer" for call in runtime._small.calls))

    def test_primary_failure_logs_fallback_reason(self):
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        logger = logging.getLogger("services.orchestrator.routing")
        logger.addHandler(handler)
        logger.setLevel(logging.WARNING)
        try:
            fallback = FakeModel("fallback")
            runtime = _runtime(
                primary_model=FakeModel("primary", fail_times=5),
                fallback_model=fallback,
                retries=0,
                model_context_window=256,
                max_output_tokens=16,
                safety_margin=8,
            )
            result = runtime.complete(
                {"prompt": "Need a fallback answer.", "system_prompt": SYSTEM}
            )
            logs = stream.getvalue()
            self.assertTrue(result.fallback_used)
            self.assertEqual(result.route, "fallback")
            self.assertEqual(len(fallback.calls), 1)
            self.assertTrue(runtime.router.fallback_events)
            event = runtime.router.fallback_events[0]
            self.assertEqual(event["reason"], "primary_model_failed")
            self.assertIn("routing_fallback", logs)
            self.assertIn("primary_model_failed", logs)
            self.assertIn("explicit_fallback", logs)
        finally:
            logger.removeHandler(handler)


class PrivacyLogTests(unittest.TestCase):
    def test_normal_request_logs_aggregates_without_canaries(self):
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setLevel(logging.DEBUG)
        loggers = [
            logging.getLogger(),
            logging.getLogger("packages.context"),
            logging.getLogger("services.orchestrator.runtime"),
            logging.getLogger("services.orchestrator.ledger"),
            logging.getLogger("services.orchestrator.routing"),
        ]
        previous = [(logger, logger.level) for logger in loggers]
        for logger in loggers:
            logger.addHandler(handler)
            logger.setLevel(logging.DEBUG)
        try:
            system_prompt = f"{SYSTEM} {SYSTEM_CANARY}."
            user_prompt = (
                f"{USER_CANARY} includes {SECRET_CANARY}, {EMAIL_CANARY}, and {PHONE_CANARY}."
            )
            runtime = _runtime(
                builder=ContextBuilder(last_n_turns=2),
                model_context_window=160,
                max_output_tokens=16,
                safety_margin=8,
            )
            history = []
            for index in range(4):
                history.append(
                    {
                        "role": "user",
                        "content": f"Earlier user turn {index} stays private.",
                    }
                )
                history.append(
                    {
                        "role": "assistant",
                        "content": f"Earlier assistant turn {index} stays private.",
                    }
                )
            result = runtime.complete(
                {
                    "prompt": user_prompt,
                    "system_prompt": system_prompt,
                    "messages": history,
                }
            )
            logs = stream.getvalue()
            canaries = [
                SYSTEM_CANARY,
                USER_CANARY,
                SECRET_CANARY,
                EMAIL_CANARY,
                PHONE_CANARY,
                user_prompt,
                system_prompt,
                result.text,
                "Earlier user turn 0",
                "Earlier assistant turn 0",
            ]
            for canary in canaries:
                self.assertNotIn(canary, logs)
            self.assertIn("token_ledger_aggregate", logs)
            self.assertIn("prompt_tokens", logs)
            self.assertIn("completion_tokens", logs)
            self.assertIn("cached_tokens", logs)
            self.assertIn("retrieval_tokens", logs)
            self.assertIn("compression_ratio", logs)
        finally:
            for logger, level in previous:
                logger.removeHandler(handler)
                logger.setLevel(level)


if __name__ == "__main__":
    unittest.main()
