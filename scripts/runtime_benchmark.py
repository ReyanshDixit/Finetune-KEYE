#!/usr/bin/env python3
"""Offline fake-model runtime benchmark. Stdlib only; no network."""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages"))
sys.path.insert(0, str(ROOT / "services"))
sys.path.insert(0, str(ROOT / "tests"))

from context.budget import hard_budget
from context.builder import ContextBuilder
from context.tokens import count_tokens
from orchestrator.fake_model import FakeModel
from orchestrator.runtime import Runtime
from test_phase2_verification import (
    LONG_MARGIN,
    LONG_MAX_OUTPUT,
    LONG_TURNS,
    LONG_WINDOW,
    RETRIEVAL_CAP,
    SYSTEM,
    oversized_snippets,
    run_long_conversation,
)

REPORT_PATH = ROOT / "reports" / "runtime-benchmark.json"
LATENCY_SAMPLES = 40


def percentile(values, pct):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    rank = max(0, min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[rank]


def make_runtime(**kwargs):
    defaults = {
        "small_model": FakeModel("small"),
        "primary_model": FakeModel("primary"),
        "timeout_seconds": 1.0,
        "retries": 1,
        "model_context_window": 512,
        "max_output_tokens": 32,
        "safety_margin": 16,
    }
    defaults.update(kwargs)
    return Runtime(**defaults)


def measure(runtime, request):
    started = time.perf_counter()
    try:
        result = runtime.complete(request)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return result, elapsed_ms, None
    except Exception as exc:  # noqa: BLE001 - benchmark records any runtime failure
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return None, elapsed_ms, exc


def short_chat():
    runtime = make_runtime()
    request = {
        "prompt": "Explain a cache hit in one sentence.",
        "system_prompt": SYSTEM,
    }
    result, latency_ms, error = measure(runtime, request)
    if error is not None:
        raise error
    return {
        "model_context_window": 512,
        "max_output_tokens": 32,
        "safety_margin": 16,
        "hard_budget": result.context.hard_budget,
        "prompt_tokens": result.usage["prompt_tokens"],
        "completion_tokens": result.usage["completion_tokens"],
        "cached_tokens": result.usage["cached_tokens"],
        "retrieval_tokens": result.usage["retrieval_tokens"],
        "compression_ratio": result.usage["compression_ratio"],
        "latency_ms": latency_ms,
        "assembled_prompt_tokens": count_tokens(result.context.prompt),
    }


def retrieval_heavy_chat():
    snippets = oversized_snippets()
    runtime = make_runtime(
        builder=ContextBuilder(last_n_turns=6, retrieval_token_cap=RETRIEVAL_CAP, top_k=4),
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
        "model_context_window": 256,
        "max_output_tokens": 16,
        "safety_margin": 8,
    }
    result, latency_ms, error = measure(runtime, request)
    if error is not None:
        raise error
    raw_tokens = result.context.raw_retrieval_tokens
    return {
        "model_context_window": 256,
        "max_output_tokens": 16,
        "safety_margin": 8,
        "hard_budget": result.context.hard_budget,
        "retrieval_token_cap": RETRIEVAL_CAP,
        "raw_retrieval_tokens": raw_tokens,
        "prompt_tokens": result.usage["prompt_tokens"],
        "completion_tokens": result.usage["completion_tokens"],
        "cached_tokens": result.usage["cached_tokens"],
        "retrieval_tokens": result.usage["retrieval_tokens"],
        "compression_ratio": result.usage["compression_ratio"],
        "latency_ms": latency_ms,
        "uncompressed_snippets_in_prompt": any(
            snippet["text"] in result.context.prompt for snippet in snippets
        ),
    }


def latency_workload():
    runtime = make_runtime(
        builder=ContextBuilder(last_n_turns=6, retrieval_token_cap=RETRIEVAL_CAP, top_k=4),
        model_context_window=256,
        max_output_tokens=16,
        safety_margin=8,
    )
    snippets = oversized_snippets()
    latencies = []
    errors = 0
    last_usage = None
    for index in range(LATENCY_SAMPLES):
        if index % 4 == 0:
            request = {
                "prompt": "Explain a cache hit in one sentence.",
                "system_prompt": SYSTEM,
                "model_context_window": 256,
                "max_output_tokens": 16,
                "safety_margin": 8,
            }
        elif index % 4 == 1:
            request = {
                "prompt": "Explain a cache hit in one sentence.",
                "system_prompt": SYSTEM,
                "model_context_window": 256,
                "max_output_tokens": 16,
                "safety_margin": 8,
            }
        elif index % 4 == 2:
            request = {
                "prompt": f"How does retrieval compression work on sample {index}?",
                "system_prompt": SYSTEM,
                "snippets": snippets,
                "retrieval": True,
                "model_context_window": 256,
                "max_output_tokens": 16,
                "safety_margin": 8,
            }
        else:
            request = {
                "prompt": f"Unique follow-up question number {index} stays offline.",
                "system_prompt": SYSTEM,
                "model_context_window": 256,
                "max_output_tokens": 16,
                "safety_margin": 8,
            }
        result, elapsed_ms, error = measure(runtime, request)
        latencies.append(elapsed_ms)
        if error is not None:
            errors += 1
        else:
            last_usage = result.usage
    return latencies, errors, last_usage, runtime


def main():
    short = short_chat()
    retrieval = retrieval_heavy_chat()
    long_report = run_long_conversation(LONG_TURNS)
    latencies, errors, last_usage, workload_runtime = latency_workload()
    sample_count = len(latencies)
    error_rate = (errors / float(sample_count)) if sample_count else 1.0
    breakdown = long_report["final_token_breakdown"]
    report = {
        "mode": "fake",
        "offline": True,
        "samples": sample_count,
        "p50_latency_ms": statistics.median(latencies),
        "p95_latency_ms": percentile(latencies, 95),
        "prompt_tokens": retrieval["prompt_tokens"],
        "completion_tokens": retrieval["completion_tokens"],
        "cached_tokens": retrieval["cached_tokens"],
        "retrieval_tokens": retrieval["retrieval_tokens"],
        "compression_ratio": retrieval["compression_ratio"],
        "error_rate": error_rate,
        "hard_budget_formula": "model_context_window - max_output_tokens - safety_margin",
        "short_chat": short,
        "retrieval_heavy_chat": retrieval,
        "long_conversation_budget": {
            "turns": long_report["turns"],
            "hard_budget": long_report["hard_budget"],
            "model_context_window": LONG_WINDOW,
            "max_output_tokens": LONG_MAX_OUTPUT,
            "safety_margin": LONG_MARGIN,
            "max_prompt_tokens_observed": long_report["max_prompt_tokens_observed"],
            "budget_never_exceeded": long_report["budget_never_exceeded"],
            "mid_sentence_truncations": long_report["mid_sentence_truncations"],
            "final_token_breakdown": breakdown,
        },
        "cache": workload_runtime.caches.aggregate_stats(),
        "notes": {
            "token_counter": "whitespace",
            "provider": "fake-model",
            "gpu_kv_cache_measured": False,
        },
    }
    if last_usage is None:
        raise SystemExit("benchmark produced no successful usage sample")
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    if not long_report["budget_never_exceeded"] or long_report["mid_sentence_truncations"]:
        raise SystemExit("long conversation budget check failed")
    if retrieval["retrieval_tokens"] > RETRIEVAL_CAP:
        raise SystemExit("retrieval token cap exceeded")
    expected_budget = hard_budget(LONG_WINDOW, LONG_MAX_OUTPUT, LONG_MARGIN)
    if long_report["hard_budget"] != expected_budget:
        raise SystemExit("hard budget formula mismatch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
