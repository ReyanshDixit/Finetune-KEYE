#!/usr/bin/env python3
import argparse
import hashlib
import http.client
import json
import math
import os
import platform
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "packages", ROOT / "services", ROOT):
    sys.path.insert(0, str(path))

from orchestrator.gemma_backend import (MAX_LINE, MAX_WIRE, NativeGemmaBackend, check_memory, memory_snapshot,
                                          pinned_prompt, private_state, required_path)
from orchestrator.native_tuning import NativeTuning
from orchestrator.ollama_backend import ModelUnavailableError

PROMPTS = (
    "Describe three concrete ways to keep a local software project reproducible. Use three short paragraphs.",
    "Explain the difference between a list and a dictionary in Python, with two simple examples.",
    "Describe how a library catalog helps a reader find a book, in six short sentences.",
)
MAX_SECONDS = 900


def physical_cores():
    if sys.platform == "darwin":
        return int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.physicalcpu"], text=True, timeout=3))
    raise ValueError("Automatic physical-core detection is qualified only on macOS; use --physical-cores for Modelfile rendering")


def idle():
    for name in ("llama-server", "ollama"):
        result = subprocess.run(["/usr/bin/pgrep", "-x", name], capture_output=True, timeout=3)
        if result.returncode != 1:
            raise ValueError("Benchmark requires idle model runtimes; no processes were stopped")
    check_memory(memory_snapshot(), startup=True)


def parse_native_completion(response, deadline):
    total = 0
    terminal = None
    fragments = []
    while time.monotonic() < deadline:
        line = response.readline(MAX_LINE + 1)
        total += len(line)
        if len(line) > MAX_LINE or total > MAX_WIRE:
            raise ValueError("Benchmark stream exceeded wire budget")
        if not line:
            break
        if not line.startswith(b"data:"):
            if line.strip():
                raise ValueError("Unexpected benchmark stream frame")
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        event = json.loads(payload)
        if not isinstance(event, dict) or terminal is not None:
            raise ValueError("Unexpected benchmark event")
        content = event.get("content", "")
        if not isinstance(content, str):
            raise ValueError("Invalid benchmark content")
        fragments.append(content)
        if event.get("stop") is True:
            terminal = event
    if terminal is None or time.monotonic() >= deadline:
        raise ValueError("Missing benchmark terminal event or exhausted deadline")
    return {**terminal, "content": "".join(fragments)}


def read_completion(provider, token_ids, tokens, deadline):
    if not provider.admission.acquire(blocking=False):
        raise ValueError("Candidate benchmark slot unavailable")
    conn = timer = None
    try:
        check_memory(memory_snapshot())
        conn = provider._connection(deadline)
        timer = threading.Timer(max(0, deadline - time.monotonic()), provider._abort, args=(conn.sock,))
        timer.daemon = True
        timer.start()
        body = json.dumps({"prompt": token_ids, "n_predict": tokens, "temperature": 0, "seed": 42,
                           "id_slot": 0, "cache_prompt": False, "stream": True}).encode()
        conn.request("POST", "/completion", body, provider._headers())
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("Native benchmark completion rejected")
        return parse_native_completion(response, deadline)
    finally:
        if timer is not None:
            timer.cancel()
        if conn is not None:
            conn.close()
        provider.admission.release()


def measure(provider, prompt, deadline, tokens):
    before = time.monotonic()
    formatted = provider._json("POST", "/apply-template", {
        "messages": [{"role": "system", "content": pinned_prompt()}, {"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False},
    }, deadline).get("prompt")
    if not isinstance(formatted, str) or not formatted:
        raise ValueError("Benchmark template unavailable")
    token_ids = provider._json("POST", "/tokenize", {
        "content": formatted, "add_special": True, "parse_special": True,
    }, deadline).get("tokens")
    if (not isinstance(token_ids, list) or not token_ids or any(type(t) is not int or t < 0 for t in token_ids)
            or len(token_ids) + tokens + 16 > 2048):
        raise ValueError("Matched benchmark exceeds common token budget")
    result = read_completion(provider, token_ids, tokens, deadline)
    timing = result.get("timings")
    if (not isinstance(timing, dict) or result.get("stop") is not True or result.get("truncated") is True
            or not isinstance(result.get("content"), str) or not result["content"].strip()):
        raise ValueError("Missing complete native benchmark generation")
    count = timing.get("predicted_n")
    rate = timing.get("predicted_per_second")
    if (type(count) is not int or not 16 <= count <= tokens or type(rate) not in (int, float)
            or not math.isfinite(rate) or not 0 < rate < 1e6):
        raise ValueError("Missing valid actual native token metrics")
    check_memory(memory_snapshot())
    return {"decode_tokens": count, "decode_tokens_per_second": rate,
            "elapsed_ms": (time.monotonic() - before) * 1000,
            "reply_sha256": hashlib.sha256(result["content"].encode()).hexdigest(),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}


def summarize(baseline, tuned):
    if not baseline or len(baseline) != len(tuned) or any(
        a["prompt_sha256"] != b["prompt_sha256"] for a, b in zip(baseline, tuned)
    ):
        raise ValueError("Benchmark workloads are not matched")
    old = statistics.median(row["decode_tokens_per_second"] for row in baseline)
    new = statistics.median(row["decode_tokens_per_second"] for row in tuned)
    return {"baseline_median_decode_tps": old, "tuned_median_decode_tps": new,
            "median_decode_change_percent": 100 * (new / old - 1),
            "exact_reply_matches": sum(a["reply_sha256"] == b["reply_sha256"] for a, b in zip(baseline, tuned)),
            "paired_samples": len(baseline), "promotion": False}


def run(args):
    from api.start_keye import launch_environment, local_path, read_config

    if not args.execute or not args.confirm_idle:
        raise ValueError("Explicit --execute and --confirm-idle required")
    idle()
    home = Path.home()
    config_path = local_path(str(args.config or home / ".config/keye/launcher.json"), "Launcher configuration")
    if config_path.resolve().is_relative_to(ROOT):
        raise ValueError("Launcher configuration must stay outside the repository")
    config = read_config(config_path, optional=args.config is None)
    os.environ.update(launch_environment(args.profile, os.environ, home, config))
    deadline = time.monotonic() + MAX_SECONDS
    measurements = {}
    order = (args.tuning, "baseline") if args.reverse else ("baseline", args.tuning)
    for mode in order:
        idle()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Benchmark deadline exhausted")
        state = private_state()
        provider = None
        try:
            provider = NativeGemmaBackend.start(state=state, server=required_path("KEYE_GEMMA_SERVER"),
                                                backbone=required_path("KEYE_GEMMA_BACKBONE"),
                                                ple=required_path("KEYE_GEMMA_PLE"), profile=args.profile,
                                                tuning_mode=mode,
                                                draft_path=args.draft if mode != "baseline" else None)
            rows = [measure(provider, prompt, min(deadline, time.monotonic()+100), args.tokens)
                    for prompt in PROMPTS]
            measurements[mode] = {"threads": provider.tuning.threads, "context": provider.context_window,
                                  "model_sha256": provider.expected_digest, "samples": rows}
        finally:
            if provider is not None:
                provider.close()
                if provider.process.poll() is None:
                    raise ValueError("Benchmark native cleanup could not be confirmed")
            state.rmdir()
    return {"status": "measured_native_diagnostic_not_release_evidence", "profile": args.profile,
            "platform": platform.platform(), "tuning": args.tuning, "draft_requested": args.draft is not None,
            "order": list(order), "results": measurements,
            "summary": summarize(measurements["baseline"]["samples"], measurements[args.tuning]["samples"])}


def main():
    parser = argparse.ArgumentParser(description="Paired local inference diagnostic on the exact private model")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--profile", choices=("full-q4", "full-q5"), default="full-q4")
    parser.add_argument("--tuning", choices=("compact", "chat", "agent"), default="compact")
    parser.add_argument("--draft", type=Path, help="Optional independently supplied pinned BF16 E2B MTP GGUF")
    parser.add_argument("--tokens", type=int, choices=(64, 96, 128), default=64)
    parser.add_argument("--reverse", action="store_true", help="Start tuned first to diagnose OS file-cache/order effects")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm-idle", action="store_true")
    args = parser.parse_args()
    previous = {}
    try:
        if not hasattr(signal, "SIGALRM") or sys.platform != "darwin":
            raise ValueError("Live benchmark requires the verified macOS memory guard and private artifacts")
        def expired(*_):
            raise TimeoutError("Benchmark wall-clock deadline exhausted")
        previous = {sig: signal.signal(sig, expired) for sig in (signal.SIGALRM, signal.SIGTERM)}
        signal.setitimer(signal.ITIMER_REAL, MAX_SECONDS)
        print(json.dumps(run(args), indent=2))
        return 0
    except (OSError, ValueError, ModelUnavailableError, http.client.HTTPException, TimeoutError, subprocess.SubprocessError) as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc), "promotion": False}), file=sys.stderr)
        return 2
    finally:
        if previous:
            signal.setitimer(signal.ITIMER_REAL, 0)
            for sig, handler in previous.items():
                signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
