"""Bounded, CPU-only local KEYE latency measurement; never updates release evidence."""
import argparse
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import platform
import statistics
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
TAG = "keye-v1-tuned:latest"
DIGEST = "c4b1e02e01361532fd9c22d3e99296adcb61536c6040206b57154d0c2a4c2244"
SYSTEM = ROOT / "services/orchestrator/prompts/keye_v3.md"
TOPICS = ("photosynthesis", "the water cycle", "gravity", "fractions", "lunar eclipses",
          "compound interest", "electric circuits", "recycling", "supply and demand", "ocean tides")
TASKS = ("Explain {} simply in three short sentences.", "Give two examples of {}.",
         "Summarize {} in one sentence.", "Describe a misconception about {}.",
         "Give a short analogy for {}.", "Explain {} in Hindi.", "Describe {} in Spanish.",
         "Why does {} matter?", "Write a quiz question about {}.", "List three facts about {}.")
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 2048, "num_predict": 64,
           "num_gpu": 0, "num_thread": 4}
MAX_SECONDS = 900


def workload():
    return [task.format(topic) for topic in TOPICS for task in TASKS]


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def percentile(values, q):
    return sorted(values)[math.ceil(q * len(values)) - 1] if values else None


def request(path, data, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("measurement deadline")
    payload = None if data is None else json.dumps(data).encode()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(urllib.request.Request("http://127.0.0.1:11434/" + path, payload,
                        {"Content-Type": "application/json"}), timeout=min(30, remaining))


def get(path, deadline):
    with request(path, None, deadline) as reply:
        return json.loads(reply.read(1024 * 1024 + 1))


def verify_tag(deadline):
    if not any(m.get("name") == TAG and m.get("digest") == DIGEST for m in get("api/tags", deadline)["models"]):
        raise ValueError("pinned model digest unavailable")


def loaded_cpu(deadline, required=False):
    models = get("api/ps", deadline)["models"]
    if any(m.get("name") != TAG for m in models):
        raise ValueError("another local model is loaded; do not interfere")
    if not models:
        if required:
            raise ValueError("model not loaded after request")
        return False
    if len(models) != 1 or models[0].get("digest") != DIGEST or type(models[0].get("size_vram")) is not int or models[0]["size_vram"] != 0:
        raise ValueError("cannot establish pinned CPU-only model")
    return True


def read_stream(reply, started, deadline):
    first = done = None
    chars = 0
    while True:
        if time.monotonic() >= deadline:
            raise TimeoutError("measurement deadline")
        raw = reply.readline(65537)
        if not raw:
            break
        if len(raw) > 65536:
            raise ValueError("oversized response frame")
        frame = json.loads(raw)
        if frame.get("error") or frame.get("model") != TAG:
            raise ValueError("provider error or unexpected model")
        if done is not None:
            raise ValueError("frame after completion")
        content = frame.get("message", {}).get("content", "")
        if not isinstance(content, str):
            raise ValueError("invalid content")
        if content:
            if first is None:
                first = (time.monotonic() - started) * 1000
            chars += len(content)
        if frame.get("done") is True:
            done = frame
    if not done or first is None or not chars or done.get("done_reason") not in ("stop", "length"):
        raise ValueError("incomplete or empty generation")
    tokens = done.get("eval_count")
    if type(tokens) is not int or not 0 < tokens <= OPTIONS["num_predict"]:
        raise ValueError("completion count outside requested budget")
    return {"ttft_ms": first, "output_tokens": tokens, "prompt_tokens": done.get("prompt_eval_count"),
            "finish": done["done_reason"], "provider_total_ns": done.get("total_duration"),
            "load_ns": done.get("load_duration"), "eval_ns": done.get("eval_duration")}


def measure(prompt, system, index, deadline):
    verify_tag(deadline)
    warm = loaded_cpu(deadline)
    started = time.monotonic()
    payload = {"model": TAG, "messages": [{"role": "system", "content": system},
                {"role": "user", "content": prompt}], "stream": True, "think": False,
                "keep_alive": "120s", "options": OPTIONS}
    with request("api/chat", payload, deadline) as reply:
        row = read_stream(reply, started, deadline)
    elapsed = (time.monotonic() - started) * 1000
    if not loaded_cpu(deadline, required=True):
        raise ValueError("CPU placement unverified")
    verify_tag(deadline)
    return {"index": index, "prompt_sha256": sha(prompt), "warm_at_start": warm,
            "size_vram_bytes": 0, "total_ms": elapsed, "status": "ok", **row}


def summarize(rows, planned):
    good = [r["total_ms"] for r in rows if r["status"] == "ok"]
    return {"attempted": len(rows), "successes": len(good), "errors": len(rows) - len(good),
            "p50_ms": statistics.median(good) if good else None, "p95_ms": percentile(good, .95),
            "complete": len(good) == planned == len(rows)}


def run(full, budget, sink):
    system = SYSTEM.read_text().strip()
    started = time.monotonic()
    deadline = started + budget
    rows = []
    planned = 100 if full else 5
    reason = "preflight_only"
    try:
        verify_tag(deadline)
        loaded_cpu(deadline)
        prompts = workload()[:planned]
    except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError) as exc:
        prompts = []
        reason = "preflight_" + type(exc).__name__
    for index, prompt in enumerate(prompts, 1):
        if time.monotonic() >= deadline:
            reason = "wall_clock_budget"
            break
        try:
            row = measure(prompt, system, index, deadline)
        except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError) as exc:
            rows.append({"index": index, "prompt_sha256": sha(prompt), "status": "error",
                         "error_type": type(exc).__name__})
            reason = "request_failure"
            break
        rows.append(row)
        if full and index == 5:
            preflight = summarize(rows, 5)
            projected = (time.monotonic() - started) / index * planned
            if preflight["p95_ms"] > 5000 or projected > budget:
                reason = "preflight_exceeds_latency_or_time_target"
                break
    else:
        if prompts:
            reason = "requested_count_complete"
    result = {"classification": "LOCAL_CPU_DIAGNOSTIC_NOT_RELEASE_EVIDENCE", "model": TAG,
              "model_digest": DIGEST, "system_sha256": sha(system), "platform": platform.machine(),
              "options": OPTIONS, "planned": planned, "status": reason, "rows": rows,
              "elapsed_seconds": time.monotonic() - started, **summarize(rows, planned)}
    json.dump(result, sink, indent=2)
    sink.write("\n")
    sink.flush()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--full", action="store_true", help="attempt 100 after passing five-sample preflight")
    parser.add_argument("--budget-seconds", type=int, default=MAX_SECONDS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({"status": "NOT_EXECUTED", "planned": 100 if args.full else 5,
                          "options": OPTIONS, "model_digest": DIGEST}))
        return 0
    if not args.output or not 1 <= args.budget_seconds <= MAX_SECONDS:
        parser.error("explicit output and 1–900 second budget required")
    path = args.output.resolve()
    if path.is_relative_to(ROOT):
        parser.error("output must be outside repository; no release evidence overwrite")
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as sink:
        result = run(args.full, args.budget_seconds, sink)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
