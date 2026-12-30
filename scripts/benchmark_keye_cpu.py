"""Bounded, CPU-only local KEYE latency measurement; never updates release evidence."""
import argparse
import hashlib
import http.client
import json
import math
import mmap
import os
from pathlib import Path
import platform
import statistics
import shutil
import subprocess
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
MEASUREMENT_MAX_SECONDS = 1800
SWEEP_SECONDS = 660
SAMPLE_COUNT = 5
OPTION_FIELDS = ("num_ctx", "num_thread", "num_batch", "keep_alive")


def workload():
    return [task.format(topic) for topic in TOPICS for task in TASKS]


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def percentile(values, q):
    return sorted(values)[math.ceil(q * len(values)) - 1] if values else None


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def local_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def request(path, data, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("measurement deadline")
    payload = None if data is None else json.dumps(data).encode()
    opener = local_opener()
    return opener.open(urllib.request.Request("http://127.0.0.1:11434/" + path, payload,
                        {"Content-Type": "application/json"}), timeout=min(30, remaining))


def get(path, deadline, data=None):
    with request(path, data, deadline) as reply:
        raw = reply.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError("model metadata exceeds limit")
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError("invalid local metadata")
    return result


def verify_tag(deadline):
    models = get("api/tags", deadline).get("models")
    if not isinstance(models, list):
        raise ValueError("local model inventory unavailable")
    matches = [m for m in models if isinstance(m, dict) and m.get("name") == TAG]
    if (len(matches) != 1 or matches[0].get("digest") != DIGEST
            or matches[0].get("remote_model") or matches[0].get("remote_host")):
        raise ValueError("unique pinned local model digest unavailable")
    info = get("api/show", deadline, {"model": TAG})
    if info.get("remote_model") or info.get("remote_host"):
        raise ValueError("remote pinned model rejected")


def cpu_snapshot(deadline, required=False):
    models = get("api/ps", deadline)["models"]
    if not isinstance(models, list) or any(not isinstance(m, dict) or m.get("name") != TAG for m in models):
        raise ValueError("another local model is loaded; do not interfere")
    if not models:
        if required:
            raise ValueError("model not loaded after request")
        return None
    if (len(models) != 1 or models[0].get("digest") != DIGEST or type(models[0].get("size_vram")) is not int
            or models[0]["size_vram"] != 0 or models[0].get("remote_model") or models[0].get("remote_host")):
        raise ValueError("cannot establish pinned CPU-only model")
    return models[0]


def loaded_cpu(deadline, required=False):
    return cpu_snapshot(deadline, required) is not None


def read_stream(reply, started, deadline):
    first = done = None
    chars = 0
    answer_hash = hashlib.sha256()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("measurement deadline")
        raw_socket = getattr(getattr(getattr(reply, "fp", None), "raw", None), "_sock", None)
        if raw_socket is not None:
            raw_socket.settimeout(min(30, remaining))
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
        message = frame.get("message", {})
        if not isinstance(message, dict) or message.get("role", "assistant") != "assistant" or message.get("tool_calls") or ("thinking" in message and message["thinking"] != ""):
            raise ValueError("invalid provider message")
        content = message.get("content", "")
        if not isinstance(content, str):
            raise ValueError("invalid content")
        if content:
            if first is None:
                first = (time.monotonic() - started) * 1000
            chars += len(content)
            answer_hash.update(content.encode("utf-8"))
        if frame.get("done") is True:
            done = frame
    if not done or first is None or not chars or done.get("done_reason") not in ("stop", "length"):
        raise ValueError("incomplete or empty generation")
    tokens = done.get("eval_count")
    if type(tokens) is not int or not 0 < tokens <= OPTIONS["num_predict"]:
        raise ValueError("completion count outside requested budget")
    def metric(name):
        value = done.get(name)
        return value if type(value) is int and value >= 0 else None

    prompt_tokens = metric("prompt_eval_count")
    prefill_ns = metric("prompt_eval_duration")
    decode_ns = metric("eval_duration")
    return {"ttft_ms": first, "output_tokens": tokens, "prompt_tokens": prompt_tokens,
            "answer_sha256": answer_hash.hexdigest(), "answer_chars": chars,
            "finish": done["done_reason"], "provider_total_ns": metric("total_duration"),
            "load_ns": metric("load_duration"), "prefill_ns": prefill_ns, "eval_ns": decode_ns,
            "prefill_tokens_per_second": prompt_tokens * 1e9 / prefill_ns if prompt_tokens is not None and prefill_ns else None,
            "prefill_rate_status": "reported prompt tokens per second; prefix reuse not observable",
            "decode_tokens_per_second": tokens * 1e9 / decode_ns if decode_ns else None,
            "prefix_reuse_tokens": None, "prefix_reuse_status": "not_observable_from_provider_metrics"}


def measure(prompt, system, index, deadline, *, options=None, keep_alive="120s"):
    profile = OPTIONS if options is None else options
    verify_tag(deadline)
    warm = cpu_snapshot(deadline) is not None
    started = time.monotonic()
    payload = {"model": TAG, "messages": [{"role": "system", "content": system},
                {"role": "user", "content": prompt}], "stream": True, "think": False,
                "keep_alive": keep_alive, "options": profile}
    with request("api/chat", payload, deadline) as reply:
        row = read_stream(reply, started, deadline)
    elapsed = (time.monotonic() - started) * 1000
    observed = cpu_snapshot(deadline, required=True)
    context = observed.get("context_length")
    if context is not None and context != profile["num_ctx"]:
        raise ValueError("requested context length not observed")
    verify_tag(deadline)
    return {"index": index, "prompt_sha256": sha(prompt), "warm_at_start": warm,
            "observed_context_length": context, "observed_expires_at": observed.get("expires_at"),
            "size_vram_bytes": 0, "total_ms": elapsed, "status": "ok", **row}


def summarize(rows, planned):
    good = [r["total_ms"] for r in rows if r["status"] == "ok"]
    return {"attempted": len(rows), "successes": len(good), "errors": len(rows) - len(good),
            "p50_ms": statistics.median(good) if good else None, "p95_ms": percentile(good, .95),
            "complete": len(good) == planned == len(rows)}


def run(full, budget, sink, *, options=None, keep_alive="120s", measurement_only=False):
    if measurement_only and not full:
        raise ValueError("measurement-only requires the full workload")
    profile = OPTIONS if options is None else options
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
            row = (measure(prompt, system, index, deadline) if options is None and keep_alive == "120s"
                   else measure(prompt, system, index, deadline, options=profile, keep_alive=keep_alive))
        except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError) as exc:
            rows.append({"index": index, "prompt_sha256": sha(prompt), "status": "error",
                         "error_type": type(exc).__name__})
            reason = "request_failure"
            break
        rows.append(row)
        if full and index == 5 and not measurement_only:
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
              "options": profile, "keep_alive": keep_alive, "planned": planned, "status": reason, "rows": rows,
              "elapsed_seconds": time.monotonic() - started, **summarize(rows, planned)}
    if measurement_only:
        good = [row for row in rows if row["status"] == "ok"]
        ttft = [row["ttft_ms"] for row in good if row.get("ttft_ms") is not None]
        rates = [row["decode_tokens_per_second"] for row in good if row.get("decode_tokens_per_second") is not None]
        result.update(measurement_only=True, ttft_p50_ms=statistics.median(ttft) if ttft else None,
                      ttft_p95_ms=percentile(ttft, .95),
                      median_decode_tokens_per_second=statistics.median(rates) if rates else None)
    json.dump(result, sink, indent=2)
    sink.write("\n")
    sink.flush()
    return result


def installed_profile_support(deadline):
    binary = shutil.which("ollama")
    if not binary:
        raise ValueError("local Ollama executable unavailable")
    with open(binary, "rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data:
        fields = {name: data.find(f'json:"{name},omitempty"'.encode()) >= 0 for name in OPTION_FIELDS}
        daemon_fields = {name: data.find(name.encode()) >= 0 for name in ("OLLAMA_KV_CACHE_TYPE", "OLLAMA_FLASH_ATTENTION")}
    if not all(fields.values()):
        raise ValueError("requested profile options not present in installed executable schema")
    version = get("api/version", deadline).get("version")
    if not isinstance(version, str) or not version:
        raise ValueError("local Ollama version unverified")
    if platform.system() != "Darwin":
        raise ValueError("physical CPU detection for this diagnostic requires Darwin sysctl")
    cores = int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.physicalcpu"], text=True, timeout=3).strip())
    logical = int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.logicalcpu"], text=True, timeout=3).strip())
    if not 2 <= cores <= logical <= 128 or cores + 2 > min(logical, 16):
        raise ValueError("physical core count outside bounded diagnostic range")
    return {"ollama_version": version, "physical_cores": cores, "logical_cores": logical, "recognized_request_fields": fields,
            "recognized_daemon_fields": daemon_fields, "evidence": "installed binary JSON schema tags and local API version"}


def profile_points(cores):
    return [("baseline", dict(OPTIONS), "120s"),
            *[(f"threads_{n}", {**OPTIONS, "num_thread": n}, "120s") for n in (cores, cores + 2, cores - 1) if n != OPTIONS["num_thread"]],
            ("context_1024", {**OPTIONS, "num_ctx": 1024}, "120s"),
            ("context_4096", {**OPTIONS, "num_ctx": 4096}, "120s"),
            *[(f"batch_{n}", {**OPTIONS, "num_batch": n}, "120s") for n in (64, 128, 512)],
            ("keep_alive_300s", dict(OPTIONS), "300s")]


def run_profile_sweep(budget, sink, *, progress=True):
    system = SYSTEM.read_text().strip()
    started = time.monotonic()
    deadline = started + budget
    support = None
    try:
        support = installed_profile_support(deadline)
        verify_tag(deadline)
        loaded_cpu(deadline)
    except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        failure = {"classification": "LOCAL_CPU_DIAGNOSTIC_NOT_RELEASE_EVIDENCE", "model": TAG,
                   "model_digest": DIGEST, "system_sha256": sha(system), "support": support,
                   "budget_seconds": budget, "elapsed_seconds": time.monotonic() - started,
                   "status": "preflight_" + type(exc).__name__, "points": [], "attempted": 0,
                   "best_measured_complete_point": None, "best_measured_runtime_eligible_point": None,
                   "target_met": False, "release_measurement": "not a 100-sample gate run"}
        json.dump(failure, sink, indent=2); sink.write("\n"); sink.flush()
        return failure
    points = [{"id": name, "requested_options": options, "keep_alive": keep, "status": "not_attempted", "rows": []}
              for name, options, keep in profile_points(support["physical_cores"])]
    result = {"classification": "LOCAL_CPU_DIAGNOSTIC_NOT_RELEASE_EVIDENCE", "model": TAG, "model_digest": DIGEST,
              "system_sha256": sha(system), "platform": platform.machine(), "support": support,
              "budget_seconds": budget, "samples_per_point": SAMPLE_COUNT, "points": points,
              "blocked_axes": {"kv_cache_f16_q8_q4": "daemon-level configuration; no verified per-request option or approved isolated daemon",
                               "flash_attention_on_off": "daemon-level configuration; no verified per-request option or approved isolated daemon",
                               "prefix_cache_on_off": "no separately verified per-request control or reuse counter"},
              "profile_observability": {"threads": "recognized requested field; effective thread count not exposed by local API",
                                        "batch": "recognized requested field; effective batch size not exposed by local API",
                                        "context": "verified from local api/ps context_length when available",
                                        "prefix_reuse": "unknown; model residency is not proof of prefix cache reuse"}}
    def checkpoint():
        for point in points:
            point.update(summarize(point["rows"], SAMPLE_COUNT))
            success = [row for row in point["rows"] if row["status"] == "ok"]
            point["ttft_p95_ms"] = percentile([r["ttft_ms"] for r in success], .95)
        complete = [point for point in points if point["complete"]]
        eligible = [point for point in complete if point["requested_options"]["num_ctx"] == OPTIONS["num_ctx"]]
        diagnostic_winner = min(complete, key=lambda point: point["p95_ms"]) if complete else None
        winner = min(eligible, key=lambda point: point["p95_ms"]) if eligible else None
        result.update(elapsed_seconds=time.monotonic() - started,
                      best_measured_complete_point=diagnostic_winner["id"] if diagnostic_winner else None,
                      best_measured_runtime_eligible_point=winner["id"] if winner else None,
                      runtime_eligibility="only 2048 context; other context lengths are diagnostic only",
                      latency_target_ms=5000,
                      target_met=bool(winner and winner["p95_ms"] <= 5000),
                      release_measurement="not a 100-sample gate run")
        sink.seek(0)
        json.dump(result, sink, indent=2)
        sink.write("\n")
        sink.truncate()
        sink.flush()
    checkpoint()
    stopped = False
    for point in points:
        if stopped or time.monotonic() >= deadline:
            point["status"] = "blocked_after_failure" if stopped else "budget_exhausted"
            continue
        point["status"] = "running"
        for index, prompt in enumerate(workload()[:SAMPLE_COUNT], 1):
            if time.monotonic() >= deadline:
                point["status"] = "budget_exhausted"
                break
            try:
                row = measure(prompt, system, index, deadline, options=point["requested_options"], keep_alive=point["keep_alive"])
            except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError) as exc:
                row = {"index": index, "prompt_sha256": sha(prompt), "status": "error", "error_type": type(exc).__name__}
                point["rows"].append(row)
                point["status"] = "request_failure"
                stopped = True
                checkpoint()
                break
            point["rows"].append(row)
            if progress:
                print(f'{point["id"]} {index}/{SAMPLE_COUNT}: {row["total_ms"]:.0f}ms', flush=True)
            checkpoint()
        else:
            point["status"] = "complete"
        checkpoint()
    result["status"] = "stopped_after_request_failure" if stopped else ("complete" if all(point["status"] == "complete" for point in points) else "budget_exhausted")
    checkpoint()
    return result


def requested_profile(num_thread=None, num_batch=None, keep_alive_seconds=None, runtime_auto_thread=False):
    if runtime_auto_thread and num_thread is not None:
        raise ValueError("runtime auto threads and explicit thread count are mutually exclusive")
    if num_thread is not None and (type(num_thread) is not int or not 1 <= num_thread <= 16):
        raise ValueError("thread count must be 1–16")
    if num_batch is not None and (type(num_batch) is not int or num_batch not in (32, 64, 128, 256, 512)):
        raise ValueError("batch must be one of 32, 64, 128, 256, 512")
    if keep_alive_seconds is not None and (type(keep_alive_seconds) is not int or not 1 <= keep_alive_seconds <= 300):
        raise ValueError("keep-alive must be 1–300 seconds to verify post-request CPU residency")
    options = dict(OPTIONS)
    if runtime_auto_thread:
        options.pop("num_thread")
    if num_thread is not None:
        options["num_thread"] = num_thread
    if num_batch is not None:
        options["num_batch"] = num_batch
    return options, f"{keep_alive_seconds or 120}s"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--full", action="store_true", help="attempt 100 after passing five-sample preflight")
    parser.add_argument("--measurement-only", action="store_true", help="record all 100 samples without the five-sample latency stop; safety checks and wall-clock budget still apply")
    parser.add_argument("--profile-sweep", action="store_true", help="bounded one-axis CPU sweep, separate from release measurement")
    parser.add_argument("--budget-seconds", type=int, default=MAX_SECONDS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--num-thread", type=int)
    parser.add_argument("--num-batch", type=int)
    parser.add_argument("--keep-alive-seconds", type=int)
    parser.add_argument("--runtime-auto-thread", action="store_true", help="omit explicit num_thread; diagnostic distinct from historical four-thread baseline")
    args = parser.parse_args()
    custom = any(value is not None for value in (args.num_thread, args.num_batch, args.keep_alive_seconds)) or args.runtime_auto_thread
    if args.profile_sweep and custom:
        parser.error("profile sweep uses its frozen one-axis point definitions")
    try:
        options, keep_alive = requested_profile(args.num_thread, args.num_batch, args.keep_alive_seconds, args.runtime_auto_thread)
    except ValueError as exc:
        parser.error(str(exc))
    if args.measurement_only and not args.full:
        parser.error("--measurement-only requires --full")
    if args.profile_sweep and args.full:
        parser.error("profile sweep and full gate workload are separate diagnostics")
    if not args.execute:
        print(json.dumps({"status": "NOT_EXECUTED", "planned": "profile-sweep" if args.profile_sweep else 100 if args.full else 5,
                          "options": options, "keep_alive": keep_alive, "model_digest": DIGEST}))
        return 0
    maximum = SWEEP_SECONDS if args.profile_sweep else MEASUREMENT_MAX_SECONDS if args.measurement_only else MAX_SECONDS
    if not args.output or not 1 <= args.budget_seconds <= maximum:
        parser.error(f"explicit output and 1–{maximum} second budget required")
    path = args.output.resolve()
    if path.is_relative_to(ROOT):
        parser.error("output must be outside repository; no release evidence overwrite")
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as sink:
        budget = args.budget_seconds
        support_elapsed = 0.0
        if custom:
            support_started = time.monotonic()
            try:
                support = installed_profile_support(support_started + min(10, budget))
                if options.get("num_thread", 1) > min(support["logical_cores"], 16):
                    raise ValueError("configured thread count exceeds detected logical CPU budget")
                support_elapsed = time.monotonic() - support_started
                budget -= support_elapsed
                if budget <= 0:
                    raise TimeoutError("profile support validation consumed budget")
            except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
                failed = {"classification":"LOCAL_CPU_DIAGNOSTIC_NOT_RELEASE_EVIDENCE", "model":TAG,
                          "model_digest":DIGEST, "options":options,"keep_alive":keep_alive,
                          "planned":100 if args.full else 5,"status":"profile_support_"+type(exc).__name__,
                          "rows":[],"complete":False,"attempted":0,"successes":0,"errors":0}
                json.dump(failed, sink, indent=2); sink.write("\n"); sink.flush()
                print(json.dumps({k:v for k,v in failed.items() if k != "rows"}))
                return 1
        result = (run_profile_sweep(budget, sink) if args.profile_sweep
                  else run(args.full, budget, sink, options=options if custom else None, keep_alive=keep_alive,
                           measurement_only=args.measurement_only))
        if custom:
            result["support_preflight_elapsed_seconds"] = support_elapsed
            result["total_budget_seconds"] = args.budget_seconds
            result["total_elapsed_seconds"] = result["elapsed_seconds"] + support_elapsed
            sink.seek(0); json.dump(result,sink,indent=2); sink.write("\n"); sink.truncate(); sink.flush()
    if args.profile_sweep:
        print(json.dumps({k: v for k, v in result.items() if k != "points"}))
        return 0 if result.get("status") == "complete" else 1
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
