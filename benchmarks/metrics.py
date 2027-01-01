import hashlib
import json
import math
import random
import time

MAX_LINE = 65536
MAX_WIRE = 1048576


def sha256(value):
    return hashlib.sha256(value.encode()).hexdigest()


def number(value, *, minimum=0):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError("Invalid numeric benchmark metric")
    return value


def percentile(values, fraction):
    if not values or not 0 < fraction <= 1:
        raise ValueError("Percentile requires nonempty samples and a valid fraction")
    ordered = sorted(number(value) for value in values)
    return ordered[math.ceil(len(ordered) * fraction) - 1]


def percentiles(values):
    return {label: percentile(values, fraction) for label, fraction in (("p50", .5), ("p95", .95), ("p99", .99))}


def parse_timed_stream(response, started, deadline, *, max_tokens, clock=time.monotonic):
    first = None
    terminal = None
    fragments = []
    total = 0
    while clock() < deadline:
        line = response.readline(MAX_LINE + 1)
        total += len(line)
        if len(line) > MAX_LINE or total > MAX_WIRE:
            raise ValueError("Native stream exceeds bounded wire budget")
        if not line:
            break
        if not line.startswith(b"data:"):
            if line.strip():
                raise ValueError("Unexpected native stream frame")
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        row = json.loads(payload)
        if not isinstance(row, dict) or terminal is not None:
            raise ValueError("Unexpected native stream event")
        content = row.get("content", "")
        if not isinstance(content, str):
            raise ValueError("Invalid native stream content")
        if content:
            if first is None:
                first = clock()
            fragments.append(content)
        if row.get("stop") is True:
            terminal = row
    now = clock()
    if (terminal is None or first is None or not started <= first <= now < deadline
            or terminal.get("truncated") is True or not "".join(fragments).strip()):
        raise ValueError("Native stream did not complete inside deadline")
    timings = terminal.get("timings")
    if not isinstance(timings, dict):
        raise ValueError("Missing native timings")
    prefill, decode = timings.get("prompt_n"), timings.get("predicted_n")
    if (type(prefill) is not int or prefill < 1 or type(decode) is not int
            or not 1 <= decode <= max_tokens or prefill + decode > 2048):
        raise ValueError("Missing or invalid native token count")
    prefill_rate = number(timings.get("prompt_per_second"), minimum=.000001)
    decode_rate = number(timings.get("predicted_per_second"), minimum=.000001)
    return {"prefill_tokens": prefill, "decode_tokens": decode,
            "prefill_tps": prefill_rate, "decode_tps": decode_rate,
            "ttft_ms": (first - started) * 1000, "e2e_ms": (now - started) * 1000,
            "reply_sha256": sha256("".join(fragments))}


def summarize(samples):
    if not samples or any(sample["status"] != "ok" for sample in samples):
        raise ValueError("Sequential benchmark samples must all complete")
    return {"samples": len(samples),
            "prefill_tps": percentiles([row["prefill_tps"] for row in samples]),
            "decode_tps": percentiles([row["decode_tps"] for row in samples]),
            "ttft_ms": percentiles([row["ttft_ms"] for row in samples]),
            "e2e_ms": percentiles([row["e2e_ms"] for row in samples])}


def compare_reports(baseline, candidate, *, max_regression=10.0):
    limit = number(max_regression)
    if limit > 10:
        raise ValueError("Regression budget may not exceed 10 percent")
    for report in (baseline, candidate):
        if not isinstance(report, dict) or (report.get("schema_version") != 1 or report.get("status") != "complete"
                or report.get("mode") not in {"fixture", "live"}):
            raise ValueError("Both reports must be complete v1 benchmark reports")
        if report["mode"] == "live" and (report.get("repo_dirty") is not False or not report.get("repo_revision")):
            raise ValueError("Live comparison requires clean revision evidence")
    if any(baseline.get(field) != candidate.get(field) for field in ("mode", "hardware", "workload", "native_revision", "native_binary_sha256", "ple_sha256")):
        raise ValueError("Benchmark reports differ in evidence mode, hardware, workload or pinned native artifacts")
    workload = baseline.get("workload")
    if not isinstance(workload, dict) or type(workload.get("repeats")) is not int or not 5 <= workload["repeats"] <= 10:
        raise ValueError("Reports must contain at least five repeats of the same workload")
    prompts = workload.get("prompts")
    if not isinstance(prompts, list) or not prompts or any(not isinstance(row, dict) or not isinstance(row.get("name"), str) or not isinstance(row.get("sha256"), str) for row in prompts):
        raise ValueError("Benchmark workload prompt digests are missing")
    expected_digests = {row["sha256"] for row in prompts}
    if len(expected_digests) != len(prompts):
        raise ValueError("Benchmark prompt digests must be distinct")
    seed = workload.get("seed")
    if type(seed) is not int or not 0 <= seed <= 2**31 - 11:
        raise ValueError("Invalid workload seed")
    rng = random.Random(seed)
    expected_schedule = []
    for repeat in range(workload["repeats"]):
        batch = list(prompts)
        rng.shuffle(batch)
        expected_schedule.extend((row["name"], row["sha256"], seed + repeat, repeat) for row in batch)
    if sha256(json.dumps(expected_schedule)) != workload.get("schedule_sha256"):
        raise ValueError("Benchmark schedule digest does not match the seeded workload")
    old_profiles = baseline.get("profiles", {})
    new_profiles = candidate.get("profiles", {})
    if not old_profiles or set(old_profiles) != set(new_profiles):
        raise ValueError("Benchmark profiles do not match")
    results = {}
    for profile, old in old_profiles.items():
        new = new_profiles[profile]
        for value in (old, new):
            if value.get("status") != "complete":
                raise ValueError("Both profile reports must be complete")
        if old.get("model_sha256") != new.get("model_sha256"):
            raise ValueError("Benchmark model digests do not match")
        def checked(profile_report):
            rows = profile_report.get("samples")
            if (not isinstance(rows, list) or len(rows) != len(expected_schedule)
                    or any(not isinstance(row, dict) or row.get("phase") != "sequential"
                           or type(row.get("seed")) is not int or type(row.get("repeat")) is not int for row in rows)
                    or [(row.get("prompt_id"), row.get("prompt_sha256"), row["seed"], row["repeat"])
                        for row in rows] != expected_schedule):
                raise ValueError("Sequential workload rows do not match the seeded schedule")
            summary = summarize(rows)
            if summary != profile_report.get("summary"):
                raise ValueError("Stored benchmark summary does not match raw samples")
            return summary
        before = number(checked(old)["ttft_ms"]["p95"], minimum=.000001)
        after = number(checked(new)["ttft_ms"]["p95"], minimum=.000001)
        change = 100 * (after / before - 1)
        results[profile] = {"baseline_p95_ttft_ms": before, "candidate_p95_ttft_ms": after,
                            "regression_percent": change, "pass": after <= before * (1 + limit / 100)}
    return {"schema_version": 1, "mode": baseline["mode"], "maximum_p95_ttft_regression_percent": limit,
            "profiles": results, "pass": all(row["pass"] for row in results.values()),
            "promotion": False}
