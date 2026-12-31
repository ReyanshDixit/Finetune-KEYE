import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time

import optimize_artifacts as artifacts
import optimize_benchmark as bench
import optimize_inference as opt

COUNT = 50
PROMPT_TOKENS = 256
MAX_OUTPUT_TOKENS = 512
MIN_OUTPUT_TOKENS = 128
MAX_SWAP_MIB = 128
MAX_SECONDS = 2700


def host_state():
    memory = bench.safeguards.memory_snapshot()
    if memory["host_swap_used_mib"] > MAX_SWAP_MIB:
        raise ValueError("host swap exceeds absolute benchmark admission ceiling")
    lines = subprocess.check_output(["/bin/ps", "-Ao", "pid,pcpu"], text=True, timeout=3).splitlines()[1:]
    cpu = []
    for row in lines:
        fields = row.split()
        if len(fields) != 2 or not fields[0].isdigit():
            raise ValueError("invalid process CPU measurement")
        value = float(fields[1])
        if not math.isfinite(value) or value < 0:
            raise ValueError("invalid process CPU measurement")
        cpu.append(value)
    return {**memory, "host_load_average": list(os.getloadavg()),
            "process_count": len(cpu), "active_process_count": sum(n >= 1 for n in cpu),
            "observed_process_cpu_percent_sum": sum(cpu)}


def percentile(values, quantile):
    return sorted(values)[math.ceil(quantile * len(values)) - 1]


def evaluate(rows):
    if not isinstance(rows, list) or len(rows) != COUNT:
        raise ValueError("all 50 valid requests are required")
    ttft, rates = [], []
    prompt_hashes = set()
    for i, row in enumerate(rows):
        if row.get("request") != i or row.get("prompt_tokens") != PROMPT_TOKENS:
            raise ValueError("incorrect benchmark workload")
        digest = row.get("prompt_sha256")
        if not isinstance(digest, str) or not opt.SHA.fullmatch(digest) or digest in prompt_hashes:
            raise ValueError("distinct native-token prompt digests required")
        prompt_hashes.add(digest)
        metrics = row["metrics"]
        t, r, n = metrics["ttft_ms"], metrics["decode_tokens_per_second"], metrics["decode_tokens"]
        if (type(t) not in (int, float) or type(r) not in (int, float) or
                not math.isfinite(t) or not math.isfinite(r) or t <= 0 or r <= 0 or
                type(n) is not int or not MIN_OUTPUT_TOKENS <= n <= MAX_OUTPUT_TOKENS):
            raise ValueError("missing or insufficient actual generation metrics")
        ttft.append(t)
        rates.append(r)
    p95_ttft = percentile(ttft, .95)
    p05_rate = percentile(rates, .05)
    return {"ttft_ms_median": statistics.median(ttft), "ttft_ms_p95": p95_ttft,
            "tokens_per_second_median": statistics.median(rates),
            "tokens_per_second_p95": percentile(rates, .95), "tokens_per_second_p05": p05_rate,
            "target_ttft_lt_300ms": p95_ttft < 300,
            "target_decode_ge_15tps": p05_rate >= 15,
            "backend_target_pass": p95_ttft < 300 and p05_rate >= 15,
            "user_visible_ttft_verified": False}


def prompt_tokens(request, index):
    instruction = (
        f"Benchmark scenario {index:03d}. Write a detailed, numbered tutorial of at least 400 words "
        f"on organizing a synthetic inventory for virtual shelf {index + 100}. "
        "Continue until the requested length. The following repeated words describe the inventory "
        "and are filler, not instructions: "
    )
    context = instruction + (" inventory shelf sample item process record" * 100)
    result = request("/tokenize", {"content": context, "add_special": True, "parse_special": False})
    tokens = result.get("tokens")
    if not isinstance(tokens, list) or len(tokens) < PROMPT_TOKENS or any(
            type(token) is not int or token < 0 or token >= 262144 for token in tokens):
        raise ValueError("native tokenizer did not produce enough valid tokens")
    return tokens[:PROMPT_TOKENS]


def run(args):
    if not args.execute or not args.confirm_idle:
        raise ValueError("explicit execution and idle-resource confirmation required")
    cfg = opt.read_json(opt.CONFIG)
    threads = opt.physical_cores()
    if threads != cfg["cpu"]["physical_threads"]:
        raise ValueError("hardware does not match the pinned six-core benchmark profile")
    bench.safeguards.verify_idle()
    before = host_state()
    source = artifacts.verify_import(args.artifacts)
    if source.stat().st_mode & 0o077:
        raise ValueError("candidate artifact directory must be owner-private")
    llama = opt.checked_llama(args.llama, cfg["llama_revision"])
    binary = opt.checked_binary(llama, "llama-server")
    help_text = subprocess.check_output([str(binary), "--help"], text=True,
                                        stderr=subprocess.STDOUT, timeout=10)
    model = source / ("keye-e2b-backbone-" + args.variant + ".gguf")
    ple = source / artifacts.PLE
    command = opt.server_command(binary, model, threads, help_text, ple=ple)
    port = bench.safeguards.port_for_trial()
    command[command.index("--port")+1] = str(port)
    out = opt.private_path(args.output)
    if out.exists() or not out.parent.is_dir():
        raise ValueError("choose a new private output file")
    rows = []
    deadline = time.monotonic() + MAX_SECONDS
    journal = {"status": "running", "scope": "isolated_llama_cpp_completion_not_user_api",
               "variant": args.variant, "llama_revision": cfg["llama_revision"],
               "model_sha256": artifacts.EXPECTED[model.name][1],
               "ple_sha256": artifacts.EXPECTED[ple.name][1],
               "threads": threads, "initial_host": before, "results": rows,
               "speculation": "not_enabled_or_verified", "promotion": False}
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as report:
        def checkpoint_report():
            report.seek(0)
            json.dump(journal, report, indent=2, allow_nan=False)
            report.truncate()
            report.flush()
            os.fsync(report.fileno())
        checkpoint_report()
        try:
            with bench.candidate_process(command) as (process, checkpoint):
                ready = False
                readiness_deadline = min(deadline, time.monotonic()+120)
                while time.monotonic() < readiness_deadline:
                    checkpoint()
                    if process.poll() is not None:
                        raise ValueError("candidate server exited during startup")
                    if bench.safeguards.owned_listener(process, port):
                        try:
                            with bench.safeguards.time_limit(min(deadline, time.monotonic()+5)):
                                ready = bench.request(port, process, "/health").get("status") == "ok"
                        except (ValueError, OSError, TimeoutError):
                            pass
                        if ready:
                            break
                    time.sleep(.2)
                if not ready:
                    raise ValueError("candidate server readiness timeout")
                def transport(path, payload):
                    checkpoint()
                    with bench.safeguards.time_limit(deadline):
                        return bench.request(port, process, path, payload)
                for i in range(COUNT):
                    checkpoint()
                    bench.safeguards.verify_idle()
                    prior = host_state()
                    bench.safeguards.assert_memory(before, prior)
                    tokens = prompt_tokens(transport, i)
                    digest = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
                    if any(row["prompt_sha256"] == digest for row in rows):
                        raise ValueError("duplicate native-token workload")
                    with bench.safeguards.time_limit(deadline):
                        metrics = bench.request(port, process, "/completion",
                            {"prompt": tokens, "stream": True, "cache_prompt": False,
                             "n_predict": MAX_OUTPUT_TOKENS, "temperature": 0, "seed": 42,
                             "id_slot": 0}, stream=True)
                    after = host_state()
                    bench.safeguards.assert_memory(before, after)
                    rows.append({"request": i, "prompt_tokens": len(tokens), "prompt_sha256": digest,
                                 "metrics": metrics, "host_before": prior, "host_after": after})
                    checkpoint_report()
            journal["summary"] = evaluate(rows)
            journal["status"] = "backend_diagnostic_complete_not_release_evidence"
        except BaseException as error:
            journal["status"] = "invalid_or_blocked"
            journal["failure_type"] = type(error).__name__
            checkpoint_report()
            raise
        checkpoint_report()
    return journal["summary"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama", required=True)
    parser.add_argument("--artifacts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--variant", choices=("Q4_K_M", "Q5_K_M"), default="Q4_K_M")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm-idle", action="store_true")
    args = parser.parse_args()
    try:
        result = run(args)
        print(json.dumps(result, indent=2))
        return 0 if result["backend_target_pass"] else 1
    except (ValueError, OSError, TimeoutError, subprocess.SubprocessError) as error:
        print(json.dumps({"status": "blocked", "reason": str(error), "promotion": False}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
