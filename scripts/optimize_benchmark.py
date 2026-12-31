#!/usr/bin/env python3
import argparse
from contextlib import contextmanager
import hashlib
import http.client
import json
import os
import signal
import subprocess
import sys
import time

import benchmark_keye_kv as safeguards
import optimize_inference as opt

MAX_BYTES = 1024 * 1024
MAX_SECONDS = 900

def request(port, process, path, payload=None, stream=False):
    if not safeguards.owned_listener(process, port):
        raise ValueError("candidate listener ownership not established")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    body = None if payload is None else json.dumps(payload).encode()
    start = time.monotonic()
    try:
        conn.request("GET" if body is None else "POST", path, body=body, headers={"Content-Type": "application/json"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise ValueError("candidate HTTP status " + str(response.status))
            if not stream:
                data = response.read(MAX_BYTES + 1)
                if len(data) > MAX_BYTES:
                    raise ValueError("oversized candidate response")
                value = json.loads(data)
                if not isinstance(value, dict):
                    raise ValueError("invalid candidate response")
                return value
            first = None
            total = 0
            fragments = []
            terminal = None
            while True:
                line = response.readline(65537)
                total += len(line)
                if total > MAX_BYTES or len(line) > 65536:
                    raise ValueError("candidate stream response too large")
                if not line:
                    break
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    continue
                event = json.loads(raw)
                if not isinstance(event, dict):
                    raise ValueError("invalid candidate stream event")
                content = event.get("content")
                if isinstance(content, str) and content:
                    if first is None:
                        first = (time.monotonic() - start) * 1000
                    fragments.append(content)
                if event.get("stop") is True:
                    terminal = event
            if terminal is None or first is None:
                raise ValueError("missing terminal or first-content event")
            content = "".join(fragments)
            timings = terminal.get("timings", {})
            if not isinstance(timings, dict):
                raise ValueError("invalid candidate stream timings")
            count = timings.get("predicted_n")
            rate = timings.get("predicted_per_second")
            if type(count) is not int or count <= 0 or type(rate) not in (int, float) or not 0 < rate < 1e6:
                raise ValueError("missing actual decode metrics")
            cached = terminal.get("tokens_cached")
            return {"ttft_ms": first, "elapsed_ms": (time.monotonic()-start)*1000,
                    "decode_tokens": count, "decode_tokens_per_second": rate,
                    "tokens_cached": cached if type(cached) is int and cached >= 0 else None,
                    "reply_sha256": hashlib.sha256(content.encode()).hexdigest(),
                    "exact_answer": content.strip() == "BLUE-731"}
    finally:
        conn.close()

@contextmanager
def candidate_process(args):
    process = None
    cancelled = False
    def defer(*_):
        nonlocal cancelled
        cancelled = True
    def checkpoint():
        if cancelled:
            raise KeyboardInterrupt("candidate diagnostic cancelled")
    previous = {sig:signal.signal(sig, defer) for sig in (signal.SIGINT,signal.SIGTERM)}
    try:
        checkpoint()
        env = {k:v for k,v in os.environ.items() if not (k.startswith("LLAMA_") or k.startswith("GGML_"))}
        process = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   start_new_session=True)
        checkpoint()
        yield process, checkpoint
    finally:
        try:
            if process is not None:
                safeguards.stop_process_group(process)
        finally:
            for sig,handler in previous.items():
                signal.signal(sig,handler)
    checkpoint()

def verify_export(directory, variant, cfg):
    directory = opt.private_path(directory)
    report = opt.read_json(directory / "export-manifest.json")
    if report.get("promotion") is not False or report.get("status") != "exported_not_evaluated":
        raise ValueError("expected candidate-only verified export")
    if report.get("adapter_sha256") != cfg["adapter_sha256"] or report.get("training_revision") != cfg["training_revision"] or report.get("llama_revision") != cfg["llama_revision"]:
        raise ValueError("wrong candidate export lineage")
    name = "keye-e2b-" + variant + ".gguf"
    path = directory / name
    opt.checked_file(path, report.get("files", {}).get(name))
    opt.check_gguf(path, {"Q4_K_M":15,"Q5_K_M":17}[variant])
    return path

def run(args):
    cfg = opt.read_json(opt.CONFIG)
    if not args.execute or not args.confirm_idle:
        raise ValueError("explicit execution and idle-resource confirmation required")
    threads = opt.physical_cores()
    safeguards.verify_idle()
    before = safeguards.memory_snapshot()
    llama = opt.checked_llama(args.llama, cfg["llama_revision"])
    binary = opt.checked_binary(llama, "llama-server")
    model = verify_export(args.export, args.variant, cfg)
    help_text = subprocess.check_output([str(binary), "--help"], text=True, stderr=subprocess.STDOUT, timeout=10)
    system = opt.ROOT / "src/prompts/keye_system_v1.md"
    opt.checked_file(system, cfg["system_prompt_sha256"])
    system_prompt = system.read_text().strip()
    results = []
    deadline = time.monotonic() + MAX_SECONDS
    for warmed in (False, True):
        safeguards.verify_idle()
        safeguards.assert_memory(before, safeguards.memory_snapshot())
        port = safeguards.port_for_trial()
        command = opt.server_command(binary, model, threads, help_text, no_mmap=args.no_mmap)
        command[command.index("--port")+1] = str(port)
        with candidate_process(command) as (process, checkpoint):
            ready = False
            ready_deadline = min(deadline, time.monotonic()+120)
            while time.monotonic() < ready_deadline:
                checkpoint()
                if process.poll() is not None:
                    raise ValueError("candidate server exited during startup")
                if safeguards.owned_listener(process, port):
                    try:
                        with safeguards.time_limit(min(deadline,time.monotonic()+5)):
                            ready = request(port,process,"/health").get("status") == "ok"
                    except (OSError, ValueError):
                        pass
                    if ready:
                        break
                if time.monotonic() >= deadline:
                    break
                time.sleep(.2)
            if not ready:
                raise ValueError("candidate server readiness timeout")
            def transport(path,payload):
                checkpoint()
                with safeguards.time_limit(deadline):
                    return request(port,process,path,payload)
            warmup = opt.warmup_prefix(transport,system_prompt) if warmed else None
            rendered = transport("/apply-template", {"messages":[{"role":"system","content":system_prompt},
                {"role":"user","content":"For a synthetic test, reply with exactly BLUE-731 and nothing else."}]})
            prompt = rendered.get("prompt")
            if not isinstance(prompt,str) or not prompt or len(prompt.encode()) > 32768:
                raise ValueError("invalid synthetic rendered prompt")
            tokens = transport("/tokenize",{"content":prompt,"add_special":False,"parse_special":True}).get("tokens")
            if not isinstance(tokens,list) or not 1 <= len(tokens) <= 2000 or any(type(t) is not int or t < 0 for t in tokens):
                raise ValueError("invalid or overlength diagnostic prompt tokens")
            with safeguards.time_limit(deadline):
                metrics=request(port,process,"/completion",{"prompt":tokens,"id_slot":0,"n_predict":32,
                    "cache_prompt":True,"temperature":0,"seed":42,"stream":True},stream=True)
            after=safeguards.memory_snapshot()
            safeguards.assert_memory(before,after)
            results.append({"warmup":warmup,"warmed":warmed,"metrics":metrics,"host_memory":after})
    return {"status":"measured_candidate_not_release_evidence","variant":args.variant,"no_mmap":args.no_mmap,
            "threads":threads,"llama_revision":cfg["llama_revision"],"model_sha256":opt.sha256(model),
            "server_sha256":opt.sha256(binary),"host_baseline":before,"results":results,"promotion":False}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--llama",required=True)
    parser.add_argument("--export",required=True)
    parser.add_argument("--variant",choices=("Q4_K_M","Q5_K_M"),default="Q4_K_M")
    parser.add_argument("--no-mmap",action="store_true")
    parser.add_argument("--execute",action="store_true")
    parser.add_argument("--confirm-idle",action="store_true")
    args=parser.parse_args()
    try:
        print(json.dumps(run(args),indent=2))
        return 0
    except (ValueError,OSError,TimeoutError,subprocess.SubprocessError) as e:
        print(json.dumps({"status":"blocked","reason":str(e),"promotion":False}),file=sys.stderr)
        return 2

if __name__=="__main__":
    raise SystemExit(main())
