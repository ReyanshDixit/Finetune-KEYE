#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/optimize-v2-inference.json"
GIB = 2 ** 30
SHA = re.compile(r"^[0-9a-f]{64}$")

def fail(message):
    raise ValueError(message)

def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def private_path(value):
    p = Path(value).expanduser().resolve()
    if p == ROOT or ROOT in p.parents:
        fail("model material must be stored outside the repository")
    return p

def read_json(p, limit=1048576):
    if not p.is_file() or p.stat().st_size > limit:
        fail("missing or oversized JSON metadata: " + p.name)
    value = json.loads(p.read_text())
    if not isinstance(value, dict):
        fail("metadata must be an object")
    return value

def checked_file(p, digest):
    if not isinstance(digest, str) or not SHA.fullmatch(digest):
        fail("invalid SHA-256")
    if p.is_symlink() or not p.is_file() or sha256(p) != digest:
        fail("artifact missing or digest mismatch: " + p.name)

def safetensors_header(p):
    with p.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if not 2 <= length <= 16 * 1024 * 1024:
            fail("invalid safetensors header")
        header = json.loads(f.read(length))
    if not isinstance(header, dict):
        fail("invalid safetensors tensor metadata")
    names = [(name, value) for name, value in header.items() if name != "__metadata__"]
    if not names or any("lora_" in name.lower() or "quant_state" in name or
                        "bitsandbytes" in name or value.get("dtype") not in
                        ("F32", "F16", "BF16", "I64", "I32", "BOOL")
                        for name, value in names):
        fail("adapter-only or quantized tensor file is not a merged checkpoint")

def verify_merge(directory, cfg):
    directory = private_path(directory)
    metadata = read_json(directory / "merge-manifest.json")
    if metadata.get("source_training_model") != cfg["training_source"] or metadata.get("source_training_revision") != cfg["training_revision"]:
        fail("training model/revision mismatch")
    if metadata.get("adapter_sha256") != cfg["adapter_sha256"] or metadata.get("system_prompt_sha256") != cfg["system_prompt_sha256"]:
        fail("adapter/system prompt mismatch")
    if metadata.get("merged") is not True or metadata.get("precision") not in ("F16", "BF16", "F32"):
        fail("full precision merged checkpoint required")
    if metadata.get("source_base_verified") is not True or metadata.get("merge_verified") is not True:
        fail("base equivalence and adapter merge verification required")
    if not SHA.fullmatch(str(metadata.get("source_base_manifest_sha256", ""))):
        fail("source base snapshot manifest digest required")
    files = metadata.get("files")
    if not isinstance(files, dict) or not files or "config.json" not in files or "tokenizer.json" not in files:
        fail("complete merged file manifest required")
    names = set()
    for name, digest in files.items():
        if not isinstance(name, str) or Path(name).name != name or name.startswith("."):
            fail("invalid manifest file name")
        checked_file(directory / name, digest)
        names.add(name)
    observed = {p.name for p in directory.iterdir() if p.is_file()}
    if observed != names | {"merge-manifest.json"} or any(p.is_dir() or p.is_symlink() for p in directory.iterdir()):
        fail("unexpected merged snapshot content")
    model_config = read_json(directory / "config.json")
    if model_config.get("model_type") != "gemma4" or model_config.get("quantization_config") is not None:
        fail("expected unquantized Gemma 4 model")
    if model_config.get("architectures") != ["Gemma4ForConditionalGeneration"]:
        fail("unexpected model architecture")
    text_config = model_config.get("text_config")
    if not isinstance(text_config, dict) or any(text_config.get(k) != v for k, v in cfg["text_config"].items()):
        fail("model shape is not the pinned Gemma E2B architecture")
    weights = sorted(directory.glob("*.safetensors"))
    if not weights or not all(p.name in names for p in weights):
        fail("full safetensors checkpoint missing")
    for p in weights:
        safetensors_header(p)
    return metadata

def checked_llama(source, revision):
    source = private_path(source)
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        fail("exact llama.cpp revision required")
    head = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True, timeout=10).strip()
    remote = subprocess.check_output(["git", "-C", str(source), "remote", "get-url", "origin"], text=True, timeout=10).strip()
    dirty = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True, timeout=10)
    if head != revision or dirty or remote not in ("https://github.com/ggml-org/llama.cpp", "https://github.com/ggml-org/llama.cpp.git"):
        fail("llama.cpp must be a clean exact upstream revision")
    return source

def checked_binary(source, name):
    p = source / "build/bin" / name
    if not p.is_file() or p.is_symlink() or not os.access(p, os.X_OK):
        fail(name + " executable not installed")
    return p

def check_gguf(path, expected_type=None):
    size = path.stat().st_size if path.is_file() else 0
    if size < 24:
        fail("missing GGUF artifact")
    with path.open("rb") as f:
        def take(n):
            if n < 0 or f.tell() + n > min(size, 512 * 1024 * 1024):
                fail("oversized or truncated GGUF metadata")
            value = f.read(n)
            if len(value) != n:
                fail("truncated GGUF metadata")
            return value
        def uint(n):
            return int.from_bytes(take(n), "little")
        def string(want=False):
            n = uint(8)
            if n > 16 * 1024 * 1024:
                fail("oversized GGUF string")
            if want:
                return take(n).decode("utf-8")
            if f.tell() + n > min(size, 512 * 1024 * 1024):
                fail("truncated GGUF string")
            f.seek(n, 1)
        def skip(typ):
            widths = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
            if typ in widths:
                take(widths[typ])
            elif typ == 8:
                string()
            elif typ == 9:
                subtype, n = uint(4), uint(8)
                if n > 2_000_000 or subtype == 9:
                    fail("unsupported GGUF array")
                if subtype in widths:
                    length = n * widths[subtype]
                    if f.tell() + length > min(size, 512 * 1024 * 1024):
                        fail("truncated GGUF array")
                    f.seek(length, 1)
                elif subtype == 8:
                    for _ in range(n):
                        string()
                else:
                    fail("invalid GGUF array element type")
            else:
                fail("invalid GGUF metadata type")
        magic, version, count, fields = take(4), uint(4), uint(8), uint(8)
        if magic != b"GGUF" or version != 3 or not 1 <= count <= 100_000 or not 1 <= fields <= 100_000:
            fail("invalid GGUF header")
        found = {}
        keys = set()
        for _ in range(fields):
            key, typ = string(True), uint(4)
            if key in keys:
                fail("duplicate GGUF metadata key")
            keys.add(key)
            if key == "general.architecture":
                if typ != 8:
                    fail("invalid architecture metadata type")
                found[key] = string(True)
            elif key == "general.file_type":
                if typ != 4:
                    fail("invalid quantization metadata type")
                found[key] = uint(4)
            else:
                skip(typ)
        if found.get("general.architecture") != "gemma4" or "general.file_type" not in found:
            fail("unexpected or absent Gemma GGUF metadata")
        if expected_type is not None and found["general.file_type"] != expected_type:
            fail("GGUF quantization mismatch")
        return found

def conversion_threads():
    if platform.system() == "Linux":
        return max(1, min(6, len(os.sched_getaffinity(0))))
    return physical_cores()

def physical_cores():
    if platform.system() != "Darwin" or platform.machine() != "x86_64":
        fail("CPU profile is for Intel macOS")
    n = int(subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True, timeout=10))
    mem = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=10))
    if not 1 <= n <= 64 or mem < 16 * GIB:
        fail("unsupported CPU hardware")
    return n

def output_artifacts(args, cfg):
    merged = private_path(args.merged)
    meta = verify_merge(merged, cfg)
    if args.revision != cfg["llama_revision"]:
        fail("llama.cpp revision differs from the verified candidate pin")
    llama = checked_llama(args.llama, args.revision)
    quant = checked_binary(llama, "llama-quantize")
    script = llama / "convert_hf_to_gguf.py"
    if not script.is_file():
        fail("llama.cpp converter missing")
    output = private_path(args.output)
    if output.exists() or not output.parent.is_dir():
        fail("use an absent new output directory")
    threads = conversion_threads()
    source_size = sum(p.stat().st_size for p in merged.glob("*.safetensors"))
    if shutil.disk_usage(output.parent).free < 3 * source_size + 4 * GIB:
        fail("insufficient disk reserve")
    if args.execute and not args.confirm_idle:
        fail("execution requires confirmed idle resource window")
    if not args.execute:
        return {"status": "preflight_pass", "execution": False, "threads": threads,
                "source_bytes": source_size, "variants": cfg["gguf_variants"]}
    stage = Path(tempfile.mkdtemp(prefix=".keye-export-", dir=output.parent))
    try:
        fp = stage / "keye-e2b-BF16.gguf"
        subprocess.run([sys.executable, str(script), str(merged), "--outfile", str(fp),
                        "--outtype", "bf16", "--use-temp-file"], cwd=llama, check=True, timeout=1800)
        check_gguf(fp, 32)
        for variant in cfg["gguf_variants"]:
            result = stage / ("keye-e2b-" + variant + ".gguf")
            subprocess.run([str(quant), str(fp), str(result), variant, str(threads)],
                           check=True, timeout=1800)
            check_gguf(result, {'Q4_K_M': 15, 'Q5_K_M': 17}[variant])
        fp.unlink()
        report = {"status": "exported_not_evaluated", "llama_revision": args.revision,
                  "quantizer_sha256": sha256(quant), "merge_manifest_sha256": sha256(merged / "merge-manifest.json"),
                  "adapter_sha256": meta["adapter_sha256"], "training_revision": meta["source_training_revision"],
                  "files": {p.name: sha256(p) for p in stage.glob("*.gguf")}, "promotion": False}
        (stage / "export-manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        if output.exists():
            fail("output directory appeared during export")
        stage.rename(output)
        return report
    finally:
        if stage.exists():
            shutil.rmtree(stage)

def server_command(binary, model, threads, help_text, *, no_mmap=False, draft=None, compatibility=False, ple=None):
    args = [str(binary), "--model", str(model), "--host", "127.0.0.1", "--port", "11989",
            "--ctx-size", "2048", "--threads", str(threads), "--parallel", "1",
            "--n-gpu-layers", "0"]
    if ple is not None:
        if no_mmap:
            fail("lazy PLE requires mmap; no-mmap cannot be combined")
        if "--shard" not in help_text or "--lazy-mode" not in help_text or "--load-mode" not in help_text:
            fail("lazy split PLE unsupported by this build")
        if "," in str(ple):
            fail("PLE path cannot contain a comma")
        args += ["--shard", str(ple), "--lazy-mode", "on", "--load-mode", "auto"]
    if no_mmap:
        if "--load-mode" in help_text:
            args += ["--load-mode", "none"]
        elif "--no-mmap" in help_text:
            args += ["--no-mmap"]
        else:
            fail("no-mmap equivalent unsupported by this build")
    if draft is not None:
        if not compatibility:
            fail("draft tokenizer and architecture not proven compatible")
        flags = ("--spec-type", "--spec-draft-model", "--spec-draft-n-max", "--spec-draft-p-min")
        if not all(flag in help_text for flag in flags):
            fail("speculative decoding not supported by this build")
        args += ["--spec-type", "draft-simple", "--spec-draft-model", str(draft),
                 "--spec-draft-n-max", "5", "--spec-draft-p-min", "0.9"]
    return args

def warmup_prefix(request, system_prompt):
    probes = ("Alpha-probe: say red.", "Zulu-probe: say blue.")
    token_lists = []
    for probe in probes:
        rendered = request("/apply-template", {"messages": [
            {"role": "system", "content": system_prompt}, {"role": "user", "content": probe}]})
        prompt = rendered.get("prompt")
        if not isinstance(prompt, str) or not prompt or len(prompt.encode("utf-8")) > 32768:
            fail("invalid candidate chat template output")
        tokens = request("/tokenize", {"content": prompt, "add_special": False, "parse_special": True}).get("tokens")
        if not isinstance(tokens, list) or not 1 <= len(tokens) <= 2048 or any(type(t) is not int or t < 0 for t in tokens):
            fail("invalid candidate tokenizer output")
        token_lists.append(tokens)
    prefix = []
    for a, b in zip(*token_lists):
        if a != b:
            break
        prefix.append(a)
    if not prefix or len(prefix) >= min(map(len, token_lists)):
        fail("no bounded shared template prefix")
    result = request("/completion", {"prompt": prefix, "n_predict": 0, "cache_prompt": True,
                                      "id_slot": 0, "stream": False, "temperature": 0})
    if not isinstance(result, dict) or result.get("content") not in ("", None):
        fail("warmup must not generate content")
    return {"prefix_tokens": len(prefix), "cache_reuse_verified": False}

def audit(cfg):
    return {"status": "not_promoted", "expected_training_model": cfg["training_source"],
            "current_ollama_model": cfg["current_ollama_model"], "model_adapter_sha256": cfg["adapter_sha256"],
            "llama_server": shutil.which("llama-server"), "llama_quantize": shutil.which("llama-quantize"),
            "nvidia_smi": shutil.which("nvidia-smi"), "system_prompt_sha256": sha256(ROOT / "src/prompts/keye_system_v1.md"),
            "user_requested_system_prompt_sha256": cfg["requested_system_prompt_sha256"]}

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("audit")
    export = sub.add_parser("export")
    export.add_argument("--merged", required=True)
    export.add_argument("--llama", required=True)
    export.add_argument("--revision", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--execute", action="store_true")
    export.add_argument("--confirm-idle", action="store_true")
    args = parser.parse_args()
    try:
        cfg = read_json(CONFIG)
        result = audit(cfg) if args.action == "audit" else output_artifacts(args, cfg)
        print(json.dumps(result, indent=2))
        return 0
    except (ValueError, OSError, subprocess.SubprocessError) as e:
        print(json.dumps({"status": "blocked", "reason": str(e), "promotion": False}), file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
