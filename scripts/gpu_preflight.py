#!/usr/bin/env python3
"""Inspect local prerequisites for the reviewed KEYE refinement, without training."""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import ast
import contextlib
import hashlib
import importlib
import importlib.metadata
import json
import io
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = "reports/refinement/phase-03-training-config.json"
STATUS_NAME = "phase-03-training-status.json"
REVIEWED_CONFIG_SHA256 = "41121b1527d42f7547400384d53293fa04efb2a9d98219f3b65e3ceb0def9a98"
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
MODEL_METADATA_URL = f"https://huggingface.co/api/models/{BASE_MODEL}/revision/{BASE_REVISION}"
GIB = 1024 ** 3
MIN_FREE_DISK_GIB = 30


def check(number, status, detail):
    return {"id": f"C{number}", "status": status, "detail": detail}


def safe_error(exc):
    # Do not reproduce package exception text that may embed a private path or credential.
    name = getattr(exc, "name", None)
    if isinstance(exc, ModuleNotFoundError) and isinstance(name, str) and name.replace("_", "").replace(".", "").isalnum():
        return f"ModuleNotFoundError: No module named {name!r}"
    return type(exc).__name__


def path_from(root, path):
    value = Path(path).expanduser()
    return value if value.is_absolute() else root / value


def config_checks(args, root):
    target = path_from(root, args.config)
    if not target.is_file():
        return (None, None, check(10, "FAIL", "Reviewed refinement config is absent"),
                check(11, "BLOCKED", "No config bytes available for trusted hash comparison"), False)
    try:
        raw = target.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
    except OSError as exc:
        return (None, None, check(10, "FAIL", f"Config is unreadable ({safe_error(exc)})"),
                check(11, "BLOCKED", "Config digest unavailable"), False)
    c10 = check(10, "PASS", f"Config present; SHA-256 {digest}")
    status_path = path_from(root, args.status) if args.status else target.with_name(STATUS_NAME)
    if digest != REVIEWED_CONFIG_SHA256:
        return None, digest, c10, check(11, "FAIL", "Config digest differs from reviewed immutable pin; further checks stopped"), True
    try:
        status = json.loads(status_path.read_text(encoding="utf-8"))
        declared = status.get("config_sha256") if isinstance(status, dict) else None
    except (OSError, ValueError):
        declared = None
    if declared is None:
        return None, digest, c10, check(11, "BLOCKED", "Trusted phase-03 status/config digest is missing"), False
    if declared != REVIEWED_CONFIG_SHA256 or declared != digest:
        return None, digest, c10, check(11, "FAIL", "Recorded status hash differs from reviewed config pin; further checks stopped"), True
    try:
        config = json.loads(raw)
    except ValueError:
        return None, digest, c10, check(11, "FAIL", "Reviewed config is not valid JSON; further checks stopped"), True
    if not isinstance(config, dict):
        return None, digest, c10, check(11, "FAIL", "Reviewed config must be an object; further checks stopped"), True
    return config, digest, c10, check(11, "PASS", "Config, recorded status digest and reviewed SHA-256 pin agree"), False


def locked_versions(root):
    result = {}
    for line in (root / "scripts/qwen3-4b-cuda-requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            name, separator, version = line.partition("==")
            if not separator or not name or not version:
                raise ValueError("Unexpected CUDA dependency lock entry")
            result[name] = version
    return result


def version_detail(distributions, lock):
    for name in distributions:
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return "BLOCKED", f"Required distribution {name} is absent"
        if name not in lock:
            return "BLOCKED", f"No reviewed version pin for {name}"
        if installed.split("+", 1)[0] != lock[name]:
            return "FAIL", f"{name} installed {installed}, reviewed pin {lock[name]}"
    return "PASS", "Reviewed package versions match (local CUDA build suffix allowed)"


def module_check(number, module, distributions, lock):
    try:
        imported = importlib.import_module(module)
    except Exception as exc:
        return None, check(number, "BLOCKED", f"{module} import unavailable ({safe_error(exc)})")
    status, detail = version_detail(distributions, lock)
    return imported, check(number, status, f"{module} import succeeded; {detail}")


def cuda_checks(torch, config, import_detail):
    if torch is None:
        return [check(3, "BLOCKED", f"CUDA cannot be inspected: {import_detail}")] + [check(i, "BLOCKED", "CUDA prerequisite unavailable because torch could not import") for i in range(4, 7)]
    try:
        available = torch.cuda.is_available()
        version = getattr(torch.version, "cuda", None)
        hip = getattr(torch.version, "hip", None)
    except Exception as exc:
        return [check(3, "BLOCKED", f"CUDA availability query failed ({safe_error(exc)})")] + [check(i, "BLOCKED", "CUDA availability could not be verified") for i in range(4, 7)]
    if not available or not version or hip:
        return [check(3, "BLOCKED", "Native NVIDIA CUDA unavailable; no MPS, CPU or ROCm fallback")] + [check(i, "BLOCKED", "NVIDIA CUDA prerequisite unavailable") for i in range(4, 7)]
    items = [check(3, "PASS", f"NVIDIA CUDA available (CUDA build {version})")]
    try:
        count = torch.cuda.device_count()
    except Exception as exc:
        return items + [check(4, "BLOCKED", f"GPU enumeration failed ({safe_error(exc)})")] + [check(i, "BLOCKED", "Single-device prerequisite unavailable") for i in range(5, 7)]
    if count != 1:
        return items + [check(4, "FAIL", f"Exactly one visible NVIDIA GPU required; found {count}")] + [check(i, "BLOCKED", "No single-device verification; VRAM cannot be summed") for i in range(5, 7)]
    try:
        name = torch.cuda.get_device_name(0)
        if (not isinstance(name, str) or not name.strip() or len(name) > 120
                or not all(char.isalnum() or char in " ._-+()" for char in name)):
            raise ValueError("invalid CUDA device name")
        known = ("nvidia", "tesla", "geforce", "quadro", "rtx", "titan", "l4", "a100", "a10", "h100", "h200", "b200", "v100", "p100")
        if not name.casefold().startswith(known):
            non_nvidia = name.casefold().startswith(("amd", "radeon", "intel", "apple", "mps"))
            return items + [check(4, "FAIL" if non_nvidia else "BLOCKED", "Visible CUDA device name is not recognized as NVIDIA; cannot verify vendor")] + [check(i, "BLOCKED", "NVIDIA device identity not verified") for i in range(5, 7)]
        items.append(check(4, "PASS", f"Exactly one visible NVIDIA GPU: {name}"))
    except Exception as exc:
        return items + [check(4, "BLOCKED", f"CUDA device name query failed ({safe_error(exc)})")] + [check(i, "BLOCKED", "NVIDIA device identity not verified") for i in range(5, 7)]
    try:
        major, minor = torch.cuda.get_device_capability(0)
        native = major >= 8 and torch.cuda.is_bf16_supported(including_emulation=False)
        items.append(check(5, "PASS" if native else "FAIL", f"{name}: compute capability {major}.{minor}; native BF16 {'supported' if native else 'not supported'} (emulation excluded)"))
    except Exception as exc:
        items.append(check(5, "BLOCKED", f"Native BF16 capability query failed ({safe_error(exc)})"))
    minimum = config.get("min_vram_gb") if config else None
    if isinstance(minimum, bool) or not isinstance(minimum, (int, float)) or not minimum > 0:
        items.append(check(6, "BLOCKED", "Verified reviewed config VRAM threshold unavailable; no fallback threshold"))
    else:
        try:
            total = torch.cuda.get_device_properties(0).total_memory
            if not isinstance(total, int) or total < 0:
                raise ValueError("invalid memory value")
            items.append(check(6, "PASS" if total >= minimum * GIB else "FAIL", f"Visible device 0 total VRAM {total} bytes ({total / GIB:.2f} GiB); reviewed minimum {minimum * GIB:.0f} bytes ({minimum:g} GiB)"))
        except Exception as exc:
            items.append(check(6, "BLOCKED", f"Device VRAM query failed ({safe_error(exc)})"))
    return items


def declared_snapshot_files(root):
    """Read the literal public metadata declarations; never import the trainer."""
    tree = ast.parse((root / "src/train_qwen3_4b.py").read_text(encoding="utf-8"))
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"BASE_ID", "REVISION", "FILES", "TOKENIZER_FILES"}:
                    values[target.id] = ast.literal_eval(node.value)
    if values.get("BASE_ID") != BASE_MODEL or values.get("REVISION") != BASE_REVISION:
        raise ValueError("Public snapshot metadata identity mismatch")
    files, tokenizer = values["FILES"], values["TOKENIZER_FILES"]
    if not isinstance(files, dict) or not tokenizer or any(name not in files for name in tokenizer):
        raise ValueError("Pinned snapshot file declarations incomplete")
    return files, tuple(tokenizer)


def default_weights_dir():
    cache = os.environ.get("HF_HUB_CACHE")
    if not cache:
        cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    return Path(cache).expanduser() / "models--Qwen--Qwen3-4B-Instruct-2507" / "snapshots" / BASE_REVISION


def verify_file(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    if len(digest) == 40:
        hasher = hashlib.sha1()
        hasher.update(f"blob {size}\0".encode())
    elif len(digest) == 64:
        hasher = hashlib.sha256()
    else:
        return False
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(part)
    return hasher.hexdigest() == digest


def probe_network():
    """Opt-in status only, pinned public metadata request, no credentials or redirects."""
    import urllib.error
    import urllib.request

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    request = urllib.request.Request(MODEL_METADATA_URL, method="GET", headers={"Accept": "application/json"})
    try:
        with opener.open(request, timeout=5) as reply:
            return reply.status
    except urllib.error.HTTPError as exc:
        try:
            return exc.code
        finally:
            exc.close()


def snapshot_checks(args, root):
    try:
        declared, tokenizer = declared_snapshot_files(root)
    except (OSError, ValueError, KeyError, SyntaxError) as exc:
        return check(13, "BLOCKED", f"Public pinned metadata unavailable ({safe_error(exc)})"), check(14, "BLOCKED", "Pinned tokenizer declarations unavailable")
    directory = path_from(root, args.weights_dir) if args.weights_dir else default_weights_dir()
    weights = [name for name in declared if name.endswith(".safetensors") or name.endswith(".safetensors.index.json")]
    if not weights:
        c13 = check(13, "BLOCKED", "Pinned weight file declarations unavailable")
    elif not directory.is_dir():
        c13 = check(13, "BLOCKED", "Local immutable model snapshot directory absent; owner must supply/download the pinned model separately; this preflight does not download")
    else:
        try:
            missing = sum(not (directory / name).is_file() for name in weights)
            wrong_size = sum((directory / name).is_file() and (directory / name).stat().st_size != declared[name][0] for name in weights)
            if missing:
                c13 = check(13, "BLOCKED", f"Pinned snapshot missing {missing} weight/index files; owner must supply/download pinned files separately; this preflight does not download")
            elif wrong_size:
                c13 = check(13, "FAIL", f"Pinned snapshot has {wrong_size} weight/index size mismatches")
            else:
                c13 = check(13, "PASS", f"All {len(weights)} pinned weight/index files present, declared sizes match; full weight hashing remains trainer responsibility")
        except OSError as exc:
            c13 = check(13, "BLOCKED", f"Snapshot inspection failed ({safe_error(exc)})")
    if args.check_network:
        try:
            code = probe_network()
            if code == 200:
                c13["detail"] += "; opt-in official metadata HTTP 200 (does not replace local weights)"
            else:
                c13 = check(13, "FAIL", f"{c13['detail']}; opt-in official metadata HTTP {code}")
        except Exception as exc:
            c13 = check(13, "BLOCKED" if c13["status"] != "FAIL" else "FAIL", f"{c13['detail']}; opt-in metadata query failed ({safe_error(exc)})")
    else:
        c13["detail"] += "; network check disabled"
    try:
        if not directory.is_dir() or any(not (directory / name).is_file() for name in tokenizer):
            c14 = check(14, "BLOCKED", "Local pinned tokenizer/config files absent")
        elif not all(verify_file(directory / name, *declared[name]) for name in tokenizer):
            c14 = check(14, "FAIL", "Tokenizer/config file declared size or digest mismatch")
        else:
            c14 = check(14, "PASS", f"All {len(tokenizer)} tokenizer/config files match reviewed declared sizes and hashes")
    except (OSError, ValueError) as exc:
        c14 = check(14, "BLOCKED", f"Tokenizer inspection failed ({safe_error(exc)})")
    return c13, c14


def private_directory_check(config, config_path):
    relative = config.get("dataset_path")
    if not isinstance(relative, str) or not relative:
        return check(15, "BLOCKED", "Private dataset directory reference unavailable")
    target = path_from(config_path.parent, relative)
    exists = target.parent.is_dir() and target.is_file()
    return check(15, "PASS" if exists else "BLOCKED", "Private dataset parent and declared file present (stat/existence only; contents not opened)" if exists else "Private training dataset is not on this host; the owner must supply it; this preflight does not open or transfer it")


def disk_check(args, config, root):
    target = args.checkpoint_dir or config.get("output_dir")
    if not isinstance(target, str) or not target:
        return check(16, "BLOCKED", "Checkpoint directory reference unavailable")
    directory = path_from(root, target).resolve()
    while not directory.exists() and directory != directory.parent:
        directory = directory.parent
    if not directory.is_dir():
        return check(16, "BLOCKED", "Checkpoint filesystem directory unavailable")
    try:
        available = shutil.disk_usage(directory).free / GIB
        return check(16, "PASS" if available >= MIN_FREE_DISK_GIB else "FAIL", f"Checkpoint filesystem free {available:.2f} GiB; conservative documented preflight minimum {MIN_FREE_DISK_GIB} GiB (config has no disk field)")
    except OSError as exc:
        return check(16, "BLOCKED", f"Free disk query failed ({safe_error(exc)})")


def process_check():
    command = shutil.which("nvidia-smi")
    if not command:
        return check(17, "PASS", "nvidia-smi unavailable: optional process inspection skipped; no host readiness implied")
    try:
        proc = subprocess.run([command, "--query-compute-apps=pid", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, check=False)
        if proc.returncode != 0:
            return check(17, "BLOCKED", f"Read-only GPU process query exited {proc.returncode}")
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        if any(not line.isdecimal() and line != "No running processes found" for line in lines):
            return check(17, "BLOCKED", "GPU process query returned unrecognized data")
        count = sum(line.isdecimal() and int(line) != os.getpid() for line in lines)
        return check(17, "BLOCKED" if count else "PASS", f"Read-only GPU process query: {count} other compute process entries (no process identifiers disclosed)")
    except (OSError, subprocess.TimeoutExpired) as exc:
        return check(17, "BLOCKED", f"GPU process query unavailable ({safe_error(exc)})")


def evaluate(args, root=ROOT):
    config, digest, c10, c11, stop = config_checks(args, root)
    checks = [check(1, "PASS" if sys.version_info >= (3, 10) else "FAIL", f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}; minimum 3.10")]
    # Prevent Hugging Face packages from making network requests or using implicit credentials during imports.
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    try:
        lock = locked_versions(root)
    except (OSError, ValueError):
        lock = {}
    torch, c2 = module_check(2, "torch", ("torch",), lock)
    checks.append(c2)
    checks.extend(cuda_checks(torch, config, c2["detail"]))
    checks.append(module_check(7, "bitsandbytes", ("bitsandbytes",), lock)[1])
    c8 = module_check(8, "transformers", ("transformers", "accelerate", "huggingface-hub", "safetensors", "setuptools"), lock)[1]
    if c8["status"] == "PASS":
        try:
            importlib.import_module("numpy")
        except Exception as exc:
            c8 = check(8, "BLOCKED", f"Additional trainer dependency NumPy unavailable ({safe_error(exc)})")
    checks.append(c8)
    checks.append(module_check(9, "peft", ("peft",), lock)[1])
    checks.extend((c10, c11))
    if stop:
        checks.extend(check(i, "BLOCKED", "Stopped after config integrity failure") for i in range(12, 18))
    elif config is None:
        checks.extend(check(i, "BLOCKED", "Verified reviewed config unavailable; further checks not performed") for i in range(12, 18))
    else:
        identity_ok = (config.get("base_model") == BASE_MODEL and config.get("base_revision") == BASE_REVISION)
        checks.append(check(12, "PASS" if identity_ok else "FAIL", f"Reviewed base model {BASE_MODEL} and immutable revision {BASE_REVISION} match" if identity_ok else "Base model or revision differs from reviewed pin"))
        if identity_ok:
            checks.extend(snapshot_checks(args, root))
            checks.append(private_directory_check(config, path_from(root, args.config)))
            checks.append(disk_check(args, config, root))
        else:
            checks.extend(check(i, "BLOCKED", "Pinned model identity verification failed") for i in range(13, 17))
        checks.append(process_check())
    statuses = {item["status"] for item in checks}
    if c11["status"] == "FAIL":
        overall = "FAIL"
    elif "BLOCKED" in statuses:
        overall = "BLOCKED"
    elif "FAIL" in statuses:
        overall = "FAIL"
    else:
        overall = "PASS"
    return {"overall": overall, "exit_code": 0 if overall == "PASS" else 1,
            "checks": checks, "config_path": str(args.config), "config_sha256": digest,
            "generated_at": datetime.now(timezone.utc).isoformat()}


def parser():
    result = argparse.ArgumentParser(description="Read-only KEYE GPU readiness; does not authorize spending or training")
    result.add_argument("--config", default=DEFAULT_CONFIG, help="Reviewed phase-03 config; never falls back to generic config")
    result.add_argument("--status", help="Reviewed phase-03 status JSON; defaults beside config")
    result.add_argument("--weights-dir", help="Local pinned snapshot directory (default HF cache for immutable revision)")
    result.add_argument("--checkpoint-dir", help="Checkpoint filesystem target; no directory creation")
    result.add_argument("--check-network", action="store_true", help="Opt-in public pinned Hugging Face metadata status only; no downloads")
    result.add_argument("--json-only", action="store_true", help="Suppress per-check stderr summary")
    result.add_argument("--report", help="Explicitly write JSON to a new file (no overwrite or parent creation)")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = evaluate(args)
        payload = json.dumps(result, sort_keys=False, indent=2)
        if args.report:
            with Path(args.report).expanduser().open("x", encoding="utf-8") as output:
                output.write(payload + "\n")
    except Exception as exc:
        if not args.json_only:
            print(f"Preflight startup/report failure ({safe_error(exc)})", file=sys.stderr)
        return 2
    if not args.json_only:
        for item in result["checks"]:
            print(f"{item['id']} {item['status']}: {item['detail']}", file=sys.stderr)
    print(payload)
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
