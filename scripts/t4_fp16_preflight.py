#!/usr/bin/env python3
"""Read-only eligibility checks for the isolated synthetic T4 FP16 pilot."""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
if __package__:
    from . import gpu_preflight as common
else:
    import gpu_preflight as common

ROOT = Path(__file__).resolve().parents[1]
GIB, MIB = 1024 ** 3, 1024 ** 2
HEADROOM_BYTES = GIB
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
METADATA_SHA256 = "3ebb897c8ebefa28c3080ab4d2ad7a835fc62b179beee0fe213ff696ad88e6bd"
LOCK_SHA256 = "367a7728eee031655cd58300845eba0e0de2605535fecf9a1406ae9c9eebdcf8"
EXPERIMENT_CONFIG = "training/experiments/t4_fp16_config.json"
EXPERIMENT_CONFIG_SHA256 = "ae33a46faa77937425ec49d8ed4fc99470aa5030c163aae26ed74e25016cf051"
BF16_CONFIG_SHA256 = "41121b1527d42f7547400384d53293fa04efb2a9d98219f3b65e3ceb0def9a98"
T4_NAMES = {"t4", "tesla t4", "nvidia t4", "nvidia tesla t4"}
RUN_ROOT = "runs/keye-t4-fp16-pilot"


def check(name, status, detail):
    return {"id": name, "status": status, "detail": detail}


def offline_environment():
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "HF_DATASETS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                       "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "PYTHONDONTWRITEBYTECODE": "1"})


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_pins(root):
    if digest(root / "scripts/qwen3-4b-cuda-requirements.txt") != LOCK_SHA256:
        raise ValueError("dependency lock mismatch")
    if digest(root / common.DEFAULT_CONFIG) != BF16_CONFIG_SHA256:
        raise ValueError("original BF16 config mismatch")
    if digest(root / EXPERIMENT_CONFIG) != EXPERIMENT_CONFIG_SHA256:
        raise ValueError("experimental configuration mismatch")
    files, tokenizer = common.declared_snapshot_files(root)
    canonical = json.dumps({"files": files, "tokenizer_files": tokenizer}, sort_keys=True,
                           separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != METADATA_SHA256:
        raise ValueError("snapshot metadata mismatch")
    return common.locked_versions(root), files


def snapshot_check(directory, files):
    if not directory.is_dir():
        return check("snapshot", "BLOCKED", "Pinned snapshot not present; no download attempted")
    try:
        missing = [name for name in files if not (directory / name).is_file()]
        if missing:
            return check("snapshot", "BLOCKED", f"Missing {len(missing)} pinned public files")
        unexpected = {p.name for p in directory.iterdir()} - set(files) - {"README.md", ".gitattributes"}
        if unexpected:
            return check("snapshot", "FAIL", "Snapshot contains undeclared files; supply a clean pinned snapshot")
        for name, (size, fingerprint) in files.items():
            if not common.verify_file(directory / name, size, fingerprint):
                return check("snapshot", "FAIL", f"Declared size or digest mismatch: {name}")
    except OSError as exc:
        return check("snapshot", "BLOCKED", f"Cannot verify local snapshot ({common.safe_error(exc)})")
    return check("snapshot", "PASS", f"All {len(files)} declared public objects matched size and digest")


def cuda_check(torch):
    if torch is None:
        return check("hardware", "BLOCKED", "Pinned torch unavailable"), None, None
    try:
        cuda = torch.cuda
        if not cuda.is_available() or not torch.version.cuda or getattr(torch.version, "hip", None):
            return check("hardware", "BLOCKED", "NVIDIA CUDA unavailable; no fallback"), None, None
        count = cuda.device_count()
        if type(count) is not int or count != 1:
            return check("hardware", "FAIL", "Exactly one visible CUDA device required; VRAM cannot be summed"), None, None
        name, capability = cuda.get_device_name(0), cuda.get_device_capability(0)
        if not isinstance(name, str) or name.strip().casefold() not in T4_NAMES or tuple(capability) != (7, 5):
            return check("hardware", "FAIL", "Visible device must be NVIDIA T4, compute capability 7.5"), None, None
        if "sm_75" not in cuda.get_arch_list():
            return check("hardware", "FAIL", "Pinned torch build does not declare sm_75 support"), None, None
        props = cuda.get_device_properties(0)
        free, total = cuda.mem_get_info(0)
        if (any(type(x) is not int for x in (free, total, props.total_memory)) or
                not 0 <= free <= total <= props.total_memory or total <= 0):
            return check("hardware", "FAIL", "CUDA memory counters inconsistent"), None, None
        hardware = {"device": "NVIDIA T4", "capability": [7, 5], "cuda_build": str(torch.version.cuda),
                    "device_total_bytes": props.total_memory, "cuda_total_bytes": total,
                    "cuda_free_bytes": free, "cuda_free_gib": free / GIB}
        status = "PASS" if free > HEADROOM_BYTES else "FAIL"
        return check("hardware", status, "Single T4 measured; live peak/headroom and kernel feasibility still unverified"), hardware, getattr(props, "uuid", None)
    except Exception as exc:
        return check("hardware", "BLOCKED", f"CUDA query failed ({common.safe_error(exc)})"), None, None


def gpu_uuid(value):
    raw = str(value).strip().lower().removeprefix("gpu-")
    return raw if re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", raw) else None


def smi(command, options):
    proc = subprocess.run([command, *options, "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, timeout=5, check=False)
    if proc.returncode != 0:
        raise RuntimeError("nvidia-smi query unsuccessful")
    return [row for row in csv.reader(io.StringIO(proc.stdout), skipinitialspace=True) if row]


def smi_check(hardware, runtime_uuid):
    if hardware is None:
        return check("smi", "BLOCKED", "No selected T4 to inspect")
    command = shutil.which("nvidia-smi")
    if not command:
        return check("smi", "BLOCKED", "Required nvidia-smi query unavailable")
    try:
        rows = smi(command, ["--query-gpu=uuid,name,memory.total,memory.free,driver_version"])
        if any(len(row) != 5 or not gpu_uuid(row[0]) for row in rows):
            raise ValueError("invalid GPU inventory")
        uuid = gpu_uuid(runtime_uuid)
        matches = [row for row in rows if gpu_uuid(row[0]) == uuid] if uuid else rows if len(rows) == 1 else []
        if len(matches) != 1:
            return check("smi", "BLOCKED", "Cannot map selected CUDA device to precisely one physical GPU")
        identifier, name, total, free, driver = matches[0]
        if name.strip().casefold() not in T4_NAMES or not re.fullmatch(r"\d+(?:\.\d+){1,3}", driver):
            raise ValueError("unrecognized T4 or driver")
        total_bytes, free_bytes = int(total) * MIB, int(free) * MIB
        if not 0 <= free_bytes <= total_bytes or total_bytes <= 0:
            raise ValueError("invalid nvidia-smi memory counters")
        tasks = smi(command, [f"--id={identifier}", "--query-compute-apps=pid"])
        if any(len(row) != 1 or not (row[0].isdecimal() or row[0] == "No running processes found") for row in tasks):
            raise ValueError("unrecognized GPU process results")
        other = sum(row[0].isdecimal() and int(row[0]) != os.getpid() for row in tasks)
        hardware.update({"smi_total_bytes": total_bytes, "smi_free_bytes": free_bytes,
                         "driver_version": driver, "other_compute_processes": other})
        if other:
            return check("smi", "BLOCKED", "Selected GPU has other compute processes")
        if free_bytes <= HEADROOM_BYTES:
            return check("smi", "FAIL", "Selected T4 free memory does not exceed pilot headroom floor")
        return check("smi", "PASS", "Selected T4 driver/memory/process counters verified; no process IDs disclosed")
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        return check("smi", "BLOCKED", f"nvidia-smi inspection incomplete ({common.safe_error(exc)})")


def disk_check(root, checkpoint_dir):
    try:
        target = Path(checkpoint_dir).expanduser() if checkpoint_dir else root / RUN_ROOT
        if not target.is_absolute():
            target = root / target
        target = target.resolve()
        while not target.exists() and target != target.parent:
            target = target.parent
        if not target.is_dir():
            return check("disk", "BLOCKED", "Checkpoint filesystem directory unavailable")
        free = shutil.disk_usage(target).free
        return check("disk", "PASS" if free >= common.MIN_FREE_DISK_GIB * GIB else "FAIL",
                     f"Checkpoint filesystem free {free} bytes; conservative preflight minimum {common.MIN_FREE_DISK_GIB} GiB")
    except OSError as exc:
        return check("disk", "BLOCKED", f"Disk inspection failed ({common.safe_error(exc)})")


def evaluate(args, root=ROOT):
    offline_environment()
    checks = [check("python", "PASS" if sys.version_info >= (3, 10) else "FAIL", "Python >=3.10 required")]
    hardware, versions = None, {}
    try:
        lock, files = checked_pins(root)
    except (OSError, ValueError, SyntaxError, KeyError) as exc:
        checks.append(check("pins", "FAIL", f"Immutable public declarations unavailable or changed ({common.safe_error(exc)})"))
    else:
        checks.append(check("pins", "PASS", "Original BF16 and experimental configs, dependency lock and public snapshot metadata pins match"))
        torch = None
        for distribution, module in (("torch", "torch"), ("bitsandbytes", "bitsandbytes"),
                                     ("transformers", "transformers"), ("accelerate", "accelerate"),
                                     ("huggingface-hub", "huggingface_hub"), ("safetensors", "safetensors"),
                                     ("setuptools", "setuptools"), ("peft", "peft")):
            status, detail = common.version_detail((distribution,), lock)
            if status == "PASS":
                try:
                    imported = importlib.import_module(module)
                    versions[distribution] = common.importlib.metadata.version(distribution)
                    if module == "torch":
                        torch = imported
                except Exception as exc:
                    status, detail = "BLOCKED", f"Import unavailable ({common.safe_error(exc)})"
            checks.append(check(distribution, status, detail))
        try:
            numpy = importlib.import_module("numpy")
            versions["numpy"] = str(numpy.__version__)
            checks.append(check("numpy", "PASS", "NumPy import succeeded; no reviewed NumPy version pin"))
        except Exception as exc:
            checks.append(check("numpy", "BLOCKED", f"NumPy unavailable ({common.safe_error(exc)})"))
        c, hardware, uuid = cuda_check(torch)
        checks.extend((c, smi_check(hardware, uuid)))
        directory = common.path_from(root, args.weights_dir) if args.weights_dir else common.default_weights_dir()
        checks.append(snapshot_check(directory, files))
        checks.append(disk_check(root, args.checkpoint_dir))
    statuses = {c["status"] for c in checks}
    overall = "FAIL" if "FAIL" in statuses else "BLOCKED" if "BLOCKED" in statuses else "PASS"
    return {"overall": overall, "exit_code": 0 if overall == "PASS" else 1, "checks": checks,
            "hardware": hardware, "dependency_versions": versions, "identity": {"profile": "t4-fp16-synthetic-pilot", "base_model": BASE_MODEL,
            "base_revision": BASE_REVISION, "precision": "fp16", "snapshot_metadata_sha256": METADATA_SHA256,
            "dependency_lock_sha256": LOCK_SHA256, "bf16_config_sha256": BF16_CONFIG_SHA256,
            "experiment_config_sha256": EXPERIMENT_CONFIG_SHA256},
            "headroom_floor_bytes": HEADROOM_BYTES, "live_probe_status": "UNVERIFIED",
            "execution_authorized": False, "private_data_required": False,
            "classification": "EXPERIMENT_ONLY", "promotion": "NON_PROMOTABLE"}


def parser():
    result = argparse.ArgumentParser(description="Read-only synthetic T4 FP16 eligibility, not training authorization")
    result.add_argument("--weights-dir", help="Local pinned snapshot (default immutable HF cache); no download")
    result.add_argument("--checkpoint-dir", help="Checkpoint filesystem target; no directories or output created")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = evaluate(args)
    except Exception as exc:
        print(json.dumps({"overall": "BLOCKED", "exit_code": 2, "execution_authorized": False,
                          "detail": f"Preflight error ({common.safe_error(exc)})"}))
        return 2
    print(json.dumps(result, indent=2))
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
