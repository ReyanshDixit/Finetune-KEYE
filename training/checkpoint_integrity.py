"""Shared checkpoint, deterministic seed, masking, and manifest integrity helpers."""
from __future__ import annotations
import hashlib, json, math, os, random, re, shutil, subprocess, tempfile
from pathlib import Path

CKPT_RE = re.compile(r"^checkpoint-(\d+)$")
REPORT_FIELDS = ("train_loss_curve", "eval_loss_curve", "tokens_per_second", "peak_vram_gb", "wall_clock_seconds")

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()

def set_deterministic_seed(seed, strict=False):
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    os.environ["PYTHONHASHSEED"] = str(seed); random.seed(seed)
    if strict:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import numpy as np; np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            if strict:
                raise
    except ImportError:
        if strict:
            raise
    return seed

def resolve_resume_checkpoint(output_dir, explicit_checkpoint=None):
    if explicit_checkpoint:
        path = Path(explicit_checkpoint)
        if not path.is_dir():
            raise FileNotFoundError(f"explicit checkpoint is missing or not a directory: {path}")
        return str(path)
    root = Path(output_dir)
    if not root.is_dir():
        return None
    found = [(int(m.group(1)), child) for child in root.iterdir() if child.is_dir() and (m := CKPT_RE.match(child.name))]
    return str(sorted(found)[-1][1]) if found else None

def build_assistant_only_labels(token_ids, assistant_spans):
    if not isinstance(token_ids, (list, tuple)) or any(type(tok) is not int for tok in token_ids):
        raise ValueError("token_ids must be a sequence of integers")
    if not isinstance(assistant_spans, (list, tuple)):
        raise ValueError("assistant_spans must be a sequence of inclusive [start, end] pairs")
    labels, occupied = [-100] * len(token_ids), [False] * len(token_ids)
    for span in assistant_spans:
        if not isinstance(span, (list, tuple)) or len(span) != 2 or type(span[0]) is not int or type(span[1]) is not int:
            raise ValueError("each assistant span must be an inclusive integer pair")
        start, end = span
        if start < 0 or end >= len(token_ids) or start > end:
            raise ValueError("assistant span is out of range or inverted")
        for index in range(start, end + 1):
            if occupied[index]:
                raise ValueError("assistant spans overlap")
            occupied[index], labels[index] = True, token_ids[index]
    return labels

def detect_vram_gb():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    except Exception:
        pass
    try:
        raw = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                      text=True, stderr=subprocess.DEVNULL)
        return float(raw.strip().splitlines()[0]) / 1024.0
    except Exception:
        return None

def check_vram_or_fail(min_vram_gb, detected_vram_gb=None):
    detected = detect_vram_gb() if detected_vram_gb is None else detected_vram_gb
    if detected is None:
        raise RuntimeError("GPU unavailable; refusing to change model, quantization, or precision")
    if detected < float(min_vram_gb):
        raise RuntimeError(f"detected VRAM {detected:.2f} GiB is below min_vram_gb {float(min_vram_gb):.2f}; "
                           "refusing to change model, quantization, or precision")
    return float(detected)

def _adapter_files(adapter_dir, manifest_path):
    root, skip, files = Path(adapter_dir), Path(manifest_path).resolve(), {}
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.resolve() != skip):
        files[str(path.relative_to(root)).replace("\\", "/")] = sha256_file(path)
    return files

def write_adapter_manifest(adapter_dir, manifest_path, dataset_sha256, config_sha256, base_model,
                           base_revision, seed, resumed_from, promotion_mode="manual", parent_weights_sha256=None):
    if promotion_mode != "manual":
        raise ValueError("promotion_mode must be 'manual'")
    payload = {"files": _adapter_files(adapter_dir, manifest_path), "dataset_sha256": dataset_sha256,
               "config_sha256": config_sha256, "base_model": base_model, "base_revision": base_revision,
               "seed": seed, "resumed_from": resumed_from, "promotion_mode": "manual"}
    if parent_weights_sha256 is not None:
        payload["parent_weights_sha256"] = parent_weights_sha256
    path = Path(manifest_path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return payload

def verify_adapter_manifest(manifest_path):
    path = Path(manifest_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("promotion_mode") != "manual":
        raise ValueError("adapter manifest promotion_mode must be 'manual'")
    expected = payload.get("files")
    if not isinstance(expected, dict) or not expected:
        raise ValueError("adapter manifest is missing file checksums")
    if _adapter_files(path.parent, path) != expected:
        raise ValueError("adapter manifest checksum mismatch; files were added, removed, or tampered")
    for key in ("dataset_sha256", "config_sha256", "base_model", "base_revision", "seed"):
        if key not in payload:
            raise ValueError(f"adapter manifest missing {key}")
    return payload

def validate_training_report(record):
    if not isinstance(record, dict):
        raise ValueError("training report must be an object")
    missing = [key for key in REPORT_FIELDS if key not in record]
    if missing:
        raise ValueError("training report missing fields: " + ", ".join(missing))
    if not isinstance(record["train_loss_curve"], list) or not isinstance(record["eval_loss_curve"], list):
        raise ValueError("loss curves must be lists")
    for key in ("tokens_per_second", "peak_vram_gb", "wall_clock_seconds"):
        value = record[key]
        if value is not None and type(value) not in (int, float):
            raise ValueError(f"{key} must be numeric or null")
    if record.get("promotion_mode") not in (None, "manual"):
        raise ValueError("promotion_mode must be 'manual'")
    return record

def checkpoint_metadata(path, identity):
    path = Path(path)
    record = json.loads((path / "checkpoint.json").read_text())
    if record.get("identity") != identity or record.get("files") != _adapter_files(path, path / "checkpoint.json"):
        raise ValueError("checkpoint identity or checksum mismatch")
    required = {"adapter/adapter_config.json", "adapter/adapter_model.safetensors", "state.pt"}
    if not required <= set(record["files"]):
        raise ValueError("checkpoint is incomplete")
    if any(type(record.get(k)) is not int or record[k] < 0 for k in ("next_epoch","next_index","steps","token_count")):
        raise ValueError("checkpoint cursor missing or invalid")
    if not isinstance(record.get("losses"), list) or len(record["losses"]) != record["steps"] or any(type(x) not in (int,float) or not math.isfinite(x) for x in record["losses"]):
        raise ValueError("checkpoint loss history invalid")
    if any(type(record.get(k)) not in (int,float) or not math.isfinite(record[k]) or record[k] < 0 for k in ("elapsed_seconds","peak_vram_gb")):
        raise ValueError("checkpoint metrics invalid")
    return record

def save_checkpoint(out, model, optimizer, torch, np, identity, steps, next_epoch, next_index, losses, token_count, elapsed, peak):
    final = out / f"checkpoint-{steps}"
    if final.exists():
        raise FileExistsError("checkpoint path already exists")
    tmp = Path(tempfile.mkdtemp(prefix=f".checkpoint-{steps}.partial-", dir=out))
    try:
        model.save_pretrained(tmp / "adapter", safe_serialization=True)
        ns = np.random.get_state()
        state = {"optimizer": optimizer.state_dict(), "python_rng": random.getstate(),
                 "numpy_rng": (ns[0], ns[1].tolist(), ns[2], ns[3], ns[4]),
                 "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()}
        torch.save(state, tmp / "state.pt")
        record = {"identity": identity, "next_epoch": next_epoch, "next_index": next_index, "steps": steps,
                  "losses": losses, "token_count": token_count, "elapsed_seconds": elapsed, "peak_vram_gb": peak,
                  "files": _adapter_files(tmp, tmp / "checkpoint.json")}
        (tmp / "checkpoint.json").write_text(json.dumps(record, sort_keys=True) + "\n")
        os.replace(tmp, final)
    except BaseException:
        if tmp.is_dir():
            shutil.rmtree(tmp)
        raise

def write_training_report(report_json_path, report_md_path, payload):
    record = dict(payload); record["promotion_mode"] = "manual"; record["runtime_defaults_modified"] = False
    record.setdefault("train_loss_curve", [])
    record.setdefault("eval_loss_curve", [])
    record.setdefault("tokens_per_second", None)
    record.setdefault("peak_vram_gb", None)
    record.setdefault("wall_clock_seconds", None)
    validate_training_report(record)
    Path(report_json_path).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    Path(report_md_path).write_text("\n".join([
        "# Adapter training report", "", f"- Status: {record.get('status', 'unknown')}",
        f"- Base model: {record.get('base_model', '')} @ {record.get('base_revision', '')}",
        f"- Seed: {record.get('seed', '')}", f"- Resumed from: {record.get('resumed_from')}",
        f"- Tokens per second: {record.get('tokens_per_second')}",
        f"- Peak VRAM (GiB): {record.get('peak_vram_gb')}",
        f"- Wall clock (seconds): {record.get('wall_clock_seconds')}",
        "- Promotion: manual (runtime defaults unchanged)", "",
        record.get("summary", "No live metrics recorded."), ""]), encoding="utf-8")
    return record
