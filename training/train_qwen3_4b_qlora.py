"""Config-driven Qwen3-4B QLoRA helpers. Live GPU training is optional; promotion stays manual."""
from __future__ import annotations
import argparse, hashlib, json, os, random, re, subprocess, sys, time
from pathlib import Path

REQUIRED = ("base_model", "base_revision", "quantization", "lora", "seed", "resume_from_checkpoint",
            "min_vram_gb", "assistant_only_loss", "include_closing_tokens", "promotion_mode")
QUANT_KEYS, LORA_KEYS, CKPT_RE = ("load_in_4bit", "quant_type", "compute_dtype", "double_quant"), ("r", "alpha", "dropout", "target_modules"), re.compile(r"^checkpoint-(\d+)$")
PINNED_BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
PINNED_BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
PINNED_QUANT = (True, "nf4", "bf16", True)
REPORT_FIELDS = ("train_loss_curve", "eval_loss_curve", "tokens_per_second", "peak_vram_gb", "wall_clock_seconds")

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()

def load_config(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("config must be a JSON object")
    missing = [key for key in REQUIRED if key not in data]
    if missing:
        raise ValueError("missing required config fields: " + ", ".join(missing))
    if data["assistant_only_loss"] is not True:
        raise ValueError("assistant_only_loss must be true")
    if data["include_closing_tokens"] is not True:
        raise ValueError("include_closing_tokens must be true")
    if data["promotion_mode"] != "manual":
        raise ValueError("promotion_mode must be 'manual'")
    if type(data["min_vram_gb"]) not in (int, float) or data["min_vram_gb"] <= 0:
        raise ValueError("min_vram_gb must be a positive number")
    if type(data["seed"]) is not int:
        raise ValueError("seed must be an integer")
    quant, lora = data["quantization"], data["lora"]
    if not isinstance(quant, dict) or any(k not in quant for k in QUANT_KEYS):
        raise ValueError("quantization must include load_in_4bit, quant_type, compute_dtype, double_quant")
    if (quant["load_in_4bit"], quant["quant_type"], quant["compute_dtype"], quant["double_quant"]) != (True, "nf4", "bf16", True):
        raise ValueError("quantization must be 4-bit nf4 with bf16 compute and double quant")
    if not isinstance(lora, dict) or any(k not in lora for k in LORA_KEYS):
        raise ValueError("lora must include r, alpha, dropout, target_modules")
    if not isinstance(data["base_model"], str) or not str(data["base_model"]).strip():
        raise ValueError("base_model must be a non-empty string")
    if not isinstance(data["base_revision"], str) or not str(data["base_revision"]).strip():
        raise ValueError("base_revision must be a pinned non-empty revision")
    if data["base_model"] != PINNED_BASE_MODEL:
        raise ValueError("base_model must stay pinned; refusing a silent model change")
    if data["base_revision"] != PINNED_BASE_REVISION:
        raise ValueError("base_revision must stay pinned; refusing a silent revision change")
    return data

def assert_no_silent_fallback(config, requested_model=None, requested_precision=None):
    """Refuse any caller request that would change the pinned model or precision."""
    if requested_model and requested_model != config["base_model"]:
        raise RuntimeError("refusing to change model, quantization, or precision")
    if requested_precision and requested_precision != config["quantization"]["compute_dtype"]:
        raise RuntimeError("refusing to change model, quantization, or precision")
    quant = config["quantization"]
    if (quant["load_in_4bit"], quant["quant_type"], quant["compute_dtype"], quant["double_quant"]) != PINNED_QUANT:
        raise RuntimeError("refusing to change model, quantization, or precision")
    return config

def set_deterministic_seed(seed):
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    os.environ["PYTHONHASHSEED"] = str(seed); random.seed(seed)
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
            pass
    except ImportError:
        pass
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
                           base_revision, seed, resumed_from, promotion_mode="manual"):
    if promotion_mode != "manual":
        raise ValueError("promotion_mode must be 'manual'")
    payload = {"files": _adapter_files(adapter_dir, manifest_path), "dataset_sha256": dataset_sha256,
               "config_sha256": config_sha256, "base_model": base_model, "base_revision": base_revision,
               "seed": seed, "resumed_from": resumed_from, "promotion_mode": "manual"}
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
        "# Qwen3-4B QLoRA training report", "", f"- Status: {record.get('status', 'unknown')}",
        f"- Base model: {record.get('base_model', '')} @ {record.get('base_revision', '')}",
        f"- Seed: {record.get('seed', '')}", f"- Resumed from: {record.get('resumed_from')}",
        f"- Tokens per second: {record.get('tokens_per_second')}",
        f"- Peak VRAM (GiB): {record.get('peak_vram_gb')}",
        f"- Wall clock (seconds): {record.get('wall_clock_seconds')}",
        "- Promotion: manual (runtime defaults unchanged)", "",
        record.get("summary", "No live metrics recorded."), ""]), encoding="utf-8")
    return record

def run_live_training(config, config_path, output_dir, dataset_path, explicit_checkpoint=None):
    check_vram_or_fail(config["min_vram_gb"])
    try:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError("ML stack missing (torch/transformers/peft); refusing to fabricate metrics") from exc
    set_deterministic_seed(config["seed"])
    assert_no_silent_fallback(config)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    policy = config.get("resume_from_checkpoint", "auto")
    resume = None if policy in (None, False, "never") and not explicit_checkpoint else resolve_resume_checkpoint(
        output_dir, explicit_checkpoint or (None if policy in ("auto", True) else policy))
    data_path = Path(dataset_path or config.get("dataset_path", ""))
    if not data_path.is_file():
        raise FileNotFoundError(f"training dataset missing: {data_path}")
    rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("training dataset is empty")
    dtype = torch.bfloat16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    tok = AutoTokenizer.from_pretrained(config["base_model"], revision=config["base_revision"], trust_remote_code=False)
    base = AutoModelForCausalLM.from_pretrained(config["base_model"], revision=config["base_revision"],
        quantization_config=quant, torch_dtype=dtype, device_map={"": 0}, trust_remote_code=False)
    lora = config["lora"]
    model = get_peft_model(prepare_model_for_kbit_training(base), LoraConfig(
        task_type="CAUSAL_LM", r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
        target_modules=list(lora["target_modules"]), bias="none"))
    if resume:
        model.load_adapter(resume, adapter_name="default")
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=float(config.get("learning_rate", 2e-4)))
    model.train(); steps, last_loss, max_length = 0, None, int(config.get("max_length", 2048))
    train_loss_curve, token_count = [], 0
    for row in rows:
        prompt, answer = str(row.get("prompt", row.get("user", ""))), str(row.get("answer", row.get("assistant", "")))
        prefix = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        ids = list(tok(prefix + answer + "<|im_end|>", add_special_tokens=False).input_ids)[:max_length]
        start = min(len(tok(prefix, add_special_tokens=False).input_ids), len(ids) - 1)
        labels = build_assistant_only_labels(ids, [(start, len(ids) - 1)])
        loss = model(input_ids=torch.tensor([ids], device=model.device), labels=torch.tensor([labels], device=model.device)).loss
        loss.backward(); opt.step(); opt.zero_grad()
        last_loss = float(loss.detach().cpu()); steps += 1
        train_loss_curve.append(last_loss); token_count += len(ids)
    eval_loss_curve = []
    eval_path = Path(config.get("eval_dataset_path") or "")
    if eval_path.is_file():
        model.eval()
        with torch.no_grad():
            for line in eval_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                prompt, answer = str(row.get("prompt", row.get("user", ""))), str(row.get("answer", row.get("assistant", "")))
                prefix = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
                ids = list(tok(prefix + answer + "<|im_end|>", add_special_tokens=False).input_ids)[:max_length]
                start = min(len(tok(prefix, add_special_tokens=False).input_ids), len(ids) - 1)
                labels = build_assistant_only_labels(ids, [(start, len(ids) - 1)])
                loss = model(input_ids=torch.tensor([ids], device=model.device),
                             labels=torch.tensor([labels], device=model.device)).loss
                eval_loss_curve.append(float(loss.detach().cpu()))
        model.train()
    wall_clock_seconds = time.perf_counter() - started
    peak_vram_gb = None
    if torch.cuda.is_available():
        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    tokens_per_second = (token_count / wall_clock_seconds) if wall_clock_seconds > 0 else None
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    adapter = out / "adapter"; model.save_pretrained(adapter, safe_serialization=True)
    manifest = write_adapter_manifest(adapter, adapter / "adapter_manifest.json", sha256_file(data_path),
                                      sha256_file(config_path), config["base_model"], config["base_revision"], config["seed"], resume)
    verify_adapter_manifest(adapter / "adapter_manifest.json")
    return write_training_report(out / "training_report.json", out / "training_report.md", {
        "status": "completed", "base_model": config["base_model"], "base_revision": config["base_revision"],
        "seed": config["seed"], "resumed_from": resume, "steps": steps, "final_loss": last_loss,
        "train_loss_curve": train_loss_curve, "eval_loss_curve": eval_loss_curve,
        "tokens_per_second": tokens_per_second, "peak_vram_gb": peak_vram_gb,
        "wall_clock_seconds": wall_clock_seconds, "manifest": manifest,
        "summary": f"Completed {steps} optimizer steps. Promotion remains manual."})

def main(argv=None):
    parser = argparse.ArgumentParser(description="Qwen3-4B QLoRA training path")
    parser.add_argument("--config", required=True); parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--output-dir"); parser.add_argument("--dataset"); parser.add_argument("--resume")
    args = parser.parse_args(argv)
    config = load_config(args.config); check_vram_or_fail(config["min_vram_gb"])
    if args.validate_only:
        print(json.dumps({"validated": True, "base_model": config["base_model"], "promotion_mode": config["promotion_mode"]}, sort_keys=True))
        return 0
    run_live_training(config, args.config, args.output_dir or config.get("output_dir", "runs/qwen3-4b-qlora"), args.dataset, args.resume)
    return 0

if __name__ == "__main__":
    sys.exit(main())
