"""Config-driven Qwen3-4B QLoRA helpers. Live GPU training is optional; promotion stays manual."""
from __future__ import annotations
import argparse, hashlib, json, math, os, random, re, shutil, subprocess, sys, tempfile, time, unicodedata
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
    if "refinement" in data:
        if data.get("micro_batch_size") != 1 or data.get("gradient_accumulation_steps") != 16:
            raise ValueError("refinement requires microbatch 1 and accumulation 16")
        if data.get("epochs") not in (1, 2) or data.get("max_length") != 2048:
            raise ValueError("refinement requires one or two epochs and context 2048")
        if not 0 < data.get("learning_rate", 0) <= 1e-4 or data["min_vram_gb"] < 16:
            raise ValueError("refinement learning rate or VRAM policy is invalid")
        if data["resume_from_checkpoint"] != "auto" or data.get("deterministic") is not True:
            raise ValueError("refinement requires deterministic checkpoint resume")
        if type(data.get("checkpoint_every_steps")) is not int or data["checkpoint_every_steps"] < 1:
            raise ValueError("checkpoint cadence must be positive")
        if (lora["r"], lora["alpha"], lora["dropout"], set(lora["target_modules"])) != (16, 32, .05, {"q_proj","k_proj","v_proj","o_proj"}):
            raise ValueError("refinement LoRA configuration must match the parent")
        required = ("parent_adapter_dir", "parent_weights_sha256", "parent_config_sha256",
                    "system_prompt_path", "system_prompt_sha256", "dataset_sha256",
                    "eval_prompt_hashes_path", "eval_prompt_hashes_sha256")
        ref = data["refinement"]
        if not isinstance(ref, dict) or any(not isinstance(ref.get(k), str) or not ref[k] for k in required):
            raise ValueError("missing pinned refinement inputs")
        for k in required:
            if k.endswith("_sha256") and not re.fullmatch(r"[0-9a-f]{64}", ref[k]):
                raise ValueError(f"invalid refinement digest: {k}")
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

def _normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_refinement_inputs(config, config_path, dataset_path=None):
    ref = config["refinement"]
    origin = Path(config_path).resolve().parent
    parent = (origin / ref["parent_adapter_dir"]).resolve()
    system_path = (origin / ref["system_prompt_path"]).resolve()
    data_path = Path(dataset_path).resolve() if dataset_path else (origin / config["dataset_path"]).resolve()
    hashes_path = (origin / ref["eval_prompt_hashes_path"]).resolve()
    for path, expected in ((parent / "adapter_model.safetensors", ref["parent_weights_sha256"]),
                           (parent / "adapter_config.json", ref["parent_config_sha256"]),
                           (system_path, ref["system_prompt_sha256"]),
                           (data_path, ref["dataset_sha256"]),
                           (hashes_path, ref["eval_prompt_hashes_sha256"])):
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"missing or modified refinement input: {path.name}")
    pcfg = json.loads((parent / "adapter_config.json").read_text())
    if (pcfg.get("base_model_name_or_path") != PINNED_BASE_MODEL or pcfg.get("revision") != PINNED_BASE_REVISION
        or pcfg.get("r") != config["lora"]["r"] or pcfg.get("lora_alpha") != config["lora"]["alpha"]
        or pcfg.get("lora_dropout") != config["lora"]["dropout"]
        or set(pcfg.get("target_modules", [])) != set(config["lora"]["target_modules"])
        or pcfg.get("task_type") != "CAUSAL_LM" or pcfg.get("peft_type") != "LORA" or pcfg.get("bias") != "none"):
        raise ValueError("parent adapter architecture/revision mismatch")
    system = system_path.read_text(encoding="utf-8")
    frozen = set(hashes_path.read_text().splitlines())
    if not frozen or any(not re.fullmatch(r"[0-9a-f]{64}", h) for h in frozen):
        raise ValueError("invalid frozen evaluation hash set")
    rows = [json.loads(l) for l in data_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not 200 <= len(rows) <= 400:
        raise ValueError("refinement candidate count is out of approved range")
    seen_prompt, seen_answer, seen_hash = set(), set(), set()
    for row in rows:
        if row.get("source") != "phase02-original-synthetic" or row.get("split") != "train_candidate" or "bad_response" in row:
            raise ValueError("diagnostic or unapproved data in training")
        prompt, answer = row.get("prompt"), row.get("correct_response")
        if not isinstance(prompt, str) or not isinstance(answer, str) or not prompt.strip() or not answer.strip():
            raise ValueError("empty refinement prompt or response")
        expected = _text_hash(json.dumps({"prompt": prompt, "correct_response": answer}, ensure_ascii=False,
                                         sort_keys=True, separators=(",", ":")))
        if row.get("content_hash") != expected or expected in seen_hash or _normalize(prompt) in seen_prompt or _normalize(answer) in seen_answer:
            raise ValueError("duplicate or corrupted training row")
        if {_text_hash(prompt), _text_hash(_normalize(prompt)), _text_hash(_normalize(answer))} & frozen:
            raise ValueError("evaluation overlap in training")
        if row.get("messages") != [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]:
            raise ValueError("candidate conversation mismatch")
        seen_hash.add(expected); seen_prompt.add(_normalize(prompt)); seen_answer.add(_normalize(answer))
    return parent, system, data_path, rows


def encode_training_row(tokenizer, row, max_length, system=None):
    from loss_mask import encode_assistant_only, render_chat
    messages = row.get("messages")
    if messages is None:
        prompt = row.get("prompt", row.get("user"))
        answer = row.get("correct_response", row.get("answer", row.get("assistant")))
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    if not isinstance(messages, list) or not messages:
        raise ValueError("empty conversation")
    if system is not None:
        if messages[0].get("role") == "system":
            if messages[0].get("content") != system:
                raise ValueError("system prompt mismatch")
        else:
            messages = [{"role": "system", "content": system}] + messages
    dialogue = messages[1:] if messages[0].get("role") == "system" else messages
    if not dialogue or len(dialogue) % 2:
        raise ValueError("expected complete user/assistant pairs")
    for i, msg in enumerate(dialogue):
        if msg.get("role") != ("user" if i % 2 == 0 else "assistant"):
            raise ValueError("unexpected conversation role")
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, str) or not content.strip() or re.search(r"<\|[^\n]*?\|>", content):
            raise ValueError("empty text or reserved role marker")
    if tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False) != render_chat(messages):
        raise ValueError("pinned tokenizer chat template mismatch")
    ids, labels = encode_assistant_only(tokenizer, messages)
    if len(ids) > max_length or not any(y != -100 for y in labels[1:]):
        raise ValueError("overlength or unsupervised row; no truncation")
    return ids, labels


def checkpoint_identity(config_path, dataset_path, config):
    identity = {"config_sha256": sha256_file(config_path), "dataset_sha256": sha256_file(dataset_path),
                "base_model": config["base_model"], "base_revision": config["base_revision"], "seed": config["seed"]}
    if "refinement" in config:
        identity["parent_weights_sha256"] = config["refinement"]["parent_weights_sha256"]
    return identity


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


def run_live_training(config, config_path, output_dir, dataset_path, explicit_checkpoint=None):
    check_vram_or_fail(config["min_vram_gb"])
    try:
        import torch
        import numpy as np
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError("ML stack missing; refusing to fabricate metrics") from exc
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 unavailable; refusing silent precision fallback")
    refinement = "refinement" in config
    assert_no_silent_fallback(config)
    set_deterministic_seed(config["seed"], strict=refinement)
    started = time.perf_counter()
    parent, system = None, None
    if refinement:
        parent, system, data_path, rows = read_refinement_inputs(config, config_path, dataset_path)
    else:
        data_path = Path(dataset_path or config.get("dataset_path", ""))
        if not data_path.is_file():
            raise FileNotFoundError(f"training dataset missing: {data_path}")
        rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("training dataset is empty")
    out = Path(output_dir).resolve()
    policy = config.get("resume_from_checkpoint", "auto")
    resume = None if policy in (None, False, "never") and not explicit_checkpoint else resolve_resume_checkpoint(
        out, explicit_checkpoint or (None if policy in ("auto", True) else policy))
    identity = checkpoint_identity(config_path, data_path, config)
    if resume and Path(resume).resolve().parent != out:
        raise ValueError("resume checkpoint must belong to this output directory")
    cursor = checkpoint_metadata(resume, identity) if resume else None
    if (out / "adapter").exists():
        raise FileExistsError("completed adapter already exists; use a new run directory")
    if out.exists() and any(out.iterdir()) and not resume:
        raise FileExistsError("nonempty output directory without a valid checkpoint")
    torch.cuda.reset_peak_memory_stats()
    dtype = torch.bfloat16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    model_source = config["base_model"]
    model_revision = config["base_revision"]
    model_hashes = None
    if refinement:
        from huggingface_hub import snapshot_download
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from train_qwen3_4b import FILES, verify_files
        snapshot = Path(snapshot_download(model_source, revision=model_revision, allow_patterns=list(FILES), token=False))
        model_hashes = verify_files(snapshot, FILES)
        model_source, model_revision = str(snapshot), None
    tok = AutoTokenizer.from_pretrained(model_source, revision=model_revision, trust_remote_code=False,
                                        use_fast=True, local_files_only=refinement)
    max_length = int(config.get("max_length", 2048))
    encoded = [encode_training_row(tok, row, max_length, system) for row in rows]
    base = AutoModelForCausalLM.from_pretrained(model_source, revision=model_revision,
        quantization_config=quant, torch_dtype=dtype, device_map={"": 0}, trust_remote_code=False,
        local_files_only=refinement, use_safetensors=True)
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = config["lora"]
    initial = Path(resume) / "adapter" if resume else parent
    if initial is not None:
        model = PeftModel.from_pretrained(base, str(initial), is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=lora["r"], lora_alpha=lora["alpha"],
            lora_dropout=lora["dropout"], target_modules=list(lora["target_modules"]), bias="none"))
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or any("lora_" not in name for name,p in model.named_parameters() if p.requires_grad):
        raise RuntimeError("unexpected trainable parameters")
    model.peft_config["default"].base_model_name_or_path = config["base_model"]
    model.peft_config["default"].revision = config["base_revision"]
    opt = torch.optim.AdamW(params, lr=float(config.get("learning_rate", 2e-4)), weight_decay=.01)
    model.train()
    steps, losses, token_count, first_epoch, first_index, prior_time, prior_peak = 0, [], 0, 0, 0, 0., 0.
    if cursor:
        state = torch.load(Path(resume) / "state.pt", map_location="cpu", weights_only=True)
        opt.load_state_dict(state["optimizer"])
        random.setstate(state["python_rng"])
        ns = state["numpy_rng"]
        np.random.set_state((ns[0], np.array(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        steps, losses, token_count = cursor["steps"], cursor["losses"], cursor["token_count"]
        first_epoch, first_index = cursor["next_epoch"], cursor["next_index"]
        prior_time, prior_peak = cursor["elapsed_seconds"], cursor["peak_vram_gb"]
    epochs, accumulate = int(config.get("epochs", 1)), int(config.get("gradient_accumulation_steps", 1))
    cadence = int(config.get("checkpoint_every_steps", 10))
    if not 0 <= first_epoch <= epochs or not 0 <= first_index < len(encoded) or first_index % accumulate:
        raise ValueError("invalid resume cursor")
    out.mkdir(parents=True, exist_ok=True)
    def supervised(example):
        return sum(x != -100 for x in example[1][1:])
    def batch_loss(example):
        ids, labels = example
        input_ids = torch.tensor([ids], device=model.device)
        return model(input_ids=input_ids, labels=torch.tensor([labels], device=model.device),
                     attention_mask=torch.ones_like(input_ids), use_cache=False).loss
    for epoch in range(first_epoch, epochs):
        order = list(range(len(encoded)))
        random.Random(config["seed"] + epoch).shuffle(order)
        for i in range(first_index if epoch == first_epoch else 0, len(order), accumulate):
            window = [encoded[k] for k in order[i:i+accumulate]]
            targets = sum(map(supervised, window))
            opt.zero_grad(set_to_none=True)
            weighted = 0.
            for example in window:
                loss = batch_loss(example)
                value = float(loss.detach().cpu())
                if not math.isfinite(value):
                    raise RuntimeError("nonfinite training loss")
                weight = supervised(example) / targets
                (loss * weight).backward()
                weighted += value * weight
                token_count += len(example[0])
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            steps += 1; losses.append(weighted)
            next_i = i + len(window)
            end_epoch = next_i == len(order)
            if steps % cadence == 0 or end_epoch:
                save_checkpoint(out, model, opt, torch, np, identity, steps,
                    epoch+1 if end_epoch else epoch, 0 if end_epoch else next_i,
                    losses, token_count, prior_time + time.perf_counter()-started,
                    max(prior_peak, torch.cuda.max_memory_allocated()/(1024**3)))
            print(json.dumps({"step": steps, "loss": weighted}), flush=True)
    eval_loss_curve = []
    eval_path = Path(config.get("eval_dataset_path") or "")
    if eval_path.is_file():
        model.eval()
        with torch.no_grad():
            for line in eval_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    v = float(batch_loss(encode_training_row(tok, json.loads(line), max_length, system)).detach().cpu())
                    if not math.isfinite(v):
                        raise RuntimeError("nonfinite evaluation loss")
                    eval_loss_curve.append(v)
    elapsed = prior_time + time.perf_counter() - started
    peak = max(prior_peak, torch.cuda.max_memory_allocated()/(1024**3))
    model.peft_config["default"].base_model_name_or_path = config["base_model"]
    model.peft_config["default"].revision = config["base_revision"]
    adapter = out / "adapter"
    model.save_pretrained(adapter, safe_serialization=True)
    manifest_parent = config.get("refinement", {}).get("parent_weights_sha256")
    manifest = write_adapter_manifest(adapter, adapter / "adapter_manifest.json", sha256_file(data_path),
                                      sha256_file(config_path), config["base_model"], config["base_revision"], config["seed"], resume,
                                      parent_weights_sha256=manifest_parent)
    verify_adapter_manifest(adapter / "adapter_manifest.json")
    return write_training_report(out / "training_report.json", out / "training_report.md", {
        "status": "completed", "base_model": config["base_model"], "base_revision": config["base_revision"],
        "seed": config["seed"], "resumed_from": resume, "parent_weights_sha256": manifest_parent,
        "steps": steps, "final_loss": losses[-1] if losses else None,
        "train_loss_curve": losses, "eval_loss_curve": eval_loss_curve,
        "tokens_per_second": token_count / elapsed if elapsed > 0 else None,
        "peak_vram_gb": peak, "wall_clock_seconds": elapsed, "input_tokens": token_count,
        "gradient_accumulation_steps": accumulate, "epochs": epochs,
        "base_files_sha256": model_hashes, "manifest": manifest, "summary": f"Completed {steps} optimizer steps. Promotion remains manual."})

def main(argv=None):
    parser = argparse.ArgumentParser(description="Qwen3-4B QLoRA training path")
    parser.add_argument("--config", required=True); parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--output-dir"); parser.add_argument("--dataset"); parser.add_argument("--resume")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if "refinement" in config:
        read_refinement_inputs(config, args.config, args.dataset)
    check_vram_or_fail(config["min_vram_gb"])
    if args.validate_only:
        if "refinement" in config:
            try:
                import torch
                import numpy
                import transformers
                import peft
                import bitsandbytes
            except ImportError as exc:
                raise RuntimeError("pinned GPU training dependencies unavailable") from exc
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError("CUDA BF16 unavailable; refusing silent precision fallback")
        print(json.dumps({"validated": True, "base_model": config["base_model"], "promotion_mode": config["promotion_mode"]}, sort_keys=True))
        return 0
    run_live_training(config, args.config, args.output_dir or config.get("output_dir", "runs/qwen3-4b-qlora"), args.dataset, args.resume)
    return 0

if __name__ == "__main__":
    sys.exit(main())
