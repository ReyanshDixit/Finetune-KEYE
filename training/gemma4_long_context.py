"""Offline audited E2B LoRA continuation; never train or promote implicitly."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import os
import random
import re
import shutil
import sys
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

from training import gemma4_candidate as candidate
from training import gemma4_long_context_data as data

SHA = re.compile(r"^[a-f0-9]{64}$")
ADAPTER_FILES = {"adapter_config.json", "adapter_model.safetensors"}
MAX_ADAPTER_BYTES = 1024 ** 3


def private_path(path):
    path = Path(path).expanduser()
    if not path.is_absolute() or path.resolve().is_relative_to(data.ROOT) or path.is_symlink():
        raise ValueError("private paths must be absolute, non-symlink and outside repository")
    return path.resolve()


def read_meta(path):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 2_000_000:
        raise ValueError("invalid metadata file")
    result = json.loads(path.read_text())
    if not isinstance(result, dict):
        raise ValueError("expected JSON object")
    return result


def verify_geometry(model_config, context):
    cfg = data.config()
    text = model_config.get("text_config", {})
    expected = {"model_type": "gemma4_text", "hidden_size": 1536, "num_hidden_layers": 35,
                "num_attention_heads": 8, "num_key_value_heads": 1, "vocab_size": 262144,
                "max_position_embeddings": cfg["native_max_context"], "sliding_window": cfg["sliding_window"],
                "rope_parameters": cfg["rope_parameters"]}
    if (model_config.get("model_type") != "gemma4"
            or model_config.get("architectures") != ["Gemma4ForConditionalGeneration"]
            or any(text.get(k) != v for k, v in expected.items())
            or str(context) not in cfg["stages"] or context > text["max_position_embeddings"]
            or len(text.get("layer_types", [])) != 35
            or set(text["layer_types"]) != {"full_attention", "sliding_attention"}):
        raise ValueError("native Gemma E2B context geometry differs from reviewed configuration")
    quant = model_config.get("quantization_config", {})
    if (quant.get("load_in_4bit") is not True or quant.get("bnb_4bit_quant_type") != "nf4"
            or quant.get("bnb_4bit_use_double_quant") is not True):
        raise ValueError("expected existing NF4 double-quantized Gemma base")


def verify_snapshot(directory, manifest, context):
    cfg = data.config()
    record = read_meta(manifest)
    if record.get("model") != cfg["base_model"] or record.get("revision") != cfg["base_revision"]:
        raise ValueError("base snapshot revision does not match parent")
    expected = record.get("files")
    if not isinstance(expected, dict) or set(expected) != set(cfg["snapshot_files"]):
        raise ValueError("complete base file checksums required")
    actual = set()
    for path in directory.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError("materialize only verified regular snapshot files")
        actual.add(path.name)
    if actual != set(expected) or any(not isinstance(h, str) or not SHA.fullmatch(h) for h in expected.values()):
        raise ValueError("snapshot manifest/file inventory mismatch")
    for name, digest in expected.items():
        path = directory / name
        pin = cfg["snapshot_files"][name]
        if path.stat().st_size != pin["bytes"] or data.digest(path) != digest:
            raise ValueError("base snapshot file checksum mismatch")
        if "sha256" in pin and digest != pin["sha256"]:
            raise ValueError("base snapshot is not the exact upstream pinned file")
        if "git_blob_sha1" in pin:
            raw = path.read_bytes()
            blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
            if blob != pin["git_blob_sha1"]:
                raise ValueError("base snapshot metadata differs from pinned upstream blob")
    if expected["tokenizer.json"] != cfg["tokenizer_sha256"]:
        raise ValueError("pinned tokenizer mismatch")
    model_config = read_meta(directory / "config.json")
    verify_geometry(model_config, context)
    return model_config


def protocol(path):
    parent = read_meta(path)
    p = parent.get("protocol", {})
    cfg = data.config()
    checks = {"base_model": cfg["base_model"], "base_revision": cfg["base_revision"],
              "seed": cfg["seed"], "micro_batch_size": cfg["micro_batch_size"],
              "gradient_accumulation_steps": cfg["gradient_accumulation_steps"], "epochs": cfg["epochs"],
              "lora_rank": cfg["lora_rank"]}
    if parent.get("checkpoint_sha256") != cfg["parent_checkpoint_sha256"] or any(p.get(k) != v for k, v in checks.items()):
        raise ValueError("prior protocol identity not documented")
    lr = p.get("learning_rate")
    if type(lr) not in (int, float) or not math.isfinite(lr) or not 0 < lr <= .001:
        raise ValueError("actual prior learning rate must be supplied")
    if p.get("compute_dtype") not in ("float32", "bfloat16"):
        raise ValueError("actual prior compute precision must be supplied")
    return p


def extract_parent(archive, directory):
    cfg = data.config()
    if not archive.is_file() or data.digest(archive) != cfg["parent_checkpoint_sha256"]:
        raise ValueError("exact published parent checkpoint digest required")
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            entries = [x for x in z.infolist() if not x.is_dir() and Path(x.filename).name in ADAPTER_FILES]
            if len(entries) != 2 or len({Path(x.filename).parent for x in entries}) != 1:
                raise ValueError("parent archive must contain exactly one complete adapter")
            for entry in entries:
                if entry.file_size > MAX_ADAPTER_BYTES:
                    raise ValueError("oversized parent adapter entry")
                with z.open(entry) as source, (directory / Path(entry.filename).name).open("xb") as target:
                    shutil.copyfileobj(source, target)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            entries = [x for x in t.getmembers() if x.isfile() and Path(x.name).name in ADAPTER_FILES]
            if len(entries) != 2 or len({Path(x.name).parent for x in entries}) != 1:
                raise ValueError("parent archive must contain exactly one complete adapter")
            for entry in entries:
                if entry.size > MAX_ADAPTER_BYTES:
                    raise ValueError("oversized parent adapter entry")
                with t.extractfile(entry) as source, (directory / Path(entry.name).name).open("xb") as target:
                    shutil.copyfileobj(source, target)
    else:
        raise ValueError("parent archive must be a supported ZIP or TAR")
    verify_adapter(directory, cfg)


def verify_adapter(directory, cfg):
    record = read_meta(directory / "adapter_config.json")
    base_name = record.get("base_model_name_or_path")
    if (record.get("peft_type") != "LORA" or record.get("r") != cfg["lora_rank"]
            or record.get("bias") != "none" or record.get("modules_to_save")
            or record.get("rank_pattern") or record.get("alpha_pattern")
            or not isinstance(base_name, str) or (base_name != cfg["base_model"] and not Path(base_name).is_absolute())
            or record.get("revision") not in (None, cfg["base_revision"])
            or not (directory / "adapter_model.safetensors").is_file()
            or record.get("lora_alpha", 0) <= 0):
        raise ValueError("parent adapter geometry is incompatible")
    allowed = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    targets = record.get("target_modules")
    if not isinstance(targets, list) or not targets or any(
        not isinstance(name, str) or name.rsplit(".", 1)[-1] not in allowed
        or "vision" in name or "audio" in name for name in targets):
        raise ValueError("parent adapter targets must be text projections")
    return record


def hardware_blocker(context, dtype="bfloat16"):
    cfg = data.config()
    if str(context) not in cfg["stages"]:
        return "unreviewed native context stage"
    missing = [name for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "numpy")
               if importlib.util.find_spec(name) is None]
    if missing:
        return "training stack absent: " + ", ".join(missing)
    try:
        import torch
        if not torch.cuda.is_available():
            return "CUDA GPU unavailable"
        if dtype == "bfloat16" and not torch.cuda.is_bf16_supported(including_emulation=False):
            return "native BF16 unavailable"
        floor = cfg["stages"][str(context)]
        free, total = torch.cuda.mem_get_info(0)
        if total < floor * 2 ** 30 or free < (floor - 2) * 2 ** 30:
            return f"context stage requires at least {floor} GiB total and {floor - 2} GiB available VRAM"
    except Exception:
        return "CUDA memory or precision preflight failed"
    return None


def load_processor(base):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    if not tokenizer.is_fast:
        raise ValueError("fast native tokenizer required")
    return SimpleNamespace(tokenizer=tokenizer, apply_chat_template=tokenizer.apply_chat_template)


def write_dataset(output, groups, context, parent_manifest):
    if output.exists():
        raise FileExistsError("never overwrite a sealed long-context dataset")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        manifest = {"schema_version": 1, "context": context, "parent_manifest_sha256": data.digest(parent_manifest),
                    "recipe_sha256": data.digest(data.RECIPES), "config_sha256": data.digest(data.CONFIG), "files": {}}
        for split, rows in groups.items():
            path = stage / (split + ".jsonl")
            path.write_text("".join(data.canonical(row) + "\n" for row in rows))
            manifest["files"][path.name] = {"sha256": data.digest(path), "records": len(rows),
                                            "min_tokens": min(row["token_count"] for row in rows),
                                            "max_tokens": max(row["token_count"] for row in rows)}
        (stage / "manifest.json").write_text(data.canonical(manifest) + "\n")
        stage.rename(output)
    return manifest


def load_dataset(directory, context, parent_manifest, processor, parent_train, parent_validation):
    cfg = data.config()
    manifest = read_meta(directory / "manifest.json")
    if (manifest.get("context") != context or manifest.get("parent_manifest_sha256") != data.digest(parent_manifest)
            or manifest.get("recipe_sha256") != data.digest(data.RECIPES)
            or manifest.get("config_sha256") != data.digest(data.CONFIG)):
        raise ValueError("long-context dataset identity mismatch")
    groups = {}
    expected = {row["case_id"]: row for row in data.recipes()}
    seen = set()
    for split, count in (("train", 12 + cfg["replay_records"]), ("holdout", 12)):
        path = directory / (split + ".jsonl")
        meta = manifest["files"][path.name]
        if meta.get("sha256") != data.digest(path) or meta.get("records") != count:
            raise ValueError("long-context dataset checksum/count mismatch")
        rows = data.read_jsonl(path, maximum=count)
        if len(rows) != count:
            raise ValueError("unexpected long-context dataset count")
        for row in rows:
            if row["case_id"] in seen:
                raise ValueError("duplicate long-context case")
            seen.add(row["case_id"])
            if row.get("task") == "replay":
                if split != "train":
                    raise ValueError("replay only permitted in train")
            else:
                recipe = expected.pop(row["case_id"])
                original = data.example(recipe, row["distractors"])
                if any(row.get(k) != v for k, v in original.items()) or recipe["split"] != split:
                    raise ValueError("sealed case differs from deterministic recipe")
        groups[split] = rows
    if expected:
        raise ValueError("missing recipe cases")
    data.assert_disjoint(groups["train"], groups["holdout"], parent_train, parent_validation)
    return groups, {split: list(data.verify_rows(rows, split, context, processor)) for split, rows in groups.items()}


def load_model(base, adapter, p, *, trainable):
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoConfig, AutoModelForMultimodalLM
    dtype = getattr(torch, p["compute_dtype"])
    model_config = AutoConfig.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    if not isinstance(model_config.quantization_config, dict):
        raise ValueError("pinned base quantization config unavailable")
    model_config.quantization_config["bnb_4bit_compute_dtype"] = p["compute_dtype"]
    base_model = AutoModelForMultimodalLM.from_pretrained(str(base), local_files_only=True,
        trust_remote_code=False, use_safetensors=True, device_map={"": 0}, dtype=dtype, config=model_config)
    if not base_model.is_loaded_in_4bit or "logits_to_keep" not in inspect.signature(base_model.forward).parameters:
        raise ValueError("pinned model lacks four-bit training or selected-logit support")
    if trainable:
        base_model.config.use_cache = False
        base_model.config.text_config.use_cache = False
        base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True,
                                                     gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(base_model, str(adapter), is_trainable=trainable)
    if trainable:
        model.peft_config["default"].base_model_name_or_path = data.config()["base_model"]
        model.peft_config["default"].revision = data.config()["base_revision"]
    for module in model.modules():
        if hasattr(module, "compute_dtype") and type(module).__name__ == "Linear4bit" and module.compute_dtype != dtype:
            raise ValueError("loaded NF4 compute dtype differs from prior protocol")
    return model


def loss_for(model, example, torch):
    ids, labels = example
    positions = [i - 1 for i in range(1, len(labels)) if labels[i] != -100]
    if not positions:
        raise ValueError("empty assistant target")
    x = torch.tensor([ids], device=model.device)
    select = torch.tensor(positions, device=model.device, dtype=torch.long)
    target = torch.tensor([labels[i + 1] for i in positions], device=model.device)
    logits = model(input_ids=x, attention_mask=torch.ones_like(x), logits_to_keep=select, use_cache=False).logits
    if logits.ndim != 3 or tuple(logits.shape[:2]) != (1, len(positions)):
        raise RuntimeError("selected-logit contract failed; refuse full-vocabulary loss")
    return torch.nn.functional.cross_entropy(logits[0].float(), target)


def train(base, adapter, output, protocol_record, identity, examples):
    import numpy as np
    import torch
    cfg = data.config()
    candidate.set_deterministic_seed(cfg["seed"], strict=True)
    output.mkdir(parents=False, exist_ok=True)
    if (output / "completed").exists():
        raise ValueError("completed candidate is immutable")
    resume = candidate.resolve_resume_checkpoint(output)
    if any(output.iterdir()) and not resume:
        raise ValueError("refusing overwrite of unrecognized output")
    cursor = candidate.checkpoint_metadata(resume, identity) if resume else None
    model = load_model(base, Path(resume) / "adapter" if resume else adapter, protocol_record, trainable=True)
    params = [parameter for name, parameter in model.named_parameters() if parameter.requires_grad and "lora_" in name]
    if not params or any(parameter.requires_grad and ("lora_" not in name or "vision" in name or "audio" in name) for name, parameter in model.named_parameters()):
        raise ValueError("only the existing text LoRA adapter may train")
    optimizer = torch.optim.AdamW(params, lr=protocol_record["learning_rate"], weight_decay=.01)
    train_rows, validation = examples["train"], examples["holdout"]
    order = list(range(len(train_rows)))
    random.Random(cfg["seed"]).shuffle(order)
    losses, steps, tokens, offset, elapsed, peak = [], 0, 0, 0, 0., 0.
    if cursor:
        if cursor["next_epoch"] not in (0, 1):
            raise ValueError("checkpoint epoch differs from one-epoch protocol")
        state = torch.load(Path(resume) / "state.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        random.setstate(state["python_rng"])
        ns = state["numpy_rng"]
        np.random.set_state((ns[0], np.array(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        losses, steps, tokens = cursor["losses"], cursor["steps"], cursor["token_count"]
        offset = len(order) if cursor["next_epoch"] == 1 else cursor["next_index"]
        elapsed, peak = cursor["elapsed_seconds"], cursor["peak_vram_gb"]
    batch_size = cfg["gradient_accumulation_steps"]
    if not 0 <= offset <= len(order) or (offset != len(order) and offset % batch_size):
        raise ValueError("invalid sealed checkpoint cursor")
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    supervised = lambda example: sum(label != -100 for label in example[1][1:])
    for start in range(offset, len(order), batch_size):
        batch = [train_rows[i] for i in order[start:start + batch_size]]
        optimizer.zero_grad(set_to_none=True)
        total = sum(map(supervised, batch))
        mean = 0.
        for example in batch:
            loss = loss_for(model, example, torch)
            value = float(loss.detach().cpu())
            if not math.isfinite(value):
                raise RuntimeError("non-finite loss")
            fraction = supervised(example) / total
            (loss * fraction).backward()
            mean += value * fraction
            tokens += len(example[0])
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        if not bool(torch.isfinite(norm)) or float(norm) == 0:
            raise RuntimeError("no finite nonzero LoRA gradient")
        optimizer.step()
        steps += 1
        losses.append(mean)
        next_index = start + len(batch)
        done = next_index == len(order)
        candidate.save_checkpoint(output, model, optimizer, torch, np, identity, steps,
            int(done), 0 if done else next_index, losses, tokens,
            elapsed + time.perf_counter() - started, max(peak, torch.cuda.max_memory_allocated() / 2 ** 30))
    model.eval()
    with torch.no_grad():
        validation_losses = [float(loss_for(model, row, torch).detach().cpu()) for row in validation]
    if not all(math.isfinite(value) for value in validation_losses):
        raise RuntimeError("non-finite held-out loss")
    duration = elapsed + time.perf_counter() - started
    report = {"status": "completed_unpromoted", "identity": identity, "optimizer_steps": steps,
              "training_loss": losses, "heldout_loss": validation_losses,
              "tokens_per_second": tokens / max(duration, .001),
              "peak_vram_gib": max(peak, torch.cuda.max_memory_allocated() / 2 ** 30),
              "wall_seconds": duration, "promotion": False, "native_runtime_modified": False}
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / "completed"
        stage.mkdir()
        model.save_pretrained(stage / "adapter", safe_serialization=True)
        manifest_path = stage / "adapter/adapter_manifest.json"
        candidate.write_adapter_manifest(stage / "adapter", manifest_path, identity["dataset_sha256"],
            identity["config_sha256"], data.config()["base_model"], data.config()["base_revision"],
            cfg["seed"], resume, parent_weights_sha256=identity["parent_adapter_sha256"])
        candidate.verify_adapter_manifest(manifest_path)
        (stage / "training_report.json").write_text(data.canonical(report) + "\n")
        stage.rename(output / "completed")
    return report


def verify_completed(directory, identity):
    cfg = data.config()
    report = read_meta(directory / "training_report.json")
    if report.get("status") != "completed_unpromoted" or report.get("identity") != identity:
        raise ValueError("candidate evaluation identity mismatch")
    manifest = candidate.verify_adapter_manifest(directory / "adapter/adapter_manifest.json")
    required = {"dataset_sha256": identity["dataset_sha256"], "config_sha256": identity["config_sha256"],
                "parent_weights_sha256": identity["parent_adapter_sha256"], "base_model": cfg["base_model"],
                "base_revision": cfg["base_revision"], "seed": cfg["seed"], "promotion_mode": "manual"}
    if any(manifest.get(key) != value for key, value in required.items()):
        raise ValueError("candidate adapter manifest lineage mismatch")
    return manifest


def live_evaluate(model, tokenizer, rows, context):
    import torch
    from eval.gemma_long_context import evaluate
    model.eval()
    def generate(row):
        messages = [{"role": "system", "content": data.system_prompt()}] + candidate.dialogue(row)[:-1]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
        if ids.shape[1] + 64 > context:
            raise ValueError("evaluation prompt exceeds context")
        with torch.no_grad():
            output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=64,
                                    do_sample=False, use_cache=True)
        return tokenizer.decode(output[0, ids.shape[1]:], skip_special_tokens=True)
    return evaluate(rows, generate, evidence_mode="live")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "prepare", "train", "evaluate"))
    parser.add_argument("--context", type=int, choices=tuple(map(int, data.config()["stages"])), default=65536)
    for name in ("base", "base-manifest", "parent-checkpoint", "parent-data", "parent-manifest", "dataset", "output"):
        parser.add_argument("--" + name, type=private_path)
    args = parser.parse_args(argv)
    cfg = data.config()
    if args.mode == "preflight":
        blocked = hardware_blocker(args.context)
        print(data.canonical({"context": args.context, "blocker": blocked, "hardware_only": True, "training_performed": False, "promotion": False}))
        return 2 if blocked else 0
    required = ("base", "base_manifest", "parent_data", "parent_manifest", "dataset")
    if args.mode in ("train", "evaluate"):
        required += ("parent_checkpoint", "output")
    if any(getattr(args, name) is None for name in required):
        parser.error("supply local paths for " + ", ".join(required))
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    os.umask(0o077)
    p = protocol(args.parent_manifest)
    if args.mode in ("train", "evaluate"):
        blocked = hardware_blocker(args.context, p["compute_dtype"])
        if blocked:
            print(data.canonical({"context": args.context, "blocker": blocked, "training_performed": False, "promotion": False}))
            return 2
    verify_snapshot(args.base, args.base_manifest, args.context)
    parent_train, parent_validation = data.parent_data(args.parent_data, args.parent_manifest)
    processor = load_processor(args.base)
    if args.mode == "prepare":
        manifest = write_dataset(args.dataset, data.prepare(processor, args.context, parent_train, parent_validation),
                                 args.context, args.parent_manifest)
        print(data.canonical(manifest))
        return 0
    groups, examples = load_dataset(args.dataset, args.context, args.parent_manifest, processor, parent_train, parent_validation)
    identity = {"parent_checkpoint_sha256": cfg["parent_checkpoint_sha256"],
                "config_sha256": data.digest(data.CONFIG), "dataset_sha256": data.digest(args.dataset / "manifest.json"),
                "base_manifest_sha256": data.digest(args.base_manifest), "parent_manifest_sha256": data.digest(args.parent_manifest),
                "context": args.context}
    with tempfile.TemporaryDirectory() as tmp:
        adapter = Path(tmp)
        extract_parent(args.parent_checkpoint, adapter)
        identity["parent_adapter_sha256"] = data.digest(adapter / "adapter_model.safetensors")
        if args.mode == "train":
            print(data.canonical(train(args.base, adapter, args.output, p, identity, examples)))
        else:
            import torch
            completed = args.output / "completed"
            verify_completed(completed, identity)
            model = load_model(args.base, adapter, p, trainable=False)
            with model.disable_adapter():
                baseline = live_evaluate(model, processor.tokenizer, groups["holdout"], args.context)
            parent = live_evaluate(model, processor.tokenizer, groups["holdout"], args.context)
            del model
            torch.cuda.empty_cache()
            model = load_model(args.base, completed / "adapter", p, trainable=False)
            tuned = live_evaluate(model, processor.tokenizer, groups["holdout"], args.context)
            print(data.canonical({"identity": identity, "base": baseline, "parent": parent, "candidate": tuned,
                                  "parent_delta": tuned["accuracy"] - parent["accuracy"], "promotion": False}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
