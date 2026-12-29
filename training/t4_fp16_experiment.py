"""Explicitly authorized, synthetic-only, non-promotable single-T4 feasibility pilot."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import math
import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace
import random
import re
import shutil
import sys
import tempfile
import time
import unicodedata

from src.train_qwen3_4b import BASE_ID, REVISION, FILES, TOKENIZER_FILES
from training.loss_mask import encode_assistant_only, render_chat

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "scripts/qwen3-4b-cuda-requirements.txt"
RUN_ROOT = ROOT / "runs/keye-t4-fp16-pilot"
CONFIG = ROOT / "training/experiments/t4_fp16_config.json"
CONFIG_SHA256 = "ae33a46faa77937425ec49d8ed4fc99470aa5030c163aae26ed74e25016cf051"
SCALE1024_CONFIG = ROOT / "training/experiments/t4_fp16_scale1024.json"
SCALE1024_SHA256 = "b8b0ae314088f7aeaca8d7f192058ace73e01e9a7cc170a8566808d9732d56cb"
SCALE1024_ROOT = ROOT / "runs/keye-t4-fp16-scale1024"
SCALE1024_INITIAL = 1024
SCALE1024_WALL_SECONDS = 300
LOCK_SHA256 = "367a7728eee031655cd58300845eba0e0de2605535fecf9a1406ae9c9eebdcf8"
BF16_CONFIG = ROOT / "reports/refinement/phase-03-training-config.json"
BF16_SHA256 = "41121b1527d42f7547400384d53293fa04efb2a9d98219f3b65e3ceb0def9a98"
METADATA_SHA256 = "3ebb897c8ebefa28c3080ab4d2ad7a835fc62b179beee0fe213ff696ad88e6bd"
T4_NAMES = {"t4", "tesla t4", "nvidia t4", "nvidia tesla t4"}
PUBLIC_CORPORA = {
    "data/quality-v2/injection-holdout.jsonl": ("7dd28969d7d5a96d0b6a854b32924e33e82eee16d36d618738f4fe578cd35998", 30, "prompt"),
    "eval/instruction_following_corpus_100.jsonl": ("56a29647b766ba90032de5299d6bf85c6fdf4951446993efb445ec52d5ece8d9", 100, "prompt"),
    "eval/step-05/injections.jsonl": ("4ff715d7a6af35af6c3a0aab103066c79513b7fc3172438b15c707f9d983efdf", 100, "injection"),
}
PROFILE = {"lane": "t4-fp16-synthetic-pilot", "EXPERIMENT_ONLY": True, "NON_PROMOTABLE": True,
           "base_model": BASE_ID, "base_revision": REVISION, "compute_dtype": "float16",
           "quantization": "nf4", "double_quant": True, "rank": 16, "alpha": 32, "dropout": .05,
           "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"], "lr": 8e-5,
           "weight_decay": .01, "gradient_clip": 1., "seed": 42, "context": 512,
           "microbatch": 1, "accumulate": 16, "max_updates": 3, "wall_seconds": 1800,
           "headroom_bytes": 1024 ** 3, "attention": "sdpa", "sdpa_backend": "math-only", "parent_adapter": None}
SYSTEM = "Synthetic numerical feasibility fixture. Return only the requested answer."
MARKER = {"EXPERIMENT_ONLY": True, "NON_PROMOTABLE": True, "promotion_mode": "forbidden"}
ACK = "FREE_T4_SYNTHETIC_ONLY"
DIAGNOSTIC_MAX_PARAMETERS = 1024
DIAGNOSTIC_MAX_ELEMENTS = 100_000_000


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            result.update(chunk)
    return result.hexdigest()


def atomic_json(path, value):
    fd, name = tempfile.mkstemp(prefix=".metadata-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def fixture():
    train = []
    for i in range(12):
        train.extend([
            (f"Add {1000+i} and eleven.", str(1011+i)),
            (f"Subtract seventeen from {2000+i}.", str(1983+i)),
            (f"Uppercase the fictional identifier trial{chr(97+i)}.", f"TRIAL{chr(65+i)}"),
            (f"Order the fictional labels {500+i} and {300+i} ascending.", f"{300+i}, {500+i}"),
        ])
    evaluation = [
        ("Render hexadecimal notation for decimal twenty-seven.", "0x1b"),
        ("Return the word after the colon in 'tag:cedar'.", "cedar"),
        ("Give the boolean negation of false.", "true"),
        ("Find the remainder when seventeen is divided by five.", "2"),
    ]
    return train, evaluation


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def overlap(left, right):
    texts = [normalized(text) for text in left + right]
    cut = len(left)
    terms = [Counter(re.findall(r"\w+", text)) for text in texts]
    docs = Counter(word for term in terms for word in term)
    vectors = [{k: v * (1. + math.log((1+len(terms))/(1+docs[k]))) for k,v in term.items()} for term in terms]
    norms = [math.sqrt(sum(v*v for v in vector.values())) for vector in vectors]
    maximum = max((sum(v*b.get(k, 0) for k,v in a.items()) / (norms[i]*norms[j])
                   for i,a in enumerate(vectors[:cut]) for j,b in enumerate(vectors[cut:],cut)
                   if norms[i] and norms[j]), default=0.)
    return {"exact": len(set(texts[:cut]) & set(texts[cut:])), "max_tfidf_cosine": maximum}


def validate_disjoint(train, evaluation):
    texts = [normalized(text) for pair in train + evaluation for text in pair]
    if any(not text for text in texts) or len(set(texts)) != len(texts):
        raise ValueError("duplicate or empty synthetic fixture text")
    result = overlap([x for pair in train for x in pair], [x for pair in evaluation for x in pair])
    if result["max_tfidf_cosine"] >= .90:
        raise ValueError("synthetic train/evaluation near overlap")
    if len(train) != PROFILE["max_updates"] * PROFILE["accumulate"] or not evaluation:
        raise ValueError("unexpected synthetic fixture cardinality")
    return result


def check_public_overlap(train, padded_train):
    public = []
    for name,(pin,count,field) in PUBLIC_CORPORA.items():
        path=ROOT/name
        if file_hash(path) != pin:
            raise ValueError("tracked public benchmark checksum mismatch")
        rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(rows) != count or any(not isinstance(row.get(field),str) or not row[field].strip() for row in rows):
            raise ValueError("tracked public benchmark shape mismatch")
        public.extend(row[field] for row in rows)
    result=overlap([text for pair in train+padded_train for text in pair], public)
    if result["exact"] or result["max_tfidf_cosine"] >= .90:
        raise ValueError("tracked public benchmark overlap detected")
    return {"public_prompt_count":len(public),**result,"threshold":.90,"private_overlap":"UNVERIFIED"}

def encode_full_context(tokenizer, pair, filler="context", padded_out=None):
    def conversation(n):
        return [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": pair[0] + (" " + filler) * n},
                {"role": "assistant", "content": pair[1]}]

    lo, hi = 0, PROFILE["context"]
    while lo <= hi:
        n = (lo + hi) // 2
        messages = conversation(n)
        rendered = render_chat(messages)
        if tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False) != rendered:
            raise ValueError("unexpected pinned chat template")
        size = len(tokenizer(rendered, add_special_tokens=False).input_ids)
        if size == PROFILE["context"]:
            ids, labels = encode_assistant_only(tokenizer, messages)
            if len(ids) != PROFILE["context"] or not supervised((ids, labels)):
                raise ValueError("invalid synthetic supervision")
            if padded_out is not None:
                padded_out.append((messages[1]["content"], messages[2]["content"]))
            return ids, labels
        if size < PROFILE["context"]:
            lo = n + 1
        else:
            hi = n - 1
    raise ValueError("cannot construct exact synthetic context; never truncate")


def supervised(example):
    return sum(label != -100 for label in example[1][1:])


def window_weights(window):
    counts = [supervised(example) for example in window]
    if len(counts) != PROFILE["accumulate"] or min(counts) <= 0:
        raise ValueError("incomplete or unsupervised accumulation window")
    return [count / sum(counts) for count in counts]


def validate_config(path=None):
    path = CONFIG if path is None else path
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONFIG_SHA256:
        raise ValueError("experimental config hash mismatch")
    expected = {"schema_version": 1, "profile": PROFILE["lane"], "classification": "EXPERIMENT_ONLY",
        "promotion": "NON_PROMOTABLE", "base_model": BASE_ID, "base_revision": REVISION,
        "quantization": {"load_in_4bit": True, "quant_type": PROFILE["quantization"],
                         "compute_dtype": "fp16", "double_quant": PROFILE["double_quant"]},
        "lora": {"r": PROFILE["rank"], "alpha": PROFILE["alpha"], "dropout": PROFILE["dropout"],
                 "target_modules": PROFILE["target_modules"]}, "seed": PROFILE["seed"],
        "max_length": PROFILE["context"], "micro_batch_size": PROFILE["microbatch"],
        "gradient_accumulation_steps": PROFILE["accumulate"], "max_optimizer_updates": PROFILE["max_updates"],
        "max_wall_seconds": PROFILE["wall_seconds"], "headroom_floor_bytes": PROFILE["headroom_bytes"],
        "learning_rate": PROFILE["lr"], "weight_decay": PROFILE["weight_decay"],
        "clip_grad_norm": PROFILE["gradient_clip"], "deterministic": True, "checkpoint_every_steps": 1,
        "assistant_only_loss": True, "include_closing_tokens": True,
        "attention_implementation": PROFILE["attention"], "output_root": "runs/keye-t4-fp16-pilot",
        "input_mode": "synthetic-only"}
    if canonical(json.loads(raw)) != canonical(expected):
        raise ValueError("experimental config does not match runner contract")
    if (file_hash(LOCK) != LOCK_SHA256 or file_hash(BF16_CONFIG) != BF16_SHA256
            or digest({"files": FILES, "tokenizer_files": TOKENIZER_FILES}) != METADATA_SHA256):
        raise ValueError("reviewed BF16 config, dependencies or model metadata mismatch")
    return CONFIG_SHA256


def validate_scale1024_config(path=None):
    path = SCALE1024_CONFIG if path is None else path
    expected = {"schema_version": 1, "profile": "t4-fp16-synthetic-scale1024",
                "classification": "EXPERIMENT_ONLY", "promotion": "NON_PROMOTABLE",
                "pilot_config_sha256": CONFIG_SHA256, "initial_scale": SCALE1024_INITIAL,
                "max_optimizer_updates": PROFILE["max_updates"],
                "max_wall_seconds": SCALE1024_WALL_SECONDS, "input_mode": "synthetic-only"}
    if file_hash(path) != SCALE1024_SHA256 or canonical(json.loads(path.read_bytes())) != canonical(expected):
        raise ValueError("scale1024 config hash or contract mismatch")
    return SCALE1024_SHA256


def initial_scaler(torch, scale1024=False):
    scaler = (torch.amp.GradScaler("cuda", init_scale=SCALE1024_INITIAL) if scale1024
              else torch.amp.GradScaler("cuda"))
    if not scaler.is_enabled() or (scale1024 and float(scaler.get_scale()) != SCALE1024_INITIAL):
        raise RuntimeError("FP16 loss scaling unavailable or initial scale mismatch")
    return scaler


def validate_scale1024_result(result):
    identity = result.get("identity", {})
    metrics = result.get("metrics", [])
    baseline, final, delta = (result.get(key) for key in ("baseline_eval", "final_eval", "paired_loss_delta"))
    if (result.get("status") != "COMPLETE" or result.get("updates") != PROFILE["max_updates"]
            or identity.get("scale1024_config_sha256") != SCALE1024_SHA256
            or identity.get("initial_scale") != SCALE1024_INITIAL
            or any(result.get(key) != value for key, value in MARKER.items())
            or not isinstance(metrics, list) or len(metrics) != PROFILE["max_updates"]
            or any(not valid_metric(metric) or metric["scale_before"] != SCALE1024_INITIAL
                   or metric["scale_after"] != SCALE1024_INITIAL for metric in metrics)
            or any(not isinstance(values, list) or len(values) != len(fixture()[1])
                   or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
                   for values in (baseline, final, delta))
            or any(v < 0 for v in baseline + final)
            or delta != [b-a for a,b in zip(baseline,final,strict=True)]):
        raise RuntimeError("incomplete or invalid scale1024 result")


def fresh_preflight(run, weights):
    from scripts.t4_fp16_preflight import evaluate
    result = evaluate(SimpleNamespace(weights_dir=str(weights.resolve()), checkpoint_dir=str(run)), root=ROOT)
    identity = result.get("identity", {})
    if (result.get("overall") != "PASS" or result.get("exit_code") != 0
            or result.get("execution_authorized") is not False
            or result.get("classification") != "EXPERIMENT_ONLY" or result.get("promotion") != "NON_PROMOTABLE"
            or identity.get("experiment_config_sha256") != CONFIG_SHA256
            or identity.get("bf16_config_sha256") != BF16_SHA256
            or identity.get("snapshot_metadata_sha256") != METADATA_SHA256
            or identity.get("dependency_lock_sha256") != LOCK_SHA256
            or identity.get("base_model") != BASE_ID or identity.get("base_revision") != REVISION
            or identity.get("precision") != "fp16" or not result.get("checks")
            or any(check.get("status") != "PASS" for check in result["checks"])):
        raise RuntimeError("fresh read-only FP16 preflight did not pass")
    return result


def pinned_versions():
    expected = dict(line.split("==", 1) for line in LOCK.read_text().splitlines()
                    if line.strip() and not line.startswith("#"))
    actual = {key: version(key) for key in (*expected, "numpy")}
    if any(actual[key].split("+", 1)[0] != want for key, want in expected.items()):
        raise RuntimeError("installed training dependency version mismatch")
    return actual


def verified_snapshot(path):
    path = path.resolve(strict=True)
    entries = set(p.name for p in path.iterdir()) if path.is_dir() else set()
    if not set(FILES) <= entries or entries - set(FILES) - {"README.md", ".gitattributes"}:
        raise ValueError("supply a clean local snapshot containing the pinned model files")
    if any(not (path / name).is_file() for name in FILES):
        raise ValueError("snapshot object is not a regular file")
    hashes = {}
    for name,(size,fingerprint) in FILES.items():
        source=path/name
        if source.stat().st_size != size:
            raise ValueError(f"model object size mismatch: {name}")
        sha256=hashlib.sha256()
        blob=hashlib.sha1(usedforsecurity=False)
        blob.update(f"blob {size}\0".encode())
        with source.open("rb") as stream:
            for chunk in iter(lambda:stream.read(1024**2),b""):
                sha256.update(chunk)
                if len(fingerprint)==40:
                    blob.update(chunk)
        if (sha256.hexdigest() if len(fingerprint)==64 else blob.hexdigest()) != fingerprint:
            raise ValueError(f"model object hash mismatch: {name}")
        hashes[name]=sha256.hexdigest()
    return path,hashes


def check_t4(torch):
    if (not torch.cuda.is_available() or not torch.version.cuda or getattr(torch.version, "hip", None)
            or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (7, 5)
            or torch.cuda.get_device_name(0).strip().casefold() not in T4_NAMES
            or "sm_75" not in torch.cuda.get_arch_list()):
        raise RuntimeError("exactly one visible NVIDIA T4 (SM75 CUDA) required")
    return memory(torch)


def memory(torch):
    torch.cuda.synchronize(0)
    free, total = torch.cuda.mem_get_info(0)
    peak_allocated, peak_reserved = torch.cuda.max_memory_allocated(0), torch.cuda.max_memory_reserved(0)
    reserved = torch.cuda.memory_reserved(0)
    if not 0 <= peak_allocated <= peak_reserved <= total or not 0 <= reserved <= peak_reserved or not 0 <= free <= total:
        raise RuntimeError("invalid CUDA memory accounting")
    external = max(0, total - free - reserved)
    if min(free, total - peak_reserved - external) < PROFILE["headroom_bytes"]:
        raise RuntimeError("one-GiB experiment memory headroom breached")
    return {"free_bytes": free, "total_bytes": total, "peak_allocated_bytes": peak_allocated,
            "peak_reserved_bytes": peak_reserved, "other_or_context_bytes": external}


def finite(torch, tensor):
    flat = tensor.detach().reshape(-1)
    return all(bool(torch.isfinite(chunk).all().item()) for chunk in flat.split(1024 ** 2))


def gradient_statistics(torch, params, deadline):
    if not 0 < len(params) <= DIAGNOSTIC_MAX_PARAMETERS or not 0 < sum(p.numel() for p in params) <= DIAGNOSTIC_MAX_ELEMENTS:
        raise RuntimeError("diagnostic gradient size limit exceeded")
    rows = []
    for index, param in enumerate(params):
        deadline()
        grad = param.grad
        elements = int(param.numel())
        row = {"parameter_index": index, "elements": elements, "missing": grad is None,
               "finite_elements": 0, "nan_elements": 0, "inf_elements": 0, "zero_elements": 0,
               "max_abs_finite": None}
        if grad is not None:
            if grad.numel() != elements:
                raise RuntimeError("diagnostic gradient size mismatch")
            for chunk in grad.detach().reshape(-1).split(1024 ** 2):
                deadline()
                mask = torch.isfinite(chunk)
                count = int(mask.sum().item())
                row["finite_elements"] += count
                row["nan_elements"] += int(torch.isnan(chunk).sum().item())
                row["inf_elements"] += int(torch.isinf(chunk).sum().item())
                row["zero_elements"] += int((chunk == 0).sum().item())
                if count:
                    maximum = float(torch.where(mask, chunk.abs(), 0).max().item())
                    if not math.isfinite(maximum):
                        raise RuntimeError("diagnostic finite maximum invalid")
                    row["max_abs_finite"] = max(row["max_abs_finite"] or 0., maximum)
            if sum(row[k] for k in ("finite_elements", "nan_elements", "inf_elements")) != elements:
                raise RuntimeError("diagnostic gradient counts inconsistent")
        rows.append(row)
    totals = {key: sum(row[key] for row in rows) for key in
              ("elements", "finite_elements", "nan_elements", "inf_elements", "zero_elements")}
    totals["missing_parameters"] = sum(row["missing"] for row in rows)
    totals["missing_elements"] = sum(row["elements"] for row in rows if row["missing"])
    nonfinite = totals["nan_elements"] + totals["inf_elements"]
    missing = totals["missing_parameters"] > 0
    classification = ("MIXED" if missing and nonfinite else "MISSING" if missing else
                      "NONFINITE" if nonfinite else "FINITE")
    return {"classification": classification, "totals": totals, "parameters": rows}


def effective_update(torch, optimizer, scaler, params, window, loss_fn, deadline, budget_check, backend_context,
                     expected_updates, diagnostic=None):
    with backend_context():
        return _effective_update(torch, optimizer, scaler, params, window, loss_fn, deadline, budget_check,
                                 expected_updates, diagnostic)


def _effective_update(torch, optimizer, scaler, params, window, loss_fn, deadline, budget_check,
                      expected_updates, diagnostic=None):
    optimizer.zero_grad(set_to_none=True)
    weighted = 0.
    scale = float(scaler.get_scale())
    if not math.isfinite(scale) or scale <= 0:
        raise RuntimeError("invalid loss scale")
    microbatches = []
    for example, weight in zip(window, window_weights(window), strict=True):
        deadline()
        loss = loss_fn(example)
        value = float(loss.detach().item())
        if not math.isfinite(value) or value < 0 or float(scaler.get_scale()) != scale:
            raise RuntimeError("nonfinite loss or changed microbatch scale")
        scaler.scale(loss * weight).backward()
        weighted += weight * value
        if diagnostic is not None:
            microbatches.append({"supervised_tokens": supervised(example), "weight": weight, "loss": value})
        budget_check()
    if diagnostic is not None:
        scaled = gradient_statistics(torch, params, deadline)
        budget_check()
    scaler.unscale_(optimizer)
    guard_failed = any(p.grad is None or not finite(torch, p.grad) for p in params)
    if diagnostic is not None:
        unscaled = gradient_statistics(torch, params, deadline)
        if guard_failed != (unscaled["classification"] != "FINITE"):
            raise RuntimeError("diagnostic counts disagree with original gradient guard")
        diagnostic({**MARKER, "schema_version": 1, "stage": "PRE_OPTIMIZER_STEP",
                    "attempted_window": expected_updates, "completed_updates_before_window": expected_updates-1,
                    "scale": scale, "weighted_loss": weighted, "microbatches": microbatches,
                    "scaled": scaled, "unscaled": unscaled, "gradient_guard_failed": guard_failed})
        deadline()
        budget_check()
    if guard_failed:
        raise RuntimeError("missing or nonfinite unscaled gradient")
    torch.nn.utils.clip_grad_norm_(params, PROFILE["gradient_clip"], error_if_nonfinite=True)
    calls = []
    hook = optimizer.register_step_post_hook(lambda *_: calls.append(1))
    try:
        deadline()
        scaler.step(optimizer)
        scaler.update()
    finally:
        hook.remove()
    after = float(scaler.get_scale())
    if len(calls) != 1 or not math.isfinite(after) or after < scale:
        raise RuntimeError("skipped, repeated or overflowing optimizer update")
    check_optimizer_state(torch, optimizer, params, expected_updates)
    budget_check()
    deadline()
    return {"loss": weighted, "scale_before": scale, "scale_after": after, "optimizer_updates": 1}


def check_optimizer_state(torch, optimizer, params, expected_updates):
    for p in params:
        if not finite(torch, p):
            raise RuntimeError("nonfinite trainable weight")
        state = optimizer.state[p]
        if any(state[name].dtype != torch.float32 or state[name].shape != p.shape
               or not finite(torch, state[name]) for name in ("exp_avg", "exp_avg_sq")):
            raise RuntimeError("invalid FP32 AdamW moments")
        step=state["step"]
        if step.numel()!=1 or not finite(torch,step) or float(step.item()) != expected_updates:
            raise RuntimeError("AdamW step state and successful-update cursor mismatch")


def file_manifest(path):
    files = {}
    for child in sorted(path.rglob("*")):
        if child.is_symlink():
            raise ValueError("symlink in checkpoint")
        if child.is_file() and child != path / "checkpoint.json":
            files[child.relative_to(path).as_posix()] = file_hash(child)
    required = {"adapter/adapter_config.json", "adapter/adapter_model.safetensors",
                "adapter/EXPERIMENT_ONLY.json", "state.pt"}
    if not required <= files.keys() or files.keys() - (required | {"adapter/README.md"}):
        raise ValueError("unexpected or missing checkpoint files")
    return files


def valid_metric(metric):
    count=PROFILE["accumulate"]*PROFILE["context"]
    keys=("loss","scale_before","scale_after","elapsed_seconds","tokens_per_second")
    if (not isinstance(metric,dict) or any(type(metric.get(k)) not in (int,float) or not math.isfinite(metric[k]) for k in keys)
            or type(metric.get("optimizer_updates")) is not int or metric["optimizer_updates"] != 1
            or metric["loss"] < 0 or metric["scale_before"] <= 0 or metric["scale_after"] < metric["scale_before"]
            or metric["elapsed_seconds"] <= 0 or metric["tokens_per_second"] <= 0
            or metric.get("input_tokens") != count
            or not math.isclose(metric["tokens_per_second"],count/metric["elapsed_seconds"],rel_tol=1e-12)):
        return False
    memory=metric.get("memory")
    keys=("free_bytes","total_bytes","peak_allocated_bytes","peak_reserved_bytes","other_or_context_bytes")
    if not isinstance(memory,dict) or set(memory)!=set(keys) or any(type(memory[k]) is not int for k in keys):
        return False
    free,total,allocated,reserved,other=(memory[k] for k in keys)
    return (0<=allocated<=reserved<=total and 0<=free<=total and 0<=other<=total
            and min(free,total-reserved-other)>=PROFILE["headroom_bytes"])


def checkpoint_metadata(path, identity):
    if path.is_symlink() or not path.is_dir() or (path/"checkpoint.json").is_symlink():
        raise ValueError("checkpoint path is not a regular directory")
    files = file_manifest(path)
    record = json.loads((path / "checkpoint.json").read_bytes())
    step = record.get("updates")
    if (record.get("identity") != identity or record.get("files") != files
            or type(step) is not int or not 1 <= step <= PROFILE["max_updates"]
            or path.name != f"checkpoint-{step}" or record.get("cursor") != step*PROFILE["accumulate"]
            or len(record.get("metrics", [])) != step
            or any(not valid_metric(m) for m in record["metrics"])
            or len(record.get("baseline_eval", [])) != len(fixture()[1])
            or any(type(v) not in (int,float) or not math.isfinite(v) or v < 0 for v in record["baseline_eval"])
            or json.loads((path / "adapter/EXPERIMENT_ONLY.json").read_bytes()) != MARKER):
        raise ValueError("checkpoint identity, cursor, metrics or checksum mismatch")
    return record


def save_checkpoint(run, model, optimizer, scaler, torch, np, identity, metrics, baseline):
    step = len(metrics)
    target = run / f"checkpoint-{step}"
    staged = Path(tempfile.mkdtemp(prefix=f".checkpoint-{step}.partial-", dir=run))
    try:
        if target.exists():
            raise FileExistsError("checkpoint already exists")
        model.save_pretrained(staged / "adapter", safe_serialization=True)
        atomic_json(staged / "adapter/EXPERIMENT_ONLY.json", MARKER)
        ns = np.random.get_state()
        torch.save({"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "python_rng": random.getstate(), "numpy_rng": (ns[0], ns[1].tolist(), *ns[2:]),
                    "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()},
                   staged / "state.pt")
        record = {"identity": identity, "updates": step, "cursor": step*PROFILE["accumulate"],
                  "metrics": metrics, "baseline_eval": baseline,
                  "files": file_manifest(staged)}
        atomic_json(staged / "checkpoint.json", record)
        os.rename(staged, target)
    finally:
        if staged.exists():
            shutil.rmtree(staged)


def restore_state(path, optimizer, scaler, torch, np):
    state = torch.load(path / "state.pt", map_location="cpu", weights_only=True)
    scale = state.get("scaler")
    if not isinstance(scale, dict) or set(scale) != {"scale", "growth_factor", "backoff_factor", "growth_interval", "_growth_tracker"}:
        raise ValueError("missing FP16 scaler state")
    if (any(type(scale[key]) not in (int,float) or not math.isfinite(scale[key])
            for key in ("scale", "growth_factor", "backoff_factor"))
            or scale["scale"] <= 0 or scale["growth_factor"] <= 1 or not 0 < scale["backoff_factor"] < 1
            or type(scale["growth_interval"]) is not int or scale["growth_interval"] < 1
            or type(scale["_growth_tracker"]) is not int or scale["_growth_tracker"] < 0):
        raise ValueError("invalid FP16 scaler state")
    if state["optimizer"]["param_groups"] != optimizer.state_dict()["param_groups"]:
        raise ValueError("optimizer group configuration mismatch")
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(scale)
    if not math.isfinite(float(scaler.get_scale())) or scaler.get_scale() != scale["scale"]:
        raise ValueError("invalid restored scaler state")
    random.setstate(state["python_rng"])
    ns = state["numpy_rng"]
    np.random.set_state((ns[0], np.array(ns[1], dtype=np.uint32), *ns[2:]))
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])


def validate_lora(config):
    unsupported = ("use_rslora", "use_dora", "use_qalora", "fan_in_fan_out", "lora_bias", "modules_to_save",
                   "rank_pattern", "alpha_pattern", "layers_to_transform", "layers_pattern", "loftq_config",
                   "eva_config", "corda_config", "target_parameters", "exclude_modules", "auto_mapping")
    if any(getattr(config, name, None) for name in unsupported):
        raise RuntimeError("unsupported LoRA architecture override")
    if getattr(config,"peft_type","LORA") != "LORA" or getattr(config,"init_lora_weights",True) is not True:
        raise RuntimeError("unsupported LoRA type or initialization")
    if (config.r != PROFILE["rank"] or config.lora_alpha != PROFILE["alpha"]
            or config.lora_dropout != PROFILE["dropout"] or set(config.target_modules) != set(PROFILE["target_modules"])
            or config.bias != "none" or config.task_type != "CAUSAL_LM"
            or config.base_model_name_or_path != BASE_ID
            or config.revision != REVISION):
        raise RuntimeError("LoRA architecture or base identity mismatch")


def load_local_base(model_class, weights, quant, dtype):
    base = model_class.from_pretrained(str(weights), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, quantization_config=quant, torch_dtype=dtype, use_kernels=False,
        device_map={"": 0}, attn_implementation=PROFILE["attention"])
    if getattr(base, "use_kernels", None) is not False:
        raise RuntimeError("optional hub kernels must stay disabled for the offline pilot")
    return base


def _worker(run, weights, started, remaining, pause_after, resume_path, diagnose_gradients=False, probe_scales=False, scale1024=False):
    try:
        _run(run, weights, started, remaining, pause_after, resume_path, diagnose_gradients, probe_scales, scale1024)
    except BaseException as exc:
        atomic_json(run / "failure.json", {**MARKER, "status": "FAILED", "error": str(exc)[:1000]})
        raise


def _run(run, weights, started, remaining, pause_after, resume_path, diagnose_gradients=False, probe_scales=False, scale1024=False):
    beginning = time.monotonic()
    def deadline():
        if time.monotonic() - beginning >= remaining:
            raise RuntimeError("pilot wall-time budget exhausted")

    def prohibit_network(event, _args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.gethostbyname",
                     "socket.gethostbyname_ex", "socket.gethostbyaddr", "socket.getnameinfo"}:
            raise RuntimeError("network disabled for synthetic pilot")

    sys.addaudithook(prohibit_network)
    config_hash = validate_config()
    if scale1024:
        if resume_path is not None or probe_scales or diagnose_gradients or pause_after != PROFILE["max_updates"]:
            raise RuntimeError("invalid scale1024 execution mode")
        validate_scale1024_config()
    preflight = fresh_preflight(run, weights)
    deadline()
    versions = pinned_versions()
    weights, model_hashes = verified_snapshot(weights)
    deadline()
    import numpy as np
    import torch
    import bitsandbytes as bnb
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from torch.nn.attention import sdpa_kernel, SDPBackend

    if not hasattr(torch.amp, "GradScaler"):
        raise RuntimeError("compatible CUDA AMP APIs unavailable")
    hardware = check_t4(torch)
    random.seed(PROFILE["seed"]); np.random.seed(PROFILE["seed"]); torch.manual_seed(PROFILE["seed"])
    torch.cuda.manual_seed_all(PROFILE["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    train, evaluation = fixture()
    raw_disjoint=validate_disjoint(train, evaluation)
    tokenizer = AutoTokenizer.from_pretrained(str(weights), local_files_only=True, trust_remote_code=False, use_fast=True)
    padded_train, padded_eval = [], []
    encoded = [encode_full_context(tokenizer, pair, "context", padded_train) for pair in train]
    eval_encoded = [encode_full_context(tokenizer, pair, "observation", padded_eval) for pair in evaluation]
    padded_disjoint=validate_disjoint(padded_train, padded_eval)
    public_overlap=check_public_overlap(train,padded_train)
    order = list(range(len(encoded)))
    random.Random(PROFILE["seed"]).shuffle(order)
    identity = {**MARKER, "run_id": run.name, "started_at": started, "profile_sha256": digest(PROFILE),
                "config_sha256": config_hash, "trainer_sha256": file_hash(__file__), "loss_mask_sha256": file_hash(ROOT/"training/loss_mask.py"),
                "dependency_lock_sha256": file_hash(LOCK), "model_hashes": model_hashes, "versions": versions,
                "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0),
                "driver_version": preflight["hardware"]["driver_version"], "preflight_identity": preflight["identity"],
                "preflight_sha256": file_hash(ROOT/"scripts/t4_fp16_preflight.py"),
                "device_total_bytes": hardware["total_bytes"], "train_sha256": digest(train),
                "eval_sha256": digest(evaluation), "padded_train_sha256": digest(padded_train),
                "padded_eval_sha256": digest(padded_eval), "encoded_sha256": digest([encoded, eval_encoded]),
                "public_corpus_pins":{name:list(pin) for name,pin in PUBLIC_CORPORA.items()},"overlap": {"raw":raw_disjoint,"padded":padded_disjoint,"public":public_overlap},
                "order_sha256": digest(order)}
    if diagnose_gradients:
        identity["diagnose_gradients"] = True
    if probe_scales:
        from training import t4_fp16_scale_probe as scale_probe
        identity["scale_probe_config_sha256"] = scale_probe.validate_config()
        identity["scale_probe_runner_sha256"] = file_hash(scale_probe.__file__)
    if scale1024:
        identity["scale1024_config_sha256"] = validate_scale1024_config()
        identity["initial_scale"] = SCALE1024_INITIAL
    cursor = checkpoint_metadata(resume_path, identity) if resume_path else None
    if cursor:
        for step in range(1, cursor["updates"]):
            prior = checkpoint_metadata(run/f"checkpoint-{step}", identity)
            if prior["metrics"] != cursor["metrics"][:step] or prior["baseline_eval"] != cursor["baseline_eval"]:
                raise ValueError("inconsistent predecessor checkpoint")
        validate_lora(SimpleNamespace(**json.loads((resume_path/"adapter/adapter_config.json").read_bytes())))
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    torch.cuda.reset_peak_memory_stats(0)
    base = load_local_base(AutoModelForCausalLM, weights, quant, torch.float16)
    if not getattr(base, "is_loaded_in_4bit", False) or base.config._attn_implementation != PROFILE["attention"]:
        raise RuntimeError("unexpected quantization or attention backend")
    quantized = [module for module in base.modules() if isinstance(module, bnb.nn.Linear4bit)]
    if not quantized or any(module.compute_dtype != torch.float16
            or module.weight.quant_state is None or module.weight.quant_state.quant_type != "nf4"
            or not module.weight.quant_state.nested for module in quantized):
        raise RuntimeError("NF4 double-quant/FP16 compute contract not established")
    for module in quantized:
        state = module.weight.quant_state
        if state.state2 is None or not all(finite(torch,tensor) for tensor in
                (state.absmax,state.code,state.state2.absmax,state.state2.code,state.offset)):
            raise RuntimeError("nonfinite or missing nested NF4 quantization state")
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    model = (PeftModel.from_pretrained(base, str(resume_path/"adapter"), is_trainable=True, autocast_adapter_dtype=True, local_files_only=True)
             if resume_path else get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=PROFILE["rank"], lora_alpha=PROFILE["alpha"],
                                lora_dropout=PROFILE["dropout"], target_modules=PROFILE["target_modules"], bias="none"),
                                autocast_adapter_dtype=True))
    model.peft_config["default"].base_model_name_or_path = BASE_ID
    model.peft_config["default"].revision = REVISION
    validate_lora(model.peft_config["default"])
    params = []
    for name, param in model.named_parameters():
        if not param.is_cuda or param.device.index != 0:
            raise RuntimeError("CPU/off-device parameter detected")
        if param.requires_grad:
            if not any(f".{target}.lora_" in name for target in PROFILE["target_modules"]) or param.dtype != torch.float32:
                raise RuntimeError("unexpected trainable parameter or non-FP32 LoRA")
            params.append(param)
        if param.is_floating_point() and not finite(torch, param):
            raise RuntimeError("nonfinite parameter at load")
    if not params:
        raise RuntimeError("no trainable LoRA parameters")
    model.peft_config["default"].base_model_name_or_path = BASE_ID
    model.peft_config["default"].revision = REVISION
    optimizer = torch.optim.AdamW(params, lr=PROFILE["lr"], weight_decay=PROFILE["weight_decay"], fused=False)
    scaler = initial_scaler(torch, scale1024)
    memory(torch)

    def loss_fn(example):
        ids, labels = (torch.tensor([part], device="cuda:0") for part in example)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            output = model(input_ids=ids, labels=labels, attention_mask=torch.ones_like(ids), use_cache=False)
        if not finite(torch, output.logits) or not finite(torch, output.loss):
            raise RuntimeError("nonfinite model logits or loss")
        return output.loss.float()

    def evaluate():
        model.eval()
        result = []
        with sdpa_kernel(SDPBackend.MATH), torch.no_grad():
            for example in eval_encoded:
                deadline()
                value = float(loss_fn(example).item())
                if not math.isfinite(value) or value < 0:
                    raise RuntimeError("nonfinite synthetic evaluation loss")
                result.append(value)
                memory(torch)
        model.train()
        return result

    if cursor:
        restore_state(resume_path, optimizer, scaler, torch, np)
        check_optimizer_state(torch, optimizer, params, cursor["updates"])
        metrics, baseline = cursor["metrics"], cursor["baseline_eval"]
    else:
        metrics, baseline = [], evaluate()
    model.train()
    for step in range(len(metrics), pause_after):
        offset = step*PROFILE["accumulate"]
        indices = order[offset:offset+PROFILE["accumulate"]]
        window = [encoded[i] for i in indices]
        step_started = time.monotonic()

        def record_diagnostic(stats):
            target = run / f"gradient-window-{step+1}.json"
            if target.exists() or target.is_symlink():
                raise FileExistsError("diagnostic window already recorded")
            atomic_json(target, {**stats, "run_id": run.name, "trainer_sha256": identity["trainer_sha256"],
                                 "config_sha256": config_hash, "order_sha256": identity["order_sha256"],
                                 "fixture_indices": indices, "memory": memory(torch),
                                 "elapsed_seconds": time.monotonic()-step_started})

        metric = effective_update(torch, optimizer, scaler, params, window, loss_fn, deadline,
                                  lambda: memory(torch), lambda: sdpa_kernel(SDPBackend.MATH), step+1,
                                  record_diagnostic if diagnose_gradients else None)
        elapsed = time.monotonic() - step_started
        metric.update({"memory": memory(torch), "input_tokens": sum(len(e[0]) for e in window),
                       "elapsed_seconds": elapsed, "tokens_per_second": sum(len(e[0]) for e in window) / elapsed})
        if scale1024 and (metric["scale_before"] != SCALE1024_INITIAL or metric["scale_after"] != SCALE1024_INITIAL):
            raise RuntimeError("scale1024 changed during optimizer window")
        if not valid_metric(metric):
            raise RuntimeError("optimizer window metric failed validation")
        metrics.append(metric)
        save_checkpoint(run, model, optimizer, scaler, torch, np, identity, metrics, baseline)
        deadline()
    if probe_scales:
        scale_probe.execute_probe(run, torch, np, optimizer, params, model, identity, encoded, order,
                                  loss_fn, deadline, lambda: memory(torch), lambda: sdpa_kernel(SDPBackend.MATH))
        return
    completed = len(metrics) == PROFILE["max_updates"]
    result = evaluate() if completed else None
    deadline()
    atomic_json(run/"result.json", {**MARKER, "status": "COMPLETE" if completed else "PAUSED",
                "identity": identity, "profile": PROFILE, "updates": len(metrics), "metrics": metrics,
                "baseline_eval": baseline, "final_eval": result,
                "paired_loss_delta": [b-a for a,b in zip(baseline,result,strict=True)] if result is not None else None,
                "elapsed_wall_seconds": time.time()-started,
                "adapter_sha256": file_hash(run/f"checkpoint-{len(metrics)}/adapter/adapter_model.safetensors"),
                "resume_equivalence": "UNVERIFIED; compare independently authorized uninterrupted and paused/resumed runs at equal updates and pinned identities; no promotion",
                "evidence": "synthetic numerical pilot only; not release or human review evidence"})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--acknowledge")
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--pause-after", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--diagnose-gradients", action="store_true",
                        help="record bounded synthetic gradient aggregates before each optimizer step; fresh three-window run only")
    parser.add_argument("--probe-scales", action="store_true", help="fresh separately pinned synthetic scale probe; no third optimizer step")
    parser.add_argument("--scale1024", action="store_true", help="separately pinned fresh three-update synthetic pilot")
    args = parser.parse_args(argv)
    if args.scale1024 and (not args.execute or args.resume or args.probe_scales or args.diagnose_gradients
                           or args.pause_after != PROFILE["max_updates"]):
        parser.error("scale1024 requires explicit fresh three-update execution, no resume or other experimental mode")
    if args.probe_scales and (not args.execute or args.resume or args.diagnose_gradients
                              or args.pause_after != PROFILE["max_updates"]):
        parser.error("scale probe requires explicit fresh execution with no resume, pause or diagnostic options")
    if args.diagnose_gradients and (not args.execute or args.resume or args.pause_after != PROFILE["max_updates"]):
        parser.error("gradient diagnostics require an explicitly authorized fresh three-window execution")
    if not args.execute:
        validate_config()
        print(json.dumps({**MARKER, "status": "NOT_EXECUTED", "profile": PROFILE}))
        return 0
    if (args.acknowledge != ACK or not args.weights_dir or not args.run_id
            or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", args.run_id)
            or not re.fullmatch(r"\d+", os.environ.get("CUDA_VISIBLE_DEVICES", ""))):
        parser.error("execute requires explicit free-host synthetic acknowledgement, a local snapshot, run ID and exactly one CUDA_VISIBLE_DEVICES index")
    validate_config()
    if args.scale1024:
        validate_scale1024_config()
        run = SCALE1024_ROOT / args.run_id
    elif args.probe_scales:
        from training import t4_fp16_scale_probe as scale_probe
        scale_probe.validate_config()
        args.pause_after = scale_probe.CHECKPOINT_UPDATES
        run = scale_probe.RUN_ROOT / args.run_id
    else:
        run = RUN_ROOT / args.run_id
    if run.resolve() != run:
        parser.error("symlinked run path refused")
    old_umask = os.umask(0o077)
    try:
        return execute(args, run, parser)
    finally:
        os.umask(old_umask)


def stop_worker(process):
    process.kill()
    process.join(5.)
    if process.is_alive():
        raise RuntimeError("worker kill requested; OS/driver termination did not confirm within five seconds")


def execute(args, run, parser):
    if args.resume:
        if not run.is_dir() or (run/"failure.json").exists() or (run/"run.json").is_symlink():
            parser.error("no safely resumable experiment")
    else:
        run.mkdir(mode=0o700, parents=True, exist_ok=False)
    lock = run/".lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    process = None
    run_marker = {**MARKER, **({"diagnose_gradients": True} if args.diagnose_gradients else {}),
                  **({"probe_scales": True} if args.probe_scales else {}),
                  **({"scale1024": True} if args.scale1024 else {})}
    try:
        if args.resume:
            state = json.loads((run/"run.json").read_bytes())
            if state.get("diagnose_gradients") or state.get("probe_scales") or state.get("scale1024"):
                raise ValueError("diagnostic runs are never resumable")
            if state["status"] not in {"PAUSED", "INTERRUPTED"}:
                raise ValueError("run not paused or safely interrupted")
            checkpoints = sorted(p for p in run.iterdir() if re.fullmatch(r"checkpoint-[1-3]", p.name))
            if (not checkpoints or [p.name for p in checkpoints] != [f"checkpoint-{i}" for i in range(1,len(checkpoints)+1)]
                    or any(p.name.startswith(".checkpoint-") or p.is_symlink() for p in run.iterdir())):
                raise ValueError("no complete checkpoint or partial checkpoint requires review")
            resume_path = checkpoints[-1]
            if int(resume_path.name[-1]) >= args.pause_after:
                raise ValueError("pause target must advance checkpoint cursor")
            started = state["started_at"]
        else:
            resume_path, started = None, time.time()
        if args.scale1024:
            wall_seconds = SCALE1024_WALL_SECONDS
        elif args.probe_scales:
            from training import t4_fp16_scale_probe as scale_probe
            wall_seconds = scale_probe.WALL_SECONDS
        else:
            wall_seconds = PROFILE["wall_seconds"]
        remaining = wall_seconds - (time.time() - started)
        if not 0 < remaining <= wall_seconds:
            raise RuntimeError("pilot wall-time budget exhausted or clock invalid")
        os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                           "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                           "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONHASHSEED": str(PROFILE["seed"])})
        atomic_json(run/"run.json", {**run_marker, "started_at": started, "status": "RUNNING"})
        process = multiprocessing.get_context("spawn").Process(target=_worker,
                  args=(run, args.weights_dir, started, remaining, args.pause_after, resume_path,
                        args.diagnose_gradients, args.probe_scales, args.scale1024))
        watchdog_started = time.monotonic()
        try:
            process.start()
            process.join(max(0., remaining - (time.monotonic() - watchdog_started)))
            if process.is_alive():
                stop_worker(process)
                raise RuntimeError("pilot watchdog stopped execution at wall-time limit")
            if process.exitcode != 0:
                raise RuntimeError("pilot worker failed; inspect local failure record")
            result = json.loads((run/"result.json").read_bytes())
            valid_status = {"PROBE_RECORDED"} if args.probe_scales else {"COMPLETE", "PAUSED"}
            if (result["updates"] != args.pause_after or result["status"] not in valid_status
                    or (args.probe_scales and (result.get("probe_optimizer_updates") != 0
                        or result.get("scale_probe_config_sha256") != scale_probe.CONFIG_SHA256
                        or result.get("probe_order") != list(scale_probe.ORDER)
                        or any(result.get(key) != value for key, value in MARKER.items())))):
                raise RuntimeError("worker did not produce current completion record")
            if args.scale1024:
                validate_scale1024_result(result)
                for step in range(1, PROFILE["max_updates"]+1):
                    if time.time()-started >= SCALE1024_WALL_SECONDS:
                        raise RuntimeError("scale1024 verification deadline exhausted")
                    checkpoint = checkpoint_metadata(run/f"checkpoint-{step}", result["identity"])
                    if (checkpoint["metrics"] != result["metrics"][:step]
                            or checkpoint["baseline_eval"] != result["baseline_eval"]):
                        raise RuntimeError("scale1024 checkpoint lineage mismatch")
                if checkpoint["files"]["adapter/adapter_model.safetensors"] != result.get("adapter_sha256"):
                    raise RuntimeError("scale1024 final adapter hash mismatch")
                if time.time()-started >= SCALE1024_WALL_SECONDS:
                    raise RuntimeError("scale1024 verification deadline exhausted")
            atomic_json(run/"run.json", {**run_marker, "started_at": started, "status": result["status"]})
            print(json.dumps({**MARKER, "status": result["status"], "updates": result["updates"], "run": str(run)}))
            return 0
        except KeyboardInterrupt:
            if process.is_alive():
                try:
                    stop_worker(process)
                except RuntimeError as exc:
                    atomic_json(run/"run.json", {**run_marker, "started_at": started, "status": "FAILED", "error": str(exc)})
                    return 1
            atomic_json(run/"run.json", {**run_marker, "started_at": started, "status": "INTERRUPTED"})
            return 130
        except Exception as exc:
            atomic_json(run/"run.json", {**run_marker, "started_at": started, "status": "FAILED", "error": str(exc)})
            return 1
    finally:
        lock.unlink()


if __name__ == "__main__":
    sys.exit(main())
