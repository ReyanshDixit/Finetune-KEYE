"""Independent paired generation on held-out conversations; no model promotion."""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from train_qwen3_4b import check_row, BASE_ID, REVISION, FILES, SPECIAL, read_splits, verify_files, sha256


def verify_adapter(run, training_report, data_hashes, prompt_hash):
    if (training_report["base"] != BASE_ID or training_report["revision"] != REVISION
            or training_report["data_sha256"] != data_hashes
            or training_report["system_prompt_sha256"] != prompt_hash
            or training_report["decision"] != "NOT PROMOTED"
            or training_report["holdout_used_for_training"] is not False):
        raise ValueError("Training provenance mismatch")
    adapter = run / "adapter"
    required = {"adapter_config.json", "adapter_model.safetensors"}
    hashes = training_report["adapter_files_sha256"]
    if not required.issubset(hashes):
        raise ValueError("Missing adapter identity")
    allowed = required | {"README.md"}
    if set(hashes) != {p.name for p in adapter.iterdir()} or not set(hashes).issubset(allowed):
        raise ValueError("Unexpected adapter files")
    for name in hashes:
        if sha256(adapter / name) != hashes[name]:
            raise ValueError(f"Adapter integrity mismatch: {name}")
    config = json.loads((adapter / "adapter_config.json").read_text())
    if config["base_model_name_or_path"] != BASE_ID or config["revision"] != REVISION:
        raise ValueError("Wrong adapter parent")
    return adapter


def select_rows(rows, per_language):
    selected = []
    counts = Counter()
    for row in rows:
        lang = row["language"]
        if per_language is None or counts[lang] < per_language:
            selected.append(row)
            counts[lang] += 1
    return selected


def summarize(records, key="language"):
    by_language = defaultdict(list)
    for record in records:
        for side, outputs in record["variants"].items():
            by_language[(record[key], side)].extend(outputs)
    summary = {}
    for (lang, side), outputs in by_language.items():
        timings = sorted(t["seconds"] for t in outputs if "seconds" in t)
        reasons = Counter(t["finish_reason"] for t in outputs)
        summary.setdefault(lang, {})[side] = {
            "turns": len(outputs), "finish_reasons": dict(reasons),
            "tokens_per_second": sum(t.get("output_tokens", 0) for t in outputs) / sum(timings) if sum(timings) else None,
            "p50_seconds": statistics.median(timings) if timings else None,
            "p95_seconds": timings[math.ceil(.95 * len(timings)) - 1] if timings else None,
        }
    return summary


def comparison_inputs(data, archive, pilot):
    import sys
    from train_qwen3_4b import DEFAULT_CONFIG, configured_weights

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
    from keye_snapshot import FROZEN, reviewed

    if not configured_weights(data, DEFAULT_CONFIG) or json.loads(
            (data / "manifest.json").read_bytes())["dataset"] not in {"keye-conversations-v2-private", "keye-conversations-v3-private"}:
        raise ValueError("A reviewed private KEYE snapshot is required")
    path = pilot / "training-report.json"
    if sha256(path) != "d85d387b6186931e214323a0e5d5d0a7378b8b39a71f5f7dfd5b08d5cb1825a8":
        raise ValueError("Unexpected pilot report")
    report = json.loads(path.read_bytes())
    folder = pilot / "adapter"
    expected = {"adapter_model.safetensors", "adapter_config.json"}
    if {p.name for p in folder.iterdir()} != expected:
        raise ValueError("Isolate the original adapter tensors and configuration")
    for name in expected:
        if sha256(folder / name) != report["adapter_files_sha256"][name]:
            raise ValueError("Pilot artifact checksum mismatch")
    if (report["base"] != BASE_ID or report["revision"] != REVISION
            or report["data_sha256"]["holdout"] != FROZEN or report["holdout_used_for_training"] is not False):
        raise ValueError("Unexpected pilot parent or evaluation split")
    held = [row for split, row in reviewed(archive) if split == "holdout"]
    if len(held) != 756:
        raise ValueError("Incomplete frozen evaluation")
    return held, FROZEN, folder, report


def comparison_order(index, compare):
    sides = ("base", "pilot", "tuned") if compare else ("base", "tuned")
    offset = index % len(sides)
    return sides[offset:] + sides[:offset]


def evaluate(args):
    import hashlib
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from train_qwen3_4b import dataset_prompt
    SYSTEM_PROMPT = dataset_prompt(args.data)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable; no CPU/paid fallback")
    rows, data_hashes = read_splits(args.data)
    report = json.loads((args.run / "training-report.json").read_text())
    prompt_hash = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()
    adapter = verify_adapter(args.run, report, data_hashes, prompt_hash)
    holdout_hash = data_hashes["holdout"]
    compare = getattr(args, "pilot", None) is not None
    provenance = {}
    if compare:
        rows["holdout"], holdout_hash, pilot_folder, pilot_report = comparison_inputs(
            args.data, args.pilot_archive, args.pilot)
        if report["base_files_sha256"] != pilot_report["base_files_sha256"]:
            raise ValueError("Pilot and candidate parents differ")
        provenance = {"pilot_adapter_sha256": sha256(pilot_folder / "adapter_model.safetensors"),
                      "pilot_report_sha256": sha256(args.pilot / "training-report.json")}
    snapshot = Path(snapshot_download(BASE_ID, revision=REVISION, allow_patterns=list(FILES),
                                      cache_dir=args.cache, token=False, local_files_only=args.offline))
    base_hashes = verify_files(snapshot, FILES)
    if base_hashes != report["base_files_sha256"]:
        raise ValueError("Checkpoint does not match training base hashes")
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False,
                                        use_fast=True)
    if report["compute_dtype"] not in {"torch.bfloat16", "torch.float16"}:
        raise ValueError("Unexpected training compute dtype")
    dtype = torch.bfloat16 if report["compute_dtype"] == "torch.bfloat16" else torch.float16
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Evaluation device lacks training compute dtype")
    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    base = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
        trust_remote_code=False, use_safetensors=True, quantization_config=config,
        torch_dtype=dtype, device_map={"": 0}, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False,
                                     local_files_only=True, use_safetensors=True)
    if compare:
        model.load_adapter(str(pilot_folder), adapter_name="pilot", is_trainable=False,
                           local_files_only=True, use_safetensors=True)
    model.eval()

    @torch.inference_mode()
    def generate(history):
        rendered = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
        inputs = tok(rendered, add_special_tokens=False, return_tensors="pt").to("cuda:0")
        if inputs.input_ids.shape[1] + args.max_new_tokens > args.context:
            return {"finish_reason": "context_budget", "answer": None}
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens,
                                pad_token_id=tok.eos_token_id, use_cache=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        ids = result[0, inputs.input_ids.shape[1]:].tolist()
        ended = bool(ids and ids[-1] == tok.eos_token_id)
        answer_ids = ids[:-1] if ended else ids
        raw = tok.decode(answer_ids, skip_special_tokens=False)
        invalid = SPECIAL.search(raw) or any(t in tok.all_special_ids for t in answer_ids)
        return {"finish_reason": "invalid_control_marker" if invalid else ("stop" if ended else "length"),
                "answer": None if invalid else raw, "raw_answer": raw,
                "input_tokens": inputs.input_ids.shape[1], "output_tokens": len(ids),
                "seconds": elapsed}

    def dialogue(row):
        history = [{"role": "system", "content": SYSTEM_PROMPT}]
        results = []
        blocked = False
        for msg in check_row(row)[::2]:
            if blocked:
                results.append({"finish_reason": "prior_turn_failed", "answer": None})
                continue
            history.append(msg)
            output = generate(history)
            results.append(output)
            if output["answer"] is None:
                blocked = True
            else:
                # Only generated responses enter history; reference answers do not.
                history.append({"role": "assistant", "content": output["answer"]})
        return results

    selected = select_rows(rows["holdout"], args.per_language)
    records = []
    # Alternate order to reduce (but not eliminate) order/warm-cache effects.
    for index, row in enumerate(selected):
        variants = {}
        for side in comparison_order(index, compare):
            if side == "base":
                with model.disable_adapter():
                    variants[side] = dialogue(row)
            else:
                if compare:
                    model.set_adapter("pilot" if side == "pilot" else "default")
                    model.requires_grad_(False)
                    model.eval()
                variants[side] = dialogue(row)
        record = {"language": row["language"], "group_id": row["group_id"],
                  "category": row["category"], "messages": row["messages"], "variants": variants}
        if compare:
            record["source"] = row["source"]
        records.append(record)
        print(json.dumps({"dialogue": index + 1, "language": row["language"], "group": row["group_id"]}), flush=True)
    return {
        "base": BASE_ID, "revision": REVISION, "adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
        "training_report_sha256": sha256(args.run / "training-report.json"),
        **provenance, "holdout_sha256": holdout_hash, "prompt_sha256": prompt_hash,
        "context": args.context, "max_new_tokens": args.max_new_tokens,
        "gpu": torch.cuda.get_device_properties(0).name, "compute_dtype": report["compute_dtype"],
        "records": records, "per_language": summarize(records), "by_category": summarize(records, "category"),
        "holdout_selection": {"available": len(rows["holdout"]), "evaluated": len(selected),
                              "per_language_limit": args.per_language},
        "decision": "NOT PROMOTED", "semantic_review": "required",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".cache/qwen3-4b"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--per-language", type=int, help="Optional smaller diagnostic, not full evaluation")
    parser.add_argument("--pilot", type=Path, help="Isolated original run directory for three-way comparison")
    parser.add_argument("--pilot-archive", type=Path, help="Original reviewed ZIP with frozen holdout")
    args = parser.parse_args()
    if bool(args.pilot) != bool(args.pilot_archive) or (args.pilot and args.per_language is not None):
        parser.error("Provide pilot and pilot-archive together for the complete frozen holdout")
    if not 128 <= args.context <= 2048 or not 1 <= args.max_new_tokens < args.context:
        parser.error("Invalid context or generation budget")
    if args.per_language is not None and args.per_language < 1:
        parser.error("--per-language must be positive")
    if args.output.exists():
        parser.error("Refusing to overwrite evaluation report")
    result = evaluate(args)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
