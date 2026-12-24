"""Normalize, dedupe, stratify, freeze a holdout, and checksum Phase 1 examples."""
from __future__ import annotations
import argparse, hashlib, json, random, re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "datasets" / "multilingual-v1"

WS, DEFAULT_SIZE_CAP = re.compile(r"\s+"), 1000  # target band 500-2,000

def normalize(text):
    return WS.sub(" ", str(text).casefold()).strip()

def prompt_of(row):
    return row.get("prompt", row.get("user", ""))

def answer_of(row):
    return row.get("answer", row.get("assistant", ""))

def prompt_key(row):
    return normalize(prompt_of(row))

def pair_key(row):
    return prompt_key(row) + "\0" + normalize(answer_of(row))

def stratum_key(row):
    return (str(row.get("language", "und")), str(row.get("category", "general")))

def deduplicate(examples):
    seen, kept = set(), []
    for row in examples:
        key = pair_key(row)
        if key not in seen:
            seen.add(key)
            kept.append(dict(row))
    return kept

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()

def canonical_jsonl(rows):
    lines = [json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) for row in rows]
    return (("\n".join(lines) + "\n") if lines else "").encode("utf-8")

def stratify(examples, size_cap=DEFAULT_SIZE_CAP, seed=42):
    if type(size_cap) is not int or size_cap < 1:
        raise ValueError("size_cap must be a positive integer")
    groups = defaultdict(list)
    for row in examples:
        groups[stratum_key(row)].append(row)
    rng, keys = random.Random(seed), sorted(groups)
    for key in keys:
        rng.shuffle(groups[key])
    selected, index = [], {key: 0 for key in keys}
    while len(selected) < min(size_cap, len(examples)):
        progressed = False
        for key in keys:
            if index[key] < len(groups[key]) and len(selected) < size_cap:
                selected.append(groups[key][index[key]]); index[key] += 1; progressed = True
        if not progressed:
            break
    return selected

def split_holdout(examples, holdout_ratio=0.2, seed=42):
    if not 0 < holdout_ratio < 1:
        raise ValueError("holdout_ratio must be between 0 and 1")
    by_prompt = defaultdict(list)
    for row in examples:
        by_prompt[prompt_key(row)].append(row)
    groups = defaultdict(list)
    for rows in by_prompt.values():
        groups[stratum_key(rows[0])].append(rows)
    rng, train, holdout = random.Random(seed), [], []
    for key in sorted(groups):
        items = list(groups[key]); rng.shuffle(items)
        n_hold = max(1, int(round(len(items) * holdout_ratio))) if len(items) > 1 else 0
        for rows in items[:n_hold]:
            holdout.extend(rows)
        for rows in items[n_hold:]:
            train.extend(rows)
    return train, holdout

def verify_no_leakage(train, holdout):
    train_prompts, train_pairs, errors = {prompt_key(r) for r in train}, {pair_key(r) for r in train}, []
    for index, row in enumerate(holdout):
        if prompt_key(row) in train_prompts:
            errors.append(f"holdout[{index}] normalized prompt overlaps train")
        if pair_key(row) in train_pairs:
            errors.append(f"holdout[{index}] normalized prompt+answer overlaps train")
    if errors:
        raise ValueError("leakage detected: " + "; ".join(errors))
    return []

def curate(examples, size_cap=DEFAULT_SIZE_CAP, seed=42, holdout_ratio=0.2):
    train, holdout = split_holdout(stratify(deduplicate(examples), size_cap, seed), holdout_ratio, seed)
    verify_no_leakage(train, holdout)
    train_bytes, holdout_bytes = canonical_jsonl(train), canonical_jsonl(holdout)
    manifest = {
        "seed": seed, "size_cap": size_cap, "holdout_ratio": holdout_ratio,
        "train": {"records": len(train), "sha256": sha256_bytes(train_bytes)},
        "holdout": {"records": len(holdout), "sha256": sha256_bytes(holdout_bytes), "frozen": True},
        "combined_sha256": sha256_bytes(train_bytes + holdout_bytes),
    }
    return {"train": train, "holdout": holdout, "manifest": manifest}

def read_jsonl(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows

def last_turn(messages, role):
    for message in reversed(messages or []):
        if message.get("role") == role and str(message.get("content") or "").strip():
            return str(message["content"])
    return ""

def reserved_prompts():
    reserved = set()
    holdout_files = (
        ROOT / "data" / "multilingual" / "holdout.jsonl",
        ROOT / "data" / "quality-v2" / "holdout.jsonl",
        ROOT / "data" / "test.jsonl",
        ROOT / "data" / "golden.jsonl",
        ROOT / "data" / "coding" / "test.jsonl",
        ROOT / "data" / "safety-v3" / "holdout.jsonl",
        ROOT / "data" / "multilingual" / "safety-holdout.jsonl",
        ROOT / "data" / "quality-v2" / "injection-holdout.jsonl",
    )
    for path in holdout_files:
        if not path.is_file():
            continue
        for row in read_jsonl(path):
            prompt = row.get("user") or row.get("prompt") or last_turn(row.get("messages"), "user")
            if prompt:
                reserved.add(normalize(prompt))
    dialogues = ROOT / "data" / "production" / "dialogues.jsonl"
    if dialogues.is_file():
        for row in read_jsonl(dialogues):
            if row.get("split") == "holdout":
                prompt = last_turn(row.get("messages"), "user")
                if prompt:
                    reserved.add(normalize(prompt))
    return reserved

def _example(prompt, answer, language, category, source, license_name, source_path):
    prompt, answer = str(prompt or "").strip(), str(answer or "").strip()
    if not prompt or not answer:
        return None
    return {
        "prompt": prompt, "answer": answer, "language": language or "und",
        "category": category or "general", "source": source, "license": license_name,
        "source_path": source_path,
    }

def load_repo_examples():
    examples = []
    simple_files = (
        ("data/multilingual/train.jsonl", None, "Apache-2.0 or original"),
        ("data/multilingual/validation.jsonl", None, "Apache-2.0 or original"),
        ("data/multilingual/aya-selected.jsonl", None, "Apache-2.0"),
        ("data/quality-v2/train.jsonl", "en", "original"),
        ("data/quality-v2/validation.jsonl", "en", "original"),
        ("data/train.jsonl", "en", "original"),
        ("data/validation.jsonl", "en", "original"),
        ("data/coding/train.jsonl", "en", "original"),
        ("data/coding/validation.jsonl", "en", "original"),
    )
    for relative, default_language, license_name in simple_files:
        path = ROOT / relative
        if not path.is_file():
            continue
        for row in read_jsonl(path):
            item = _example(row.get("user"), row.get("assistant"),
                            default_language or row.get("language"),
                            "code" if relative.startswith("data/coding/") else row.get("category"),
                            row.get("source", relative), license_name, relative)
            if item:
                examples.append(item)
    mbpp = ROOT / "data" / "coding" / "mbpp-selected.jsonl"
    if mbpp.is_file():
        for row in read_jsonl(mbpp):
            item = _example(row.get("task"), row.get("solution"), "en", "code",
                            row.get("source", "mbpp"), row.get("source_license", "CC-BY-4.0"),
                            "data/coding/mbpp-selected.jsonl")
            if item:
                item["tests"] = row.get("tests", [])
                examples.append(item)
    scenarios = ROOT / "data" / "coding" / "scenarios.jsonl"
    if scenarios.is_file():
        for row in read_jsonl(scenarios):
            if row.get("split") == "test":
                continue
            item = _example(row.get("task"), row.get("solution"), "en", "code",
                            row.get("source", "original-coding-scenario-v1"), "original",
                            "data/coding/scenarios.jsonl")
            if item:
                item["tests"] = row.get("tests", [])
                examples.append(item)
    for relative, license_name in (
        ("data/production/dialogues.jsonl", "original"),
        ("data/safety-v3/train.jsonl", "original"),
        ("data/safety-v3/validation.jsonl", "original"),
    ):
        path = ROOT / relative
        if not path.is_file():
            continue
        for row in read_jsonl(path):
            if relative.endswith("dialogues.jsonl") and row.get("split") == "holdout":
                continue
            item = _example(last_turn(row.get("messages"), "user"), last_turn(row.get("messages"), "assistant"),
                            row.get("language", "en"), row.get("category"),
                            row.get("source", relative), license_name, relative)
            if item:
                examples.append(item)
    reserved = reserved_prompts()
    return [row for row in examples if prompt_key(row) not in reserved]

def write_dataset(result, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_bytes, holdout_bytes = canonical_jsonl(result["train"]), canonical_jsonl(result["holdout"])
    (output / "train.jsonl").write_bytes(train_bytes)
    (output / "holdout.jsonl").write_bytes(holdout_bytes)
    languages, categories = defaultdict(int), defaultdict(int)
    for row in result["train"] + result["holdout"]:
        languages[row["language"]] += 1
        categories[row["category"]] += 1
    manifest = dict(result["manifest"])
    manifest.update({
        "dataset": "multilingual-v1",
        "holdout_file": "holdout.jsonl",
        "train_file": "train.jsonl",
        "languages": dict(sorted(languages.items())),
        "categories": dict(sorted(categories.items())),
        "sources": sorted({row.get("source_path", "") for row in result["train"] + result["holdout"]}),
    })
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--size-cap", type=int, default=DEFAULT_SIZE_CAP)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--holdout-ratio", type=float, default=0.2)
    args = parser.parse_args()
    examples = load_repo_examples()
    result = curate(examples, size_cap=args.size_cap, seed=args.seed, holdout_ratio=args.holdout_ratio)
    total = len(result["train"]) + len(result["holdout"])
    if not 500 <= total <= 2000:
        raise SystemExit(f"curated size {total} is outside the 500-2000 band")
    manifest = write_dataset(result, args.output)
    print(json.dumps({"records": total, "train": manifest["train"]["records"],
                      "holdout": manifest["holdout"]["records"],
                      "combined_sha256": manifest["combined_sha256"]}, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
