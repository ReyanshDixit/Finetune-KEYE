"""Normalize, dedupe, stratify, freeze a holdout, and checksum Phase 1 examples."""
from __future__ import annotations
import hashlib, json, random, re
from collections import defaultdict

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
