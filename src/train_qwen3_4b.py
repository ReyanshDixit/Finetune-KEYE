"""Pinned CUDA-only Qwen3-4B QLoRA experiment; never changes runtime selection."""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict, deque
from pathlib import Path

BASE_ID = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
# Official repository metadata at this exact immutable revision; LFS SHA-256
# for large objects and Git blob SHA-1 for Git-managed objects.
FILES = {
    "LICENSE": (11343, "6634c8cc3133b3848ec74b9f275acaaa1ea618ab"),
    "config.json": (727, "6988f134db143052042f2bd6e0c897bc6a605189"),
    "generation_config.json": (238, "432531a002c181a19de338313d2375e9d7494d7e"),
    "merges.txt": (1671839, "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0"),
    "model-00001-of-00003.safetensors": (3957900840, "75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6"),
    "model-00002-of-00003.safetensors": (3987450520, "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1"),
    "model-00003-of-00003.safetensors": (99630640, "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d"),
    "model.safetensors.index.json": (32819, "4747b0297d3109f14db49886972e3369c9a00b2a"),
    "tokenizer.json": (11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    "tokenizer_config.json": (9377, "51c1be0d9192e7f6e6596de71d0f07d58fbc32ac"),
    "vocab.json": (2776833, "4783fe10ac3adce15ac8f358ef5462739852c569"),
}
START, END = "<|im_start|>", "<|im_end|>"
SPECIAL = re.compile(r"<\|[^\n]*?\|>|</?tool_(?:call|response)>")
SPLITS = ("train", "validation", "holdout")
TOKENIZER_FILES = ("config.json", "tokenizer_config.json", "tokenizer.json", "merges.txt", "vocab.json")
IMPORT_SOURCES = {
    "aya_instruction": "CohereLabs/aya_dataset train",
    "oasst1_dialogue": "OpenAssistant/oasst1 train",
    "oasst2_dialogue": "OpenAssistant/oasst2 train",
}
SOURCE_CATEGORIES = {source: category for category, source in IMPORT_SOURCES.items()}
# Independently checked, manually curated OASST1 transcript in
# data/production/dialogues.jsonl. Hash the exact canonical generated row
# (without the tracked split field) so arbitrary source/category mismatches
# cannot evade the pilot cap by claiming manual review.
CURATED_OASST1_ROWS = {
    "oasst1-tasklist-en-01": "18e1c07c908b958bff6588dc65d70defb19eb34554dea953a31a45d941833266",
}
PILOT_POLICY = "authored-language-source-balanced-multi-turn-v2"
WEIGHTED_POLICY = "reviewed-technical-reserved-source-weighted-v3"
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config/qwen3-4b-training.json"

V3_DATASETS = {"keye-conversations-v3-private", "keye-conversations-v3-public"}
V3_VERSION = "keye-conversation-v3"
GSM = "openai/gsm8k-train"


@lru_cache(maxsize=1)
def v3_prompt():
    return (DEFAULT_CONFIG.parents[1] / "services/orchestrator/prompts/keye_v3.md").read_text(encoding="utf-8").strip()


def dataset_prompt(data):
    from snapshot_prompt import SYSTEM_PROMPT

    manifest = json.loads((data / "manifest.json").read_bytes())
    return v3_prompt() if manifest.get("dataset") in V3_DATASETS else SYSTEM_PROMPT


def load_training_config(path):
    from snapshot_prompt import SYSTEM_PROMPT, PROMPT_VERSION
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if (cfg.get("schema_version") != 1 or cfg.get("system_prompt_version") != PROMPT_VERSION
            or cfg.get("system_prompt_sha256") != hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()
            or cfg.get("holdout_policy") != "preserve-byte-identical"
            or cfg.get("require_all_curated") is not True):
        raise ValueError("Invalid training configuration or system prompt")
    validate_weights(cfg.get("sampling_weights"))
    return cfg

def validate_weights(weights):
    if (not isinstance(weights,dict) or set(weights) != set(IMPORT_SOURCES)
            or any(type(v) is not int or not 1 <= v <= 10 for v in weights.values())):
        raise ValueError("Invalid import-family sampling weights")
    return weights

def published_manifest(meta):
    if meta.get("dataset") != "keye-conversations-v3-private":
        return meta
    result = {name: {key: meta[name][key] for key in ("records", "sha256")} for name in SPLITS}
    result["manifest_sha256"] = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    return result


def configured_weights(data, config):
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("dataset") in V3_DATASETS:
        root = DEFAULT_CONFIG.parents[1] / "datasets/keye-conversations-v3"
        kind = manifest["dataset"].rsplit("-", 1)[1]
        expected = json.loads((root / "manifest.json").read_bytes()).get(kind)
        weights = load_training_config(config)["sampling_weights"]
        if (published_manifest(manifest) != expected or weights != manifest["sampling_weights"]
                or sha256(root / "seed.jsonl") != manifest["seed_sha256"]
                or sha256(root / "sources.json") != manifest["sources_sha256"]
                or hashlib.sha256(v3_prompt().encode()).hexdigest() != manifest["system_prompt_migration"]["system_prompt_sha256"]):
            raise ValueError("Unverified v3 snapshot or training configuration")
        return weights
    if manifest.get("dataset") in {"keye-conversations-v2-seed", "keye-conversations-v2-private"}:
        root = DEFAULT_CONFIG.parents[1] / "datasets/keye-conversations-v2"
        kind = manifest["dataset"].rsplit("-", 1)[1]
        expected = json.loads((root / "manifest.json").read_bytes())[kind]
        cfg = load_training_config(config)
        if (manifest != expected or sha256(root / "seed.jsonl") != expected["seed_sha256"]
                or sha256(DEFAULT_CONFIG.parent / "keye-references.json") != expected["references_sha256"]
                or cfg["sampling_weights"] != {"aya_instruction": 1, "oasst1_dialogue": 2, "oasst2_dialogue": 2}):
            raise ValueError("Unverified KEYE snapshot or sampling weights")
        return cfg["sampling_weights"]
    merge = manifest.get("technical_merge")
    if merge is None:
        return None
    cfg = load_training_config(config)
    if (merge.get("config_sha256") != sha256(config)
            or merge.get("baseline_manifest_sha256") != cfg["baseline_manifest_sha256"]
            or merge.get("technical_manifest_sha256") != cfg["technical_manifest_sha256"]
            or merge.get("sampling_weights") != cfg["sampling_weights"]):
        raise ValueError("Merged dataset/config provenance mismatch")
    if (sha256(data / "val.jsonl") != sha256(data / "validation.jsonl")
            or sha256(data / "val.parquet") != sha256(data / "validation.parquet")):
        raise ValueError("Validation alias mismatch")
    if sha256(data / "technical_provenance.json") != merge.get("provenance_sha256"):
        raise ValueError("Technical provenance checksum mismatch")
    return cfg["sampling_weights"]



def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_files(snapshot, names):
    hashes = {}
    for name in names:
        size, fingerprint = FILES[name]
        path = snapshot / name
        if path.stat().st_size != size:
            raise ValueError(f"Model object size mismatch: {name}")
        actual = sha256(path)
        if len(fingerprint) == 64:
            verified = actual
        else:
            digest = hashlib.sha1(usedforsecurity=False)
            digest.update(f"blob {size}\0".encode())
            digest.update(path.read_bytes())
            verified = digest.hexdigest()
        if verified != fingerprint:
            raise ValueError(f"Model object hash mismatch: {name}")
        hashes[name] = actual
    return hashes


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def check_row(row):
    if not isinstance(row, dict) or not all(isinstance(row.get(k), str) and row[k].strip()
                                           for k in ("language", "category", "source", "group_id")):
        raise ValueError("Missing row metadata")
    messages = row.get("messages")
    if isinstance(messages,list) and messages and isinstance(messages[0],dict) and messages[0].get("role")=="system":
        from snapshot_prompt import SYSTEM_PROMPT
        expected = v3_prompt() if row.get("prompt_version") == V3_VERSION else SYSTEM_PROMPT
        if messages[0] != {"role":"system","content":expected}:
            raise ValueError("Noncanonical system role")
        messages = messages[1:]
    if not isinstance(messages, list) or not messages or len(messages) % 2:
        raise ValueError("Expected complete user/assistant pairs")
    for i, msg in enumerate(messages):
        role = "user" if i % 2 == 0 else "assistant"
        if not isinstance(msg, dict) or set(msg) != {"role", "content"} or msg["role"] != role:
            raise ValueError("Disallowed message fields or role")
        content = msg["content"]
        if not isinstance(content, str) or not content.strip() or SPECIAL.search(content):
            raise ValueError("Empty content or reserved role marker")
    return messages


def read_splits(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    rows, hashes, owners, prompts = {}, {}, {}, {}
    for split in SPLITS:
        path = directory / f"{split}.jsonl"
        hashes[split] = sha256(path)
        metadata = manifest[split]
        if hashes[split] != metadata["sha256"]:
            raise ValueError(f"Dataset checksum mismatch: {split}")
        rows[split] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if type(metadata["records"]) is not int or len(rows[split]) != metadata["records"] or not rows[split]:
            raise ValueError(f"Dataset count mismatch or empty split: {split}")
        for row in rows[split]:
            messages = check_row(row)
            imported_family(row)
            group = row["group_id"]
            if group in owners:
                if owners[group] != split:
                    raise ValueError("Group leakage between splits")
                raise ValueError("Repeated group within split")
            owners[group] = split
            # Entire user history signature; identical generic greetings in
            # unrelated histories should not alone constitute leakage.
            signature = tuple(normalize(m["content"]) for m in messages if m["role"] == "user")
            if signature in prompts:
                raise ValueError("Duplicate normalized user-history signature")
            prompts[signature] = split
    return rows, hashes


def require_current_system_snapshot(data, rows):
    """Block stale prompt/data bundles before tokenization or GPU work."""
    from snapshot_prompt import SYSTEM_PROMPT, PROMPT_VERSION
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("dataset") in V3_DATASETS:
        configured_weights(data, DEFAULT_CONFIG)
        SYSTEM_PROMPT, PROMPT_VERSION = v3_prompt(), V3_VERSION
    migrated = manifest.get("system_prompt_migration", {})
    expected = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()
    if migrated.get("version") != PROMPT_VERSION or migrated.get("system_prompt_sha256") != expected:
        raise ValueError("Canonical system-prompt migration required")
    for split in SPLITS:
        if any(row["messages"][0] != {"role": "system", "content": SYSTEM_PROMPT} for row in rows[split]):
            raise ValueError("Every sample must contain the canonical system role")
    if migrated.get("records") != sum(len(rows[split]) for split in SPLITS):
        raise ValueError("Migration record count mismatch")


def encode(tok, row, system, maximum):
    dialogue = check_row(row)
    if row["messages"][0].get("role") == "system" and row["messages"][0]["content"] != system:
        raise ValueError("Encoding system does not match migrated record")
    messages = [{"role": "system", "content": system}, *dialogue]
    rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    # Validate the exact template instead of assuming arbitrary token offsets.
    # The pinned Instruct-2507 template has no thinking block or tool messages.
    expected = "".join(f"{START}{msg['role']}\n{msg['content']}{END}\n" for msg in messages)
    if rendered != expected or tok.eos_token != END:
        raise ValueError("Unexpected chat template or EOS token")
    labels = []
    # Tokenize the exact full sequence with offsets. Mask role-boundary
    # crossings; supervise assistant content and its closing EOS only.
    spans, offset = [], 0
    for msg in messages:
        prefix = f"{START}{msg['role']}\n"
        end = offset + len(prefix) + len(msg["content"]) + len(END)
        if msg["role"] == "assistant":
            spans.append((offset + len(prefix), end))
        offset = end + 1
    encoded = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(encoded.input_ids)
    if len(ids) > maximum:
        raise ValueError("Sequence exceeds configured context budget")
    offsets = list(encoded.offset_mapping)
    if len(ids) != len(offsets):
        raise ValueError("Tokenizer did not return aligned offsets")
    eos_count = [0] * len(spans)
    content_count = [0] * len(spans)
    for token, (left, right) in zip(ids, offsets, strict=True):
        span_idx = next((i for i, (a, b) in enumerate(spans) if a <= left < right <= b), None)
        labels.append(-100 if span_idx is None else token)
        if span_idx is not None:
            if token == tok.eos_token_id:
                eos_count[span_idx] += 1
            elif token in tok.all_special_ids:
                raise ValueError("Unexpected special token in supervised answer")
            else:
                content_count[span_idx] += 1
    if any(n != 1 for n in eos_count) or any(n == 0 for n in content_count):
        raise ValueError("Incomplete assistant supervision")
    return ids, labels


def imported_family(row):
    """Identify approved import families consistently from source and category."""
    category = row["category"] if row["category"] in IMPORT_SOURCES else None
    source_category = SOURCE_CATEGORIES.get(row["source"])
    if category != source_category:
        if category is None and source_category == "oasst1_dialogue":
            pinned = CURATED_OASST1_ROWS.get(row["group_id"])
            if pinned is not None:
                original = {**row, "messages": check_row(row)}
                if original.get("prompt_version") == V3_VERSION:
                    original.pop("prompt_version")
                digest = hashlib.sha256(json.dumps(
                    original, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                ).encode("utf-8")).hexdigest()
                if digest == pinned:
                    return None
        raise ValueError("Imported source/category mismatch")
    return category


def multi_turn(row):
    """An actual complete conversation with more than one user/assistant pair."""
    return len(check_row(row)) > 2


def select_training(accepted, maximum, seed, weights=None):
    """Bound a pilot without losing authored rows, languages or import families."""
    if maximum is not None and (type(maximum) is not int or maximum < 0):
        raise ValueError("Training limit must be a nonnegative integer")
    weights = validate_weights(weights) if weights is not None else {k:1 for k in IMPORT_SOURCES}
    groups = set()
    curated = []
    pools = {True: defaultdict(lambda: defaultdict(list)),
             False: defaultdict(lambda: defaultdict(list))}
    families = set()
    languages = set()
    for row, item in accepted:
        group = row["group_id"]
        if group in groups:
            raise ValueError("Repeated training group")
        groups.add(group)
        languages.add(row["language"])
        family = imported_family(row)
        if family is None:
            curated.append((row, item))
        else:
            families.add(family)
            pools[multi_turn(row)][family][row["language"]].append((row, item))
    if not maximum or len(accepted) <= maximum:
        return accepted

    represented = {r["language"] for r, _ in curated}
    missing = languages - represented
    if maximum < len(curated) + len(missing):
        raise ValueError("Training limit cannot retain curated examples and all languages")

    # Maximum matching covers as many imported families as possible while
    # reserving exactly one row for each missing language. A greedy choice
    # can falsely reject a feasible cap (e.g. one source supports two
    # languages but another supports only the first).
    options = {
        lang: sorted(
            (family for family in families if any(
                pools[turns].get(family, {}).get(lang) for turns in (True, False))),
            key=lambda family: (not pools[True].get(family, {}).get(lang), family))
        for lang in missing
    }
    family_match = {}

    def match(language, visited):
        for family in options[language]:
            if family in visited:
                continue
            visited.add(family)
            if family not in family_match or match(family_match[family], visited):
                family_match[family] = language
                return True
        return False

    for language in sorted(missing, key=lambda lang: (len(options[lang]), lang)):
        match(language, set())
    matched_language = {lang: family for family, lang in family_match.items()}
    minimum = len(curated) + len(missing) + len(families) - len(family_match)
    if maximum < minimum:
        raise ValueError("Training limit cannot retain curated examples, all languages and import families")

    rng = random.Random(seed)
    for pool in pools.values():
        for family, by_language in sorted(pool.items()):
            for language in sorted(by_language):
                rng.shuffle(by_language[language])
                by_language[language] = deque(by_language[language])

    selected = list(curated)
    language_counts = Counter(row["language"] for row, _ in selected)
    family_counts = Counter()
    selected_multi = sum(multi_turn(row) for row, _ in selected)

    def take(turns, *, language=None, family=None):
        """Prefer least-represented available source, then actual language."""
        nonlocal selected_multi
        candidates = [
            (source, lang)
            for source, by_language in pools[turns].items()
            if family is None or source == family
            for lang, queue in by_language.items()
            if queue and (language is None or lang == language)
        ]
        if not candidates:
            return False
        source, lang = min(candidates, key=lambda x: (
            family_counts[x[0]] / weights[x[0]], language_counts[x[1]], x[0], x[1]))
        row, item = pools[turns][source][lang].popleft()
        selected.append((row, item))
        family_counts[source] += 1
        language_counts[lang] += 1
        selected_multi += multi_turn(row)
        return True

    # Coverage first: prefer a genuine multi-turn row, not a source name.
    for language in sorted(missing):
        family = matched_language.get(language)
        if not (take(True, language=language, family=family)
                or take(False, language=language, family=family)):
            raise RuntimeError("Unable to retain a represented language")

    # All available approved import families must appear in a bounded pilot.
    # Refuse a too-small cap instead of silently omitting an entire corpus.
    for family in sorted(families - set(family_counts)):
        if len(selected) >= maximum:
            raise ValueError("Training limit cannot retain curated examples, all languages and import families")
        if not (take(True, family=family) or take(False, family=family)):
            raise RuntimeError("Unable to retain an available import family")

    # Aim for at least half actual multi-turn conversations, including authored
    # paths and prior coverage rows. When supply runs out, fill with single turns.
    target_multi = (maximum + 1) // 2
    while len(selected) < maximum and selected_multi < target_multi and take(True):
        pass
    while len(selected) < maximum and take(False):
        pass
    # If single-turn supply was exhausted, use remaining multi-turn paths.
    while len(selected) < maximum and take(True):
        pass
    if len(selected) != maximum:
        raise RuntimeError("Unable to fill the requested training pilot")
    return selected


def select_v3(accepted, maximum, seed, weights):
    if not maximum or len(accepted) <= maximum:
        return select_training(accepted, maximum, seed, weights)
    math_rows = [pair for pair in accepted if pair[0]["source"] == GSM]
    others = [pair for pair in accepted if pair[0]["source"] != GSM]
    math_rows.sort(key=lambda pair: hashlib.sha256(f"{seed}/{pair[0]['group_id']}".encode()).digest())
    keep = max(maximum - len(others), min(len(math_rows), maximum // 8))
    return select_training(others + math_rows[:keep], maximum, seed, weights)


def preflight(tok, rows, system, max_length, train_limit=None, seed=42, weights=None):
    encoded, stats = {}, {}
    # Holdout is checked for integrity only; never tokenized or scored by training.
    for split in ("train", "validation"):
        accepted, skipped = [], Counter()
        raw_counts = Counter(r["language"] for r in rows[split])
        for row in rows[split]:
            try:
                accepted.append((row, encode(tok, row, system, max_length)))
            except ValueError as exc:
                if str(exc) != "Sequence exceeds configured context budget":
                    raise
                skipped[row["language"]] += 1
        retained = Counter(row["language"] for row, _ in accepted)
        if not accepted or any(retained[lang] / count < .85 for lang, count in raw_counts.items()):
            raise ValueError(f"Excessive token-budget exclusions: {split}")
        v3 = system == v3_prompt()
        sampler = select_v3 if v3 else select_training
        selected = sampler(accepted, train_limit, seed, weights) if split == "train" else accepted
        if weights is not None and (sum(r["category"] == "technical_qa" for r in rows[split])
                != sum(r["category"] == "technical_qa" for r, _ in selected)):
            raise ValueError(f"Reviewed technical examples excluded: {split}")
        encoded[split] = [item for _, item in selected]
        selected_multi = sum(multi_turn(row) for row, _ in selected)
        target_multi = ((len(selected) + 1) // 2
                        if split == "train" and len(selected) < len(accepted) else None)
        stats[split] = {
            "accepted": len(accepted), "excluded_by_language": dict(skipped),
            "retained_by_language": dict(retained), "selected": len(selected),
            "selected_by_language": dict(Counter(row["language"] for row, _ in selected)),
            "selection_policy": ("v3-math-eighth" if v3 else WEIGHTED_POLICY if weights is not None else PILOT_POLICY)
            if split == "train" else "all-retained",
            "sampling_weights": weights if split == "train" else None,
            "accepted_total_tokens": sum(len(ids) for _, (ids, _) in accepted),
            "accepted_supervised_tokens": sum(sum(t != -100 for t in labels) for _, (_, labels) in accepted),
            "selected_total_tokens": sum(len(ids) for ids, _ in encoded[split]),
            "technical_accepted": sum(row["category"] == "technical_qa" for row, _ in accepted),
            "technical_selected": sum(row["category"] == "technical_qa" for row, _ in selected),
            "technical_total_tokens": sum(len(ids) for row, (ids, _) in accepted if row["category"] == "technical_qa"),
            "technical_supervised_tokens": sum(sum(t != -100 for t in labels) for row, (_, labels) in accepted if row["category"] == "technical_qa"),
            "available_multi_turn": sum(multi_turn(row) for row, _ in accepted),
            "available_by_source": dict(Counter(row["source"] for row, _ in accepted)),
            "available_multi_turn_by_source": dict(Counter(
                row["source"] for row, _ in accepted if multi_turn(row))),
            "selected_multi_turn": selected_multi,
            "selected_multi_turn_fraction": selected_multi / len(selected),
            "selected_multi_turn_target": target_multi,
            "selected_multi_turn_shortfall": (max(0, target_multi - selected_multi)
                                              if target_multi is not None else None),
            "selected_by_category": dict(Counter(row["category"] for row, _ in selected)),
            "selected_by_source": dict(Counter(row["source"] for row, _ in selected)),
            "selected_curated": sum(imported_family(row) is None and row["source"] != GSM for row, _ in selected),
            "selected_imported_by_family": dict(Counter(
                family for row, _ in selected if (family := imported_family(row)) is not None)),
            "selected_multi_turn_by_source": dict(Counter(
                row["source"] for row, _ in selected if multi_turn(row))),

            "selected_groups_sha256": hashlib.sha256(
                "\n".join(row["group_id"] for row, _ in selected).encode()
            ).hexdigest(),
            "max_tokens": max(len(ids) for ids, _ in encoded[split]),
            "supervised_tokens": sum(sum(t != -100 for t in labels) for _, labels in encoded[split]),
        }
    return encoded, stats


def validate_args(args):
    if not 128 <= args.max_length <= 2048 or not 1 <= args.accumulate <= 64:
        raise ValueError("Unsafe context length or accumulation")
    if args.max_train_examples < 0:
        raise ValueError("Training limit must be nonnegative")
    if not 1 <= args.epochs <= 3 or not 0 < args.lr <= 3e-4:
        raise ValueError("Experiment hyperparameters out of range")


def trainer_batch(example, device):
    """Exact one-example tensor collator used in both CPU dry-run and GPU training."""
    import torch
    ids, labels = example
    if not ids or len(ids) != len(labels) or not any(x != -100 for x in labels[1:]):
        raise ValueError("Invalid or unsupervised trainer example")
    if any(y != -100 and y != x for x,y in zip(ids,labels,strict=True)):
        raise ValueError("Label/input alignment mismatch")
    return {"input_ids": torch.tensor([ids], device=device, dtype=torch.long),
            "labels": torch.tensor([labels], device=device, dtype=torch.long),
            "attention_mask": torch.ones((1,len(ids)), device=device, dtype=torch.long)}

def cpu_batch_check(tok, rows, encoded, system, maximum):
    import torch
    # Select a technical example that actually survived the configured sampler.
    for row in rows["train"]:
        if row["category"] != "technical_qa":
            continue
        item = encode(tok,row,system,maximum)
        if item in encoded["train"]:
            loader = torch.utils.data.DataLoader([item],batch_size=1,
                collate_fn=lambda batch: trainer_batch(batch[0], "cpu"))
            batch = next(iter(loader))
            if any(v.shape != batch["input_ids"].shape or v.dtype != torch.long for v in batch.values()):
                raise ValueError("Batch shape/dtype mismatch")
            if not torch.equal(batch["input_ids"][batch["labels"] != -100],batch["labels"][batch["labels"] != -100]):
                raise ValueError("Invalid supervised tokens")
            return {"status":"PASS","device":"cpu","torch":torch.__version__,"group_id":row["group_id"],
                    "input_ids_shape":list(batch["input_ids"].shape),"labels_shape":list(batch["labels"].shape),
                    "attention_mask_shape":list(batch["attention_mask"].shape),
                    "supervised_tokens":int((batch["labels"] != -100).sum()),"schema_errors":0,
                    "model_loaded":False,"optimizer_steps":0}
    raise ValueError("No technical example in the selected training batch")

def check_tokenizer(args):
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    SYSTEM_PROMPT = dataset_prompt(args.data)

    rows, hashes = read_splits(args.data)
    require_current_system_snapshot(args.data, rows)
    snapshot = Path(snapshot_download(BASE_ID, revision=REVISION, allow_patterns=list(TOKENIZER_FILES),
                                      cache_dir=args.cache, token=False, local_files_only=args.offline))
    model_hashes = verify_files(snapshot, TOKENIZER_FILES)
    tok = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=False, local_files_only=True,
                                        use_fast=True)
    weights = configured_weights(args.data,args.config)
    encoded, stats = preflight(tok, rows, SYSTEM_PROMPT, args.max_length, args.max_train_examples, args.seed, weights)
    batch = cpu_batch_check(tok,rows,encoded,SYSTEM_PROMPT,args.max_length) if args.mode == "check-batch" else None
    print(json.dumps({"preflight": stats, "batch_dry_run":batch, "data_sha256": hashes,
                      "tokenizer_files_sha256": model_hashes, "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()}, ensure_ascii=False, indent=2))


def train(args):
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    import torch
    from accelerate.utils import set_seed
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    SYSTEM_PROMPT = dataset_prompt(args.data)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable; no CPU/paid fallback")
    if json.loads((args.data / "manifest.json").read_bytes()).get("dataset") == "keye-conversations-v3-public":
        raise ValueError("Use the mixed private v3 dataset for training. Public arithmetic is preflight only.")
    gpu = torch.cuda.get_device_properties(0)
    if gpu.total_memory < 14 * 1024**3:
        raise RuntimeError("At least 14 GiB GPU memory required for this experiment")
    bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    set_seed(args.seed)
    rows, hashes = read_splits(args.data)
    require_current_system_snapshot(args.data, rows)
    configured_weights(args.data,args.config)
    cache = args.cache.resolve()
    snapshot = Path(snapshot_download(BASE_ID, revision=REVISION, allow_patterns=list(FILES),
                                      cache_dir=cache, token=False, local_files_only=args.offline))
    model_hashes = verify_files(snapshot, FILES)
    tok = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=False, local_files_only=True,
                                        use_fast=True)
    encoded, stats = preflight(tok, rows, SYSTEM_PROMPT, args.max_length, args.max_train_examples, args.seed, configured_weights(args.data,args.config))
    print(json.dumps({"preflight": stats}, ensure_ascii=False), flush=True)
    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    base = AutoModelForCausalLM.from_pretrained(
        snapshot, quantization_config=config, torch_dtype=dtype, device_map={"": 0},
        local_files_only=True, trust_remote_code=False, use_safetensors=True,
        attn_implementation="sdpa",
    )
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], bias="none",
    ))
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or any("lora_" not in name for name, p in model.named_parameters() if p.requires_grad):
        raise RuntimeError("Unexpected non-LoRA trainable parameters")
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=.01)
    device = torch.device("cuda:0")

    def tensors(example):
        return trainer_batch(example,device)

    def supervised(example):
        return sum(token != -100 for token in example[1][1:])

    @torch.no_grad()
    def loss_on_validation():
        model.eval()
        total, tokens = 0., 0
        for example in encoded["validation"]:
            n = supervised(example)
            loss = model(**tensors(example), use_cache=False).loss.item()
            if not math.isfinite(loss):
                raise RuntimeError("Nonfinite validation loss")
            total += loss * n
            tokens += n
        model.train()
        return total / tokens

    before = loss_on_validation()
    print(json.dumps({"validation_loss_before": before}), flush=True)
    rng = random.Random(args.seed)
    losses = []
    start = time.monotonic()
    # One microbatch, accumulation weighted by actual supervised targets,
    # including the final partial accumulation window.
    for epoch in range(args.epochs):
        sequence = list(encoded["train"])
        rng.shuffle(sequence)
        model.train()
        for i in range(0, len(sequence), args.accumulate):
            window = sequence[i:i + args.accumulate]
            targets = sum(map(supervised, window))
            optimizer.zero_grad(set_to_none=True)
            average = 0.
            for example in window:
                loss = model(**tensors(example), use_cache=False).loss
                value = loss.item()
                if not math.isfinite(value):
                    raise RuntimeError("Nonfinite training loss")
                weight = supervised(example) / targets
                (loss * weight).backward()
                average += value * weight
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(average)
            if len(losses) == 1 or len(losses) % 10 == 0:
                print(json.dumps({"step": len(losses), "loss": average}), flush=True)
    after = loss_on_validation()
    model.peft_config["default"].base_model_name_or_path = BASE_ID
    model.peft_config["default"].revision = REVISION
    adapter = args.output / "adapter"
    model.save_pretrained(adapter, safe_serialization=True)
    report = {
        "base": BASE_ID, "revision": REVISION, "base_license": "Apache-2.0",
        "base_files_sha256": model_hashes,
        "data_sha256": hashes, "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "code_sha256": sha256(Path(__file__)),
        "dataset_preflight": stats, "holdout_used_for_training": False,
        "gpu": gpu.name, "gpu_memory_bytes": gpu.total_memory,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "compute_dtype": str(dtype), "seed": args.seed, "epochs": args.epochs,
        "max_length": args.max_length, "lr": args.lr, "accumulate": args.accumulate,
        "max_train_examples": args.max_train_examples,
        "steps": len(losses), "training_loss": losses,
        "validation_loss_before": before, "validation_loss_after": after,
        "seconds": time.monotonic() - start, "trainable_parameters": sum(p.numel() for p in params),
        "adapter_files_sha256": {p.name: sha256(p) for p in adapter.iterdir() if p.is_file()},
        "decision": "NOT PROMOTED", "quality_evaluation": "not run",
    }
    # Store the complete environment resolution, but never any auth state.
    result = subprocess.run([sys.executable, "-m", "pip", "list", "--format=json"],
                            capture_output=True, check=True, text=True)
    report["installed_packages"] = json.loads(result.stdout)
    (args.output / "training-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"steps": len(losses), "validation_loss_after": after, "decision": "NOT PROMOTED"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check-data", "check-tokenizer", "check-batch", "train"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache/qwen3-4b"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--accumulate", type=int, default=16)
    parser.add_argument("--max-train-examples", type=int,
                        help="Balanced pilot cap; 0 uses all accepted training rows")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=8e-5)
    args = parser.parse_args()
    default_data = args.data is None
    cfg = load_training_config(args.config) if default_data else {}
    if default_data:
        args.data = Path(__file__).resolve().parents[1] / cfg["dataset_path"]
    for attr, fallback in (("seed",42),("max_length",2048),("max_train_examples",2048)):
        if getattr(args,attr) is None:
            setattr(args,attr,cfg.get(attr,fallback))
    validate_args(args)
    if args.mode == "check-data":
        rows, hashes = read_splits(args.data)
        require_current_system_snapshot(args.data,rows)
        weights = configured_weights(args.data,args.config)
        print(json.dumps({"records": {s: len(r) for s, r in rows.items()}, "sha256": hashes,"sampling_weights":weights}))
        return
    if args.mode in ("check-tokenizer","check-batch"):
        check_tokenizer(args)
        return
    if args.output is None:
        parser.error("--output is required for training")
    # Never overwrite old runs or deploy into the selected model registry.
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        train(args)
    except Exception as exc:
        (args.output / "failed.json").write_text(json.dumps({"status": "FAILED", "error_type": type(exc).__name__,
                                                           "decision": "NOT PROMOTED"}) + "\n")
        raise


if __name__ == "__main__":
    main()
