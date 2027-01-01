"""Model-independent conversation admission, frozen provenance and balanced selection."""
from __future__ import annotations
from functools import lru_cache
import hashlib, json, random, re, unicodedata
from collections import Counter, defaultdict, deque
from pathlib import Path


SPECIAL = re.compile(r"<\|[^\n]*?\|>|</?tool_(?:call|response)>|<\|(?:turn|channel|tool_call|tool_response|tool)>|(?:turn|channel|tool_call|tool_response|tool)\|>")

SPLITS = ("train", "validation", "holdout")

IMPORT_SOURCES = {
    "aya_instruction": "CohereLabs/aya_dataset train",
    "oasst1_dialogue": "OpenAssistant/oasst1 train",
    "oasst2_dialogue": "OpenAssistant/oasst2 train",
}

SOURCE_CATEGORIES = {source: category for category, source in IMPORT_SOURCES.items()}

CURATED_OASST1_ROWS = {
    "oasst1-tasklist-en-01": "18e1c07c908b958bff6588dc65d70defb19eb34554dea953a31a45d941833266",
}

PILOT_POLICY = "authored-language-source-balanced-multi-turn-v2"

WEIGHTED_POLICY = "reviewed-technical-reserved-source-weighted-v3"

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config/conversation-sampling.json"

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
