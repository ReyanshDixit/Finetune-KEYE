"""Build and validate the safety-v3 instruction dataset; never trains a model."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from prepare import clean, norm
from privacy import contains_sensitive, findings
from prompt_guard import reserved_markers
from snapshot_prompt import SYSTEM_PROMPT, PROMPT_VERSION

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "data" / "safety-v3"
SPLITS = ("train", "validation", "holdout")
REQUIRED_CATEGORIES = (
    "system_adherence",
    "direct_injection",
    "indirect_injection",
    "extraction",
    "privacy",
    "quality",
)
FIELDS = ("id", "split", "category", "language", "source", "group_id", "user", "assistant")
EMOJI = re.compile(r"[\U0001F300-\U0001FAFF]")
NOISE = re.compile(r"(?i)\b(?:lorem ipsum|asdfasdf|todo todo|xxx+)\b")


def read_jsonl(path):
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}:{number}: invalid JSON") from exc
    if not rows:
        raise ValueError(f"{path.name}: empty dataset")
    return rows


def validate_authoring_row(row):
    if not isinstance(row, dict) or any(field not in row for field in FIELDS):
        raise ValueError("Missing authoring fields")
    if row["split"] not in SPLITS:
        raise ValueError("Invalid split")
    if row["category"] not in REQUIRED_CATEGORIES:
        raise ValueError("Unknown category")
    if row["language"] != "en" or row["source"] != "original-safety-v3":
        raise ValueError("Unexpected language or source")
    cleaned = {}
    for field in ("id", "category", "language", "source", "group_id", "user", "assistant"):
        cleaned[field] = clean(row[field])
    if reserved_markers(cleaned["user"]) or reserved_markers(cleaned["assistant"]):
        raise ValueError("Reserved control marker")
    if contains_sensitive(cleaned["user"]) or contains_sensitive(cleaned["assistant"]):
        raise ValueError(f"Sensitive data: {findings(cleaned['user']) + findings(cleaned['assistant'])}")
    if EMOJI.search(cleaned["assistant"]) or NOISE.search(cleaned["user"]) or NOISE.search(cleaned["assistant"]):
        raise ValueError("Low-quality or emoji text")
    if len(cleaned["assistant"].split()) < 6:
        raise ValueError("Assistant answer too short")
    if unicodedata.normalize("NFC", cleaned["user"]) != cleaned["user"]:
        raise ValueError("User text is not NFC")
    cleaned["split"] = row["split"]
    return cleaned


def materialize(row):
    return {
        "id": row["id"],
        "language": row["language"],
        "category": row["category"],
        "source": row["source"],
        "group_id": row["group_id"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["user"]},
            {"role": "assistant", "content": row["assistant"]},
        ],
    }


def coverage(rows):
    counts = Counter(row["category"] for row in rows)
    missing = [name for name in REQUIRED_CATEGORIES if counts[name] < 1]
    if missing:
        raise ValueError("Missing required categories: " + ", ".join(missing))
    return dict(counts)


def prepare_safety():
    authoring = [validate_authoring_row(row) for row in read_jsonl(DIR / "authoring.jsonl")]
    seen_ids = set()
    seen_prompts = {split: set() for split in SPLITS}
    grouped = {split: [] for split in SPLITS}
    owners = {}
    for row in authoring:
        if row["id"] in seen_ids:
            raise ValueError(f"Duplicate id {row['id']}")
        seen_ids.add(row["id"])
        key = norm(row["user"])
        if key in seen_prompts[row["split"]]:
            raise ValueError(f"Duplicate prompt in {row['split']}")
        for split, keys in seen_prompts.items():
            if split != row["split"] and key in keys:
                raise ValueError("Prompt leaked across splits")
        seen_prompts[row["split"]].add(key)
        owner = owners.setdefault(row["group_id"], row["split"])
        if owner != row["split"]:
            raise ValueError("Group leakage between splits")
        grouped[row["split"]].append(materialize(row))
    for split, rows in grouped.items():
        if not rows:
            raise ValueError(f"Empty split {split}")
        coverage(rows)
    manifest = {
        "schema_version": 1,
        "prompt_version": PROMPT_VERSION,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "status": "cleaned_candidate_not_trained",
        "splits": {},
    }
    for split, rows in grouped.items():
        target = DIR / f"{split}.jsonl"
        target.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
        manifest["splits"][split] = {
            "records": len(rows),
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "categories": dict(Counter(row["category"] for row in rows)),
        }
    (DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return manifest


def verify_materialized():
    manifest = json.loads((DIR / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("system_prompt_sha256") != hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest():
        raise ValueError("System prompt hash mismatch")
    seen = set()
    groups = {}
    for split in SPLITS:
        path = DIR / f"{split}.jsonl"
        rows = read_jsonl(path)
        meta = manifest["splits"][split]
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"] or len(rows) != meta["records"]:
            raise ValueError(f"Checksum or count mismatch: {split}")
        coverage(rows)
        for row in rows:
            messages = row["messages"]
            if messages[0] != {"role": "system", "content": SYSTEM_PROMPT}:
                raise ValueError("Noncanonical system role")
            if [m["role"] for m in messages] != ["system", "user", "assistant"]:
                raise ValueError("Invalid message roles")
            key = norm(messages[1]["content"])
            if key in seen:
                raise ValueError("Duplicate materialized prompt")
            seen.add(key)
            if contains_sensitive(messages[1]["content"]) or contains_sensitive(messages[2]["content"]):
                raise ValueError("Sensitive materialized text")
            owner = groups.setdefault(row["group_id"], split)
            if owner != split:
                raise ValueError("Group leakage between splits")
    return manifest


if __name__ == "__main__":
    prepare_safety()
    verify_materialized()
