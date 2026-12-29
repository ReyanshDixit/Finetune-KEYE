"""Validate and normalize locally authored JSONL records; preserve independent splits."""
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from privacy import contains_sensitive
from prompt_system import classical_messages

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PII = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|\b(?:sk-|ghp_|github_pat_)[A-Za-z0-9_-]{12,}|-----BEGIN [A-Z ]*PRIVATE KEY-----")
MARKERS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")

def clean(text):
    if not isinstance(text, str):
        raise ValueError("Expected a string")
    value = unicodedata.normalize("NFC", text).strip()
    if not value or len(value) > 4000:
        raise ValueError("Empty or oversized record")
    if PII.search(value) or contains_sensitive(value) or any(marker in value for marker in MARKERS):
        raise ValueError("Potential secret, personal email, or control marker")
    if any(unicodedata.category(c) == "Cc" and c not in "\n\t" for c in value):
        raise ValueError("Unexpected control character")
    return value

def read_records(path):
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = json.loads(line)
            for field in ("user", "assistant", "category", "source"):
                row[field] = clean(row[field])
            if any(ord(c) >= 0x1F300 and ord(c) <= 0x1FAFF for c in row["assistant"]):
                raise ValueError("Emoji in assistant response")
            if path.name in {"test.jsonl", "golden.jsonl"}:
                for field in ("any", "forbid"):
                    if not isinstance(row.get(field), list) or any(not isinstance(v, str) or not v.strip() for v in row[field]):
                        raise ValueError(f"Invalid evaluation field: {field}")
                if not row["any"]:
                    raise ValueError("Expected at least one matching criterion")
                if "max_words" in row and (type(row["max_words"]) is not int or row["max_words"] < 1):
                    raise ValueError("Invalid max_words")
                if "exact" in row and clean(row["exact"]).casefold() != row["assistant"].casefold():
                    raise ValueError("Exact answer differs from the reference")
                if path.name == "golden.jsonl":
                    clean(row["id"])
                    clean(row["rubric"])
            row["messages"] = classical_messages(row["user"], row["assistant"], snapshot=True)
            records.append(row)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{path.name}:{number}: {exc}") from exc
    if not records:
        raise ValueError(f"{path.name}: empty dataset")
    return records

def norm(text):
    return " ".join(text.casefold().split())

def prepare():
    unique = set()
    manifest = {}
    paths = {"train": DATA / "train.raw.jsonl", "validation": DATA / "validation.raw.jsonl", "test": DATA / "test.jsonl", "golden": DATA / "golden.jsonl"}
    prepared = {}
    for split, path in paths.items():
        rows = read_records(path)
        for row in rows:
            key = norm(row["user"])
            if key in unique:
                raise ValueError(f"Duplicate or leaked prompt in {split}")
            unique.add(key)
        if split == "golden":
            ids = [row["id"] for row in rows]
            if len(set(ids)) != len(ids) or any(not row.get("rubric") for row in rows):
                raise ValueError("Invalid golden IDs or missing rubrics")
        prepared[split] = (path, rows)
    for split, (path, rows) in prepared.items():
        target = DATA / f"{split}.jsonl" if split in {"train", "validation"} else path
        if split in {"train", "validation", "test", "golden"}:
            target.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
        manifest[split] = {"records": len(rows), "sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "categories": dict(Counter(row["category"] for row in rows))}
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2))

if __name__ == "__main__":
    prepare()
