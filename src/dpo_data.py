"""Validate teacher-authored preferences without loading model dependencies."""
import json
import unicodedata
from pathlib import Path
from privacy import contains_sensitive

ROOT = Path(__file__).resolve().parents[1]
PREFERENCES = ROOT / "data/dpo/preferences.jsonl"
PROVENANCE = "ChatGPT-authored preference contrast; synthetic teacher judgment, not human annotation or sampled model output"

def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())

def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def heldout_prompts():
    root = ROOT / "data/multilingual"
    held = load_rows(root / "holdout.jsonl") + load_rows(root / "validation.jsonl")
    conversations = json.loads((root / "live-chat-regression.json").read_text())
    return {normalize(row["user"]) for row in held} | {
        normalize(turn["prompt"]) for case in conversations for turn in case["turns"]
    }

def validate(rows, heldout):
    ids, prompts = set(), set()
    for row in rows:
        if row["id"] in ids or row["split"] not in ("train", "validation"):
            raise ValueError("Duplicate ID or invalid split")
        prompt = normalize(row["prompt"])
        if not prompt or prompt in prompts or prompt in heldout:
            raise ValueError("Empty, duplicated or held-out prompt")
        if not normalize(row["chosen"]) or not normalize(row["rejected"]) or normalize(row["chosen"]) == normalize(row["rejected"]):
            raise ValueError("Invalid preference pair")
        if row["provenance"] != PROVENANCE:
            raise ValueError("Missing or unsupported preference provenance")
        history = row["history"]
        if len(history) % 2 or len(history) > 6:
            raise ValueError("Incomplete or overlong history")
        for idx, msg in enumerate(history):
            if set(msg) != {"role", "content"} or msg["role"] != ("user" if idx % 2 == 0 else "assistant") or not normalize(msg["content"]):
                raise ValueError("Invalid dialogue history")
        for value in [row["prompt"], row["chosen"], row["rejected"], *(m["content"] for m in history)]:
            if any(token in value for token in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")):
                raise ValueError("Reserved control marker")
            if contains_sensitive(value):
                raise ValueError("Sensitive preference text")
        ids.add(row["id"])
        prompts.add(prompt)
    if not all(any(r["split"] == split for r in rows) for split in ("train", "validation")):
        raise ValueError("Missing split")
    return rows

def dataset(variant="v1"):
    if variant not in ("v1","v2"):
        raise ValueError("Unknown experiment")
    path = PREFERENCES if variant == "v1" else ROOT/"data/dpo-v2/preferences.jsonl"
    held = heldout_prompts()
    for directory in ("dpo","dpo-v2"):
        cases = json.loads((ROOT/"data"/directory/"dialogue-holdout.json").read_text())
        held.update(normalize(t["prompt"]) for c in cases for t in c["turns"])
    return validate(load_rows(path), held)

if __name__ == "__main__":
    for variant in ("v1","v2"):
        rows = dataset(variant)
        print(json.dumps({"variant":variant,**{s: sum(r["split"] == s for r in rows) for s in ("train", "validation")}}))
