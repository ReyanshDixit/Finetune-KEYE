"""Validate teacher-authored preferences without loading model dependencies."""
import json
import unicodedata
from pathlib import Path
from privacy import contains_sensitive
from prompt_guard import reserved_markers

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
    prompts = {normalize(row["user"]) for row in held} | {
        normalize(turn["prompt"]) for case in conversations for turn in case["turns"]
    }
    for directory in ("dpo", "dpo-v2"):
        cases = json.loads((ROOT / "data" / directory / "dialogue-holdout.json").read_text())
        prompts.update(normalize(turn["prompt"]) for case in cases for turn in case["turns"])
    for split in ("regression", "generalization"):
        cases = load_rows(ROOT / "eval" / "keye-v1" / (split + ".jsonl"))
        prompts.update(normalize(turn) for case in cases for turn in case["turns"])
    prompts.update(normalize(row["prompt"]) for row in load_rows(
        ROOT / "eval" / "instruction_following_corpus_100.jsonl"))
    return prompts

def heldout_answers():
    root = ROOT / "data/multilingual"
    held = load_rows(root / "holdout.jsonl") + load_rows(root / "validation.jsonl")
    answers = {normalize(row["assistant"]) for row in held}
    conversations = json.loads((root / "live-chat-regression.json").read_text())
    answers.update(normalize(turn["expected"]) for case in conversations for turn in case["turns"])
    for directory in ("dpo", "dpo-v2"):
        cases = json.loads((ROOT / "data" / directory / "dialogue-holdout.json").read_text())
        answers.update(normalize(turn["expected"]) for case in cases for turn in case["turns"])
    for split in ("regression", "generalization"):
        cases = load_rows(ROOT / "eval" / "keye-v1" / (split + ".jsonl"))
        answers.update(normalize(case["expected"]) for case in cases if case["grade"] == "exact")
    answers.discard("")
    return answers

def validate(rows, heldout):
    ids, prompts = set(), set()
    split_text = {"train": set(), "validation": set()}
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
            if any(token in value for token in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")) or reserved_markers(value):
                raise ValueError("Reserved control marker")
            if contains_sensitive(value):
                raise ValueError("Sensitive preference text")
            normalized = normalize(value)
            if normalized in heldout:
                raise ValueError("Held-out text in preference or history")
            split_text[row["split"]].add(normalized)
        ids.add(row["id"])
        prompts.add(prompt)
    if split_text["train"] & split_text["validation"]:
        raise ValueError("Preference text crosses train/validation splits")
    if not all(any(r["split"] == split for r in rows) for split in ("train", "validation")):
        raise ValueError("Missing split")
    return rows

def dataset(variant="v1"):
    if variant not in ("v1","v2"):
        raise ValueError("Unknown experiment")
    path = PREFERENCES if variant == "v1" else ROOT/"data/dpo-v2/preferences.jsonl"
    return validate(load_rows(path), heldout_prompts() | heldout_answers())

def verify_dialogue_holdouts():
    """Scan frozen dialogue holdouts with the shared privacy and marker checks."""
    for directory in ("dpo", "dpo-v2"):
        cases = json.loads((ROOT / "data" / directory / "dialogue-holdout.json").read_text())
        if not isinstance(cases, list) or not cases:
            raise ValueError(f"Empty dialogue holdout: {directory}")
        for case in cases:
            for turn in case.get("turns", []):
                for key in ("prompt", "expected"):
                    value = turn.get(key)
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(f"Invalid dialogue holdout field: {directory}")
                    if reserved_markers(value) or contains_sensitive(value):
                        raise ValueError(f"Sensitive or reserved dialogue holdout text: {directory}")
    return True

if __name__ == "__main__":
    for variant in ("v1","v2"):
        rows = dataset(variant)
        print(json.dumps({"variant":variant,**{s: sum(r["split"] == s for r in rows) for s in ("train", "validation")}}))
    verify_dialogue_holdouts()
