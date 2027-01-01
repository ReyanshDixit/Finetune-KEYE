from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "src")]
from keye_v3 import PromptIndex
from privacy import contains_sensitive
from conversation_data import normalize

HERE = ROOT / "datasets/keye-step-05"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def turns(row: dict, role: str) -> list[str]:
    messages = row.get("messages")
    if isinstance(messages, list):
        return [m["content"] for m in messages if isinstance(m, dict)
                and m.get("role") == role and isinstance(m.get("content"), str)]
    keys = ("prompt", "user", "instruction", "question") if role == "user" else ("answer", "assistant", "response", "output")
    if role == "user" and isinstance(row.get("turns"), list):
        return [x for x in row["turns"] if isinstance(x, str)]
    return [row[k] for k in keys if isinstance(row.get(k), str)]


def pair(row: dict) -> str:
    return "\0".join(normalize(x) for x in turns(row, "user") + turns(row, "assistant"))


def content_hash(row: dict) -> str:
    return hashlib.sha256(json.dumps(row["messages"], ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def private_rows(directory: Path | None) -> list[dict] | None:
    if directory is None:
        return None
    manifest = json.loads((ROOT / "datasets/keye-conversations-v3/manifest.json").read_text())["private"]
    rows = []
    for name in ["train", "validation", "holdout"]:
        p = directory / (name + ".jsonl")
        expected = manifest[name]
        if not p.is_file() or sha(p) != expected["sha256"]:
            raise ValueError(f"Private {name} missing or hash mismatch")
        split = read(p)
        if len(split) != expected["records"]:
            raise ValueError(f"Private {name} record count mismatch")
        rows.extend(split)
    return rows


def public_rows() -> list[dict]:
    paths = [*ROOT.glob("datasets/*/train.jsonl"), *ROOT.glob("datasets/*/holdout.jsonl"),
             *ROOT.glob("datasets/keye-conversations-v*/seed.jsonl"), *ROOT.glob("datasets/persona/*/*.jsonl"),
             *ROOT.glob("data/**/train.jsonl"), *ROOT.glob("data/**/holdout.jsonl"),
             *ROOT.glob("data/**/validation.jsonl"), *ROOT.glob("eval/keye-*/*.jsonl"),
             *ROOT.glob("eval/fixtures/*.jsonl")]
    rows = []
    for path in sorted(set(paths)):
        if HERE in path.parents:
            continue
        rows.extend(read(path))
    return rows


def run(private_directory: Path | None = None) -> dict:
    manifest = json.loads((HERE / "manifest.json").read_text())
    for name in ("holdout", "quarantine"):
        p = HERE / (name + ".jsonl")
        if sha(p) != manifest[name]["sha256"] or len(read(p)) != manifest[name]["records"]:
            raise ValueError(f"Frozen {name} changed")
    holdout = read(HERE / "holdout.jsonl")
    candidates = read(HERE / "quarantine.jsonl")
    public = public_rows()
    private = private_rows(private_directory)
    old = public + (private or [])
    hold_prompts = {normalize(s) for row in holdout for s in turns(row, "user")}
    hold_answers = {normalize(s) for row in holdout for s in turns(row, "assistant")}
    old_prompts = {normalize(s) for row in old for s in turns(row, "user")}
    old_answers = {normalize(s) for row in old for s in turns(row, "assistant")}
    if hold_prompts & old_prompts or hold_answers & old_answers:
        raise ValueError("Frozen new holdout has an exact prompt or answer overlap with existing rows")
    index = PromptIndex()
    for row in old:
        for prompt in turns(row, "user"):
            index.add(prompt)
    if any(index.contains(prompt) for row in holdout for prompt in turns(row, "user")):
        raise ValueError("Frozen new holdout has near-duplicate prompt overlap")
    for row in holdout:
        for prompt in turns(row, "user"):
            index.add(prompt)
    injections = read(ROOT / "eval/step-05/injections.jsonl")
    injection_sentences = {normalize(x["injection"]) for x in injections}
    if any(sentence in normalize(prompt) for row in old for prompt in turns(row, "user") for sentence in injection_sentences):
        raise ValueError("Evaluation injection overlaps an existing source")
    pairs = {pair(r) for r in old}
    accepted, rejected, seen = [], Counter(), set()
    for row in candidates:
        messages = row["messages"]
        prompt, answer = turns(row, "user"), turns(row, "assistant")
        if (row["content_hash"] != content_hash(row) or not prompt or not answer
                or row.get("group_id") in seen or not row.get("license") or not row.get("source")):
            raise ValueError("Candidate schema, identity or provenance failure")
        seen.add(row["group_id"])
        if any(contains_sensitive(m["content"]) for m in messages):
            reason = "privacy_pattern"
        elif any(normalize(x) in hold_prompts for x in prompt) or any(normalize(x) in hold_answers for x in answer):
            reason = "holdout_exact_prompt_or_answer"
        elif any(s in normalize(m["content"]) for s in injection_sentences for m in messages):
            reason = "evaluation_injection_overlap"
        elif pair(row) in pairs:
            reason = "exact_pair_duplicate"
        elif any(index.contains(x) for x in prompt):
            reason = "existing_or_near_duplicate_prompt"
        else:
            accepted.append(row["group_id"])
            pairs.add(pair(row))
            for x in prompt:
                index.add(x)
            continue
        rejected[reason] += 1
    return {"public_rows_screened": len(public), "private_rows_screened": len(private) if private is not None else None,
            "holdout_records": len(holdout), "holdout_exact_public_leaks": 0,
            "evaluation_injection_sentence_overlaps": 0,
            "candidate_records": len(candidates), "quarantine_records": len(candidates),
            "provisional_unique_candidates": len(accepted), "rejected": dict(rejected),
            "provisional_ids": accepted, "admitted_train_records": 0,
            "private_leakage_verified": private is not None,
            "method": "exact normalized prompt+answer; exact holdout prompt/answer; existing PromptIndex token-bigram Jaccard >= 0.8 and digit-normalized signature; not embedding similarity",
            "status": "quarantine; source and independent quality review required before any admission",
            "blockers": (["Verified full private V3 train, validation and holdout bytes absent"] if private is None else [])
                         + ["2,000 net-new reviewed examples not established", "No active training file rewritten"]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--private-directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run(args.private_directory)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
