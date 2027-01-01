"""Public-only, read-only leakage screen for a quarantined correction slice."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

PROMPT_KEYS = ("prompt", "user", "instruction", "question", "task", "input", "injection")
ANSWER_KEYS = ("answer", "assistant", "response", "output", "expected", "reference", "chosen", "rejected", "base_answer", "candidate_answer")
TSV_SCHEMA = {
    "data/multilingual/conversation.tsv": (2, 3),
    "data/multilingual/holdout.tsv": (1, 2),
    "data/quality-v2/authoring.tsv": (2, 3),
    "data/quality-v2/holdout.tsv": (1, 2),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def documents(path: Path, relative: str):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    yield json.loads(line)
    elif path.suffix == ".json":
        yield json.loads(path.read_text(encoding="utf-8"))
    elif relative in TSV_SCHEMA:
        prompt_col, answer_col = TSV_SCHEMA[relative]
        with path.open(encoding="utf-8", newline="") as source:
            for row in csv.reader(source, delimiter="\t"):
                if row and len(row) > max(prompt_col, answer_col):
                    yield {"prompt": row[prompt_col], "answer": row[answer_col]}


def extracted(node, prompts: set[str], answers: set[str], turns):
    if isinstance(node, list):
        for item in node:
            extracted(item, prompts, answers, turns)
    elif isinstance(node, dict):
        prompts.update(turns(node, "user"))
        answers.update(turns(node, "assistant"))
        for key in PROMPT_KEYS:
            if isinstance(node.get(key), str):
                prompts.add(node[key])
        for key in ANSWER_KEYS:
            if isinstance(node.get(key), str):
                answers.add(node[key])
        role, content = node.get("role"), node.get("content")
        if isinstance(content, str):
            if role == "user":
                prompts.add(content)
            elif role == "assistant":
                answers.add(content)
        for key, value in node.items():
            if key in {"turns", "history"} and isinstance(value, list):
                prompts.update(text for text in value if isinstance(text, str))
            if isinstance(value, (dict, list)):
                extracted(value, prompts, answers, turns)


def tracked_sources(repo: Path):
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=repo).decode("utf-8").split("\0")
    for relative in sorted(set(files) - {""}):
        path = repo / relative
        if "keye-concept-corrections-cycle-1" in path.parts:
            continue
        if relative.startswith(("data/", "datasets/", "eval/", "tests/fixtures/", "reports/eval/")) or relative == "reports/golden-evaluation.json":
            if path.suffix in {".json", ".jsonl"} or relative in TSV_SCHEMA:
                if not path.is_file():
                    raise ValueError(f"Tracked source missing: {relative}")
                yield relative, path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=REPO)
    parser.add_argument("--qa-prompts", type=Path, help="Optional local JSONL of JSON string prompts; only counts/hashes are reported")
    parser.add_argument("--qa-scope", choices=("relevant-only", "complete"), default="relevant-only")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    repo = args.repository.resolve()
    sys.path[:0] = [str(repo / "datasets"), str(repo / "training"), str(repo / "src")]
    from step05_preflight import content_hash, turns
    from keye_v3 import PromptIndex
    from conversation_data import check_row, normalize
    from privacy import contains_sensitive

    candidate_path = HERE / "quarantine.jsonl"
    rows = [json.loads(line) for line in candidate_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    if manifest["quarantine"] != {"records": len(rows), "sha256": sha(candidate_path)} or not 1 <= len(rows) <= 20:
        raise ValueError("Candidate count or checksum invalid")
    if manifest["status"] != "QUARANTINED_NOT_ADMITTED" or manifest["admitted_train_records"] != 0 or manifest["private_leakage_verified"] is not False:
        raise ValueError("Candidate manifest must remain quarantined")

    public_prompts, public_answers = set(), set()
    sources = []
    for relative, path in tracked_sources(repo):
        prompts, answers = set(), set()
        for item in documents(path, relative):
            extracted(item, prompts, answers, turns)
        prompts = {normalize(x) for x in prompts if x.strip()}
        answers = {normalize(x) for x in answers if x.strip()}
        public_prompts.update(prompts)
        public_answers.update(answers)
        sources.append({"path": relative, "sha256": sha(path), "unique_prompts": len(prompts), "unique_answers": len(answers)})
    if not public_prompts:
        raise ValueError("No accessible public prompts")
    public = PromptIndex()
    for prompt in sorted(public_prompts):
        public.add(prompt)

    qa_prompts = set()
    if args.qa_prompts:
        for line in args.qa_prompts.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                if not isinstance(item, str) or not item.strip():
                    raise ValueError("Expected nonempty JSON string per QA prompt line")
                qa_prompts.add(normalize(item))
    if args.qa_scope == "complete" and len(qa_prompts) < 60:
        raise ValueError("Declared complete QA scope requires at least 60 distinct supplied prompts")
    qa = PromptIndex()
    for prompt in sorted(qa_prompts):
        qa.add(prompt)

    seen_ids, seen_hashes, seen_pairs, seen_answers = set(), set(), set(), set()
    seen_prompts = PromptIndex()
    verdicts = []
    for row in rows:
        candidate_id = row.get("group_id")
        messages = check_row(row)
        if row.get("split") != "quarantine" or row.get("training_eligible") is not False or row.get("license") != manifest["licensed_original_wording"]:
            raise ValueError(f"Quarantine boundary violated: {candidate_id}")
        if row["content_hash"] != content_hash(row) or candidate_id in seen_ids or row["content_hash"] in seen_hashes:
            raise ValueError(f"Content hash or ID invalid: {candidate_id}")
        if row.get("concept_family") not in manifest["source_references"] or row.get("requires_search") is not False or row.get("retrieval_date") is not None:
            raise ValueError(f"Provenance or retrieval metadata invalid: {candidate_id}")
        seen_ids.add(candidate_id)
        seen_hashes.add(row["content_hash"])
        prompt, answer = normalize(messages[0]["content"]), normalize(messages[1]["content"])
        if len(messages) != 2:
            raise ValueError(f"Expected exactly one user/assistant pair: {candidate_id}")
        overlap = {
            "public_exact_prompt": prompt in public_prompts,
            "public_near_prompt": public.contains(prompt),
            "public_exact_answer": answer in public_answers,
            "qa_exact_prompt": prompt in qa_prompts,
            "qa_near_prompt": qa.contains(prompt),
            "candidate_near_prompt": seen_prompts.contains(prompt),
            "candidate_exact_answer": answer in seen_answers,
            "candidate_exact_pair": (prompt, answer) in seen_pairs,
            "sensitive_content_pattern": any(contains_sensitive(m["content"]) for m in messages),
        }
        verdicts.append({"group_id": candidate_id, "content_hash": row["content_hash"], "checks": overlap})
        seen_prompts.add(prompt)
        seen_pairs.add((prompt, answer))
        seen_answers.add(answer)
    if dict(Counter(x["concept_family"] for x in rows)) != manifest["category_balance"] or dict(Counter(x["language"] for x in rows)) != manifest["language_balance"]:
        raise ValueError("Candidate balance manifest mismatch")
    overlaps = sum(any(x["checks"].values()) for x in verdicts)
    report = {
        "status": "QUARANTINE_ONLY" if not overlaps else "REJECT_OVERLAP",
        "baseline_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "candidate_records": len(rows), "candidate_sha256": sha(candidate_path),
        "public_sources_screened": len(sources), "public_unique_prompts": len(public_prompts), "public_unique_answers": len(public_answers),
        "public_source_inventory": sources, "qa_prompt_count": len(qa_prompts), "qa_scope": args.qa_scope if args.qa_prompts else "not_supplied",
        "qa_prompt_sha256": sorted(hashlib.sha256(x.encode()).hexdigest() for x in qa_prompts),
        "qa_declared_complete_list_screened": bool(args.qa_prompts and args.qa_scope == "complete" and not overlaps),
        "qa_complete_corpus_independently_verified": False,
        "private_leakage_verified": False, "admitted_train_records": 0, "candidate_rows_with_overlap": overlaps,
        "method": "Existing check_row, content_hash, normalize, privacy screen and PromptIndex (normalized exact, digit-normalized signature and >=0.8 token-bigram Jaccard); exact answer/pair checks. Lexical screening, not semantic equivalence.",
        "verdicts": verdicts,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return int(bool(overlaps))


if __name__ == "__main__":
    raise SystemExit(main())
