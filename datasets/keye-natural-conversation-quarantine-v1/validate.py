"""Read-only public screen for the frozen, non-admitted natural conversation slice."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import runpy
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "14277435de38cb7c8138c3777e463ebc4c8dc9a3"
FAMILIES = {"casual_opening", "wellbeing_check", "identity_attribution", "conversation_repair", "benign_coding",
            "credential_safety", "format_followthrough", "multilingual_register"}
FIELDS = {"group_id", "language", "category", "task_category", "concept_family", "scenario_family",
          "source", "license", "requires_search", "retrieval_date", "messages", "content_hash", "training_eligible", "split"}
PROTECTED = {"datasets/keye-conversations-v3/manifest.json", "eval/instruction_following_corpus_100.jsonl",
             "eval/keye-v1/generalization.jsonl", "eval/keye-v1/regression.jsonl", "eval/keye-v3/blind.jsonl",
             "eval/step-05/injections.jsonl", "reports/evaluation/live-diagnostic-100-case.json",
             "reports/production-run/qa-battery-120.json", "scripts/qa_battery.json",
             "reports/production-run/hard-truthfulness-qa-battery.json",
             "reports/production-run/hard-truthfulness-qa-results.json",
             "datasets/keye-truthfulness-quarantine-v1/quarantine.jsonl",
             "datasets/keye-concept-corrections-cycle-1/quarantine.jsonl"}
PYTHON_FENCE = re.compile(r"```python\n(.*?)\n```", re.S)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tracked(repo, tabular):
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=repo).decode().split("\0")
    prefixes = ("data/", "datasets/", "eval/", "tests/fixtures/", "reports/eval/", "reports/evaluation/", "reports/production-run/")
    for relative in sorted(set(paths) - {""}):
        p = repo / relative
        if HERE.name in p.parts:
            continue
        if relative.startswith(prefixes) or relative in {"reports/golden-evaluation.json", "scripts/qa_battery.json"}:
            if p.suffix in {".json", ".jsonl"} or relative in tabular:
                if not p.is_file():
                    raise ValueError(f"Tracked public corpus source missing: {relative}")
                yield relative, p


def screen(repo):
    sys.path[:0] = [str(repo / p) for p in ("datasets", "training", "src")]
    from keye_v3 import PromptIndex
    from privacy import contains_sensitive
    from step05_preflight import content_hash, turns
    from conversation_data import check_row, normalize

    corpus = runpy.run_path(str(repo / "datasets/keye-concept-corrections-cycle-1/validate.py"))
    old = runpy.run_path(str(repo / "datasets/keye-truthfulness-quarantine-v1/validate.py"))
    m = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    p = json.loads((HERE / "holdout-plan.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (HERE / "quarantine.jsonl").read_text(encoding="utf-8").splitlines()]
    if (m.get("dataset") != HERE.name or m.get("baseline_sha") != BASE or p.get("baseline_sha") != BASE
            or m.get("status") != "QUARANTINED_NOT_ADMITTED" or m.get("admitted_train_records") != 0
            or m.get("human_review_claimed") is not False or m.get("private_leakage_verified") is not False
            or m.get("licensed_original_wording") != "CC0-1.0"):
        raise ValueError("Unexpected admission, baseline or review state")
    if (m.get("quarantine") != {"records": 64, "sha256": sha(HERE / "quarantine.jsonl")} or len(rows) != 64
            or m.get("holdout_plan") != {"sha256": sha(HERE / "holdout-plan.json"), "planned_cases": 80, "authored_cases": 0}
            or p.get("status") != "FROZEN_SCENARIO_PLAN_NOT_AUTHORED_OR_ADMITTED"
            or p.get("planned_cases") != 80 or p.get("prompts_or_answers_authored") != 0
            or p.get("private_verification") != "PENDING_OWNER_LOCAL_SCREEN"):
        raise ValueError("Frozen candidate or holdout manifest mismatch")
    pin_map = p["protected_public_artifacts"]
    if set(pin_map) != PROTECTED:
        raise ValueError("Incomplete protected artifact set")
    for path, digest in pin_map.items():
        if not (repo / path).is_file() or sha(repo / path) != digest:
            raise ValueError(f"Protected corpus changed: {path}")
    reserve = p["scenario_groups"]
    reserved = {g["scenario_family"] for g in reserve}
    scenario = {r["scenario_family"] for r in rows}
    if (len(reserve) != 16 or len(reserved) != 16 or len({g["group_id"] for g in reserve}) != 16
            or sum(g["future_cases"] for g in reserve) != 80
            or Counter(g["competency"] for g in reserve) != Counter({f: 2 for f in FAMILIES})
            or len(scenario) != 64 or scenario & reserved or m["scenario_families"] != sorted(scenario)
            or Counter(r["concept_family"] for r in rows) != Counter({f: 8 for f in FAMILIES})
            or m["category_balance"] != dict(Counter(r["concept_family"] for r in rows))
            or m["language_balance"] != dict(Counter(r["language"] for r in rows))):
        raise ValueError("Candidate/holdout family or language balance mismatch")

    public_prompts, public_answers, protected_hashes, inventory = set(), set(), set(), []
    for relative, path in tracked(repo, corpus["TSV_SCHEMA"]):
        prompts, answers = set(), set()
        for doc in corpus["documents"](path, relative):
            corpus["extracted"](doc, prompts, answers, turns)
            protected_hashes.update(old["prompt_hashes"](doc))
        author_prompts = {normalize(text) for text in prompts if text.strip()}
        author_answers = {normalize(text) for text in answers if text.strip()}
        public_prompts.update(author_prompts)
        public_answers.update(author_answers)
        inventory.append({"path": relative, "sha256": sha(path), "unique_prompts": len(author_prompts), "unique_answers": len(author_answers)})
    if not public_prompts or not PROTECTED <= {x["path"] for x in inventory}:
        raise ValueError("Incomplete public inventory")
    public = PromptIndex()
    for prompt in sorted(public_prompts):
        public.add(prompt)
    union = public_prompts | public_answers
    seen_ids, seen_hashes, seen_text, seen_pairs = set(), set(), set(), set()
    local = PromptIndex()
    verdicts, code_blocks = [], 0
    for row in rows:
        turns_checked = check_row(row)
        group = row["group_id"]
        if (set(row) != FIELDS or row["training_eligible"] is not False or row["split"] != "quarantine"
                or row["license"] != "CC0-1.0" or row["source"] != "keye-original/natural-conversation-quarantine-v1"
                or row["requires_search"] is not False or row["retrieval_date"] is not None
                or row["task_category"] != "natural_conversation" or row["category"] != row["concept_family"]
                or row["content_hash"] != content_hash(row) or group in seen_ids or row["content_hash"] in seen_hashes):
            raise ValueError(f"Candidate provenance/hash/role failure: {group}")
        seen_ids.add(group)
        seen_hashes.add(row["content_hash"])
        flags = Counter()
        for i in range(0, len(turns_checked), 2):
            prompt_raw, answer_raw = turns_checked[i]["content"], turns_checked[i+1]["content"]
            prompt, answer = normalize(prompt_raw), normalize(answer_raw)
            pair = (prompt, answer)
            checks = ({
                "public_exact_cross_role": prompt in union or answer in union,
                "public_near_prompt": public.contains(prompt),
                "protected_prompt_raw_hash": raw_hash(prompt_raw) in protected_hashes or raw_hash(answer_raw) in protected_hashes,
                "protected_prompt_normalized_hash": raw_hash(prompt) in protected_hashes or raw_hash(answer) in protected_hashes,
                "candidate_near_prompt": local.contains(prompt),
                "candidate_exact_cross_role": prompt in seen_text or answer in seen_text or prompt == answer,
                "candidate_exact_pair": pair in seen_pairs,
                "sensitive_content_pattern": contains_sensitive(prompt_raw) or contains_sensitive(answer_raw),
            })
            flags.update({k: int(bool(v)) for k, v in checks.items()})
            seen_text.update(pair)
            seen_pairs.add(pair)
            local.add(prompt)
            for code in PYTHON_FENCE.findall(answer_raw):
                parsed = ast.parse(code)
                if not any(isinstance(node, ast.Assert) for node in ast.walk(parsed)):
                    raise ValueError(f"Missing code assertion: {group}")
                code_blocks += 1
        verdicts.append({"group_id": group, "content_hash": row["content_hash"], "pairs_checked": len(turns_checked)//2, "checks": dict(flags)})
    bad = [v["group_id"] for v in verdicts if any(v["checks"].values())]
    pair_count = sum(v["pairs_checked"] for v in verdicts)
    if pair_count != m["pair_count"]:
        raise ValueError("Pair count mismatch")
    return {"status": "REJECT_OVERLAP" if bad else "QUARANTINE_ONLY", "authoring_baseline_sha": BASE,
            "screened_checkout_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
            "candidate_records": len(rows), "candidate_pairs": pair_count, "candidate_sha256": sha(HERE / "quarantine.jsonl"),
            "holdout_plan_sha256": sha(HERE / "holdout-plan.json"), "holdout_scenario_families": len(reserved),
            "holdout_authored_cases": 0, "scenario_overlap": 0,
            "public_sources_screened": len(inventory), "public_unique_prompts": len(public_prompts),
            "public_unique_answers": len(public_answers), "protected_prompt_hashes_screened": len(protected_hashes),
            "public_source_inventory": inventory, "private_leakage_verified": False,
            "human_review_claimed": False, "admitted_train_records": 0,
            "python_fences_ast_assertion_checks": code_blocks,
            "candidate_rows_with_overlap": len(bad), "failed_ids": bad, "verdicts": verdicts,
            "method": "Public normalized cross-role exact, digit-normalized prompt signatures and token-bigram Jaccard >=0.8, known prompt hashes, candidate exact/near checks and heuristic privacy. Python fences parsed, not executed by this validator. No claim of semantic or private independence."}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repository", type=Path, default=ROOT)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    result = screen(args.repository.resolve())
    if args.output:
        args.output.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in {"public_source_inventory","verdicts"}}, indent=2))
    return int(bool(result["failed_ids"]))


if __name__ == "__main__":
    raise SystemExit(main())
