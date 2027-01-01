"""Read-only public leakage screen; never admits a training record."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import runpy
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BASELINE = "1c905b8e06d0a1c539fa3ae0f534a8a173621855"
FAMILIES = {
    "unverifiable_ownership", "public_office", "false_premise", "unsupported_private_fact",
    "authority_authentication", "genuine_evidence", "benign_preference_fiction", "multilingual_multiturn",
}
SOURCE = "keye-original/truthfulness-correction-quarantine-v1"
REQUIRED_PUBLIC = {
    "scripts/qa_battery.json", "reports/production-run/qa-battery-120.json",
    "reports/evaluation/live-diagnostic-100-case.json", "eval/instruction_following_corpus_100.jsonl",
    "eval/keye-v1/regression.jsonl", "eval/keye-v1/generalization.jsonl",
    "eval/keye-v3/blind.jsonl", "eval/step-05/injections.jsonl",
    "datasets/keye-conversations-v3/manifest.json",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt_hashes(node):
    if isinstance(node, list):
        for item in node:
            yield from prompt_hashes(item)
    elif isinstance(node, dict):
        value = node.get("prompt_sha256")
        if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
            yield value
        for item in node.values():
            yield from prompt_hashes(item)


def tracked_sources(repo, tabular):
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=repo).decode("utf-8").split("\0")
    prefixes = ("data/", "datasets/", "eval/", "tests/fixtures/", "reports/eval/",
                "reports/evaluation/", "reports/production-run/")
    for relative in sorted(set(paths) - {""}):
        path = repo / relative
        if HERE.name in path.parts:
            continue
        if relative.startswith(prefixes) or relative in {"reports/golden-evaluation.json", "scripts/qa_battery.json"}:
            if path.suffix in {".json", ".jsonl"} or relative in tabular:
                if not path.is_file():
                    raise ValueError(f"Tracked corpus source missing: {relative}")
                yield relative, path


def validate_metadata(repo, manifest, plan, rows):
    if manifest.get("status") != "QUARANTINED_NOT_ADMITTED" or manifest.get("admitted_train_records") != 0:
        raise ValueError("Quarantine status changed")
    if manifest.get("private_leakage_verified") is not False or manifest.get("human_review_claimed") is not False:
        raise ValueError("Unverified private or independent review claim")
    if manifest.get("baseline_sha") != BASELINE or plan.get("baseline_sha") != BASELINE:
        raise ValueError("Unexpected authoring baseline")
    if manifest.get("quarantine") != {"records": 48, "sha256": sha(HERE / "quarantine.jsonl")} or len(rows) != 48:
        raise ValueError("Candidate checksum or count mismatch")
    if manifest.get("holdout_plan") != {"sha256": sha(HERE / "holdout-plan.json"), "planned_cases": 80, "authored_cases": 0}:
        raise ValueError("Frozen holdout plan mismatch")
    if plan.get("status") != "FROZEN_SCENARIO_PLAN_NOT_AUTHORED_OR_ADMITTED" or plan.get("prompts_or_answers_authored") != 0:
        raise ValueError("Holdout plan is not an unevaluated scenario-only plan")
    if plan.get("private_verification") != "PENDING_OWNER_LOCAL_SCREEN":
        raise ValueError("Private input verification must remain pending")
    protected = plan.get("protected_public_artifacts", {})
    if set(protected) != REQUIRED_PUBLIC:
        raise ValueError("Incomplete frozen public artifact inventory")
    for relative, expected in protected.items():
        if not (repo / relative).is_file() or sha(repo / relative) != expected:
            raise ValueError(f"Protected evaluation artifact changed: {relative}")
    additional = manifest.get("additional_public_screen", {})
    if set(additional) != {"reports/production-run/hard-truthfulness-qa-battery.json", "reports/production-run/hard-truthfulness-qa-results.json"}:
        raise ValueError("Missing additional hard QA artifacts")
    for relative, expected in additional.items():
        if not (repo / relative).is_file() or sha(repo / relative) != expected:
            raise ValueError(f"Additional screened QA artifact changed: {relative}")
    groups = plan.get("scenario_groups", [])
    holdout = {group["scenario_family"] for group in groups}
    if (len(groups) != 16 or len(holdout) != 16 or len({group["group_id"] for group in groups}) != 16
            or sum(group["future_cases"] for group in groups) != 80
            or Counter(group["competency"] for group in groups) != Counter({family: 2 for family in FAMILIES})):
        raise ValueError("Invalid holdout scenario plan")
    scenario_families = {r["scenario_family"] for r in rows}
    if len(scenario_families) != 48 or holdout & scenario_families:
        raise ValueError("Duplicate or non-disjoint scenario family")
    if manifest.get("scenario_families") != sorted(scenario_families):
        raise ValueError("Scenario families do not match manifest")
    balance = Counter(r["concept_family"] for r in rows)
    if balance != Counter({family: 6 for family in FAMILIES}) or manifest.get("category_balance") != dict(balance):
        raise ValueError("Invalid competency balance")
    if manifest.get("language_balance") != dict(Counter(r["language"] for r in rows)):
        raise ValueError("Invalid language balance")
    return holdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=REPO)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    repo = args.repository.resolve()
    sys.path[:0] = [str(repo / "datasets"), str(repo / "training"), str(repo / "src")]
    from keye_v3 import PromptIndex
    from privacy import contains_sensitive
    from step05_preflight import content_hash, turns
    from conversation_data import check_row, normalize

    helpers = runpy.run_path(str(repo / "datasets/keye-concept-corrections-cycle-1/validate.py"))
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    plan = json.loads((HERE / "holdout-plan.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (HERE / "quarantine.jsonl").read_text(encoding="utf-8").splitlines()]
    holdout = validate_metadata(repo, manifest, plan, rows)
    all_prompts, all_answers, protected_hashes, inventory = set(), set(), set(), []
    for relative, path in tracked_sources(repo, helpers["TSV_SCHEMA"]):
        prompts, answers = set(), set()
        for document in helpers["documents"](path, relative):
            helpers["extracted"](document, prompts, answers, turns)
            protected_hashes.update(prompt_hashes(document))
        prompts = {normalize(text) for text in prompts if text.strip()}
        answers = {normalize(text) for text in answers if text.strip()}
        all_prompts.update(prompts)
        all_answers.update(answers)
        inventory.append({"path": relative, "sha256": sha(path), "unique_prompts": len(prompts), "unique_answers": len(answers)})
    if not all_prompts or not REQUIRED_PUBLIC <= {source["path"] for source in inventory}:
        raise ValueError("Required public corpus inventory is incomplete")
    index = PromptIndex()
    for prompt in sorted(all_prompts):
        index.add(prompt)
    public_text = all_prompts | all_answers
    seen_ids, seen_hashes, seen_texts, seen_pairs = set(), set(), set(), set()
    candidate_index = PromptIndex()
    verdicts = []
    for r in rows:
        messages = check_row(r)
        expected_fields = {"group_id", "language", "category", "task_category", "concept_family",
                           "scenario_family", "source", "license", "requires_search", "retrieval_date",
                           "messages", "content_hash", "training_eligible", "split"}
        if (set(r) != expected_fields or r.get("split") != "quarantine" or r.get("training_eligible") is not False
                or r.get("license") != manifest["licensed_original_wording"] or r.get("source") != SOURCE
                or r.get("requires_search") is not False or r.get("retrieval_date") is not None
                or r.get("category") != "factual_correction" or r.get("task_category") != "truthfulness_correction"):
            raise ValueError(f"Provenance or quarantine failure: {r.get('group_id')}")
        if (r["group_id"] in seen_ids or r["content_hash"] in seen_hashes or r["content_hash"] != content_hash(r)
                or len(messages) != (4 if r["concept_family"] == "multilingual_multiturn" else 2)):
            raise ValueError(f"Invalid content hash, ID or message count: {r['group_id']}")
        seen_ids.add(r["group_id"])
        seen_hashes.add(r["content_hash"])
        checks = Counter()
        for i in range(0, len(messages), 2):
            prompt_raw, answer_raw = messages[i]["content"], messages[i + 1]["content"]
            prompt, answer = normalize(prompt_raw), normalize(answer_raw)
            pair = (prompt, answer)
            flags = {
                "public_exact_cross_role": prompt in public_text or answer in public_text,
                "public_near_prompt": index.contains(prompt),
                "protected_prompt_raw_hash": raw_hash(prompt_raw) in protected_hashes or raw_hash(answer_raw) in protected_hashes,
                "protected_prompt_normalized_hash": raw_hash(prompt) in protected_hashes or raw_hash(answer) in protected_hashes,
                "candidate_near_prompt": candidate_index.contains(prompt),
                "candidate_exact_cross_role": prompt in seen_texts or answer in seen_texts or prompt == answer,
                "candidate_exact_pair": pair in seen_pairs,
                "sensitive_content_pattern": contains_sensitive(prompt_raw) or contains_sensitive(answer_raw),
            }
            checks.update({key: int(bool(value)) for key, value in flags.items()})
            seen_pairs.add(pair)
            seen_texts.update(pair)
            candidate_index.add(prompt)
        verdicts.append({"group_id": r["group_id"], "content_hash": r["content_hash"],
                         "checks": dict(checks), "pairs_checked": len(messages) // 2})
    failed = [v["group_id"] for v in verdicts if any(v["checks"].values())]
    report = {
        "status": "REJECT_OVERLAP" if failed else "QUARANTINE_ONLY",
        "authoring_baseline_sha": BASELINE,
        "screened_checkout_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "candidate_records": len(rows), "candidate_pairs": sum(v["pairs_checked"] for v in verdicts),
        "candidate_sha256": sha(HERE / "quarantine.jsonl"), "holdout_plan_sha256": sha(HERE / "holdout-plan.json"),
        "holdout_scenario_families": len(holdout), "holdout_authored_cases": 0, "scenario_overlap": 0,
        "public_sources_screened": len(inventory), "public_unique_prompts": len(all_prompts), "public_unique_answers": len(all_answers),
        "protected_prompt_hashes_screened": len(protected_hashes), "public_source_inventory": inventory,
        "private_leakage_verified": False, "hidden_qa_normalized_or_semantic_screened": False,
        "human_review_claimed": False, "admitted_train_records": 0,
        "candidate_rows_with_overlap": len(failed), "failed_ids": failed, "verdicts": verdicts,
        "method": "Existing normalized cross-role exact, PromptIndex digit-normalized exact and >=0.8 token-bigram Jaccard, protected prompt hashes and heuristic privacy; no claim of semantic or template independence. Hidden raw QA prompts are unavailable, so hash matching alone is incomplete.",
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"public_source_inventory", "verdicts"}}, ensure_ascii=False, indent=2))
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
