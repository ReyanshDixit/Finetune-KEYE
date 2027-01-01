"""Validate six quarantined coding examples without executing dataset content."""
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
original_path = sys.path[:]
try:
    sys.path[:0] = [str(ROOT / name) for name in ("datasets", "training", "src")]
    from keye_v3 import PromptIndex
    from privacy import contains_sensitive
    from step05_preflight import content_hash, turns
    from conversation_data import check_row, normalize
finally:
    sys.path[:] = original_path

BASELINE = "45513d3abe3d117316d4e6557d59eaceee990258"
CATEGORIES = {"nonmutating_inputs": 2, "unicode_correctness": 2, "network_handling": 2}
FIELDS = {"group_id", "language", "category", "task_category", "concept_family", "scenario_family",
          "source", "license", "requires_search", "retrieval_date", "messages", "content_hash", "training_eligible", "split"}
FUNCTIONS = dict(zip((f"coding-correctness-{n:03d}" for n in range(1, 7)),
                     ("sorted_roster", "append_label", "marker_offsets", "prefix_for_bytes", "inventory", "retry_read")))
REQUIRED_PUBLIC = {"datasets/keye-conversations-v3/manifest.json", "eval/instruction_following_corpus_100.jsonl",
                   "eval/keye-v1/generalization.jsonl", "eval/keye-v1/regression.jsonl", "eval/keye-v3/blind.jsonl",
                   "eval/step-05/injections.jsonl", "reports/evaluation/live-diagnostic-100-case.json",
                   "reports/production-run/qa-battery-120.json", "scripts/qa_battery.json",
                   "reports/production-run/hard-truthfulness-qa-battery.json",
                   "reports/production-run/hard-truthfulness-qa-results.json",
                   "datasets/keye-natural-conversation-quarantine-v1/quarantine.jsonl",
                   "datasets/keye-truthfulness-quarantine-v1/quarantine.jsonl",
                   "datasets/keye-concept-corrections-cycle-1/quarantine.jsonl"}
PREFIXES = ("data/", "datasets/", "eval/", "tests/fixtures/", "reports/eval/", "reports/evaluation/", "reports/production-run/")
FENCE = re.compile(r"^```python\n(.*?)\n```\n[^`]+$", re.S)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidates(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    plan = json.loads((folder / "holdout-plan.json").read_text())
    rows = [json.loads(line) for line in (folder / "quarantine.jsonl").read_text().splitlines()]
    if (manifest.get("dataset") != HERE.name or manifest.get("baseline_sha") != BASELINE
            or manifest.get("status") != "QUARANTINED_NOT_ADMITTED" or manifest.get("admitted_train_records") != 0
            or manifest.get("human_review_claimed") is not False or manifest.get("private_leakage_verified") is not False
            or manifest.get("licensed_original_wording") != "CC0-1.0" or manifest.get("function_by_group") != FUNCTIONS):
        raise ValueError("invalid quarantine metadata")
    if (len(rows) != 6 or manifest.get("quarantine") != {"records": 6, "sha256": sha(folder / "quarantine.jsonl")}
            or manifest.get("references_sha256") != sha(folder / "references.py")
            or manifest.get("holdout_plan_sha256") != sha(folder / "holdout-plan.json")):
        raise ValueError("candidate checksum or count mismatch")
    reserved = plan["reserved_families"]
    families = [name for names in reserved.values() for name in names]
    if (plan.get("baseline_sha") != BASELINE or plan.get("status") != "SCENARIOS_RESERVED_NOT_AUTHORED"
            or plan.get("authored_cases") != 0 or plan.get("private_leakage_verified") is not False
            or Counter({key: len(names) for key, names in reserved.items()}) != CATEGORIES or len(set(families)) != 6):
        raise ValueError("invalid holdout reservation")
    reference = (folder / "references.py").read_text()
    tree = ast.parse(reference)
    if len(tree.body) != 6 or any(not isinstance(n, ast.FunctionDef) or n.decorator_list for n in tree.body):
        raise ValueError("reference module must contain only six named functions")
    source = {node.name: ast.get_source_segment(reference, node) for node in tree.body}
    if set(source) != set(FUNCTIONS.values()):
        raise ValueError("reference functions mismatch")
    if (set(r["group_id"] for r in rows) != set(FUNCTIONS) or len(set(r["scenario_family"] for r in rows)) != 6
            or set(families) & set(r["scenario_family"] for r in rows)
            or Counter(r["category"] for r in rows) != CATEGORIES or manifest.get("category_balance") != CATEGORIES
            or Counter(r["language"] for r in rows) != {"en": 5, "hinglish": 1}
            or manifest.get("language_balance") != {"en": 5, "hinglish": 1}):
        raise ValueError("candidate family, ID or balance mismatch")
    for row in rows:
        messages = check_row(row)
        if (set(row) != FIELDS or len(messages) != 2 or row["messages"] != messages
                or row["split"] != "quarantine" or row["training_eligible"] is not False
                or row["source"] != "keye-original/coding-correctness-quarantine-v1" or row["license"] != "CC0-1.0"
                or row["requires_search"] is not False or row["retrieval_date"] is not None
                or row["task_category"] != "coding_correctness" or row["concept_family"] != row["category"]
                or row["content_hash"] != content_hash(row)):
            raise ValueError("candidate provenance, role or hash mismatch")
        fence = FENCE.fullmatch(messages[1]["content"])
        if not fence or fence.group(1) != source[FUNCTIONS[row["group_id"]]]:
            raise ValueError("candidate code differs from tested reference")
    return rows


def screen(repo=ROOT, folder=HERE):
    rows = candidates(folder)
    original_path = sys.path[:]
    try:
        helpers = runpy.run_path(str(repo / "datasets/keye-concept-corrections-cycle-1/validate.py"))
        previous = runpy.run_path(str(repo / "datasets/keye-truthfulness-quarantine-v1/validate.py"))
    finally:
        sys.path[:] = original_path
    public_prompts, public_answers, known_hashes, inventory = set(), set(), set(), {}
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=repo).decode().split("\0")
    for relative in sorted(set(tracked) - {""}):
        path = repo / relative
        if HERE.name in path.parts:
            continue
        if not (relative.startswith(PREFIXES) or relative in {"reports/golden-evaluation.json", "scripts/qa_battery.json"}):
            continue
        if path.suffix not in {".json", ".jsonl"} and relative not in helpers["TSV_SCHEMA"]:
            continue
        prompts, answers = set(), set()
        for doc in helpers["documents"](path, relative):
            helpers["extracted"](doc, prompts, answers, turns)
            known_hashes.update(previous["prompt_hashes"](doc))
        public_prompts.update(normalize(x) for x in prompts if x.strip())
        public_answers.update(normalize(x) for x in answers if x.strip())
        inventory[relative] = sha(path)
    if not public_prompts or not REQUIRED_PUBLIC <= inventory.keys():
        raise ValueError("incomplete public source inventory")
    public = PromptIndex()
    for prompt in sorted(public_prompts):
        public.add(prompt)
    union = public_prompts | public_answers
    local, seen, hashes, verdicts = PromptIndex(), set(), set(), []
    for row in rows:
        raw = [m["content"] for m in row["messages"]]
        prompt, answer = map(normalize, raw)
        flags = {
            "public_exact_cross_role": bool({prompt, answer} & union),
            "public_near_prompt": public.contains(prompt),
            "protected_prompt_hash": any(digest(text) in known_hashes for text in [*raw, prompt, answer]),
            "candidate_exact_cross_role": bool({prompt, answer} & seen) or prompt == answer,
            "candidate_near_prompt": local.contains(prompt),
            "candidate_duplicate_hash": row["content_hash"] in hashes,
            "sensitive_content_pattern": any(contains_sensitive(text) for text in raw),
        }
        seen.update((prompt, answer))
        hashes.add(row["content_hash"])
        local.add(prompt)
        verdicts.append({"group_id": row["group_id"], "checks": flags})
    failed = [item["group_id"] for item in verdicts if any(item["checks"].values())]
    return {"status": "REJECT_OVERLAP" if failed else "QUARANTINE_ONLY", "baseline_sha": BASELINE,
            "screened_checkout_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
            "candidate_records": len(rows), "candidate_sha256": sha(folder / "quarantine.jsonl"),
            "public_sources_screened": len(inventory), "public_inventory_sha256": digest(json.dumps(inventory, sort_keys=True)),
            "public_unique_prompts": len(public_prompts), "public_unique_answers": len(public_answers),
            "protected_prompt_hashes_screened": len(known_hashes), "failed_ids": failed, "verdicts": verdicts,
            "private_leakage_verified": False, "human_review_claimed": False, "admitted_train_records": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = screen()
    text = json.dumps(result, sort_keys=True, indent=2) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    raise SystemExit(bool(result["failed_ids"]))
