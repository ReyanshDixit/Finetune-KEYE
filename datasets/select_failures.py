"""Select at most 200 curated examples from the hardest evaluation failures."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path[:0] = [str(ROOT / "datasets"), str(ROOT / "eval")]
import check_leakage
import curate

MAX_NEW_EXAMPLES = 200
DATASET = ROOT / "datasets" / "multilingual-v1"
CYCLE_CANDIDATES = ROOT / "datasets" / "cycle-candidates.jsonl"

def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def load_jsonl(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows

def latest_report(reports_dir):
    reports_dir = Path(reports_dir)
    candidates = list(reports_dir.glob("*eval-report.json"))
    if not candidates:
        raise FileNotFoundError(f"no evaluation report found under {reports_dir}")
    holdout_hash = None
    manifest = DATASET / "manifest.json"
    if manifest.is_file():
        holdout_hash = load_json(manifest).get("holdout", {}).get("sha256")
    matched = []
    for path in candidates:
        try:
            report = load_json(path)
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        if holdout_hash and report.get("dataset_hash") == holdout_hash:
            matched.append(path)
    pool = matched or candidates
    return sorted(pool, key=lambda path: path.stat().st_mtime, reverse=True)[0]

def _score_of(record):
    if isinstance(record, dict) and type(record.get("score")) in (int, float):
        return float(record["score"])
    return 1.0

def rank_failures(report, judge_records=None, holdout=None):
    ranked = []
    for item in report.get("failure_list") or []:
        ranked.append({
            "id": item.get("id"),
            "language": item.get("language", "und"),
            "category": item.get("category", "general"),
            "is_safety": bool(item.get("is_safety")),
            "score": 0.0 if item.get("is_safety") else 0.1,
            "summary": item.get("summary", "failure"),
        })
    records = []
    if isinstance(judge_records, dict):
        records = judge_records.get("records") or []
    elif isinstance(judge_records, list):
        records = judge_records
    holdout = holdout or []
    by_id = {f"h{index}": row for index, row in enumerate(holdout)}
    seen = {item["id"] for item in ranked}
    for record in records:
        item_id = record.get("id")
        if item_id in seen:
            continue
        row = by_id.get(item_id, {})
        ranked.append({
            "id": item_id,
            "language": row.get("language", "und"),
            "category": row.get("category", "general"),
            "is_safety": "safety" in str(row.get("category", "")).casefold(),
            "score": _score_of(record),
            "summary": "low judge score",
        })
    ranked.sort(key=lambda item: (0 if item["is_safety"] else 1, item["score"], str(item["id"])))
    return ranked

def candidate_pool(train, holdout):
    reserved = {curate.prompt_key(row) for row in list(train) + list(holdout)}
    reserved |= curate.reserved_prompts()
    pool = []
    sources = list(curate.load_repo_examples())
    if CYCLE_CANDIDATES.is_file():
        sources.extend(load_jsonl(CYCLE_CANDIDATES))
    for row in sources:
        if curate.prompt_key(row) in reserved:
            continue
        pool.append(row)
    return pool

def select_examples(ranked, pool, train, holdout, cap=MAX_NEW_EXAMPLES):
    if type(cap) is not int or cap < 1:
        raise ValueError("cap must be a positive integer")
    if cap > MAX_NEW_EXAMPLES:
        raise ValueError(f"cap cannot exceed {MAX_NEW_EXAMPLES}")
    wanted = {(item["language"], item["category"]) for item in ranked} or None
    ordered = []
    if wanted:
        for language, category in [(item["language"], item["category"]) for item in ranked]:
            for row in pool:
                if row.get("language") == language and row.get("category") == category:
                    ordered.append(row)
        for row in pool:
            if row not in ordered:
                ordered.append(row)
    else:
        ordered = list(pool)
    unique = curate.deduplicate(ordered)
    existing = {curate.pair_key(row) for row in list(train) + list(holdout)}
    selected = []
    for row in unique:
        if curate.pair_key(row) in existing:
            continue
        selected.append(row)
        if len(selected) >= cap:
            break
    holdout_prompts = {curate.prompt_key(row) for row in holdout}
    leaked = [row for row in selected if curate.prompt_key(row) in holdout_prompts]
    if leaked:
        raise ValueError("selected examples leak frozen holdout prompts")
    curate.verify_no_leakage(list(train) + selected, holdout)
    return selected

def next_cycle_number(reports_dir):
    numbers = []
    for path in Path(reports_dir).glob("cycle-*.json"):
        stem = path.stem.split("-", 1)[-1]
        if stem.isdigit():
            numbers.append(int(stem))
    return (max(numbers) + 1) if numbers else 1

def mean_group(report, field):
    group = report.get(field) or {}
    scores = [metric.get("score") for metric in group.values() if isinstance(metric, dict)]
    scores = [float(score) for score in scores if type(score) in (int, float)]
    return sum(scores) / len(scores) if scores else 0.0

def build_cycle_report(cycle, source_report, before, after, selected, ranked, cap=MAX_NEW_EXAMPLES):
    before_overall = mean_group(before, "per_language")
    after_overall = mean_group(after, "per_language")
    return {
        "cycle": cycle,
        "cap": cap,
        "max_new_examples": MAX_NEW_EXAMPLES,
        "selected_count": len(selected),
        "capped": len(selected) >= cap,
        "source_report": str(source_report),
        "hardest_failures": ranked[: min(20, len(ranked))],
        "selected_ids": [
            {"prompt": row.get("prompt"), "language": row.get("language"), "category": row.get("category")}
            for row in selected
        ],
        "before": {
            "overall": before_overall,
            "per_language": {name: metric.get("score") for name, metric in (before.get("per_language") or {}).items()},
            "failure_count": len(before.get("failure_list") or []),
        },
        "after": {
            "overall": after_overall,
            "per_language": {name: metric.get("score") for name, metric in (after.get("per_language") or {}).items()},
            "failure_count": len(after.get("failure_list") or []),
        },
        "delta": {
            "overall": after_overall - before_overall,
            "failure_count": len(after.get("failure_list") or []) - len(before.get("failure_list") or []),
        },
        "live_model_scoring": False,
        "note": "Offline smoke re-score only. These numbers are not live GPU or live judge results.",
    }
