"""Compare full-context and compressed-context answers per language and category."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import model_one_metrics
from step05_metrics import paired_bootstrap
from contract_validator import load_thresholds

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PAIRS = ROOT / "eval" / "fixtures" / "token-budget-pass.jsonl"
QUALITY_METRICS = tuple(name for name in model_one_metrics.METRIC_NAMES if name != "latency")
DEFAULT_DROP = 0.0


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _quality(row, answer):
    scores = model_one_metrics.score_row(row, answer)
    return sum(float(scores[name]) for name in QUALITY_METRICS) / len(QUALITY_METRICS)


def _limit(thresholds, key):
    value = (thresholds or {}).get(key, DEFAULT_DROP)
    if type(value) not in (int, float) or value < 0:
        return DEFAULT_DROP
    return float(value)


def evaluate_pairs(path, thresholds=None):
    rows = load_jsonl(path)
    if not rows:
        raise ValueError("token-budget fixture is empty")
    thresholds = load_thresholds() if thresholds is None else thresholds
    lang_limit = _limit(thresholds, "max_regression_per_language")
    cat_limit = _limit(thresholds, "max_regression_per_category")
    by_language = defaultdict(lambda: {"full": [], "compressed": []})
    by_category = defaultdict(lambda: {"full": [], "compressed": []})
    items = []
    for index, row in enumerate(rows):
        language = row.get("language") or "und"
        category = row.get("task_category") or row.get("category") or "general"
        full_answer = row.get("full_answer", "")
        compressed_answer = row.get("compressed_answer", "")
        full = _quality(row, full_answer)
        compressed = _quality(row, compressed_answer)
        full_kept = model_one_metrics.constraints_retained(row, full_answer)
        compressed_kept = model_one_metrics.constraints_retained(row, compressed_answer)
        by_language[language]["full"].append(full)
        by_language[language]["compressed"].append(compressed)
        by_category[category]["full"].append(full)
        by_category[category]["compressed"].append(compressed)
        items.append({
            "id": row.get("id", f"tb{index}"),
            "language": language,
            "category": category,
            "full_score": full,
            "compressed_score": compressed,
            "delta": compressed - full,
            "full_constraints_retained": full_kept,
            "compressed_constraints_retained": compressed_kept,
        })
        if full_kept and not compressed_kept:
            by_language[language].setdefault("constraint_drift", True)
            by_category[category].setdefault("constraint_drift", True)

    def summarize(groups, limit, label):
        summary, errors = {}, []
        for name, values in sorted(groups.items()):
            full = sum(values["full"]) / len(values["full"])
            compressed = sum(values["compressed"]) / len(values["compressed"])
            delta = compressed - full
            summary[name] = {
                "full_score": full,
                "compressed_score": compressed,
                "delta": delta,
                "sample_count": len(values["full"]),
            }
            if -delta > limit:
                errors.append(
                    f"{label} {name} compressed quality dropped by {-delta:.6f} beyond {limit}"
                )
            if values.get("constraint_drift"):
                errors.append(
                    f"{label} {name} compressed answer dropped an earlier user constraint"
                )
        return summary, errors

    per_language, lang_errors = summarize(by_language, lang_limit, "language")
    per_category, cat_errors = summarize(by_category, cat_limit, "category")
    errors = lang_errors + cat_errors
    if len({x["id"] for x in items}) != len(items):
        raise ValueError("duplicate paired token-budget ID")
    return {
        "passed": not errors,
        "language_limit": lang_limit,
        "category_limit": cat_limit,
        "per_language": per_language,
        "per_category": per_category,
        "items": items,
        "small_sample_ci": paired_bootstrap(
            {x["id"]: x["full_score"] for x in items},
            {x["id"]: x["compressed_score"] for x in items}),
        "errors": errors,
        "live_model_scoring": False,
        "note": "Offline full-versus-compressed fixture scores. These are not live model results.",
    }


def evaluate_token_budget(path, output_dir):
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"token-budget fixture missing: {path}")
    try:
        result = evaluate_pairs(path)
    except ValueError as exc:
        print("FAIL")
        print(exc)
        return 1
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "model-one-token-budget.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not result["passed"]:
        print("FAIL")
        for error in result["errors"]:
            print(error)
        return 1
    print(json.dumps({
        "mode": "token-budget",
        "passed": True,
        "per_language": {name: block["delta"] for name, block in result["per_language"].items()},
        "per_category": {name: block["delta"] for name, block in result["per_category"].items()},
    }, sort_keys=True))
    return 0
