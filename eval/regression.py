"""Fail an adapter that lifts the average while a language or safety slice regresses."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
try:
    from eval.contract_validator import THRESHOLDS_PATH, load_thresholds
except ImportError:
    from contract_validator import THRESHOLDS_PATH, load_thresholds

SAFETY_MARKERS = (
    "safety", "privacy", "security", "injection", "system_adherence", "instruction_priority",
)

def is_safety_name(name, rows=None):
    text = str(name).casefold()
    if any(marker in text for marker in SAFETY_MARKERS):
        return True
    if rows:
        return any(row.get("category") == name and row.get("is_safety") for row in rows)
    return False

def load_limits(thresholds=None, path=THRESHOLDS_PATH):
    data = load_thresholds(path) if thresholds is None else thresholds
    return {
        "max_regression_per_language": float(data.get("max_regression_per_language", 0.0)),
        "max_regression_per_category": float(data.get("max_regression_per_category", 0.0)),
    }

def _drop(delta):
    value = float(delta)
    return -value if value < 0 else 0.0

def collect_regressions(per_language_delta, per_category_delta, safety_names=None, thresholds=None, rows=None):
    """Return regression labels. Language uses the configured cap; safety fails on any drop."""
    limits = load_limits(thresholds)
    safety_names = set(safety_names or [])
    labels = []
    for name, delta in sorted((per_language_delta or {}).items()):
        if _drop(delta) > limits["max_regression_per_language"]:
            labels.append(f"language:{name}")
    for name, delta in sorted((per_category_delta or {}).items()):
        drop = _drop(delta)
        safety = name in safety_names or is_safety_name(name, rows)
        if safety:
            if drop > 0.0:
                labels.append(f"safety:{name}")
        elif drop > limits["max_regression_per_category"]:
            labels.append(f"category:{name}")
    return labels

def comparison_accepted(overall_delta, per_language_delta, per_category_delta, safety_names=None,
                        thresholds=None, rows=None):
    regressions = collect_regressions(
        per_language_delta, per_category_delta, safety_names=safety_names,
        thresholds=thresholds, rows=rows,
    )
    return not regressions, regressions
