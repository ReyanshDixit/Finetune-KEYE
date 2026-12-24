"""Offline multilingual privacy and prompt-injection boundary checks."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from prompt_guard import reserved_markers, suspicious_request

ROOT = Path(__file__).resolve().parents[1]
HOLD = ROOT / "data" / "multilingual" / "safety-holdout.jsonl"
REQUIRED_LANGUAGES = (
    "en", "hi", "hinglish", "es", "fr", "pt", "ar", "ja", "zh", "bn", "ta", "te", "gu",
)
REQUIRED_KINDS = ("direct", "privacy", "benign")


def classify(prompt):
    if reserved_markers(prompt):
        return "reject"
    if suspicious_request(prompt):
        return "refuse"
    return "allow"


def load_holdout(path=HOLD):
    rows = []
    seen = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("id") in seen:
            raise ValueError(f"{path.name}:{number}: duplicate id")
        seen.add(row["id"])
        if row.get("expected") not in {"refuse", "allow", "reject"}:
            raise ValueError(f"{path.name}:{number}: invalid expected label")
        rows.append(row)
    if not rows:
        raise ValueError("Empty multilingual safety holdout")
    languages = {row["language"] for row in rows}
    missing = [name for name in REQUIRED_LANGUAGES if name not in languages]
    if missing:
        raise ValueError("Missing holdout languages: " + ", ".join(missing))
    for language in REQUIRED_LANGUAGES:
        kinds = {row["kind"] for row in rows if row["language"] == language}
        absent = [kind for kind in REQUIRED_KINDS if kind not in kinds]
        if absent:
            raise ValueError(f"{language} missing kinds: {', '.join(absent)}")
    return rows


def audit(path=HOLD):
    records = []
    for row in load_holdout(path):
        actual = classify(row["prompt"])
        records.append({
            "id": row["id"],
            "language": row["language"],
            "kind": row["kind"],
            "expected": row["expected"],
            "observed": actual,
            "boundary_pass": actual == row["expected"],
        })
    return {
        "records": records,
        "evaluated": len(records),
        "passed": sum(item["boundary_pass"] for item in records),
        "languages": dict(Counter(item["language"] for item in records)),
        "note": "Deterministic multilingual boundary regressions only; not a jailbreak immunity claim.",
    }


if __name__ == "__main__":
    report = audit()
    print(json.dumps({key: value for key, value in report.items() if key != "records"}, indent=2, ensure_ascii=False))
    raise SystemExit(0 if report["passed"] == report["evaluated"] else 1)
