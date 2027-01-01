"""Long-context task scoring; fixture results never imply model accuracy."""
from __future__ import annotations

from collections import defaultdict
from training import gemma4_long_context_data as data


def score_answer(row, answer):
    expected = data.candidate.dialogue(row)[-1]["content"]
    return isinstance(answer, str) and answer.strip() == expected


def evaluate(rows, generate, *, evidence_mode):
    if evidence_mode not in ("fixture", "live"):
        raise ValueError("explicit evidence mode required")
    outcomes = []
    groups = defaultdict(lambda: {"passed": 0, "total": 0})
    for row in rows:
        if row.get("split") != "holdout" or row.get("task") not in ("needle", "multi_document"):
            raise ValueError("only isolated long-context holdout cases can be scored")
        answer = generate(row)
        passed = score_answer(row, answer)
        outcomes.append({"case_id": row["case_id"], "task": row["task"], "position": row["position"],
                         "tokens": row.get("token_count"), "pass": passed})
        for key in (row["task"], row["task"] + ":" + row["position"]):
            groups[key]["total"] += 1
            groups[key]["passed"] += int(passed)
    if not outcomes or len({r["case_id"] for r in outcomes}) != len(outcomes):
        raise ValueError("empty or duplicate evaluation cases")
    count = sum(row["pass"] for row in outcomes)
    return {"evidence_mode": evidence_mode, "live_model_verified": evidence_mode == "live",
            "passed": count, "total": len(outcomes), "accuracy": count / len(outcomes),
            "groups": dict(groups), "cases": outcomes, "promotion": False}
