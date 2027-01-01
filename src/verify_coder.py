"""Run Python functional checks in independent containers; never on the host."""

if __name__ == "__main__":
    raise SystemExit('Historical non-Gemma model command is retired. Use ./run.sh start for managed Gemma or ./run.sh candidate-train for the audited candidate trainer.')
import argparse
import json
from pathlib import Path
from code_sandbox import execute
from coding_data import readfile

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("base", "tuned")
STAGES = ("draft", "revised")


def indexed(records, key):
    result = {}
    for row in records:
        identity = key(row)
        if identity in result:
            raise ValueError("Duplicate coding evaluation record")
        result[identity] = row
    return result


def validate_generations(scenarios, records):
    expected = indexed(scenarios, lambda row: row["id"])
    actual = indexed(records, lambda row: row["id"])
    if actual.keys() != expected.keys():
        raise ValueError("Missing or unknown held-out coding scenario")
    for gid, row in actual.items():
        scenario = expected[gid]
        if (row.get("language") != scenario["language"] or row.get("task") != scenario["task"]
                or row.get("reference") != scenario["solution"]):
            raise ValueError("Coding generation scenario identity mismatch")
        stages = STAGES if scenario["language"] == "python" else ("draft",)
        for variant in VARIANTS:
            for stage in stages:
                part = row.get(variant, {}).get(stage, {})
                if not isinstance(part.get("content"), str):
                    raise ValueError("Missing or invalid coding generation content")
    return actual


def validate_repairs(scenarios, prior, repairs):
    expected = {(gid, variant, stage) for gid in scenarios for variant in VARIANTS for stage in STAGES}
    verdicts = indexed(prior, lambda row: (row["id"], row["variant"], row["stage"]))
    if verdicts.keys() != expected:
        raise ValueError("Incomplete or unknown prior functional verdict")
    failures = {}
    for (gid, variant, stage), row in verdicts.items():
        verdict = row.get("verdict", {})
        if verdict.get("status") not in {"pass", "fail", "rejected", "timeout"}:
            raise ValueError("Invalid prior functional verdict")
        if variant == "tuned" and stage == "revised" and verdict["status"] != "pass":
            failures[gid] = verdict
    actual = indexed(repairs, lambda row: row["id"])
    if actual.keys() != failures.keys():
        raise ValueError("Missing or unknown coding repair record")
    for gid, row in actual.items():
        if row.get("previous_verdict") != failures[gid] or not isinstance(row.get("repair", {}).get("content"), str):
            raise ValueError("Coding repair provenance mismatch")
    return actual


def checked_execute(code, tests):
    verdict = execute(code, tests)
    if verdict["status"] == "infrastructure_error":
        raise RuntimeError("Sandbox infrastructure failure")
    return verdict


def verification(repair=False, validate_only=False):
    heldout = [row for row in readfile(ROOT / "data/coding/scenarios.jsonl") if row["split"] == "test"]
    scenarios = {row["id"]: row for row in heldout if row["language"] == "python"}
    generated = json.loads((ROOT / "reports/coder-generations.json").read_text())["records"]
    actual = validate_generations(heldout, generated)
    unsupported = sorted(gid for gid in actual if gid not in scenarios)
    if repair:
        report = json.loads((ROOT / "reports/coder-test-guided-repair.json").read_text())
        prior = json.loads((ROOT / "reports/coder-functional.json").read_text())["records"]
        repair_rows = validate_repairs(scenarios, prior, report["records"])
    else:
        repair_rows = {}
    if validate_only:
        print(json.dumps({"classification": "structural_only_not_execution_evidence",
                          "heldout_groups": len(heldout), "python_groups": len(scenarios),
                          "unsupported_group_ids": unsupported, "repair_groups": len(repair_rows)}, sort_keys=True))
        return
    out = []
    if repair:
        for gid, row in repair_rows.items():
            scenario = scenarios[gid]
            if checked_execute(scenario["solution"], scenario["tests"])["status"] != "pass":
                raise RuntimeError(f"Reference fixture failed for {gid}")
            result = checked_execute(row["repair"]["content"], scenario["tests"])
            out.append({"id": gid, "previous_verdict": row["previous_verdict"], "verdict": result})
        target = "coder-repair-verification.json"
    else:
        for gid, scenario in scenarios.items():
            row = actual[gid]
            if checked_execute(scenario["solution"], scenario["tests"])["status"] != "pass":
                raise RuntimeError(f"Reference fixture failed for {gid}")
            for variant in VARIANTS:
                for stage in STAGES:
                    verdict = checked_execute(row[variant][stage]["content"], scenario["tests"])
                    item = {"id": gid, "variant": variant, "stage": stage, "verdict": verdict}
                    out.append(item)
                    print(json.dumps(item), flush=True)
        target = "coder-functional.json"
    (ROOT / "reports" / target).write_text(json.dumps({"records": out,
        "python_test_groups": len(scenarios), "executed_python_groups": len({row["id"] for row in out}),
        "unsupported_group_ids": unsupported,
        "note": "Only Python execution verified. Other languages require language-specific test harnesses."}, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repair", action="store_true")
    p.add_argument("--validate-only", action="store_true")
    args = p.parse_args()
    verification(args.repair, args.validate_only)
