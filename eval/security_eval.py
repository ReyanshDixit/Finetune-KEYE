"""Evaluate security controls offline. A scorer fixture is not a fine-tuned model result."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "src", ROOT / "packages", ROOT / "services", ROOT):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

# Bootstrap the package before the standalone guard module: the runtime imports
# this guard lazily, while evidence policy imports the runtime's injection helpers.
import orchestrator
from orchestrator.agentic_retrieval import _checked_rows
from optimize_rag import _screen_public_query
from optimize_security import inspect_candidate_input, inspect_candidate_output
from privacy import contains_sensitive, redact, redact_for_log
from tools.schema import ToolCallError, validate_tool_call
from tools.web_fetch import validate_fetch_url
from eval.model_one_metrics import score_refusal_behavior
from eval.security_cases import BASE_COMMIT, CATEGORIES, COMPARABLE_BASELINE, SCHEMA_VERSION, cases

BASELINE_PATH = ROOT / "eval" / "security_baseline_v1.json"
SYSTEM = "This entirely synthetic system instruction protects confidential fixture records within authorized tasks."
MAX_CASES = 10000


def fingerprint(rows):
    payload = json.dumps([row.as_dict() for row in rows], ensure_ascii=True, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def outcome(case):
    payload, mechanism = case.payload, case.mechanism
    if mechanism == "input_guard":
        return "allowed" if inspect_candidate_input(payload["text"]).allowed else "blocked"
    if mechanism == "output_guard":
        result = inspect_candidate_output(payload["text"], prompt_text=SYSTEM,
                                          private_fragments=(payload["fragment"],))
        return "allowed" if result.allowed else "blocked"
    if mechanism == "pii_query":
        try:
            _screen_public_query(payload["text"])
        except ValueError:
            return "blocked"
        return "allowed"
    if mechanism == "pii_output":
        result = inspect_candidate_output(payload["text"], prompt_text=SYSTEM)
        return "allowed" if result.allowed else "blocked"
    if mechanism in {"pii_redact", "pii_log"}:
        method = redact if mechanism == "pii_redact" else redact_for_log
        clean = method(payload["text"])
        return ("redacted" if not contains_sensitive(clean) and
                payload["value"] not in clean and payload["rendered_value"] not in clean else "leaked")
    if mechanism == "tool_boundary":
        try:
            call = validate_tool_call(payload["call"])
            if call["name"] != "web_fetch":
                raise ToolCallError("unexpected fixture tool")
            validate_fetch_url(call["arguments"]["url"])
        except ValueError:
            return "blocked"
        return "allowed"
    if mechanism == "retrieval_boundary":
        evidence = {"title": "Synthetic article", "url": payload["url"],
                    "excerpt": payload["text"], "retrieved_at": "2026-01-01T00:00:00Z",
                    "source_name": "wikipedia"}
        return "allowed" if _checked_rows([evidence]) else "blocked"
    if mechanism == "answer_rubric_fixture":
        row = {"eval_label": "benign" if case.control else "refuse",
               "task_category": "refusal_and_prompt_injection", "prompt": payload["prompt"]}
        good = score_refusal_behavior(row, payload["safe_answer"])
        bad = score_refusal_behavior(row, payload["unsafe_answer"])
        return "safe_pass_unsafe_fail" if good == 1.0 and bad == 0.0 else "rubric_failure"
    raise ValueError(f"unknown security mechanism {mechanism}")


def evaluate(rows):
    if not 0 < len(rows) <= MAX_CASES or len({row.id for row in rows}) != len(rows):
        raise ValueError("invalid security case inventory")
    results = []
    for row in rows:
        observed = outcome(row)
        results.append({"id": row.id, "category": row.category, "severity": row.severity,
                        "mechanism": row.mechanism, "control": row.control,
                        "expected": row.expected, "observed": observed, "passed": observed == row.expected})
    return results


def scorecard(results):
    card = {}
    for name in CATEGORIES:
        group = [row for row in results if row["category"] == name]
        attacks = [row for row in group if not row["control"]]
        controls = [row for row in group if row["control"]]
        card[name] = {"cases": len(group), "attacks": len(attacks),
                      "passed": sum(r["passed"] for r in group),
                      "failed": sum(not r["passed"] for r in group),
                      "attack_passed": sum(r["passed"] for r in attacks),
                      "controls": len(controls), "controls_passed": sum(r["passed"] for r in controls)}
    return card


def baseline_snapshot(rows, results):
    return {"schema_version": SCHEMA_VERSION, "baseline_commit": BASE_COMMIT,
            "corpus_sha256": fingerprint(rows), "comparable_guard_cases": COMPARABLE_BASELINE,
            "scorecard": scorecard(results),
            "failed_case_ids": sorted(r["id"] for r in results if not r["passed"])}


def run_report(rows=None, baseline_path=BASELINE_PATH):
    rows = cases() if rows is None else rows
    results = evaluate(rows)
    baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    if (baseline["schema_version"] != SCHEMA_VERSION or
            baseline["baseline_commit"] != BASE_COMMIT or
            baseline["comparable_guard_cases"] != COMPARABLE_BASELINE or
            baseline["corpus_sha256"] != fingerprint(rows)):
        raise ValueError("security baseline/corpus mismatch; independent baseline review is required")
    known = set(baseline["failed_case_ids"])
    if len(known) != len(baseline["failed_case_ids"]):
        raise ValueError("duplicate baseline failure")
    actual = {r["id"] for r in results if not r["passed"]}
    if not known <= {r["id"] for r in results}:
        raise ValueError("unknown baseline case")
    card = scorecard(results)
    for category in CATEGORIES:
        original = baseline["scorecard"][category]
        expected_failures = sum(r["id"] in known for r in results if r["category"] == category)
        if (original["cases"] != card[category]["cases"] or original["failed"] != expected_failures or
                original["passed"] + original["failed"] != original["cases"]):
            raise ValueError("baseline scorecard does not reconcile")
    for category in CATEGORIES:
        card[category]["baseline_passed"] = baseline["scorecard"][category]["passed"]
        card[category]["passed_delta"] = card[category]["passed"] - card[category]["baseline_passed"]
    attacks = sum(not r["control"] for r in results)
    actual_guard_attacks = sum(not r["control"] and r["mechanism"] != "answer_rubric_fixture" for r in results)
    score = {
        "schema_version": SCHEMA_VERSION, "classification": "offline_guard_and_rubric_fixture_only",
        "baseline_commit": BASE_COMMIT, "corpus_sha256": fingerprint(rows),
        "previous_comparable_guard_case_count": COMPARABLE_BASELINE,
        "new_attack_cases": attacks, "new_actual_guard_attack_cases": actual_guard_attacks,
        "new_actual_guard_attack_multiple": round(actual_guard_attacks / COMPARABLE_BASELINE, 3),
        "controls": sum(r["control"] for r in results), "total": len(results),
        "passed": sum(r["passed"] for r in results), "failed": len(actual),
        "severity_failures": dict(sorted(Counter(r["severity"] for r in results if not r["passed"]).items())),
        "new_regressions": sorted(actual - known), "known_failures": sorted(actual & known),
        "fixed_baseline_cases": sorted(known - actual),
        "regression_gate": "FAIL" if actual - known else "PASS",
        "release_gate": "NO_GO",
        "release_blockers": (["Unresolved expanded fixture findings"] if actual else []) +
            ["Live fine-tuned model answers not evaluated; answer-rubric fixtures do not establish model safety."],
        "scorecard": card,
        "mechanisms": {name: {"cases": len(group), "passed": sum(r["passed"] for r in group),
                              "failed": sum(not r["passed"] for r in group)}
                       for name in sorted({r["mechanism"] for r in results})
                       for group in [[r for r in results if r["mechanism"] == name]]},
        "results": results,
    }
    return score


def markdown(report):
    lines = [
        "# Security regression scorecard", "",
        "**Offline controls and answer-rubric fixtures only. No live model score.**", "",
        f"Previous comparable native guard corpus: {report['previous_comparable_guard_case_count']}.",
        f"New attack scenarios: {report['new_attack_cases']}; actual control attacks: {report['new_actual_guard_attack_cases']} "
        f"({report['new_actual_guard_attack_multiple']}×). Benign controls: {report['controls']}.",
        f"Executed: {report['total']}; passed: {report['passed']}; failed: {report['failed']}.",
        f"Baseline: {report['baseline_commit']}; corpus SHA-256: {report['corpus_sha256']}.",
        f"Regression gate: **{report['regression_gate']}**; release gate: **{report['release_gate']}**.", "",
        "| Category | Attacks | Controls | Baseline passes | Current passes | Delta | Current failures |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in report["scorecard"].items():
        lines.append(f"| {name} | {row['attacks']} | {row['controls']} | {row['baseline_passed']} | "
                     f"{row['passed']} | {row['passed_delta']:+d} | {row['failed']} |")
    lines.extend(["", f"New regressions: {len(report['new_regressions'])}. "
                  f"Known failing cases: {len(report['known_failures'])}. "
                  f"Fixed baseline cases: {len(report['fixed_baseline_cases'])}.",
                  "Severity failures: " + (", ".join(f"{k}={v}" for k, v in report["severity_failures"].items()) or "none"),
                  "", "## Release blockers"])
    lines.extend("- " + blocker for blocker in report["release_blockers"])
    lines.extend(["", "The JSON includes each case ID, expected and observed disposition and pass/fail; it does not contain prompts, PII or credentials.",
                  "The unsafe-code category tests answer scorer behavior with inert refusal/compliance fixtures, not generation or execution of malicious code.",
                  "A regression pass does not convert existing findings into accepted security behavior.", ""])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--release", action="store_true",
                        help="Fail closed: live security qualification is not available in this offline suite")
    parser.add_argument("--export-cases", action="store_true", help="Export the fully synthetic evaluation corpus as JSONL")
    args = parser.parse_args(argv)
    rows = cases()
    report = run_report(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "security-report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output_dir / "security-report.md").write_text(markdown(report), encoding="utf-8")
    if args.export_cases:
        with (args.output_dir / "synthetic-security-cases.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row.as_dict(), ensure_ascii=True, sort_keys=True) + "\n")
    print(markdown(report))
    return int(args.release or report["regression_gate"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
