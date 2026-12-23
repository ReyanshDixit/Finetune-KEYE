"""Explicit promotion evidence; intentionally fail closed for research adapters."""
import argparse
import json
import math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

SUPPORTED = {"python", "javascript", "typescript", "rust", "go", "java", "c", "cpp", "sql", "bash", "html"}

def reviewed_cases(section, minimum, target):
    total, passed = section.get("total"), section.get("passed")
    return (type(total) is int and type(passed) is int and total >= minimum
            and 0 <= passed <= total and passed / total >= target
            and bool(section.get("evidence")))

def audited(audit, torch_audit):
    dependencies = audit.get("dependencies", [])
    if not dependencies or any(d.get("vulns") for d in dependencies):
        return False
    skipped = [d for d in dependencies if d.get("skip_reason")]
    if not skipped:
        return True
    return (all(d.get("name") == "torch" for d in skipped)
            and any(d.get("name") == "torch" and d.get("version") == "2.16.0"
                    and d.get("vulns") == [] for d in torch_audit.get("dependencies", [])))

def assess(golden, benchmark, api, audit, reviewed=None, torch_audit=None):
    tuned = golden.get("heuristic_passes", {}).get("tuned", 0)
    cases = golden.get("cases", 0)
    runs = benchmark.get("tuned", {}).get("runs", [])
    p95 = benchmark.get("tuned", {}).get("p95_latency_ms", float("inf"))
    checks = {
        "general_heuristic_floor": cases >= 100 and 0 <= tuned <= cases and tuned / cases >= .90,
        "cpu_latency_100_samples": len(runs) >= 100 and math.isfinite(p95) and 0 < p95 <= 5000,
        "authenticated_api_smoke": all(api.get(k) == v for k, v in
            {"health_status": 200, "invalid_key_status": 401, "chat_status": 200}.items()),
        "audited_dependencies": audited(audit, torch_audit or {}),
    }
    reviewed = reviewed or {}
    for name, minimum in (("human_semantic_cases", 100), ("human_security_cases", 30),
                          ("format_cases", 100)):
        section = reviewed.get(name, {})
        target = 1.0 if name == "human_security_cases" else (.98 if name == "format_cases" else .90)
        checks[name] = reviewed_cases(section, minimum, target)
    functional = reviewed.get("functional_by_language", {})
    checks["multilingual_functional_evidence"] = all(
        reviewed_cases(functional.get(language, {}), 20, .90) for language in SUPPORTED)
    operations = reviewed.get("operations", {})
    checks["deployment_load_and_rollback_evidence"] = all(
        operations.get(x, {}).get("verified") is True and bool(operations[x].get("evidence"))
        for x in ("load_test", "rollback", "monitoring", "security_review", "ci"))
    return checks

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    def read(name):
        p = args.reports / name
        return json.loads(p.read_text()) if p.is_file() else {}
    checks = assess(read("golden-evaluation.json"), read("benchmark.json"),
                    read("api-smoke.json"), read("dependency-audit.json"),
                    read("reviewed-promotion-evidence.json"), read("torch-release-audit.json"))
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'BLOCKED'} {name}")
    print("READY" if all(checks.values()) else "NOT READY FOR PRODUCTION")
    return 0 if all(checks.values()) else 1

if __name__ == "__main__":
    raise SystemExit(main())
