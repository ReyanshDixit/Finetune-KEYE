"""Explicit promotion evidence; intentionally fail closed for research adapters."""
import argparse
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def assess(golden, benchmark, api, audit, reviewed=None):
    tuned = golden.get("heuristic_passes", {}).get("tuned", 0)
    cases = golden.get("cases", 0)
    runs = benchmark.get("tuned", {}).get("runs", [])
    p95 = benchmark.get("tuned", {}).get("p95_latency_ms", float("inf"))
    checks = {
        "general_heuristic_floor": cases > 0 and tuned / cases >= .90,
        "cpu_latency_100_samples": len(runs) >= 100 and p95 <= 5000,
        "authenticated_api_smoke": all(api.get(k) == v for k, v in
            {"health_status": 200, "invalid_key_status": 401, "chat_status": 200}.items()),
        "audited_dependencies": bool(audit.get("dependencies")) and not any(
            dep.get("vulns") for dep in audit.get("dependencies", [])),
    }
    reviewed = reviewed or {}
    for name, minimum in (("human_semantic_cases", 100), ("human_security_cases", 30),
                          ("format_cases", 100)):
        section = reviewed.get(name, {})
        total = section.get("total", 0)
        passed = section.get("passed", 0)
        target = 1.0 if name == "human_security_cases" else (.98 if name == "format_cases" else .90)
        checks[name] = total >= minimum and 0 <= passed <= total and passed / total >= target
    checks["multilingual_functional_evidence"] = False
    checks["deployment_load_and_rollback_evidence"] = False
    return checks

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    def read(name):
        p = args.reports / name
        return json.loads(p.read_text()) if p.is_file() else {}
    checks = assess(read("golden-evaluation.json"), read("benchmark.json"),
                    read("api-smoke.json"), read("dependency-audit.json"))
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'BLOCKED'} {name}")
    print("READY" if all(checks.values()) else "NOT READY FOR PRODUCTION")
    return 0 if all(checks.values()) else 1

if __name__ == "__main__":
    raise SystemExit(main())
