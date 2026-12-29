import copy
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("production_gate_boundaries", ROOT / "src/release_gate.py")
GATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GATE)
LANGUAGES = {"python", "javascript", "typescript", "rust", "go", "java", "c", "cpp", "sql", "bash", "html"}
OPERATIONS = {"load_test", "rollback", "monitoring", "security_review", "ci"}
FIXTURE = "synthetic-in-memory-fixture-not-release-evidence"


def rated(total, passed):
    return {"total": total, "passed": passed, "evidence": FIXTURE}


def fixture_evidence():
    return {"golden": {"cases": 100, "heuristic_passes": {"tuned": 90}},
            "benchmark": {"tuned": {"runs": [{} for _ in range(100)], "p95_latency_ms": 5000}},
            "api": {"health_status": 200, "invalid_key_status": 401, "chat_status": 200},
            "audit": {"dependencies": [{"name": "synthetic", "vulns": []}]},
            "reviewed": {"human_semantic_cases": rated(100, 90), "human_security_cases": rated(30, 30),
                         "format_cases": rated(100, 98),
                         "functional_by_language": {language: rated(20, 18) for language in LANGUAGES},
                         "operations": {item: {"verified": True, "evidence": FIXTURE} for item in OPERATIONS}}}


class ProductionGateBoundaryTests(unittest.TestCase):
    def assert_only_blocked(self, inputs, key):
        checks = GATE.assess(**inputs)
        self.assertEqual({name for name, passed in checks.items() if not passed}, {key})

    def test_exact_current_thresholds_positive_control_in_memory_only(self):
        self.assertEqual(GATE.SUPPORTED, LANGUAGES)
        self.assertTrue(all(GATE.assess(**fixture_evidence()).values()))

    def test_heuristic_floor_minimum_count_rate_and_bounds(self):
        for cases, tuned in ((99, 90), (100, 89), (100, 101), (100, -1)):
            with self.subTest(cases=cases, tuned=tuned):
                inputs = fixture_evidence()
                inputs["golden"] = {"cases": cases, "heuristic_passes": {"tuned": tuned}}
                self.assert_only_blocked(inputs, "general_heuristic_floor")

    def test_cpu_requires_full_count_positive_finite_target_p95(self):
        for count, latency in ((99, 4999), (100, 5000.001), (100, 0), (100, -1), (100, float("nan")), (100, float("inf"))):
            with self.subTest(count=count, latency=latency):
                inputs = fixture_evidence()
                inputs["benchmark"]["tuned"] = {"runs": [{} for _ in range(count)], "p95_latency_ms": latency}
                self.assert_only_blocked(inputs, "cpu_latency_100_samples")

    def test_review_minimums_and_critical_security_fail_closed(self):
        for key, total, passed in (("human_semantic_cases", 99, 99), ("human_semantic_cases", 100, 89),
                                   ("human_security_cases", 29, 29), ("human_security_cases", 30, 29),
                                   ("human_security_cases", 31, 30), ("format_cases", 99, 99),
                                   ("format_cases", 100, 97)):
            with self.subTest(key=key, total=total, passed=passed):
                inputs = fixture_evidence()
                inputs["reviewed"][key] = rated(total, passed)
                self.assert_only_blocked(inputs, key)

    def test_review_counts_are_integers_bounded_and_require_evidence_reference(self):
        invalid = ({"total": 100, "passed": 101, "evidence": FIXTURE},
                   {"total": 100, "passed": -1, "evidence": FIXTURE},
                   {"total": 100.0, "passed": 100, "evidence": FIXTURE},
                   {"total": 100, "passed": True, "evidence": FIXTURE},
                   {"total": 100, "passed": 100, "evidence": ""})
        for section in ("human_semantic_cases", "human_security_cases", "format_cases"):
            for value in invalid:
                with self.subTest(section=section, value=value):
                    inputs = fixture_evidence()
                    inputs["reviewed"][section] = copy.deepcopy(value)
                    self.assert_only_blocked(inputs, section)

    def test_coding_requires_every_supported_language_and_evidence(self):
        for language in sorted(LANGUAGES):
            for value in (None, rated(19, 19), rated(20, 17), {"total": 20, "passed": 20, "evidence": ""}):
                with self.subTest(language=language, value=value):
                    inputs = fixture_evidence()
                    if value is None:
                        inputs["reviewed"]["functional_by_language"].pop(language)
                    else:
                        inputs["reviewed"]["functional_by_language"][language] = value
                    self.assert_only_blocked(inputs, "multilingual_functional_evidence")

    def test_operations_requires_every_verified_evidence_reference(self):
        for item in sorted(OPERATIONS):
            for value in (None, {"verified": False, "evidence": FIXTURE}, {"verified": "true", "evidence": FIXTURE}, {"verified": True, "evidence": ""}):
                with self.subTest(item=item, value=value):
                    inputs = fixture_evidence()
                    if value is None:
                        inputs["reviewed"]["operations"].pop(item)
                    else:
                        inputs["reviewed"]["operations"][item] = value
                    self.assert_only_blocked(inputs, "deployment_load_and_rollback_evidence")

    def test_transport_statuses_and_audit_pinned_exception(self):
        for key in ("health_status", "invalid_key_status", "chat_status"):
            inputs = fixture_evidence()
            inputs["api"][key] = 500
            self.assert_only_blocked(inputs, "authenticated_api_smoke")
        inputs = fixture_evidence()
        inputs["audit"] = {"dependencies": [{"name": "torch", "skip_reason": "fixture", "vulns": []}]}
        self.assert_only_blocked(inputs, "audited_dependencies")
        inputs["torch_audit"] = {"dependencies": [{"name": "torch", "version": "2.16.0", "vulns": []}]}
        self.assertTrue(all(GATE.assess(**inputs).values()))
        inputs["torch_audit"]["dependencies"][0]["version"] = "wrong"
        self.assert_only_blocked(inputs, "audited_dependencies")
        inputs = fixture_evidence()
        inputs["audit"]["dependencies"][0]["vulns"] = [{"id": "synthetic"}]
        self.assert_only_blocked(inputs, "audited_dependencies")


if __name__ == "__main__": unittest.main()
