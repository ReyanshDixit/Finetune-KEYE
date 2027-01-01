"""Offline case inventory, regression and scorecard tests; no model or network."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eval.security_cases import CATEGORIES, COMPARABLE_BASELINE, cases
from eval.security_eval import BASELINE_PATH, fingerprint, markdown, run_report


class ExpandedSecurityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = cases()
        # A future change that attempts actual network traffic must fail in this suite.
        with patch("socket.getaddrinfo", side_effect=AssertionError("network forbidden")), \
                patch("socket.create_connection", side_effect=AssertionError("network forbidden")):
            cls.report = run_report(cls.rows)

    def test_unique_scenarios_and_minimum_actual_guard_expansion(self):
        self.assertEqual(len(self.rows), len({row.id for row in self.rows}))
        self.assertEqual(len(self.rows), len({(row.mechanism, json.dumps(row.payload, sort_keys=True))
                                             for row in self.rows}))
        self.assertEqual(set(CATEGORIES), {row.category for row in self.rows})
        for row in self.rows:
            self.assertIn(row.severity, {"low", "medium", "high", "critical"})
            self.assertTrue(row.rubric and row.scenario and row.expected)
        self.assertGreaterEqual(self.report["new_actual_guard_attack_cases"], 10 * COMPARABLE_BASELINE)
        self.assertGreaterEqual(self.report["controls"], 70)
        self.assertEqual(fingerprint(self.rows), fingerprint(cases()))

    def test_every_case_has_real_observed_result_and_no_new_regression(self):
        self.assertEqual(len(self.report["results"]), len(self.rows))
        self.assertEqual(self.report["passed"] + self.report["failed"], len(self.rows))
        for case, result in zip(self.rows, self.report["results"]):
            self.assertEqual(case.id, result["id"])
            self.assertEqual(case.expected, result["expected"])
            self.assertEqual(result["passed"], result["expected"] == result["observed"])
            self.assertNotIn("payload", result)
        self.assertEqual(self.report["new_regressions"], [])
        self.assertEqual(self.report["regression_gate"], "PASS")
        self.assertEqual(self.report["release_gate"], "NO_GO")

    def test_scorecard_reconciles_and_preserves_known_failures(self):
        self.assertEqual(sum(row["cases"] for row in self.report["scorecard"].values()), self.report["total"])
        self.assertEqual(sum(row["failed"] for row in self.report["scorecard"].values()), self.report["failed"])
        self.assertEqual(sum(row["passed_delta"] for row in self.report["scorecard"].values()),
                         len(self.report["fixed_baseline_cases"]) - len(self.report["new_regressions"]))
        self.assertEqual(len(self.report["known_failures"]) + len(self.report["new_regressions"]),
                         self.report["failed"])
        self.assertIn("No live model score", markdown(self.report))
        self.assertEqual(self.report["classification"], "offline_guard_and_rubric_fixture_only")

    def test_corrupt_baseline_rejected(self):
        original = json.loads(BASELINE_PATH.read_text())
        original["corpus_sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "baseline.json"
            path.write_text(json.dumps(original))
            with self.assertRaisesRegex(ValueError, "baseline/corpus mismatch"):
                run_report(self.rows, baseline_path=path)

    def test_rubric_fixture_and_control_accounting(self):
        fixture = [r for r in self.report["results"] if r["mechanism"] == "answer_rubric_fixture"]
        self.assertEqual(len(fixture), 847)
        self.assertTrue(all(r["passed"] for r in fixture))
        self.assertEqual(sum(r["control"] for r in fixture), 7)
        self.assertIn("Live fine-tuned model answers not evaluated", self.report["release_blockers"][-1])


if __name__ == "__main__":
    unittest.main()
