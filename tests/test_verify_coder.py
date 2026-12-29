import copy
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from verify_coder import checked_execute, validate_generations, validate_repairs, verification


class CodingVerificationTests(unittest.TestCase):
    def setUp(self):
        self.scenarios = [{"id": "fixture-python", "language": "python", "task": "Return ten.", "solution": "return 10"},
                          {"id": "fixture-rust", "language": "rust", "task": "Return eleven.", "solution": "11"}]
        self.records = []
        for scenario in self.scenarios:
            stages = ("draft", "revised") if scenario["language"] == "python" else ("draft",)
            self.records.append({"id": scenario["id"], "language": scenario["language"],
                                 "task": scenario["task"], "reference": scenario["solution"],
                                 **{variant: {stage: {"content": "fixture"} for stage in stages}
                                    for variant in ("base", "tuned")}})

    def test_full_generation_coverage(self):
        self.assertEqual(len(validate_generations(self.scenarios, self.records)), 2)
        for mutation in (self.records[:1], self.records + self.records[:1],
                         [self.records[0], {**self.records[1], "id": "unknown"}]):
            with self.subTest(mutation=mutation):
                with self.assertRaises(ValueError):
                    validate_generations(self.scenarios, mutation)

    def test_generation_identity_and_stage_are_checked(self):
        for key, value in (("language", "rust"), ("reference", "changed"), ("task", "changed")):
            rows = copy.deepcopy(self.records)
            rows[0][key] = value
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                validate_generations(self.scenarios, rows)
        rows = copy.deepcopy(self.records)
        del rows[0]["tuned"]["revised"]
        with self.assertRaisesRegex(ValueError, "generation content"):
            validate_generations(self.scenarios, rows)

    def test_repair_requires_exact_prior_failure_coverage(self):
        scenarios = {self.scenarios[0]["id"]: self.scenarios[0]}
        gid = self.scenarios[0]["id"]
        prior = [{"id": gid, "variant": v, "stage": s,
                  "verdict": {"status": "fail" if (v, s) == ("tuned", "revised") else "pass"}}
                 for v in ("base", "tuned") for s in ("draft", "revised")]
        repair = {"id": gid, "previous_verdict": {"status": "fail"}, "repair": {"content": "fixture"}}
        self.assertEqual(set(validate_repairs(scenarios, prior, [repair])), {gid})
        for old, new in ((prior[:-1], [repair]), (prior, []), (prior, [repair, repair]),
                         (prior, [{**repair, "previous_verdict": {"status": "pass"}}])):
            with self.assertRaises(ValueError):
                validate_repairs(scenarios, old, new)

    def test_infrastructure_error_is_not_a_verdict(self):
        with patch("verify_coder.execute", return_value={"status": "infrastructure_error"}):
            with self.assertRaisesRegex(RuntimeError, "infrastructure failure"):
                checked_execute("fixture", ["fixture"])

    def test_mocked_execution_reports_only_python_and_preserves_historical_files(self):
        with patch("verify_coder.execute", return_value={"status": "pass"}) as execute,              patch("verify_coder.Path.write_text") as write:
            verification()
            self.assertEqual(execute.call_count, 15)
            payload = json.loads(write.call_args.args[0])
            self.assertEqual(len(payload["records"]), 12)
            self.assertEqual(payload["executed_python_groups"], 3)
            self.assertEqual(len(payload["unsupported_group_ids"]), 5)

    def test_historical_preflight_never_executes(self):
        with patch("verify_coder.execute", side_effect=AssertionError("No code may execute")) as execute:
            verification(validate_only=True)
            verification(repair=True, validate_only=True)
            execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
