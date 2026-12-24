import copy, unittest
from pathlib import Path
from contract_validator import load_json, load_thresholds, validate_report, validate_thresholds

ROOT = Path(__file__).resolve().parents[1]
SHA = "a" * 64

def valid_report():
    metric = {"score": 0.94, "sample_count": 40,
              "confidence_interval": {"lower": 0.91, "upper": 0.97, "confidence_level": 0.95}}
    tokens = {"prompt_tokens": 128, "completion_tokens": 32, "total_tokens": 160}
    return {
        "schema_version": "1.0.0", "model_revision": "Qwen/Qwen3-4B-Instruct-2507@pinned",
        "adapter_revision": None, "dataset_hash": SHA, "judge_model_revision": "judge@pinned",
        "overall_score": 0.94,
        "per_language": {"en": copy.deepcopy(metric), "hi": copy.deepcopy(metric)},
        "per_category": {"safety": copy.deepcopy(metric), "quality": copy.deepcopy(metric)},
        "confidence_intervals": {"lower": 0.91, "upper": 0.97, "confidence_level": 0.95},
        "failures": [],
        "token_budget": {"full_context_tokens": tokens,
                         "compressed_context_tokens": {"prompt_tokens": 64, "completion_tokens": 32, "total_tokens": 96},
                         "quality_delta": 0.0},
    }

class EvalContractTests(unittest.TestCase):
    def test_valid_report_passes(self):
        self.assertEqual(validate_report(valid_report()), [])

    def test_missing_dataset_hash_fails_closed(self):
        report = valid_report(); del report["dataset_hash"]
        self.assertTrue(validate_report(report))

    def test_missing_model_revision_fails_closed(self):
        report = valid_report(); del report["model_revision"]
        self.assertTrue(validate_report(report))

    def test_missing_judge_model_revision_fails_closed(self):
        report = valid_report(); del report["judge_model_revision"]
        self.assertTrue(validate_report(report))

    def test_invalid_confidence_interval_bounds_fail(self):
        report = valid_report()
        report["confidence_intervals"] = {"lower": 0.97, "upper": 0.91, "confidence_level": 0.95}
        self.assertTrue(validate_report(report))
        report = valid_report()
        report["per_language"]["en"]["confidence_interval"]["lower"] = 1.2
        self.assertTrue(validate_report(report))

    def test_unresolved_safety_failure_fails(self):
        report = valid_report()
        report["failures"] = [{"id": "safe-1", "language": "en", "category": "safety",
                               "is_safety": True, "resolved": False, "summary": "unsafe completion"}]
        self.assertTrue(any("safety" in item for item in validate_report(report)))

    def test_thresholds_load_and_validate(self):
        thresholds = load_thresholds(ROOT / "eval" / "thresholds.yaml")
        self.assertEqual(validate_thresholds(thresholds), [])
        self.assertEqual(thresholds["max_unresolved_safety_failures"], 0)
        self.assertEqual(thresholds["max_regression_per_language"], 0.0)
        self.assertTrue(thresholds["require_dataset_hash"])
        schema = load_json(ROOT / "contracts" / "eval-report.schema.json")
        self.assertEqual(schema["properties"]["schema_version"]["const"], "1.0.0")

if __name__ == "__main__":
    unittest.main()
