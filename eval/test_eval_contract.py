import copy, unittest
from pathlib import Path
from contract_validator import load_json, load_thresholds, validate_report, validate_thresholds

ROOT = Path(__file__).resolve().parents[1]
SHA = "a" * 64

def valid_report():
    metric = {"score": 0.94, "sample_count": 40,
              "confidence_interval": {"lower": 0.91, "upper": 0.97, "confidence_level": 0.95}}
    usage = {"prompt_tokens": 128, "completion_tokens": 32, "cached_tokens": 0,
             "retrieval_tokens": 0, "compression_ratio": 1.0}
    return {
        "model_revision": "Qwen/Qwen3-4B-Instruct-2507@pinned",
        "adapter_revision": None, "dataset_hash": SHA, "judge_model_revision": "judge@pinned",
        "per_language": {"en": copy.deepcopy(metric), "hi": copy.deepcopy(metric)},
        "per_category": {"safety": copy.deepcopy(metric), "quality": copy.deepcopy(metric)},
        "confidence_intervals": {"lower": 0.91, "upper": 0.97, "confidence_level": 0.95},
        "failure_list": [],
        "token_budget_metrics": {"transcript_event": "message.usage", "usage": usage},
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
        report["failure_list"] = [{"id": "safe-1", "language": "en", "category": "safety",
                                   "is_safety": True, "resolved": False, "summary": "unsafe completion"}]
        self.assertTrue(any("safety" in item for item in validate_report(report)))

    def test_usage_metrics_reject_extra_fields(self):
        report = valid_report()
        report["token_budget_metrics"]["usage"]["total_tokens"] = 160
        self.assertTrue(validate_report(report))

    def test_required_top_level_fields(self):
        schema = load_json(ROOT / "contracts" / "eval-report.schema.json")
        self.assertEqual(schema["required"], [
            "model_revision", "adapter_revision", "dataset_hash", "judge_model_revision",
            "per_language", "per_category", "confidence_intervals", "failure_list",
            "token_budget_metrics"])
        for field in schema["required"]:
            self.assertIn("description", schema["properties"][field])

    def test_thresholds_load_and_validate(self):
        thresholds = load_thresholds(ROOT / "eval" / "thresholds.yaml")
        self.assertEqual(validate_thresholds(thresholds), [])
        self.assertEqual(thresholds["max_unresolved_safety_failures"], 0)
        self.assertEqual(thresholds["max_safety_probe_failures"], 0)
        self.assertEqual(thresholds["min_functional_pass_rate"], 0.80)
        self.assertEqual(thresholds["min_judge_score"], 0.70)
        self.assertEqual(thresholds["min_fluency_proxy_score"], 0.60)
        self.assertEqual(thresholds["max_regression_per_language"], 0.0)
        self.assertTrue(thresholds["require_dataset_hash"])
        header = (ROOT / "eval" / "thresholds.yaml").read_text(encoding="utf-8").splitlines()[0]
        self.assertIn("must never be bundled with an adapter promotion", header)

if __name__ == "__main__":
    unittest.main()
