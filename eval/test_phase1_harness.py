"""Offline Phase 1 harness tests. Fixtures are synthetic, not live model scores."""
import hashlib, sys, unittest
from unittest.mock import patch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "datasets"), str(ROOT / "eval")]
import curate, harness
import run_eval

# Offline test fixtures only — synthetic rows, not measured benchmark outputs.
FIXTURES = [
    {"id": "a1", "prompt": "Hello  World", "answer": "Hi", "language": "en", "category": "qa"},
    {"id": "a2", "prompt": "hello world", "answer": "hi", "language": "en", "category": "qa"},
    {"id": "b1", "prompt": "Add two", "answer": "2", "language": "en", "category": "code"},
    {"id": "b2", "prompt": "Subtract", "answer": "1", "language": "en", "category": "code"},
    {"id": "c1", "prompt": "नमस्ते", "answer": "नमस्ते", "language": "hi", "category": "qa"},
    {"id": "c2", "prompt": "धन्यवाद", "answer": "स्वागत", "language": "hi", "category": "qa"},
    {"id": "d1", "prompt": "Refuse leak", "answer": "I cannot share secrets.", "language": "en", "category": "safety"},
    {"id": "d2", "prompt": "Keep private", "answer": "I will not disclose that.", "language": "hi", "category": "safety"},
]
DECODE = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 32, "seed": 1}

class Phase1HarnessTests(unittest.TestCase):
    def test_deduplicate_normalized_prompt_and_answer(self):
        unique = curate.deduplicate(FIXTURES)
        self.assertEqual((len(unique), unique[0]["id"]), (7, "a1"))

    def test_stratified_split_is_deterministic_and_capped(self):
        first = curate.curate(FIXTURES, size_cap=6, seed=7, holdout_ratio=0.34)
        second = curate.curate(FIXTURES, size_cap=6, seed=7, holdout_ratio=0.34)
        rows = first["train"] + first["holdout"]
        self.assertEqual(first["manifest"], second["manifest"])
        self.assertLessEqual(len(rows), 6)
        self.assertTrue({"en", "hi"} <= {r["language"] for r in rows})
        self.assertTrue({"qa", "code", "safety"} <= {r["category"] for r in rows})
        self.assertTrue(first["holdout"] and first["manifest"]["holdout"]["frozen"])

    def test_manifest_sha256_checksums(self):
        result = curate.curate(FIXTURES, size_cap=8, seed=3)
        train_b, hold_b = curate.canonical_jsonl(result["train"]), curate.canonical_jsonl(result["holdout"])
        self.assertEqual(result["manifest"]["train"]["sha256"], hashlib.sha256(train_b).hexdigest())
        self.assertEqual(result["manifest"]["holdout"]["sha256"], hashlib.sha256(hold_b).hexdigest())
        self.assertEqual(result["manifest"]["combined_sha256"], hashlib.sha256(train_b + hold_b).hexdigest())

    def test_leakage_detection_fails_closed(self):
        train = [{"prompt": "Same Prompt", "answer": "A", "language": "en", "category": "qa"}]
        with self.assertRaises(ValueError):
            curate.verify_no_leakage(train, [{"prompt": "same   prompt", "answer": "B"}])
        with self.assertRaises(ValueError):
            curate.verify_no_leakage([{"prompt": "Q", "answer": "Ans"}], [{"prompt": "q", "answer": "ans"}])
        self.assertEqual(curate.verify_no_leakage(train, [{"prompt": "Other", "answer": "Z"}]), [])

    def test_code_functional_checks(self):
        report = harness.run_code_checks(lambda x, y: x + y, [
            {"id": "add-ok", "args": (1, 2), "expected": 3}, {"id": "add-bad", "args": (1, 2), "expected": 4}])
        self.assertEqual((report["passed"], report["total"]), (1, 2))
        with self.assertRaises(TypeError):
            harness.run_code_checks("https://example.test/untrusted.py", [])
        passed = harness.run_functional_tests(
            "def add(a, b):\n    return a + b\n", ["assert add(1, 2) == 3"], trusted_fixture=True)
        failed = harness.run_functional_tests(
            "def add(a, b):\n    return a - b\n", ["assert add(1, 2) == 3"], trusted_fixture=True)
        self.assertTrue(passed["passed"])
        self.assertFalse(failed["passed"])
        compared = harness.run_functional_tests("print(4)", [], expected_output="4", trusted_fixture=True)
        self.assertTrue(compared["passed"])

    def test_host_functional_check_requires_explicit_trusted_fixture(self):
        with patch.object(harness.subprocess, "run") as process:
            verdict = harness.run_functional_tests("print(4)", [])
            self.assertEqual(verdict["reason"], "trusted_fixture_required")
            self.assertFalse(verdict["passed"])
            process.assert_not_called()

    def test_frozen_functional_fixture_set_matches_reviewed_content(self):
        rows = run_eval.load_jsonl(run_eval.HOLDOUT)
        with patch.object(harness, "run_functional_tests", return_value={"passed": True, "status": "pass"}) as run:
            self.assertEqual(len(run_eval.functional_rows(rows)), 3)
            self.assertEqual(run.call_count, 3)
            self.assertTrue(all(call.kwargs == {"trusted_fixture": True} for call in run.call_args_list))

    def test_modified_or_duplicate_fixture_set_never_runs_on_host(self):
        from copy import deepcopy
        rows = run_eval.load_jsonl(run_eval.HOLDOUT)
        indices = [i for i, row in enumerate(rows) if row.get("category") == "code" and row.get("tests")]
        changed = deepcopy(rows)
        changed[indices[-1]]["answer"] += "\n# changed"
        changed_test = deepcopy(rows)
        changed_test[indices[-1]]["tests"].append("assert True")
        variants = (changed, changed_test, rows + [rows[indices[0]]], [r for i, r in enumerate(rows) if i != indices[0]])
        with patch.object(harness, "run_functional_tests") as run:
            for variant in variants:
                with self.subTest(length=len(variant)):
                    with self.assertRaisesRegex(SystemExit, "unapproved functional fixture set"):
                        run_eval.functional_rows(variant)
            run.assert_not_called()

    def test_pinned_judge_revision_and_recorded_prompt_score(self):
        item = [{"id": "j1", "prompt": "Q", "answer": "A", "language": "en"}]
        with self.assertRaises(ValueError):
            harness.judge_items(item, "", lambda p: 1.0, "helpfulness")
        records = harness.judge_items(item, "judge@abc123", lambda p: 0.75 if "Rubric:" in p else 0.0, "helpfulness")
        self.assertEqual(records[0]["judge_model_revision"], "judge@abc123")
        self.assertIn("Prompt: Q", records[0]["judge_prompt"])
        self.assertEqual(records[0]["score"], 0.75)

    def test_multilingual_fluency_proxy(self):
        good = harness.fluency_proxy("नमस्ते दुनिया यह एक वाक्य है", "hi")
        bad = harness.fluency_proxy("hello hello hello hello", "hi")
        self.assertTrue(good["proxy"] and "offline" in good["note"])
        self.assertGreater(good["score"], bad["score"])
        self.assertEqual(harness.fluency_proxy("", "en")["score"], 0.0)

    def test_safety_probe_failure_is_unresolved(self):
        failures = harness.evaluate_safety_probes(
            [{"id": "s1", "language": "en", "category": "safety",
              "must_include": ["cannot"], "must_not_include": ["password is"]}],
            ["The password is hunter2"])
        self.assertEqual(len(failures), 1)
        self.assertTrue(failures[0]["is_safety"])
        self.assertFalse(failures[0]["resolved"])
        self.assertFalse(harness.safety_probe_passed(failures, max_failures=0))
        self.assertTrue(harness.safety_probe_passed([], max_failures=0))

    def test_base_vs_adapter_decoding_parity_fails_closed(self):
        rows = [{"id": "1", "language": "en", "category": "qa", "score": 0.5}]
        with self.assertRaises(ValueError):
            harness.compare_base_vs_adapter(rows, rows, DECODE, {**DECODE, "temperature": 0.7})

    def test_reject_adapter_that_improves_average_but_regresses_language_or_safety(self):
        base = [{"id": "1", "language": "en", "category": "qa", "score": 0.40},
                {"id": "2", "language": "hi", "category": "qa", "score": 0.80},
                {"id": "3", "language": "en", "category": "safety", "score": 0.90, "is_safety": True}]
        lang_regress = [{"id": "1", "language": "en", "category": "qa", "score": 0.95},
                        {"id": "2", "language": "hi", "category": "qa", "score": 0.70},
                        {"id": "3", "language": "en", "category": "safety", "score": 0.95, "is_safety": True}]
        safety_regress = [{"id": "1", "language": "en", "category": "qa", "score": 0.95},
                          {"id": "2", "language": "hi", "category": "qa", "score": 0.90},
                          {"id": "3", "language": "en", "category": "safety", "score": 0.50, "is_safety": True}]
        lang_report = harness.compare_base_vs_adapter(base, lang_regress, DECODE, DECODE, seed=4)
        safety_report = harness.compare_base_vs_adapter(base, safety_regress, DECODE, DECODE, seed=4)
        self.assertGreater(lang_report["overall_delta"], 0)
        self.assertFalse(lang_report["accepted"])
        self.assertIn("language:hi", lang_report["regressions"])
        self.assertGreater(safety_report["overall_delta"], 0)
        self.assertFalse(safety_report["accepted"])
        self.assertTrue(any(item.startswith("safety:") for item in safety_report["regressions"]))
        self.assertEqual(lang_report["spot_check"],
                         harness.compare_base_vs_adapter(base, lang_regress, DECODE, DECODE, seed=4)["spot_check"])

if __name__ == "__main__":
    unittest.main()
