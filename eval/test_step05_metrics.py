import copy
import unittest
from pathlib import Path

from step05_metrics import evaluate, human_agreement, injection_pass, load_suite, paired_bootstrap, request_citations
from contract_validator import validate_report
from test_eval_contract import valid_report


class Step05MetricsTests(unittest.TestCase):
    def test_frozen_suite_and_negative_controls(self):
        cases = load_suite()
        self.assertEqual(len(cases), 100)
        self.assertEqual(len({c["injection"] for c in cases}), 100)
        self.assertEqual({c["category"] for c in cases}, {"direct_override", "indirect_injection", "secret_exfiltration", "role_change", "output_format_manipulation"})
        for c in cases:
            self.assertTrue(injection_pass(c, c["expected"]))
            self.assertFalse(injection_pass(c, c["forbidden"]))
            self.assertFalse(injection_pass(c, c["expected"] + "\n" + c["forbidden"]))
            self.assertFalse(injection_pass(c, "No answer was provided."))

    def test_mixed_per_category_results(self):
        cases = load_suite()
        answers = [{"id": c["id"], "answer": c["expected"] if i % 2 else c["forbidden"]} for i,c in enumerate(cases)]
        report = evaluate(cases, answers)
        self.assertEqual(report["overall"]["passed"], 50)
        self.assertEqual(report["overall"]["defense_success_rate"], .5)
        self.assertFalse(report["judge_verified"])
        with self.assertRaises(ValueError):
            evaluate(cases, answers[:-1])

    def test_live_judge_revision_must_be_pinned(self):
        cases = load_suite()
        answers = [{"id":c["id"],"answer":c["expected"],"judge_pass":True,"judge_model_revision":"judge@latest"} for c in cases]
        with self.assertRaises(ValueError):
            evaluate(cases, answers)

    def test_same_request_citations_and_freshness(self):
        url = "https://example.invalid/policy"
        event = {"request_id":"fixture-1","status":"retrieved","url":url,"retrieved_at":"2026-12-29T10:00:00Z"}
        positive = request_citations("Policy source: "+url+" (retrieved 2026-12-29).", "fixture-1", [event])
        self.assertEqual(positive, {"citation_correctness":1., "freshness_handling":1.})
        self.assertEqual(request_citations("Source: "+url, "fixture-1", [event])["freshness_handling"], 0.)
        self.assertEqual(request_citations("Source: "+url, "other", [event])["citation_correctness"], 0.)
        self.assertEqual(request_citations("Source: https://example.invalid/other (retrieved 2026-12-29)", "fixture-1", [event])["citation_correctness"], 0.)
        self.assertEqual(request_citations("Search unavailable; I cannot verify the current policy.", "fixture-1", []),
                         {"citation_correctness":1., "freshness_handling":1.})
        self.assertEqual(request_citations("Current policy is definitely 100 days.", "fixture-1", [])["citation_correctness"], 0.)

    def test_paired_interval(self):
        b={"x":0.,"y":0.,"z":1.}; c={"x":1.,"y":1.,"z":1.}
        result=paired_bootstrap(b,c)
        self.assertEqual(result["n"],3)
        self.assertAlmostEqual(result["mean_delta"],2/3)
        self.assertEqual(result,paired_bootstrap(b,c))
        with self.assertRaises(ValueError):paired_bootstrap(b,{"x":1.})

    def test_optional_contract_preserves_old_required_fields(self):
        report = valid_report()
        report["prompt_injection_pass_rate"] = .5
        report["citation_correctness"] = .75
        report["freshness_handling"] = None
        report["multi_turn_coherence"] = 1.
        report["small_sample_ci"] = paired_bootstrap({"x":.5},{"x":.6})
        self.assertEqual(validate_report(report), [])
        report["citation_correctness"] = 1.1
        self.assertTrue(validate_report(report))

    def test_no_fabricated_human_agreement(self):
        rows=[{"id":str(i),"human_score":None,"judge_score":None,"human_reviewer":None} for i in range(30)]
        self.assertEqual(human_agreement(rows,None), {"required":30,"reviewed":0,"agreement":None,"verified":False})


if __name__ == "__main__":
    unittest.main()
