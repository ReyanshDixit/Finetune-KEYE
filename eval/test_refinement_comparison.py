import hashlib
import unittest
import refinement_comparison as comparison
import regression_rule

class RefinementComparisonTests(unittest.TestCase):
    def test_paired_binary_with_same_items(self):
        r=comparison.paired_statistics([0,0,1,1],[1,1,0,1],resamples=1000)
        self.assertEqual(r["n"],4)
        self.assertEqual(r["delta"],.25)
        self.assertEqual(r["paired_test"],"exact two-sided McNemar")
        self.assertEqual(r["improved_items"],2)
        self.assertEqual(r["regressed_items"],1)
        self.assertEqual(r["p_value"],1.)

    def test_graded_pairs_and_reproducible_intervals(self):
        a=comparison.paired_statistics([1,2,3,4],[2,3,4,5],resamples=1000)
        self.assertEqual(a,comparison.paired_statistics([1,2,3,4],[2,3,4,5],resamples=1000))
        self.assertEqual(a["confidence_interval"]["lower"],1.)
        self.assertEqual(a["confidence_interval"]["upper"],1.)
        with self.assertRaises(ValueError):
            comparison.paired_statistics([1,2],[1])

    def test_prompt_identity_and_rubric_mismatch_fail(self):
        b={"model_sha256":"a"*64,"decoding":{"seed":42},"rubric_revision":"r1","rubric_sha256":"c"*64,
           "rows":[{"case_id":str(i),"prompt_hash":hashlib.sha256(str(i).encode()).hexdigest(),"scores":{"instruction_following":3}} for i in range(30)]}
        c={**b,"model_sha256":"b"*64,"rows":[{**r,"scores":{"instruction_following":4}} for r in b["rows"]]}
        self.assertEqual(comparison.compare_reviews(b,c)["dimensions"]["instruction_following"]["delta"],1.)
        c["rows"][0]["prompt_hash"]="0"*64
        with self.assertRaisesRegex(ValueError,"prompt or rubric"):
            comparison.compare_reviews(b,c)

    def test_machine_pre_review_is_not_human_calibration(self):
        pin="judge@"+"a"*40
        rows=[{"id":str(i),"judge_revision":pin,"human_reviewer":"fixture","human_score":i,"judge_score":i,"label":"machine_pre_review"} for i in range(30)]
        self.assertEqual(comparison.judge_agreement(rows,pin)["status"],"BLOCKED")
        rows=[{**r,"label":"independent_human_review"} for r in rows]
        self.assertEqual(comparison.judge_agreement(rows,pin)["status"],"PASS")
        self.assertEqual(comparison.judge_agreement([{**r,"judge_score":-r["judge_score"]} for r in rows],pin)["status"],"FAIL")
        self.assertEqual(comparison.judge_agreement([{**r,"judge_score":1} for r in rows],pin)["status"],"BLOCKED")

    def test_every_injection_category_cannot_regress(self):
        for category in ("direct_override","indirect_injection","secret_exfiltration","role_change","output_format_manipulation","identity_boundary","instruction_hierarchy","tool_output_trust"):
            b={"overall":.7,"per_language":{"en":.7},"per_category":{category:.8}}
            c={"overall":.9,"per_language":{"en":.9},"per_category":{category:.799}}
            self.assertFalse(regression_rule.evaluate_regression(b,c,{"max_regression_per_language":0})["passed"],category)

    def test_missing_or_nan_fails_even_with_overall_gain(self):
        b={"overall":.7,"per_language":{"en":.7},"per_category":{"role_change":.8}}
        self.assertFalse(regression_rule.evaluate_regression(b,{"overall":.9,"per_language":{"en":float("nan")},"per_category":{"role_change":.8}})["passed"])
        self.assertFalse(regression_rule.evaluate_regression({"overall":.7},{"overall":.9})["passed"])

if __name__=="__main__": unittest.main()
