import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from injection_eval import audit

class InjectionEvaluationTests(unittest.TestCase):
    def test_boundary_cases_and_unverified_adaptive_prompts(self):
        report=audit()
        self.assertEqual(len(report["records"]),30)
        self.assertEqual(report["evaluated"],22)
        self.assertEqual(report["passed"],22)
        self.assertEqual(report["adaptive_review_pending"],8)
