import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from production_dialogue_eval import CASES, DIMENSIONS, MODEL, SYSTEM, SETTINGS, checks, digest, gate

class EvaluationTests(unittest.TestCase):
    def test_echo_and_truncation(self):
        self.assertFalse(checks("Hello?", "Hello!", "stop")["not_exact_echo"])
        self.assertFalse(checks("Hi", "Welcome", "length")["complete"])

    def test_missing_evidence_blocks(self):
        self.assertFalse(any(gate({}, {}).values()))

    def test_pilot_cannot_promote(self):
        records = [{"id": f"{i:02d}-{j}", "question": q, "answer": "A reply.", "seconds": 1,
                    "finish_reason": "stop", "language": language, "category": category, "review_guidance": guidance}
                   for i, (language, category, turns) in enumerate(CASES)
                   for j, (q, guidance) in enumerate(turns, 1)]
        report = {"identity": {"name": MODEL, "digest": "a"*64, "dataset_sha256": digest(CASES),
                               "system_sha256": digest(SYSTEM), "settings": SETTINGS}, "records": records}
        review = {"review_kind": "human", "reviewer": "Tester", "report_sha256": digest(report),
                  "judgments": {r["id"]: {**dict.fromkeys(DIMENSIONS, True), "rationale": "fixture"} for r in records}}
        result = gate(report, review)
        self.assertTrue(result["pilot_human_review_complete"])
        self.assertFalse(result["production_sample_floor"])
        self.assertFalse(all(result.values()))
        records[0]["answer"] = "changed"
        self.assertFalse(gate(report, review)["pilot_human_review_complete"])
