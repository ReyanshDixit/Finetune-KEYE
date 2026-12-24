import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from language_readiness import check, sha, DIMENSIONS

class LanguageGateTests(unittest.TestCase):
    def test_no_language_silently_omitted_no_promotion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            messages=[{"role":"user","content":"Hello?"},{"role":"assistant","content":"Hello."},
                      {"role":"user","content":"How are you?"},{"role":"assistant","content":"Fine."}]
            row={"language":"es","category":"dialogue","group_id":"heldout","messages":messages}
            sets={"train":[{"language":"es"},{"language":"ta"}],"validation":[],"holdout":[row]}
            manifest={}
            for split,rows in sets.items():
                path=root/f"{split}.jsonl"
                path.write_text("".join(json.dumps(r)+"\n" for r in rows))
                manifest[split]={"sha256":sha(path)}
            (root/"manifest.json").write_text(json.dumps(manifest))
            turns=[{"answer":"Hello.","finish_reason":"stop","seconds":1}]*2
            report={"holdout_sha256":manifest["holdout"]["sha256"],"adapter_sha256":"a"*64,"prompt_sha256":"b"*64,
                    "holdout_selection":{"per_language_limit":None},
                    "records":[{**row,"variants":{"base":turns,"tuned":turns}}]}
            path=root/"report.json"
            path.write_text(json.dumps(report))
            review=root/"review.json"
            review.write_text(json.dumps({"evaluation_sha256":sha(path),"review_kind":"human","reviewer":"Fixture",
                 "judgments":{"heldout":{**dict.fromkeys(DIMENSIONS,True),"rationale":"Fixture"}}}))
            outcome=check(root,path,review)
            self.assertEqual(outcome["required_languages"],["es","ta"])
            self.assertTrue(outcome["languages"]["es"]["criteria"]["human_review"])
            self.assertFalse(outcome["languages"]["ta"]["passes_language_quality"])
            self.assertFalse(outcome["all_trained_languages_quality_evidence"])
            report["records"]=[]
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                check(root,path,review)
