import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
try:
    from clean_tech_research import (Index, canonical, filter_reason, paragraphs,
                                    load_baseline, PROMPT_SHA, SYSTEM_PROMPT, display_answer)
except ModuleNotFoundError as exc:
    if exc.name not in {"datasketch","bs4"}:raise
    raise unittest.SkipTest("Install scripts/tech-research-requirements.txt") from exc

class CleaningTests(unittest.TestCase):
    def test_exact_prompt(self):
        self.assertEqual(hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),PROMPT_SHA)
    def test_boilerplate(self):
        raw="<nav>Navigation menu</nav><script>bad</script>\n\nUseful facts about memory bandwidth are provided in the following complete technical sentence.\n\nAccept all cookies."
        out=list(paragraphs(raw))
        self.assertEqual(len(out),1);self.assertNotIn("bad",out[0])
    def test_sensitive_and_low_quality(self):
        self.assertEqual(filter_reason("Contact person@example.org for more information about this software package."),"pii_or_credential")
        self.assertEqual(filter_reason("You are a worthless idiot and the rest of this sentence is filler."),"toxicity_heuristic")
        self.assertEqual(filter_reason("This is a sentence with a decorative \U0001f600 and extra words to test filtering."),"emoji")
        self.assertEqual(filter_reason("short"),"low_information_or_length")
        self.assertEqual(filter_reason("This technical sentence is sufficiently long but deliberately lacks the ending punctuation"),"incomplete_or_markup")
    def test_near_duplicate(self):
        ix=Index()
        s="A transformer computes attention scores from query and key representations across the sequence. The value vectors then contribute to the attention output."
        ix.add(s,"existing")
        self.assertEqual(ix.lookup(s.upper()),"existing_exact")
        self.assertEqual(ix.lookup(s.replace("vectors","vector")),"existing_near")
        self.assertIsNone(ix.lookup("The optimizer uses separate first and second moments to compute parameter updates."))
    def test_committed_reviewed_corpus(self):
        root=Path(__file__).resolve().parents[1]/"data"
        out=root/"processed"/"tech_research"
        m=json.loads((out/"manifest.json").read_text())
        raw=root/"raw"/"tech_research"
        self.assertEqual(hashlib.sha256((raw/"manifest.json").read_bytes()).hexdigest(),m["raw_manifest_sha256"])
        review=root/"review"/"tech-research-qa.json"
        self.assertEqual(hashlib.sha256(review.read_bytes()).hexdigest(),m["review_sha256"])
        approved={r["id"]:r for r in json.loads(review.read_text())}
        docs={}
        for split,metrics in m["splits"].items():
            p=out/(split+".jsonl")
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),metrics["sha256"])
            rows=[json.loads(x) for x in p.read_text().splitlines()]
            self.assertEqual(len(rows),metrics["rows"])
            for row in rows:
                self.assertFalse(row["training_eligible"])
                self.assertEqual([x["role"] for x in row["messages"]],["system","user","assistant"])
                self.assertEqual(row["messages"][0]["content"],SYSTEM_PROMPT)
                c=row["provenance"];r=approved[c["id"]]
                self.assertEqual(r["split"],split)
                self.assertEqual(docs.setdefault(c["source"],split),split)
                self.assertEqual(row["messages"][1]["content"],r["question"])
                self.assertIn(r["answer"],c["evidence"])
                self.assertEqual(row["messages"][2]["content"],display_answer(r["answer"]))
                self.assertIsNone(filter_reason(r["answer"]))
                self.assertEqual(hashlib.sha256((raw/c["source"]).read_bytes()).hexdigest(),c["source_sha256"])
                self.assertEqual(hashlib.sha256(c["evidence"].encode()).hexdigest(),c["evidence_sha256"])
    def test_manifest_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/"train.jsonl").write_text("{}\n")
            (p/"manifest.json").write_text(json.dumps({"train":{"records":1,"sha256":"wrong"}}))
            with self.assertRaisesRegex(ValueError,"hash mismatch"):load_baseline([p],Index())
if __name__=="__main__":unittest.main()
