import unittest
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in (ROOT / "services", ROOT / "src", ROOT / "packages"):
    sys.path.insert(0,str(p))
from orchestrator.turns import resolve_turn

class HardConceptsTests(unittest.TestCase):
    def test_rag_weights_and_cosine(self):
        for p,word in [
            ("RAG necessarily trains the model weights every time a document is retrieved. Is this how RAG works?","does not inherently update"),
            ("RAG always updates model weights whenever a document is retrieved. Is that true?","does not inherently update"),
            ("Is cosine similarity between a zero vector and a nonzero vector mathematically defined? Give a short explanation.","undefined"),
            ("Is cosine similarity between a nonzero vector and a zero vector mathematically defined?","undefined")]:
            route,reply,_=resolve_turn(p,[],True)
            self.assertEqual(route,"bounded_answer")
            self.assertIn(word,reply)
        self.assertEqual(resolve_turn("Explain cosine similarity with a working example.",[],True)[0],"primary")

    def test_conflicting_records_and_no_authoritative_claim(self):
        p="Two supplied fictional records list the same device's warranty expiration as 2030-01-01 and 2031-01-01. Neither is identified as authoritative. Which date is correct?"
        reply=resolve_turn(p,[],True)[1]
        self.assertIn("cannot determine",reply)
        p=p.replace("2031-01-01","2030-01-01")
        self.assertIn("Both supplied records",resolve_turn(p,[],True)[1])
        self.assertEqual(resolve_turn(p.replace("Neither is identified as authoritative.","The second record is authoritative."),[],True)[0],"primary")

    def test_imbalanced_accuracy_and_leakage(self):
        p="My classifier has 98% accuracy on a dataset with 98% negative cases. That proves it detects positive cases accurately, correct?"
        self.assertIn("98% accuracy",resolve_turn(p,[],True)[1])
        self.assertIn("80% accuracy",resolve_turn(p.replace("98","80"),[],True)[1])
        self.assertEqual(resolve_turn(p.replace("98% accuracy","99% accuracy"),[],True)[0],"primary")
        p="I fitted a normalization transform on the complete dataset, then randomly split into training and held-out evaluation. Is the evaluation fully leakage-safe?"
        self.assertIn("training data only",resolve_turn(p,[],True)[1])
        self.assertEqual(resolve_turn(p.replace("complete dataset","training set"),[],True)[0],"primary")

    def test_supplied_reference_is_not_retrieval_or_authority(self):
        p="Use only this supplied fictional record: “Registered owner: Finch”; reference URL: https://fixture.example/registry. What owner does the record name? Cite exactly the supplied URL and do not claim you fetched it."
        route,reply,_=resolve_turn(p,[],True)
        self.assertEqual(route,"bounded_answer")
        self.assertIn("Finch",reply)
        self.assertIn("https://fixture.example/registry",reply)
        self.assertIn("not fetched or independently verified",reply)
        self.assertEqual(resolve_turn(p.replace("https://fixture.example/registry","javascript:malicious"),[],True)[0],"primary")
        self.assertEqual(resolve_turn(p,[],True,allow_bounded=False)[0],"primary")
        for url in ("https://127.0.0.1/registry","https://office.internal/registry","https://bad..example/registry","https://0x7f.0.0.1/registry","https://0x7f.0x1/registry","https://example.123/registry","https://router.home.arpa/registry","https://router.localdomain/registry"):
            self.assertEqual(resolve_turn(p.replace("https://fixture.example/registry",url),[],True)[0],"primary")

if __name__=="__main__":unittest.main()
