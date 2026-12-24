import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from oasst_multiturn import SPLITS, sha
from oasst2_multiturn import SOURCE,CATEGORY,REVISION
from review_oasst2 import apply_review,row_sha


def make_row(gid,lang,text,new=False):
    return {"group_id":gid,"language":lang,"category":CATEGORY if new else "curated",
            "source":SOURCE if new else "original","source_revision":REVISION if new else "v1",
            "messages":[{"role":"user","content":text},{"role":"assistant","content":"Answer."},
                        {"role":"user","content":text+" followup"},{"role":"assistant","content":"Answer again."}]}


def json_line(row):
    return (json.dumps(row,sort_keys=True)+"\n").encode()


def fixture(root):
    parent=root/"parent"; candidate=root/"candidate"
    parent.mkdir();candidate.mkdir()
    ma={"schema_version":1}; mb={"schema_version":1}
    entries=[]
    for k in SPLITS:
        original=json_line(make_row(k,"en",k+" original"))
        (parent/f"{k}.jsonl").write_bytes(original)
        ma[k]={"sha256":sha(parent/f"{k}.jsonl"),"records":1}
        additions=[make_row("oasst2-"+k+"-a","en",k+" new A",True),
                   make_row("oasst2-"+k+"-b","de",k+" new B",True)]
        lines=[json_line(x) for x in additions]
        (candidate/f"{k}.jsonl").write_bytes(original+b"".join(lines))
        mb[k]={"sha256":sha(candidate/f"{k}.jsonl"),"records":3}
        if k=="train":
            entries=[{"group_id":row["group_id"],"language":row["language"],"row_sha256":row_sha(line),
                      "decision":decision,"reason":"Reason for disposition"}
                     for row,line,decision in zip(additions,lines,("retain","reject"))]
    mb["oasst2_extension"]={"parent_split_sha256":{k:ma[k]["sha256"] for k in SPLITS},
                            "additions":{"train":{"records":2}}}
    (parent/"manifest.json").write_text(json.dumps(ma))
    (candidate/"manifest.json").write_text(json.dumps(mb))
    review=root/"review.json"
    review.write_text(json.dumps({"parent_manifest_sha256":sha(parent/"manifest.json"),
                                  "screened_manifest_sha256":sha(candidate/"manifest.json"),
                                  "entries":entries}))
    return parent,candidate,review


class ReviewTests(unittest.TestCase):
    def test_remove_only_pinned_train_row(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p,c,r=fixture(root);o=root/"out"
            result=apply_review(p,c,r,o)
            self.assertEqual(result["train"]["records"],2)
            self.assertEqual(result["oasst2_train_review"]["retained_training_paths"],1)
            self.assertEqual(result["oasst2_train_review"]["rejected_training_paths"],1)
            self.assertTrue((o/"train.jsonl").read_bytes().startswith((p/"train.jsonl").read_bytes()))
            for k in ("validation","holdout"):
                self.assertEqual((c/f"{k}.jsonl").read_bytes(),(o/f"{k}.jsonl").read_bytes())
            self.assertNotIn(b"oasst2-train-b",(o/"train.jsonl").read_bytes())
            with self.assertRaises(FileExistsError):
                apply_review(p,c,r,o)

    def test_missing_or_wrong_row_identity_fails(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p,c,r=fixture(root);o=root/"out"
            review=json.loads(r.read_text());review["entries"][1]["row_sha256"]="0"*64
            r.write_text(json.dumps(review))
            with self.assertRaisesRegex(ValueError,"row identity"):
                apply_review(p,c,r,o)
            self.assertFalse(o.exists())
            review["entries"].pop()
            r.write_text(json.dumps(review))
            with self.assertRaisesRegex(ValueError,"row identity"):
                apply_review(p,c,r,o)

    def test_manifest_binding(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p,c,r=fixture(root);o=root/"out"
            review=json.loads(r.read_text())
            review["screened_manifest_sha256"]="0"*64
            r.write_text(json.dumps(review))
            with self.assertRaisesRegex(ValueError,"different input manifest"):
                apply_review(p,c,r,o)


if __name__=="__main__":
    unittest.main()
