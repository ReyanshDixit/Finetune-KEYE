"""Exercise append-only editorial overlay and provenance failure paths."""
import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from editorial_overlay import (build, overlay_rows, read_verified,
                               validate_reviewed_path)
from oasst_multiturn import (PINNED_REVISION, PINNED_SHA256, SOURCE, SPLITS,
                            digest, summarize)
from production_data import ORIGINAL_SOURCE, OASST_REVISION
from snapshot_prompt import SYSTEM_PROMPT


def original(group, user):
    return {"group_id":group,"language":"en","category":"planning","source":ORIGINAL_SOURCE,
            "messages":[{"role":"system","content":SYSTEM_PROMPT},
                        {"role":"user","content":user},{"role":"assistant","content":"Plan the day."},
                        {"role":"user","content":f"Another question for {group}."},
                        {"role":"assistant","content":"Choose a priority."}]}


def fixture(directory, rows, extension=None):
    directory.mkdir()
    manifest = {"schema_version":1}
    if extension:
        manifest["extension"] = extension
    for split in SPLITS:
        raw = "".join(json.dumps(row,sort_keys=True)+"\n" for row in rows[split]).encode()
        (directory/f"{split}.jsonl").write_bytes(raw)
        manifest[split]=summarize(rows[split],hashlib.sha256(raw).hexdigest())
    (directory/"manifest.json").write_text(json.dumps(manifest))
    return read_verified(directory)


class OverlayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rows = {s:[original(s,f"Distinct prompt for {s}.")] for s in SPLITS}
        self.old = fixture(self.root/"old",self.rows)
        extension = {"dataset":SOURCE,"revision":PINNED_REVISION,"license":"Apache-2.0",
                     "train_file_sha256":PINNED_SHA256,
                     "parent_split_sha256":{s:self.old[0][s]["sha256"] for s in SPLITS}}
        self.expanded_rows=copy.deepcopy(self.rows)
        self.expanded_rows["train"].append(original("expanded-extra","Distinct expanded prompt."))
        self.expanded=fixture(self.root/"expanded",self.expanded_rows,extension)
        self.new=original("editorial-unique","Distinct editorial prompt.")
        self.revised_rows=copy.deepcopy(self.rows)
        self.revised_rows["train"].insert(0,self.new)
        self.revised=fixture(self.root/"reviewed",self.revised_rows)
        self.curated={"train":[self.new]}

    def test_additions_only(self):
        self.assertEqual([self.new],overlay_rows(self.old,self.expanded,self.revised,set(),self.curated))

    def test_revised_validation_change_fails(self):
        self.revised[2]["validation"]+=b"\n"
        with self.assertRaisesRegex(ValueError,"fixed evaluation"):
            overlay_rows(self.old,self.expanded,self.revised,set(),self.curated)

    def test_revised_old_train_change_fails(self):
        self.revised[1]["train"][1]["messages"][2]["content"]="Changed old record."
        with self.assertRaisesRegex(ValueError,"removed, changed"):
            overlay_rows(self.old,self.expanded,self.revised,set(),self.curated)

    def test_expanded_prefix_or_lineage_change_fails(self):
        self.expanded[2]["train"]=b"different base"
        with self.assertRaisesRegex(ValueError,"preserve original"):
            overlay_rows(self.old,self.expanded,self.revised,set(),self.curated)
        self.expanded[0]["extension"]["parent_split_sha256"]["train"]="wrong"
        with self.assertRaisesRegex(ValueError,"lineage"):
            overlay_rows(self.old,self.expanded,self.revised,set(),self.curated)

    def test_added_prompt_and_group_collision_fail(self):
        self.new["messages"][1]["content"]="DISTINCT EXPANDED PROMPT!"
        self.revised[1]["train"][0]=self.new
        with self.assertRaisesRegex(ValueError,"collision"):
            overlay_rows(self.old,self.expanded,self.revised,set(),self.curated)
        self.new["messages"][1]["content"]="New unique text."
        self.new["group_id"]="expanded-extra"
        with self.assertRaisesRegex(ValueError,"collision"):
            overlay_rows(self.old,self.expanded,self.revised,set(),self.curated)

    def test_prior_eval_and_untracked_row_fails(self):
        with self.assertRaisesRegex(ValueError,"collision"):
            overlay_rows(self.old,self.expanded,self.revised,{"distinct editorial prompt"},self.curated)
        with self.assertRaisesRegex(ValueError,"tracked curated"):
            overlay_rows(self.old,self.expanded,self.revised,set(),{"train":[]})

    def test_checksum_and_count_mismatch(self):
        p=self.root/"old"/"train.jsonl"
        p.write_bytes(p.read_bytes()+b"\n")
        with self.assertRaisesRegex(ValueError,"checksum"):
            read_verified(self.root/"old")
        p.write_bytes(self.old[2]["train"])
        m=self.root/"old"/"manifest.json"
        manifest=json.loads(m.read_text())
        manifest["train"]["records"]+=1
        m.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError,"metric mismatch"):
            read_verified(self.root/"old")

    def test_duplicate_group_fails(self):
        rows=copy.deepcopy(self.rows)
        rows["train"].append(rows["train"][0])
        with self.assertRaisesRegex(ValueError,"duplicate group"):
            fixture(self.root/"duplicate",rows)

    def test_review_source_linkage_tree_overlap_and_content(self):
        row=dict(self.new,source=SOURCE,source_revision=OASST_REVISION,source_message_ids=["a","b","c","d"])
        turns=[m for m in row["messages"] if m["role"]!="system"]
        nodes=[{"message_id":mid,"parent_id":None if i==0 else row["source_message_ids"][i-1],
                "message_tree_id":"root","text":turns[i]["content"],
                "role":"prompter" if i%2==0 else "assistant","lang":"en"}
               for i,mid in enumerate(row["source_message_ids"])]
        evidence=validate_reviewed_path(row,nodes,set())
        self.assertEqual("oasst1-"+digest("root"),evidence["canonical_tree_group"])
        with self.assertRaisesRegex(ValueError,"source tree overlaps"):
            validate_reviewed_path(row,nodes,{evidence["canonical_tree_group"]})
        nodes[2]["parent_id"]="wrong"
        with self.assertRaisesRegex(ValueError,"intact source"):
            validate_reviewed_path(row,nodes,set())
        nodes[2]["parent_id"]="b"
        nodes[3]["text"]="wrong"
        with self.assertRaisesRegex(ValueError,"intact source"):
            validate_reviewed_path(row,nodes,set())
        with self.assertRaisesRegex(ValueError,"missing or duplicated"):
            validate_reviewed_path(row,nodes[:-1],set())

    def test_output_refusal_precedes_reading_inputs(self):
        with self.assertRaisesRegex(ValueError,"Output already exists"):
            build(self.root/"nonexistent",self.root/"nonexistent",self.root/"nonexistent",
                  self.root/"nonexistent",self.root)


if __name__=="__main__":
    unittest.main()
