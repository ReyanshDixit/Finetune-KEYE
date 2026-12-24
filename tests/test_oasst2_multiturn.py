import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from oasst2_multiturn import (distinct_trees, historical_prompts, new_timestamp,
                              read_dataset, release1_inventory)
from oasst_multiturn import normalized, sha


def node(mid,tree,parent=None,date="2023-04-13T00:00:00+00:00"):
    return {"message_id":mid,"message_tree_id":tree,"parent_id":parent,"created_date":date}


class Oasst2Tests(unittest.TestCase):
    def test_whole_tree_overlap(self):
        rows=[node("new-root","t1"),node("old-reply","t1","new-root"),
              node("new-root2","old-tree"),node("new-child","old-tree","new-root2"),
              node("new-node","t3","old-parent"),node("distinct-root","t4"),
              node("distinct-reply","t4","distinct-root")]
        result,stats=distinct_trees(rows,{"old-reply","old-parent"},{"old-tree"})
        self.assertEqual([r["message_id"] for r in result],["distinct-root","distinct-reply"])
        self.assertEqual(stats["shared_message_ids"],1)
        self.assertEqual(stats["shared_tree_ids"],1)
        self.assertEqual(stats["trees_with_shared_message_or_parent"],2)
        self.assertEqual(stats["excluded_overlap_or_date_trees"],3)

    def test_cutoff_excludes_every_old_timestamp_in_tree(self):
        rows=[node("a","t1"),node("b","t1","a","2023-04-12T23:59:59Z"),
              node("c","t2",date=None),node("d","t3",date="2023-04-13T00:00:00Z")]
        remaining,stats=distinct_trees(rows,set(),set())
        self.assertEqual([r["message_id"] for r in remaining],["d"])
        self.assertEqual(stats["trees_with_pre_snapshot_or_invalid_date"],2)
        self.assertFalse(new_timestamp("2023-04-13T01:00:00+03:00"))
        self.assertFalse(new_timestamp("2023-04-13T00:00:00")) # unknown zone
        self.assertFalse(new_timestamp("not a timestamp"))

    def test_complete_identity_inventory_removes_need_for_date_cutoff(self):
        rows=[node("new-old","novel",date="2023-03-01T01:00:00Z"),
              node("old-root","prior-heldout",date="2023-03-01T01:00:00Z"),
              node("new-reply","prior-heldout","old-root",date="2023-12-01T01:00:00Z")]
        remaining,stats=distinct_trees(rows,{"old-root"},{"prior-heldout"},conservative_dates=False)
        self.assertEqual([r["message_id"] for r in remaining],["new-old"])
        self.assertEqual(stats["excluded_overlap_or_date_trees"],1)
        self.assertEqual(stats["trees_with_pre_snapshot_or_invalid_date"],2)

    def test_duplicate_and_bad_id_fail_closed(self):
        with self.assertRaises(ValueError):
            distinct_trees([node("a","a"),node("a","b")],set(),set())
        with self.assertRaises(ValueError):
            release1_inventory([("a","t1","q"),("a","t2","r")])

    def test_release1_prompt_inventory(self):
        mids,trees,prompts=release1_inventory([("a","tree","Hello?"),("b","tree",None)])
        self.assertEqual(mids,{"a","b"})
        self.assertEqual(trees,{"tree"})
        self.assertEqual(prompts,{normalized("HELLO!")})

    def test_parent_with_extension_prefix_and_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            m={"schema_version":1,"extension":{"dataset":"OpenAssistant/oasst1 train"},
               "editorial_overlay":{"records":13}}
            for split in ("train","validation","holdout"):
                row={"group_id":split,"messages":[{"role":"user","content":split+" question"}]}
                file=base/f"{split}.jsonl"
                file.write_text(json.dumps(row)+"\n",encoding="utf-8")
                m[split]={"sha256":sha(file),"records":1}
            (base/"manifest.json").write_text(json.dumps(m),encoding="utf-8")
            data,manifest,blocked=read_dataset(base)
            self.assertEqual(len(data["train"]),1)
            self.assertIn("extension",manifest)
            self.assertEqual(len(blocked),3)
            (base/"holdout.jsonl").write_text("{}\n",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"checksum"):
                read_dataset(base)

    def test_parent_prompt_leakage_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            m={"schema_version":1}
            for split in ("train","validation","holdout"):
                row={"group_id":split,"messages":[{"role":"user","content":"Repeated prompt!"}]}
                file=base/f"{split}.jsonl"
                file.write_text(json.dumps(row)+"\n",encoding="utf-8")
                m[split]={"sha256":sha(file),"records":1}
            (base/"manifest.json").write_text(json.dumps(m),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"prompt leakage"):
                read_dataset(base)

    def test_versioned_reservations_cover_recent_probes(self):
        prompts=historical_prompts()
        self.assertIn(normalized("Google kab bana? Ek line mein jawab do."),prompts)
        self.assertIn(normalized("Accha, Hinglish mein batao tum kaise ho?"),prompts)


if __name__=="__main__":
    unittest.main()
