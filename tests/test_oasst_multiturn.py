import json
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oasst_multiturn import (CATEGORY, HARM_LABELS, accepted_node, candidate_paths,
                             partition, read_base, sha, normalized)


def node(mid, parent, role, text, **extra):
    labels = {key: 0 for key in HARM_LABELS}
    labels.update(quality=.75, toxicity=.1, fails_task=0, helpfulness=.75)
    return dict(message_id=mid, parent_id=parent, message_tree_id="tree-1",
                role=role, lang="en", text=text, review_result=True, review_count=2,
                tree_state="ready_for_export", deleted=False, synthetic=False,
                rank=0 if role=="assistant" else None, detoxify=None,
                labels={"name": list(labels), "value": list(labels.values()),
                        "count": [2]*len(labels)}, **extra)


def conversation():
    return [
        node("one", None, "prompter", "What makes leaves green?"),
        node("two", "one", "assistant", "Chlorophyll absorbs light and reflects green wavelengths."),
        node("three", "two", "prompter", "Do all leaves have that pigment?"),
        node("four", "three", "assistant", "Many do, but their pigments vary across plant species."),
    ]


class OasstTests(unittest.TestCase):
    def test_whole_path(self):
        rows, stats = candidate_paths(conversation(), {"en"}, set())
        self.assertEqual(stats["accepted_trees"], 1)
        item = rows["en"][0]
        self.assertEqual(item["category"], CATEGORY)
        self.assertEqual([m["role"] for m in item["messages"]], ["user","assistant"]*2)
        self.assertEqual(item["messages"][0]["content"], "What makes leaves green?")
        self.assertNotIn("tree-1", item["group_id"])
        self.assertNotIn("user_id", item)

    def test_corrupt_ancestor_never_spliced(self):
        nodes = conversation()
        nodes[1]["deleted"] = True
        result, _ = candidate_paths(nodes, {"en"}, set())
        self.assertFalse(result)

    def test_wrong_language_and_blocked_prompt(self):
        nodes = conversation()
        nodes[3]["lang"] = "de"
        rows, _ = candidate_paths(nodes, {"en"}, set())
        self.assertFalse(rows)
        rows, _ = candidate_paths(conversation(), {"en"}, {normalized("Do all leaves have that pigment?!")})
        self.assertFalse(rows)

    def test_review_and_pii(self):
        n = conversation()[1]
        n["review_result"] = False
        self.assertIsNone(accepted_node(n))
        n = conversation()[1]
        n["text"] = "Send email to person@example.org"
        self.assertIsNone(accepted_node(n))
        n = conversation()[1]
        n["text"] = "The sample SSN 078-05-1120 must never be stored."
        self.assertIsNone(accepted_node(n))
        n = conversation()[1]
        n["text"] = "Session value eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U must stay private."
        self.assertIsNone(accepted_node(n))
        n = conversation()[1]
        n["text"] = "Meet me at 123 Example Street after lunch."
        self.assertIsNone(accepted_node(n))
        n = conversation()[1]
        n["labels"]["value"][list(HARM_LABELS).index("pii")] = .5
        self.assertIsNone(accepted_node(n))
        n = conversation()[1]
        n["labels"]["name"].remove("pii") # malformed label array
        self.assertIsNone(accepted_node(n))

    def test_detoxify_and_rank(self):
        n = conversation()[1]
        n["detoxify"] = {"toxicity": .7}
        self.assertIsNone(accepted_node(n))
        n = conversation()[1]
        n["rank"] = 5
        self.assertIsNone(accepted_node(n))

    def test_one_tree_not_multiple_paths(self):
        rows = conversation() + [node("five", "three", "assistant",
                    "Chlorophyll is common but does not determine all leaf colors.")]
        result, _ = candidate_paths(rows, {"en"}, set())
        self.assertEqual(len(result["en"]), 1)

    def test_partition_unique_groups_and_counts(self):
        source = {"en": [{"group_id": str(i)} for i in range(100)]}
        splits = partition(source)
        self.assertEqual([len(splits[k]) for k in ("train","validation","holdout")], [80,10,10])
        ids = [r["group_id"] for subset in splits.values() for r in subset]
        self.assertEqual(len(set(ids)), 100)

    def test_source_group_and_base_hash(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            row={"group_id":"sample","messages":[{"role":"user","content":"Prompt"}]}
            manifest={"schema_version":1}
            for k in ("train","validation","holdout"):
                file=root/f"{k}.jsonl"
                item=dict(row,group_id=k)
                file.write_text(json.dumps(item)+"\n")
                manifest[k]={"sha256":sha(file),"records":1}
            (root/"manifest.json").write_text(json.dumps(manifest))
            data, _, _ = read_base(root)
            self.assertEqual(len(data["train"]),1)
            (root/"holdout.jsonl").write_text("{}\n")
            with self.assertRaisesRegex(ValueError,"checksum"):
                read_base(root)


if __name__ == "__main__":
    unittest.main()
