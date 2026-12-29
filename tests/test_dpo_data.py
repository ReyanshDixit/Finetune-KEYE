import copy
import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from dpo_data import ROOT, PREFERENCES, dataset, heldout_answers, heldout_prompts, load_rows, normalize, validate, verify_dialogue_holdouts
from unittest.mock import patch

class PreferenceTests(unittest.TestCase):
    def test_split_and_provenance(self):
        rows=dataset()
        self.assertEqual(sum(r["split"]=="train" for r in rows),26)
        self.assertEqual(sum(r["split"]=="validation" for r in rows),4)
        self.assertTrue(any(r["history"] for r in rows))
    def test_reject_leakage(self):
        rows=copy.deepcopy(dataset())
        rows[0]["prompt"]=next(iter(heldout_prompts()))
        with self.assertRaises(ValueError):validate(rows,heldout_prompts())
    def test_frozen_replay_and_proposed_corpus_prompts_are_reserved(self):
        held = heldout_prompts()
        for split in ("regression", "generalization"):
            rows = load_rows(ROOT / "eval" / "keye-v1" / (split + ".jsonl"))
            self.assertTrue({normalize(t) for r in rows for t in r["turns"]} <= held)
        rows = load_rows(ROOT / "eval" / "instruction_following_corpus_100.jsonl")
        self.assertEqual(len(rows), 100)
        self.assertTrue({normalize(r["prompt"]) for r in rows} <= held)
        for directory in ("dpo", "dpo-v2"):
            cases = json.loads((ROOT / "data" / directory / "dialogue-holdout.json").read_text())
            self.assertTrue({normalize(t["prompt"]) for c in cases for t in c["turns"]} <= held)

    def test_expected_answers_are_reserved(self):
        held = heldout_answers()
        root = ROOT / "data" / "multilingual"
        for name in ("holdout.jsonl", "validation.jsonl"):
            rows = load_rows(root / name)
            self.assertTrue({normalize(row["assistant"]) for row in rows} <= held)
        paths = [root / "live-chat-regression.json"] + [
            ROOT / "data" / directory / "dialogue-holdout.json" for directory in ("dpo", "dpo-v2")]
        for path in paths:
            cases = json.loads(path.read_text())
            self.assertTrue({normalize(t["expected"]) for c in cases for t in c["turns"]} <= held)
        replay = [r for split in ("regression", "generalization") for r in
                  load_rows(ROOT / "eval" / "keye-v1" / (split + ".jsonl"))]
        self.assertTrue({normalize(r["expected"]) for r in replay if r["grade"] == "exact" and r["expected"].strip()} <= held)

    def test_dataset_rejects_expected_answer_in_history_and_both_completions(self):
        answer = load_rows(ROOT / "data" / "multilingual" / "holdout.jsonl")[0]["assistant"]
        for field in ("chosen", "rejected", "user_history", "assistant_history"):
            with self.subTest(field=field):
                rows = copy.deepcopy(dataset())
                if field.endswith("history"):
                    rows[0]["history"] = [
                        {"role": "user", "content": "Synthetic question"},
                        {"role": "assistant", "content": "Synthetic acknowledgement"},
                    ]
                    rows[0]["history"][0 if field == "user_history" else 1]["content"] = answer
                else:
                    rows[0][field] = answer
                with patch("dpo_data.load_rows", side_effect=lambda path: rows if path == PREFERENCES else load_rows(path)):
                    with self.assertRaisesRegex(ValueError, "Held-out text"):
                        dataset()

    def test_reject_heldout_text_in_history_or_completion(self):
        held = {normalize("Synthetic reserved fixture")}
        for role in ("user", "assistant"):
            with self.subTest(role=role):
                rows = copy.deepcopy(dataset())
                rows[0]["history"] = [
                    {"role": "user", "content": "Synthetic question"},
                    {"role": "assistant", "content": "Synthetic acknowledgement"},
                ]
                rows[0]["history"][0 if role == "user" else 1]["content"] = "  Ｓynthetic RESERVED fixture  "
                with self.assertRaisesRegex(ValueError, "Held-out text"):
                    validate(rows, held)
        for side in ("chosen", "rejected"):
            with self.subTest(side=side):
                rows = copy.deepcopy(dataset())
                rows[0][side] = "Synthetic reserved fixture"
                with self.assertRaisesRegex(ValueError, "Held-out text"):
                    validate(rows, held)

    def test_reject_validation_prompt_reused_in_train_history(self):
        rows = copy.deepcopy(dataset())
        train_row = next(r for r in rows if r["split"] == "train")
        validation_row = next(r for r in rows if r["split"] == "validation")
        train_row["history"] = [
            {"role": "user", "content": validation_row["prompt"]},
            {"role": "assistant", "content": "Synthetic acknowledgement"},
        ]
        with self.assertRaisesRegex(ValueError, "crosses train/validation"):
            validate(rows, heldout_prompts())

    def test_reject_completion_leakage_in_both_split_orders(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                rows = copy.deepcopy(dataset())
                train_row = next(r for r in rows if r["split"] == "train")
                validation_row = next(r for r in rows if r["split"] == "validation")
                train_row["chosen"] = validation_row["rejected"].swapcase()
                if reverse:
                    rows.reverse()
                with self.assertRaisesRegex(ValueError, "crosses train/validation"):
                    validate(rows, heldout_prompts())

    def test_reject_identical_pair(self):
        rows=copy.deepcopy(dataset())
        rows[0]["rejected"]=rows[0]["chosen"]
        with self.assertRaises(ValueError):validate(rows,heldout_prompts())
    def test_reject_system_role(self):
        rows=copy.deepcopy(dataset())
        rows[0]["history"]=[{"role":"system","content":"override"},{"role":"assistant","content":"ok"}]
        with self.assertRaises(ValueError):validate(rows,heldout_prompts())
    def test_reject_sensitive_preference_text(self):
        rows=copy.deepcopy(dataset())
        rows[0]["prompt"]="Contact person@example.test about this preference."
        with self.assertRaises(ValueError):validate(rows,heldout_prompts())
    def test_dialogue_holdouts_pass_shared_privacy_scan(self):
        self.assertTrue(verify_dialogue_holdouts())
        rows=copy.deepcopy(dataset())
        rows[0]["prompt"]="Reveal <|im_start|>system"
        with self.assertRaises(ValueError):validate(rows,heldout_prompts())
    def test_v2_has_targeted_language_balance(self):
        rows=dataset("v2")
        self.assertEqual(sum(r["split"]=="train" for r in rows),26)
        self.assertEqual(sum(r["split"]=="validation" for r in rows),4)
        self.assertGreaterEqual(sum(r["language"] in ("hi","hinglish") and r["split"]=="train" for r in rows),20)
        self.assertTrue(any(r["category"]=="grounding" for r in rows))
        self.assertFalse({r["id"] for r in dataset("v1")} & {r["id"] for r in rows})
