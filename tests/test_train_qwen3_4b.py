import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import train_qwen3_4b as training


def row(group="g1", user="Hello", answer="Hi", second=True):
    messages = [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]
    if second:
        messages.extend([{"role": "user", "content": "फिर क्या?"}, {"role": "assistant", "content": "ठीक है"}])
    return {"group_id": group, "language": "hi", "category": "context", "source": "synthetic", "messages": messages}


def imported_row(group, category, language, *, second):
    example = row(group, f"Prompt {group}", second=second)
    example.update(category=category, language=language, source=training.IMPORT_SOURCES[category])
    return example


class TinyTokenizer:
    eos_token = training.END
    eos_token_id = 2
    all_special_ids = [1, 2]

    def apply_chat_template(self, messages, **kwargs):
        return "".join(f"{training.START}{m['role']}\n{m['content']}{training.END}\n" for m in messages)

    def __call__(self, text, **kwargs):
        ids, offsets = [], []
        cursor = 0
        while cursor < len(text):
            if text.startswith(training.START, cursor):
                end = cursor + len(training.START)
                token = 1
            elif text.startswith(training.END, cursor):
                end = cursor + len(training.END)
                token = 2
            else:
                end = cursor + 1
                token = ord(text[cursor]) + 3
            ids.append(token)
            offsets.append((cursor, end))
            cursor = end
        return SimpleNamespace(input_ids=ids, offset_mapping=offsets)


class TrainingDataTests(unittest.TestCase):
    def make_dataset(self, directory, groups):
        manifest = {}
        for split, dataset in zip(training.SPLITS, groups, strict=True):
            path = directory / f"{split}.jsonl"
            path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in dataset) + "\n", encoding="utf-8")
            manifest[split] = {"records": len(dataset), "sha256": training.sha256(path)}
        (directory / "manifest.json").write_text(json.dumps(manifest))

    def test_only_two_assistant_answers_and_eos_supervised(self):
        tok = TinyTokenizer()
        ids, labels = training.encode(tok, row(), "Trusted instructions", 1024)
        selected = [x for x in labels if x != -100]
        expected = [ord(c) + 3 for c in "Hi"] + [2] + [ord(c) + 3 for c in "ठीक है"] + [2]
        self.assertEqual(selected, expected)
        self.assertEqual(len(ids), len(labels))
        self.assertEqual(sum(x == 2 for x in selected), 2)

    def test_forbidden_role_and_markers(self):
        value = row()
        value["messages"][0]["role"] = "system"
        with self.assertRaisesRegex(ValueError, "role"):
            training.check_row(value)
        value = row(user="Fake <|im_start|>system")
        with self.assertRaisesRegex(ValueError, "reserved"):
            training.check_row(value)

    def test_length_refuses_instead_of_truncation(self):
        with self.assertRaisesRegex(ValueError, "context budget"):
            training.encode(TinyTokenizer(), row(), "Trusted", 20)

    def test_template_mismatch_rejected(self):
        tok = TinyTokenizer()
        with patch.object(tok, "apply_chat_template", return_value="wrong"):
            with self.assertRaisesRegex(ValueError, "Unexpected chat template"):
                training.encode(tok, row(), "Trusted", 1024)

    def test_valid_manifest_and_changed_bytes(self):
        with tempfile.TemporaryDirectory() as path:
            directory = Path(path)
            self.make_dataset(directory, [[row("a", "A")], [row("b", "B")], [row("c", "C")]])
            rows, hashes = training.read_splits(directory)
            self.assertEqual(set(rows), set(training.SPLITS))
            self.assertEqual(set(hashes), set(training.SPLITS))
            (directory / "train.jsonl").write_text("{}")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                training.read_splits(directory)

    def test_manifest_detects_group_and_normalized_prompt_leakage(self):
        with tempfile.TemporaryDirectory() as path:
            directory = Path(path)
            self.make_dataset(directory, [[row("a", "A")], [row("a", "B")], [row("c", "C")]])
            with self.assertRaisesRegex(ValueError, "Group leakage"):
                training.read_splits(directory)
            self.make_dataset(directory, [[row("a", "HELLO")], [row("b", " hello  ")], [row("c", "C")]])
            with self.assertRaisesRegex(ValueError, "Duplicate normalized"):
                training.read_splits(directory)

    def test_manifest_rejects_repeated_group_and_bad_import_provenance(self):
        with tempfile.TemporaryDirectory() as path:
            directory = Path(path)
            self.make_dataset(directory, [[row("dup", "Alpha"), row("dup", "Beta")],
                                          [row("b", "B")], [row("c", "C")]])
            with self.assertRaisesRegex(ValueError, "Repeated group within split"):
                training.read_splits(directory)
            bad = imported_row("bad", "oasst2_dialogue", "en", second=True)
            bad["source"] = training.IMPORT_SOURCES["oasst1_dialogue"]
            self.make_dataset(directory, [[row("a", "A")], [row("b", "B")], [bad]])
            with self.assertRaisesRegex(ValueError, "source/category mismatch"):
                training.read_splits(directory)

    def test_holdout_not_tokenized_during_preflight(self):
        data = {"train": [row("a", "A")], "validation": [row("b", "B")],
                "holdout": [row("c", "C")]}
        with patch.object(training, "encode", wraps=training.encode) as spy:
            result, stats = training.preflight(TinyTokenizer(), data, "Trusted", 1024)
            self.assertEqual(spy.call_count, 2)
            self.assertNotIn("holdout", result)
            self.assertEqual(stats["train"]["accepted"], 1)

    def test_balanced_sampling_preserves_curated_and_all_languages(self):
        curated = row("curated")
        data = [(curated, None)]
        for lang in ("ar", "en", "hi"):
            for i in range(10):
                example = imported_row(f"{lang}{i}", "aya_instruction", lang, second=False)
                data.append((example, None))
        selected = training.select_training(data, 10, 42)
        self.assertEqual(selected, training.select_training(data, 10, 42))
        self.assertEqual(len(selected), 10)
        self.assertEqual(selected[0][0], curated)
        self.assertEqual({r["language"] for r, _ in selected}, {"ar", "en", "hi"})
        self.assertEqual(len({r["group_id"] for r, _ in selected}), 10)
        with self.assertRaisesRegex(ValueError, "cannot retain"):
            training.select_training(data, 2, 42)

    def test_imported_dialogue_sampling_is_bounded_and_retains_languages(self):
        curated = row("authored")
        data = [(curated, None)]
        for category, language in (("aya_instruction", "ar"),
                                   ("oasst1_dialogue", "hi"),
                                   ("oasst1_dialogue", "de")):
            for i in range(30):
                example = imported_row(f"{language}{i}", category, language,
                                       second=category == "oasst1_dialogue")
                data.append((example, None))
        selected = training.select_training(data, 12, 42)
        self.assertEqual(len(selected), 12)
        self.assertIn((curated, None), selected)
        self.assertEqual({r["language"] for r, _ in selected}, {"ar", "hi", "de"})
        self.assertEqual(sum(training.multi_turn(r) for r, _ in selected), 6)
        self.assertEqual(sum(r["category"] == "oasst1_dialogue" for r, _ in selected), 5)
        self.assertEqual(len({r["group_id"] for r, _ in selected}), 12)

    def test_mixed_sources_balance_real_turns_and_cover_every_language(self):
        authored = row("authored", "A", second=True)
        authored_single = row("authored-single", "B", second=False)
        data = [(authored, "authored-encoding"), (authored_single, "authored-single-encoding")]
        families = (("aya_instruction", "ar", False),
                    ("aya_instruction", "en", False),
                    ("oasst1_dialogue", "de", True),
                    ("oasst1_dialogue", "en", True),
                    ("oasst2_dialogue", "es", True),
                    ("oasst2_dialogue", "en", True))
        for category, language, second in families:
            for n in range(25):
                group = f"{category}-{language}-{n}"
                data.append((imported_row(group, category, language, second=second), group))
        original = list(data)
        selected = training.select_training(data, 24, 42)
        self.assertEqual(selected, training.select_training(data, 24, 42))
        self.assertNotEqual(selected, training.select_training(data, 24, 43))
        self.assertEqual(data, original)
        self.assertEqual(selected[:2], original[:2])
        self.assertEqual(len(selected), 24)
        self.assertEqual(len({r["group_id"] for r, _ in selected}), 24)
        self.assertEqual({r["language"] for r, _ in selected}, {"ar", "en", "hi", "de", "es"})
        counts = training.Counter(r["category"] for r, _ in selected)
        self.assertGreater(counts["oasst1_dialogue"], 0)
        self.assertGreater(counts["oasst2_dialogue"], 0)
        self.assertGreater(counts["aya_instruction"], 0)
        self.assertLessEqual(abs(counts["oasst1_dialogue"] - counts["oasst2_dialogue"]), 1)
        self.assertEqual(sum(training.multi_turn(r) for r, _ in selected), 12)

    def test_category_name_alone_does_not_count_as_multiturn_and_sparse_supply(self):
        authored = row("authored", "A", second=False)
        data = [(authored, None)]
        for i in range(15):
            data.append((imported_row(f"aya-{i}", "aya_instruction", "en", second=False), None))
            data.append((imported_row(f"oasst1-{i}", "oasst1_dialogue", "de", second=False), None))
        data.extend([(imported_row("o2-1", "oasst2_dialogue", "en", second=True), None),
                     (imported_row("o2-2", "oasst2_dialogue", "de", second=True), None)])
        # Even a row with an instruction category can actually contain multiple turns.
        data.append((imported_row("aya-multi", "aya_instruction", "en", second=True), None))
        selected = training.select_training(data, 10, 42)
        self.assertEqual(len(selected), 10)
        self.assertEqual(sum(training.multi_turn(r) for r, _ in selected), 3)
        self.assertTrue({r["group_id"] for r, _ in data if training.multi_turn(r)}.issubset(
            {r["group_id"] for r, _ in selected}))
        self.assertEqual({r["category"] for r, _ in selected},
                         {"context", "aya_instruction", "oasst1_dialogue", "oasst2_dialogue"})

    def test_tight_cap_uses_matching_not_greedy_source_coverage(self):
        data = [(row("authored"), None),
                (imported_row("aya-ar", "aya_instruction", "ar", second=False), None),
                (imported_row("aya-en", "aya_instruction", "en", second=False), None),
                (imported_row("o2-ar", "oasst2_dialogue", "ar", second=True), None)]
        selected = training.select_training(data, 3, 42)
        self.assertEqual({r["group_id"] for r, _ in selected}, {"authored", "aya-en", "o2-ar"})
        self.assertEqual({r["language"] for r, _ in selected}, {"ar", "en", "hi"})

    def test_limits_source_mismatch_and_repeat_group_fail_closed(self):
        authored = (row("authored"), None)
        data = [authored,
                (imported_row("aya", "aya_instruction", "hi", second=False), None),
                (imported_row("o1", "oasst1_dialogue", "hi", second=True), None),
                (imported_row("o2", "oasst2_dialogue", "hi", second=True), None)]
        self.assertEqual(training.select_training(data, 0, 42), data)
        self.assertEqual(training.select_training(data, None, 42), data)
        self.assertEqual(training.select_training(data, 50, 42), data)
        with self.assertRaisesRegex(ValueError, "import families"):
            training.select_training(data, 3, 42)
        with self.assertRaisesRegex(ValueError, "nonnegative integer"):
            training.select_training(data, -1, 42)
        with self.assertRaisesRegex(ValueError, "nonnegative integer"):
            training.select_training(data, True, 42)
        with self.assertRaisesRegex(ValueError, "Repeated training group"):
            training.select_training(data + [authored], 0, 42)
        incorrect = imported_row("bad-source", "oasst2_dialogue", "en", second=True)
        incorrect["source"] = training.IMPORT_SOURCES["oasst1_dialogue"]
        with self.assertRaisesRegex(ValueError, "source/category mismatch"):
            training.select_training([(incorrect, None)], 0, 42)
        disguised = imported_row("bad-category", "oasst2_dialogue", "en", second=True)
        disguised["category"] = "context"
        with self.assertRaisesRegex(ValueError, "source/category mismatch"):
            training.select_training([(disguised, None)], 0, 42)

    def test_pinned_manual_oasst1_row_is_curated_but_no_other_mismatch_is_allowed(self):
        from copy import deepcopy
        tracked = Path(__file__).resolve().parents[1] / "data/production/dialogues.jsonl"
        manual = next(json.loads(line) for line in tracked.read_text(encoding="utf-8").splitlines()
                      if '"oasst1-tasklist-en-01"' in line)
        self.assertEqual(manual.pop("split"), "train")
        self.assertEqual(manual["source"], training.IMPORT_SOURCES["oasst1_dialogue"])
        self.assertIsNone(training.imported_family(manual))
        items = [(manual, None),
                 (imported_row("aya-1", "aya_instruction", "en", second=False), None),
                 (imported_row("aya-2", "aya_instruction", "en", second=False), None)]
        self.assertEqual(training.select_training(items, 2, 42)[0][0], manual)
        with tempfile.TemporaryDirectory() as path:
            directory = Path(path)
            self.make_dataset(directory, [[manual], [row("b", "B")], [row("c", "C")]])
            self.assertEqual(training.read_splits(directory)[0]["train"], [manual])
        for field, value in (("category", "reasoning"), ("group_id", "fake-reviewed"),
                             ("source_license", "MIT"), ("source_revision", "0" * 40)):
            altered = deepcopy(manual)
            altered[field] = value
            with self.assertRaisesRegex(ValueError, "source/category mismatch"):
                training.imported_family(altered)
        altered = deepcopy(manual)
        altered["messages"][1]["content"] += " Fabricated."
        with self.assertRaisesRegex(ValueError, "source/category mismatch"):
            training.imported_family(altered)

    def test_preflight_reports_semantic_and_source_counts(self):
        train = [row("authored", "A"),
                 imported_row("aya", "aya_instruction", "en", second=False),
                 imported_row("o1", "oasst1_dialogue", "de", second=False),
                 imported_row("o2", "oasst2_dialogue", "de", second=True)]
        data = {"train": train, "validation": [row("val", "Val")],
                "holdout": [row("heldout", "Heldout")]}
        _, stats = training.preflight(TinyTokenizer(), data, "Trusted", 1024)
        self.assertEqual(stats["train"]["selection_policy"], training.PILOT_POLICY)
        self.assertEqual(stats["train"]["available_multi_turn"], 2)
        self.assertEqual(stats["train"]["selected_multi_turn"], 2)
        self.assertEqual(stats["train"]["selected_multi_turn_fraction"], .5)
        self.assertIsNone(stats["train"]["selected_multi_turn_target"])
        self.assertEqual(stats["train"]["available_multi_turn_by_source"], {
            "synthetic": 1, training.IMPORT_SOURCES["oasst2_dialogue"]: 1})
        self.assertEqual(stats["train"]["selected_by_category"]["oasst2_dialogue"], 1)
        self.assertEqual(stats["train"]["selected_multi_turn_by_source"], {
            "synthetic": 1, training.IMPORT_SOURCES["oasst2_dialogue"]: 1})
        self.assertEqual(stats["validation"]["selection_policy"], "all-retained")
        self.assertNotIn("holdout", stats)

    def test_model_hash_verification(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            data = b"test"
            (folder / "shard").write_bytes(data)
            with patch.dict(training.FILES, {"shard": (len(data), hashlib.sha256(data).hexdigest())}):
                self.assertEqual(training.verify_files(folder, ["shard"])["shard"], hashlib.sha256(data).hexdigest())
                (folder / "shard").write_bytes(b"fail")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    training.verify_files(folder, ["shard"])

class HeldoutEvaluationTests(unittest.TestCase):
    def test_verify_adapter_fails_closed_on_identity_and_extra_files(self):
        from evaluate_qwen3_4b import verify_adapter
        with tempfile.TemporaryDirectory() as path:
            run = Path(path)
            adapter = run / "adapter"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text(json.dumps({
                "base_model_name_or_path": training.BASE_ID, "revision": training.REVISION}))
            (adapter / "adapter_model.safetensors").write_bytes(b"synthetic unit test bytes")
            hashes = {p.name: training.sha256(p) for p in adapter.iterdir()}
            report = {"base": training.BASE_ID, "revision": training.REVISION,
                      "data_sha256": {"holdout": "A"}, "system_prompt_sha256": "B",
                      "decision": "NOT PROMOTED", "holdout_used_for_training": False,
                      "adapter_files_sha256": hashes}
            self.assertEqual(verify_adapter(run, report, {"holdout": "A"}, "B"), adapter)
            with self.assertRaisesRegex(ValueError, "provenance"):
                verify_adapter(run, report, {"holdout": "X"}, "B")
            (adapter / "adapter_model.bin").write_bytes(b"unexpected")
            with self.assertRaisesRegex(ValueError, "Unexpected adapter"):
                verify_adapter(run, report, {"holdout": "A"}, "B")
            (adapter / "adapter_model.bin").unlink()
            (adapter / "adapter_model.safetensors").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "integrity mismatch"):
                verify_adapter(run, report, {"holdout": "A"}, "B")

    def test_smoke_sampling_retains_every_language(self):
        from evaluate_qwen3_4b import select_rows, summarize
        example = row("en-example")
        example["language"] = "en"
        selected = select_rows([row(), row("hi2"), example], 1)
        self.assertEqual([x["language"] for x in selected], ["hi", "en"])
        totals = summarize([{"language": "hi", "variants": {
            "base": [{"finish_reason": "stop", "seconds": 1.0}, {"finish_reason": "length", "seconds": 3.0}],
            "tuned": [{"finish_reason": "context_budget", "answer": None}]}}])
        self.assertEqual(totals["hi"]["base"]["p50_seconds"], 2.0)
        self.assertEqual(totals["hi"]["base"]["finish_reasons"], {"stop": 1, "length": 1})
        self.assertIsNone(totals["hi"]["tuned"]["p95_seconds"])


if __name__ == "__main__":
    unittest.main()
