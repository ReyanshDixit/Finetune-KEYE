from __future__ import annotations

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from training import gemma4_long_context as g
from training import gemma4_long_context_data as d
from training.test_gemma4_candidate import MockProcessor


class LongContextTests(unittest.TestCase):
    def test_recipe_coverage_and_isolated_outputs(self):
        recipes = d.recipes()
        self.assertEqual(len(recipes), 24)
        rows = [d.example(case, 20) for case in recipes]
        self.assertEqual(len({d.content_hash(row) for row in rows}), 24)
        train = [row for row in rows if row["split"] == "train"]
        held = [row for row in rows if row["split"] == "holdout"]
        d.assert_disjoint(train, held, [], [])
        with self.assertRaisesRegex(ValueError, "leakage"):
            d.assert_disjoint(train + held[:1], held, [], [])
        for case, row in zip(recipes, rows):
            answer = row["messages"][-1]["content"]
            question = row["messages"][0]["content"]
            self.assertIn(d.code(case, "target"), question)
            self.assertEqual(d.example(case, 20), row)
            self.assertNotIn(answer, [other["messages"][-1]["content"] for other in rows if other != row])
            if case["task"] == "multi_document":
                self.assertIn(d.code(case, "other"), question)
                self.assertEqual(answer, d.code(case, "target") + " | " + d.code(case, "other"))

    def test_materialized_row_measured_and_masked(self):
        case = d.recipes()[0]
        row = d.materialize(MockProcessor(), case, "System", 2048)
        ids, labels = d.candidate.encode(MockProcessor(), row, "System", 2048 - 128)
        self.assertEqual(row["token_count"], len(ids))
        self.assertGreaterEqual(len(ids), int(2048 * .80) - 128)
        self.assertLessEqual(len(ids), int(2048 * .95) - 128)
        self.assertEqual([label for label in labels if label != -100],
                         [ord(ch) + 10 for ch in row["messages"][-1]["content"]] + [3])

    def test_native_geometry_no_arbitrary_rope_or_context(self):
        cfg = d.config()
        text = {"model_type": "gemma4_text", "hidden_size": 1536, "num_hidden_layers": 35,
                "num_attention_heads": 8, "num_key_value_heads": 1, "vocab_size": 262144,
                "max_position_embeddings": 131072, "sliding_window": 512,
                "rope_parameters": cfg["rope_parameters"], "layer_types": ["sliding_attention", "full_attention"] * 17 + ["full_attention"]}
        model = {"model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"], "text_config": text,
                 "quantization_config": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True}}
        g.verify_geometry(model, 65536)
        g.verify_geometry(model, 131072)
        with self.assertRaisesRegex(ValueError, "geometry"):
            g.verify_geometry(model, 262144)
        model["text_config"]["rope_parameters"] = {"rope_theta": 5}
        with self.assertRaisesRegex(ValueError, "geometry"):
            g.verify_geometry(model, 65536)

    def test_prior_protocol_required_and_not_guessed(self):
        cfg = d.config()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            record = {"checkpoint_sha256": cfg["parent_checkpoint_sha256"], "protocol": {
                "base_model": cfg["base_model"], "base_revision": cfg["base_revision"], "seed": cfg["seed"],
                "micro_batch_size": 1, "gradient_accumulation_steps": 8, "epochs": 1, "lora_rank": 8,
                "learning_rate": .0001, "compute_dtype": "float32"}}
            path.write_text(json.dumps(record))
            self.assertEqual(g.protocol(path)["compute_dtype"], "float32")
            del record["protocol"]["learning_rate"]
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "prior learning rate"):
                g.protocol(path)

    def test_checkpoint_rejects_wrong_digest_and_only_extracts_adapter(self):
        cfg = d.config()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "parent.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("checkpoint/adapter_config.json", json.dumps({"peft_type": "LORA", "r": 8,
                    "bias": "none", "base_model_name_or_path": cfg["base_model"], "lora_alpha": 16,
                    "target_modules": ["q_proj", "v_proj"]}))
                z.writestr("checkpoint/adapter_model.safetensors", b"fixture")
                z.writestr("../not-extracted", "ignore")
            output = root / "target"
            output.mkdir()
            with self.assertRaisesRegex(ValueError, "exact published"):
                g.extract_parent(archive, output)
            with patch.object(d, "config", return_value={**cfg, "parent_checkpoint_sha256": d.digest(archive)}):
                g.extract_parent(archive, output)
            self.assertEqual({x.name for x in output.iterdir()}, g.ADAPTER_FILES)
            self.assertFalse((root / "not-extracted").exists())

    def test_completed_adapter_manifest_binds_exact_lineage(self):
        cfg = d.config()
        identity = {"dataset_sha256": "d" * 64, "config_sha256": "c" * 64, "parent_adapter_sha256": "a" * 64}
        manifest = {"dataset_sha256": identity["dataset_sha256"], "config_sha256": identity["config_sha256"],
                    "parent_weights_sha256": identity["parent_adapter_sha256"], "base_model": cfg["base_model"],
                    "base_revision": cfg["base_revision"], "seed": cfg["seed"], "promotion_mode": "manual"}
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "training_report.json").write_text(json.dumps({"status": "completed_unpromoted", "identity": identity}))
            with patch.object(g.candidate, "verify_adapter_manifest", return_value=manifest):
                self.assertEqual(g.verify_completed(directory, identity), manifest)
                for field in manifest:
                    with self.subTest(field=field), patch.dict(manifest, {field: "tampered"}):
                        with self.assertRaisesRegex(ValueError, "manifest lineage mismatch"):
                            g.verify_completed(directory, identity)

    def test_preflight_no_fake_success(self):
        result = io.StringIO()
        with patch.object(g, "hardware_blocker", return_value="CUDA absent"), contextlib.redirect_stdout(result):
            self.assertEqual(g.main(["preflight", "--context", "65536"]), 2)
        record = json.loads(result.getvalue())
        self.assertFalse(record["training_performed"])
        self.assertFalse(record["promotion"])
        self.assertEqual(record["blocker"], "CUDA absent")

    def test_dataset_atomic_no_overwrite(self):
        with tempfile.TemporaryDirectory() as in_tmp:
            root = Path(in_tmp)
            out = root / "sealed"
            source = root / "parent.json"
            source.write_text("{}")
            rows = {split: [{"token_count": 100}] for split in ("train", "holdout")}
            report = g.write_dataset(out, rows, 65536, source)
            for name, entry in report["files"].items():
                self.assertEqual(d.digest(out / name), entry["sha256"])
            with self.assertRaises(FileExistsError):
                g.write_dataset(out, rows, 65536, source)


if __name__ == "__main__":
    unittest.main()
