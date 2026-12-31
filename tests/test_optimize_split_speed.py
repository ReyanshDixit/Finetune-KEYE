import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import optimize_artifacts as artifacts
import optimize_inference as opt
import optimize_speed_gate as speed
sys.path.pop(0)


class SplitArtifactTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "downloads"
        self.source.mkdir()
        self.dest = self.root / "artifacts"
        expected, entries = {}, {}
        for i, name in enumerate(artifacts.EXPECTED):
            data = ("synthetic" + str(i)).encode()
            digest = hashlib.sha256(data).hexdigest()
            expected[name] = (len(data), digest)
            entries[name] = {"bytes": len(data), "sha256": digest}
            (self.source / name).write_bytes(data)
        entries[artifacts.PLE]["tensor_sha256"] = artifacts.PLE_TENSOR_SHA256
        cfg = opt.read_json(opt.CONFIG)
        self.manifest = {
            "status": "exploratory_split_with_exact_bf16_ple",
            "source_revision": cfg["training_revision"], "adapter_sha256": cfg["adapter_sha256"],
            "llama_revision": cfg["llama_revision"], "official_release_sha256": artifacts.RELEASE_SHA256,
            "upstream_weight_verified": False, "promotion": False, "files": entries}
        self.write_manifest()
        patcher = patch.object(artifacts, "EXPECTED", expected)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write_manifest(self):
        (self.source / artifacts.MANIFEST).write_text(json.dumps(self.manifest))

    def test_import_exact_and_idempotent(self):
        self.assertEqual(artifacts.import_artifacts(self.source, self.dest)["status"],
                         "imported_exact_exploratory_split")
        self.assertEqual(self.dest.stat().st_mode & 0o077, 0)
        self.assertEqual(artifacts.import_artifacts(self.source, self.dest)["status"], "already_verified")
        self.assertEqual(set(p.name for p in self.dest.iterdir()),
                         set(artifacts.EXPECTED) | {artifacts.MANIFEST})

    def test_hash_mismatch_rolls_back(self):
        p = self.source / artifacts.PLE
        p.write_bytes(b"WRONG!!!!!")
        with self.assertRaises(ValueError):
            artifacts.import_artifacts(self.source, self.dest)
        self.assertFalse(self.dest.exists())
        self.assertFalse(any(self.root.glob(".keye-artifacts-*")))

    def test_manifest_tamper_and_false_promotion(self):
        self.manifest["promotion"] = True
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "wrong exploratory"):
            artifacts.import_artifacts(self.source, self.dest)
        self.manifest["promotion"] = False
        self.manifest["files"][artifacts.PLE]["sha256"] = "a"*64
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "pinned evidence"):
            artifacts.import_artifacts(self.source, self.dest)

    def test_synmlink_and_fifo_rejected(self):
        artifact = self.source / artifacts.PLE
        hidden = self.root / "target"
        artifact.rename(hidden)
        artifact.symlink_to(hidden)
        with self.assertRaises(OSError):
            artifacts.import_artifacts(self.source, self.dest)
        artifact.unlink()
        os.mkfifo(artifact)
        with self.assertRaisesRegex(ValueError, "regular"):
            artifacts.import_artifacts(self.source, self.dest)

    def test_existing_destination_never_overwritten(self):
        self.dest.mkdir()
        (self.dest / "existing").write_text("keep")
        with self.assertRaises(OSError):
            artifacts.import_artifacts(self.source, self.dest)
        self.assertEqual((self.dest / "existing").read_text(), "keep")

    def test_lazy_ple_requires_mmap_and_supported_flags(self):
        flags = "--shard --lazy-mode --load-mode"
        args = opt.server_command("llama-server", "backbone", 6, flags, ple="table.gguf")
        self.assertEqual(args[args.index("--shard")+1], "table.gguf")
        self.assertEqual(args[args.index("--lazy-mode")+1], "on")
        self.assertEqual(args[args.index("--load-mode")+1], "auto")
        with self.assertRaisesRegex(ValueError, "requires mmap"):
            opt.server_command("llama-server", "backbone", 6, flags, ple="table.gguf", no_mmap=True)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            opt.server_command("llama-server", "backbone", 6, "--shard", ple="table.gguf")
        with self.assertRaisesRegex(ValueError, "comma"):
            opt.server_command("llama-server", "backbone", 6, flags, ple="a,b.gguf")


class SpeedGateTests(unittest.TestCase):
    def rows(self):
        return [{"request": i, "prompt_tokens": 256, "prompt_sha256": hashlib.sha256(str(i).encode()).hexdigest(),
                 "metrics": {"ttft_ms": 299, "decode_tokens": 512, "decode_tokens_per_second": 15}}
                for i in range(50)]

    def test_gate_pass_never_implies_user_visible_ttft(self):
        result = speed.evaluate(self.rows())
        self.assertTrue(result["backend_target_pass"])
        self.assertFalse(result["user_visible_ttft_verified"])

    def test_exact_threshold_and_low_tail_are_strict(self):
        rows = self.rows()
        for row in rows[-3:]:
            row["metrics"]["ttft_ms"] = 300
        self.assertFalse(speed.evaluate(rows)["target_ttft_lt_300ms"])
        rows = self.rows()
        for row in rows[-3:]:
            row["metrics"]["decode_tokens_per_second"] = 14.99
        self.assertFalse(speed.evaluate(rows)["target_decode_ge_15tps"])

    def test_missing_duplicate_short_and_non_finite_rejected(self):
        with self.assertRaisesRegex(ValueError, "all 50"):
            speed.evaluate(self.rows()[:-1])
        rows = self.rows()
        rows[1]["prompt_sha256"] = rows[0]["prompt_sha256"]
        with self.assertRaisesRegex(ValueError, "distinct"):
            speed.evaluate(rows)
        for key, value in (("decode_tokens", 127), ("decode_tokens", 513),
                           ("decode_tokens_per_second", float("inf")), ("ttft_ms", float("nan"))):
            rows = self.rows()
            rows[0]["metrics"][key] = value
            with self.assertRaisesRegex(ValueError, "generation"):
                speed.evaluate(rows)

    def test_native_prompt_count_and_token_validation(self):
        observed = []
        def request(path,payload):
            observed.append((path,payload))
            return {"tokens": list(range(300))}
        self.assertEqual(len(speed.prompt_tokens(request, 17)), 256)
        self.assertIn("017", observed[0][1]["content"])
        self.assertEqual(observed[0][0], "/tokenize")
        for bad in ([1]*255, [True]*256, [262144]*256):
            with self.assertRaisesRegex(ValueError, "native tokenizer"):
                speed.prompt_tokens(lambda *_: {"tokens":bad}, 0)

    def test_absolute_swap_gate_precedes_process_probe(self):
        with patch.object(speed.bench.safeguards, "memory_snapshot",
                          return_value={"host_free_percent": 90, "host_swap_used_mib": 129}):
            with patch.object(speed.subprocess, "check_output") as check:
                with self.assertRaisesRegex(ValueError, "absolute benchmark"):
                    speed.host_state()
                check.assert_not_called()


if __name__ == "__main__":
    unittest.main()
