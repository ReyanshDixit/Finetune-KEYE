import importlib.util
import tempfile
import sys
import io
from unittest.mock import patch
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts/optimize_inference.py"
spec = importlib.util.spec_from_file_location("optimize_inference", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class OptimizeInferenceTests(unittest.TestCase):
    def test_current_runtime_not_promoted(self):
        cfg = mod.read_json(mod.CONFIG)
        self.assertFalse(cfg["promotion"])
        self.assertNotEqual(cfg["system_prompt_sha256"], cfg["requested_system_prompt_sha256"])

    def test_cpu_profile(self):
        args = mod.server_command("llama-server", "/tmp/model.gguf", 6, "")
        self.assertEqual(args[args.index("--ctx-size") + 1], "2048")
        self.assertEqual(args[args.index("--threads") + 1], "6")
        self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
        self.assertNotIn("--no-mmap", args)

    def test_load_mode_version_check(self):
        for help_text, flag in [("--load-mode", "--load-mode"), ("--no-mmap", "--no-mmap")]:
            self.assertIn(flag, mod.server_command("llama-server", "model", 6, help_text, no_mmap=True))
        with self.assertRaises(ValueError):
            mod.server_command("llama-server", "model", 6, "", no_mmap=True)

    def test_draft_requires_verified_compatibility(self):
        with self.assertRaisesRegex(ValueError, "compatible"):
            mod.server_command("llama-server", "target", 6, "", draft="qwen")
        with self.assertRaisesRegex(ValueError, "supported"):
            mod.server_command("llama-server", "target", 6, "", draft="gemma", compatibility=True)
        flags = "--spec-type --spec-draft-model --spec-draft-n-max --spec-draft-p-min"
        args = mod.server_command("llama-server", "target", 6, flags, draft="gemma", compatibility=True)
        self.assertEqual(args[args.index("--spec-draft-n-max") + 1], "5")
        self.assertEqual(args[args.index("--spec-draft-p-min") + 1], "0.9")

    def test_repository_artifacts_disallowed(self):
        with self.assertRaises(ValueError):
            mod.private_path(mod.ROOT / "model.gguf")

    def test_missing_merged_source_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                mod.verify_merge(Path(tmp), mod.read_json(mod.CONFIG))

    def test_invalid_gguf_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.gguf"
            p.write_bytes(b"not a gguf")
            with self.assertRaises(ValueError):
                mod.check_gguf(p)

    def test_warmup_uses_native_shared_token_prefix_only(self):
        calls = []
        def request(path, payload):
            calls.append((path, payload))
            if path == "/apply-template":
                return {"prompt": payload["messages"][1]["content"]}
            if path == "/tokenize":
                return {"tokens": [1, 2, 3, 4] if "Alpha" in payload["content"] else [1, 2, 8]}
            return {"content": ""}
        result = mod.warmup_prefix(request, "system")
        self.assertEqual(result, {"prefix_tokens": 2, "cache_reuse_verified": False})
        self.assertEqual(calls[-1][1]["prompt"], [1, 2])
        self.assertEqual(calls[-1][1]["n_predict"], 0)
        self.assertEqual(calls[-1][1]["id_slot"], 0)

    def test_warmup_rejects_malformed_tokenization(self):
        def request(path, payload):
            return {"prompt": "x"} if path == "/apply-template" else {"tokens": ["bad"]}
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            mod.warmup_prefix(request, "system")

    def test_gguf_real_metadata_type(self):
        import struct
        def string(s):
            b=s.encode()
            return struct.pack("<Q",len(b))+b
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"model.gguf"
            data=b"GGUF"+struct.pack("<IQQ",3,1,2)
            data+=string("general.architecture")+struct.pack("<I",8)+string("gemma4")
            data+=string("general.file_type")+struct.pack("<II",4,15)
            p.write_bytes(data)
            self.assertEqual(mod.check_gguf(p,15)["general.file_type"],15)
            with self.assertRaisesRegex(ValueError,"quantization mismatch"):
                mod.check_gguf(p,17)

    def test_stream_metrics_only_after_content_and_terminal(self):
        sys.path.insert(0,str(SCRIPT.parent))
        try:
            import optimize_benchmark as bench
        finally:
            sys.path.pop(0)
        class Response(io.BytesIO):
            status=200
        class Connection:
            def __init__(self,*args,**kwargs):
                pass
            def request(self,*args,**kwargs):
                pass
            def getresponse(self):
                return Response(b'data: {"content":""}\n\ndata: {"content":"BLUE-731"}\n\ndata: {"stop":true,"timings":{"predicted_n":5,"predicted_per_second":13.5},"tokens_cached":21}\n\n')
            def close(self):
                pass
        with patch.object(bench.safeguards,"owned_listener",return_value=True), patch.object(bench.http.client,"HTTPConnection",Connection):
            result=bench.request(11989,object(),"/completion",{},stream=True)
            self.assertTrue(result["exact_answer"])
            self.assertEqual(result["decode_tokens_per_second"],13.5)
            self.assertEqual(result["tokens_cached"],21)
            self.assertGreaterEqual(result["ttft_ms"],0)
        with patch.object(bench.safeguards,"owned_listener",return_value=False):
            with self.assertRaisesRegex(ValueError,"ownership"):
                bench.request(11989,object(),"/completion",{},stream=True)
