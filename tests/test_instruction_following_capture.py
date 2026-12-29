import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import capture_instruction_following as capture


def fake_replay(requests, baseline, limit):
    assert not baseline and limit == 100
    assert os.environ["WEB_SEARCH_PROVIDER"] == ""
    assert os.environ["ASSISTANT_WEB_SEARCH"] == "0"
    for index, r in enumerate(requests):
        item = {"answer": "unscored text", "finish": "stop", "seconds": 0.1, "tokens": 2}
        if index == 1:
            item["finish"] = "length"
        if index == 2:
            item = {"error": "OSError", "seconds": 0.1}
        yield {"id": r["id"], "outputs": [item], "digest": capture.DIGEST,
               "system_sha256": capture.SYSTEM_SHA, "provider_calls": [{}], "status": "review"}


class CaptureTests(unittest.TestCase):
    def test_frozen_and_ordered(self):
        rows = capture.load_corpus()
        self.assertEqual(len(rows), 100)
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "altered.jsonl"
            bad.write_bytes(capture.CORPUS.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                capture.load_corpus(bad)

    def test_default_is_no_run(self):
        with patch.object(capture, "supervise", side_effect=AssertionError("must not run")):
            self.assertEqual(capture.main([]), 0)

    def test_private_records_no_scores_or_provenance_and_partial(self):
        rows = capture.load_corpus()[:3]
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ):
            path = Path(td)
            capture.collect(rows, path, 100, fake_replay)
            records = capture.read_safe_prefix(path / "review-candidate.jsonl")
            self.assertEqual([r["case_id"] for r in records], [r["case_id"] for r in rows])
            self.assertEqual(set(records[0]), {"case_id", "prompt", "response", "rubric_criteria"})
            self.assertEqual(records[2]["response"], None)
            states = capture.read_safe_prefix(path / "PRIVATE-diagnostics.jsonl")
            self.assertEqual([r["capture_state"] for r in states], ["captured", "partial", "unavailable"])
            for file in path.iterdir():
                self.assertEqual(stat.S_IMODE(file.stat().st_mode), 0o600)
            with self.assertRaises(FileExistsError):
                capture.collect(rows, path, 100, fake_replay)

    def test_fake_loopback_response_capture(self):
        spec = importlib.util.spec_from_file_location("capture_runtime_server", ROOT / "api/server.py")
        server_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(server_module)
        build_runtime, make_server = server_module.build_runtime, server_module.make_server
        from keye_benchmark import api_turn
        rows = capture.load_corpus()[:1]
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ):
            with make_server(port=0, runtime=build_runtime(backend="fake")) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                def local_replay(requests, baseline, limit):
                    for request in requests:
                        text, finish, tokens = api_turn(
                            server.server_port, [{"role": "user", "content": request["turns"][0]}], limit)
                        yield {"id": request["id"], "outputs": [{"answer": text, "finish": finish, "tokens": tokens}],
                               "digest": capture.DIGEST, "system_sha256": capture.SYSTEM_SHA, "provider_calls": []}
                try:
                    capture.collect(rows, Path(td), 100, local_replay)
                    result = capture.read_safe_prefix(Path(td) / "review-candidate.jsonl")
                    self.assertEqual(len(result), 1)
                    self.assertTrue(result[0]["response"])
                finally:
                    server.shutdown()
                    thread.join(2)

    def test_mismatched_identity_or_order_fails_without_record(self):
        rows = capture.load_corpus()[:1]
        def wrong_identity(requests, baseline, limit):
            for row in fake_replay(requests, baseline, limit):
                row["digest"] = "wrong"
                yield row
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ):
            with self.assertRaisesRegex(ValueError, "identity"):
                capture.collect(rows, Path(td), 100, wrong_identity)
            self.assertEqual(capture.read_safe_prefix(Path(td) / "review-candidate.jsonl"), [])

    def test_incomplete_last_line_ignored(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "partial"
            path.write_text('{"case_id":"a"}\n{"ca')
            self.assertEqual(capture.read_safe_prefix(path), [{"case_id": "a"}])
            path.write_bytes(b'{"case_id":"a"}\n{"response":"' + bytes([0xe0, 0xa4]))
            self.assertEqual(capture.read_safe_prefix(path), [{"case_id": "a"}])

    def test_wall_budget_stops_and_reports_partial(self):
        class FakeProcess:
            returncode = None
            killed = False
            waits = []
            def wait(self, timeout=None):
                self.waits.append(timeout)
                if not self.killed:
                    raise subprocess.TimeoutExpired("fake", timeout)
                self.returncode = -9
            def kill(self):
                self.killed = True
        process = FakeProcess()
        with tempfile.TemporaryDirectory() as td, patch.object(
                capture.subprocess, "Popen", return_value=process):
            meta, complete = capture.supervise(capture.load_corpus(), Path(td), 100, 7)
            self.assertEqual(process.waits, [7, 5])
            self.assertTrue(meta["timed_out"])
            self.assertFalse(complete)
            self.assertEqual(meta["paired_records"], 0)
            self.assertEqual(meta["worker_exit"], -9)
            self.assertEqual(meta["status"], "partial")

    def test_stubborn_worker_returns_unconfirmed_without_reading_live_records(self):
        class FakeStubborn:
            returncode = None
            def wait(self, timeout=None):
                raise subprocess.TimeoutExpired("fake", timeout)
            def kill(self):
                pass
        with tempfile.TemporaryDirectory() as td, patch.object(
                capture.subprocess, "Popen", return_value=FakeStubborn()), patch.object(
                    capture, "read_safe_prefix", side_effect=AssertionError("live output must not be read")):
            meta, complete = capture.supervise(capture.load_corpus(), Path(td), 100, 7)
            self.assertTrue(meta["termination_unconfirmed"])
            self.assertFalse(complete)
            self.assertEqual(meta["paired_records"], 0)

    def test_no_write_inside_repository(self):
        with self.assertRaises(SystemExit):
            capture.main(["--execute", "--output", str(ROOT / "would-not-write")])


if __name__ == "__main__":
    unittest.main()
