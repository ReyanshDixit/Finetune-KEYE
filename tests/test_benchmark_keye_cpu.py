import io
import http.client
import json
import time
import unittest
from unittest.mock import patch

from scripts import benchmark_keye_cpu as bench


class CpuBenchmarkTests(unittest.TestCase):
    def test_workload_unique_and_bounded(self):
        self.assertEqual(len(bench.workload()), 100)
        self.assertEqual(len(set(bench.workload())), 100)
        self.assertEqual(bench.OPTIONS["num_gpu"], 0)
        self.assertEqual(bench.OPTIONS["num_predict"], 64)

    def test_stream_does_not_retain_content(self):
        frames = [{"model": bench.TAG, "message": {"content": "synthetic"}, "done": False},
                  {"model": bench.TAG, "message": {"content": ""}, "done": True,
                   "done_reason": "stop", "eval_count": 2}]
        data = io.BytesIO(b"".join(json.dumps(f).encode()+b"\n" for f in frames))
        row = bench.read_stream(data, time.monotonic(), time.monotonic()+1)
        self.assertEqual(row["output_tokens"], 2)
        self.assertNotIn("synthetic", json.dumps(row))
        self.assertIsNotNone(row["ttft_ms"])

    def test_reject_invalid_or_incomplete_stream(self):
        for frame in (
            {"model": bench.TAG, "message": {"content": "x"}, "done": False},
            {"model": "other", "message": {"content": "x"}, "done": True, "done_reason": "stop", "eval_count": 2},
            {"model": bench.TAG, "message": {"content": "x"}, "done": True, "done_reason": "stop", "eval_count": 65},
        ):
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                bench.read_stream(io.BytesIO(json.dumps(frame).encode()+b"\n"), time.monotonic(), time.monotonic()+1)

    def test_reject_gpu_or_other_model(self):
        for model in ({"name": bench.TAG, "digest": bench.DIGEST, "size_vram": 1},
                      {"name": "other", "digest": bench.DIGEST, "size_vram": 0},
                      {"name": bench.TAG, "digest": "wrong", "size_vram": 0}):
            with patch.object(bench, "get", return_value={"models": [model]}), self.assertRaises(ValueError):
                bench.loaded_cpu(time.monotonic()+1)
        with patch.object(bench, "get", return_value={"models": [{"name": bench.TAG, "digest": bench.DIGEST, "size_vram": 0}]}):
            self.assertTrue(bench.loaded_cpu(time.monotonic()+1, required=True))

    def test_full_stops_after_slow_preflight(self):
        sink=io.StringIO()
        with patch.object(bench, "verify_tag"), patch.object(bench, "loaded_cpu"), patch.object(bench, "measure", return_value={"total_ms": 6001, "status": "ok"}) as measure:
            result=bench.run(True, 900, sink)
        self.assertEqual(measure.call_count, 5)
        self.assertEqual(result["status"], "preflight_exceeds_latency_or_time_target")
        self.assertFalse(result["complete"])
        self.assertEqual(json.loads(sink.getvalue())["successes"], 5)

    def test_missing_model_preflight_records_failure(self):
        sink=io.StringIO()
        with patch.object(bench, "verify_tag", side_effect=ValueError("missing")), patch.object(bench, "measure") as measure:
            result=bench.run(True, 900, sink)
        self.assertFalse(result["complete"])
        self.assertEqual(result["status"], "preflight_ValueError")
        self.assertEqual(result["attempted"], 0)
        measure.assert_not_called()

    def test_truncated_http_frame_writes_failure_report(self):
        sink=io.StringIO()
        with patch.object(bench, "verify_tag"), patch.object(bench, "loaded_cpu"), patch.object(bench, "measure", side_effect=http.client.IncompleteRead(b"partial")):
            result=bench.run(True, 900, sink)
        self.assertFalse(result["complete"])
        self.assertEqual(result["status"], "request_failure")
        report=json.loads(sink.getvalue())
        self.assertEqual(report["errors"], 1)
        self.assertEqual(report["rows"][0]["error_type"], "IncompleteRead")
        self.assertNotIn("partial", sink.getvalue())

    def test_full_count_and_percentile(self):
        sink=io.StringIO()
        with patch.object(bench, "verify_tag"), patch.object(bench, "loaded_cpu"), patch.object(bench, "measure", return_value={"total_ms": 1200, "status": "ok"}) as measure:
            result=bench.run(True, 900, sink)
        self.assertTrue(result["complete"])
        self.assertEqual(measure.call_count, 100)
        self.assertEqual(result["p95_ms"], 1200)
        self.assertEqual(bench.percentile(list(range(1, 101)), .95), 95)


if __name__ == "__main__":
    unittest.main()
