import io
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading
from urllib.error import HTTPError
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
        self.assertEqual(row["answer_sha256"], bench.sha("synthetic"))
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

    def test_measurement_only_records_all_slow_samples(self):
        sink = io.StringIO()
        row = {"status": "ok", "total_ms": 12000, "ttft_ms": 850,
               "decode_tokens_per_second": 6.0}
        with patch.object(bench, "verify_tag"), patch.object(bench, "loaded_cpu"), patch.object(bench, "measure", return_value=row) as measure:
            result = bench.run(True, 1800, sink, measurement_only=True)
        self.assertEqual(measure.call_count, 100)
        self.assertTrue(result["complete"])
        self.assertEqual(result["p95_ms"], 12000)
        self.assertEqual(result["ttft_p95_ms"], 850)
        self.assertEqual(result["median_decode_tokens_per_second"], 6.0)
        self.assertTrue(json.loads(sink.getvalue())["measurement_only"])
        self.assertEqual(result["classification"], "LOCAL_CPU_DIAGNOSTIC_NOT_RELEASE_EVIDENCE")

    def test_measurement_only_keeps_safety_and_budget_stops(self):
        with self.assertRaises(ValueError):
            bench.run(False, 900, io.StringIO(), measurement_only=True)
        with patch.object(bench, "verify_tag"), patch.object(bench, "loaded_cpu"), patch.object(bench, "measure", side_effect=ValueError("invalid model metadata")) as measure:
            result = bench.run(True, 1800, io.StringIO(), measurement_only=True)
        measure.assert_called_once()
        self.assertFalse(result["complete"])
        self.assertEqual(result["status"], "request_failure")
        with patch.object(bench, "verify_tag"), patch.object(bench, "loaded_cpu"), patch.object(bench, "measure") as measure, patch.object(bench.time, "monotonic", side_effect=[0, 2, 2]):
            result = bench.run(True, 1, io.StringIO(), measurement_only=True)
        measure.assert_not_called()
        self.assertEqual(result["status"], "wall_clock_budget")
        self.assertFalse(result["complete"])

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

    def test_profile_stream_metrics_are_observed_not_inferred(self):
        frame = {"model": bench.TAG, "message": {"content": "synthetic"}, "done": True,
                 "done_reason":"stop", "eval_count": 8, "prompt_eval_count": 20,
                 "total_duration": 4000000000, "load_duration": 500000000,
                 "prompt_eval_duration": 1000000000,"eval_duration":2000000000}
        row = bench.read_stream(io.BytesIO(json.dumps(frame).encode()+b"\n"), time.monotonic(), time.monotonic()+1)
        self.assertEqual(row["prefill_ns"], 1000000000)
        self.assertEqual(row["prefill_tokens_per_second"],20)
        self.assertEqual(row["decode_tokens_per_second"],4)
        self.assertIsNone(row["prefix_reuse_tokens"])
        self.assertNotIn("synthetic",json.dumps(row))

    def test_profile_sweep_selects_only_complete_2048_points_for_runtime(self):
        sink=io.StringIO()
        def synthetic_measure(prompt, system, index, deadline, *, options, keep_alive):
            elapsed=2000 if options["num_ctx"]==1024 else 6000 if options["num_thread"]==6 else 8000
            return {"status":"ok", "total_ms":elapsed, "ttft_ms":500, "prompt_sha256":bench.sha(prompt)}
        with patch.object(bench,"installed_profile_support",return_value={"physical_cores":6}), patch.object(bench,"verify_tag"), patch.object(bench,"loaded_cpu"), patch.object(bench,"measure",side_effect=synthetic_measure) as measure:
            result=bench.run_profile_sweep(660,sink,progress=False)
        self.assertEqual(measure.call_count,50)
        self.assertEqual(result["best_measured_complete_point"],"context_1024")
        self.assertEqual(result["best_measured_runtime_eligible_point"],"threads_6")
        self.assertFalse(result["target_met"])
        self.assertEqual(result["points"][0]["requested_options"],bench.OPTIONS)
        for point in result["points"]:
            self.assertEqual(len({row["prompt_sha256"] for row in point["rows"]}),5)

    def test_profile_sweep_stops_after_request_failure(self):
        sink=io.StringIO()
        with patch.object(bench,"installed_profile_support",return_value={"physical_cores":6}), patch.object(bench,"verify_tag"), patch.object(bench,"loaded_cpu"), patch.object(bench,"measure",side_effect=TimeoutError("synthetic")) as measure:
            result=bench.run_profile_sweep(660,sink,progress=False)
        measure.assert_called_once()
        self.assertEqual(result["status"],"stopped_after_request_failure")
        self.assertEqual(result["points"][0]["status"],"request_failure")
        self.assertTrue(all(point["status"]=="blocked_after_failure" for point in result["points"][1:]))
        self.assertNotIn("synthetic",sink.getvalue())

    def test_selected_profile_flags_keep_gate_invariants(self):
        options, keep = bench.requested_profile(6,128,300)
        self.assertEqual(options,{**bench.OPTIONS,"num_thread":6,"num_batch":128})
        self.assertEqual(keep,"300s")
        auto, _ = bench.requested_profile(runtime_auto_thread=True)
        self.assertNotIn("num_thread",auto)
        self.assertEqual(auto["num_ctx"],2048)
        for arguments in ((0,None,None,False),(17,None,None,False),(None,63,None,False),(None,None,0,False),(6,None,None,True)):
            with self.assertRaises(ValueError): bench.requested_profile(*arguments)
        sink=io.StringIO()
        with patch.object(bench,"verify_tag"), patch.object(bench,"loaded_cpu"), patch.object(bench,"measure",return_value={"total_ms":6001,"status":"ok"}) as measure:
            result=bench.run(True,900,sink,options=options,keep_alive=keep)
        self.assertEqual(measure.call_count,5)
        self.assertEqual(measure.call_args.kwargs,{"options":options,"keep_alive":keep})
        self.assertEqual(result["planned"],100)
        self.assertFalse(result["complete"])
        self.assertEqual(result["status"],"preflight_exceeds_latency_or_time_target")

    def test_unique_local_tag_and_show_validation(self):
        tag = {"name":bench.TAG,"digest":bench.DIGEST}
        for items in ([tag,tag],[tag,{**tag,"digest":"wrong"}],[{**tag,"remote_model":"cloud"}],[{"name":bench.TAG,"digest":"wrong"}]):
            with self.subTest(items=items), patch.object(bench,"get",return_value={"models":items}) as get:
                with self.assertRaises(ValueError):
                    bench.verify_tag(time.monotonic()+1)
                get.assert_called_once()
        with patch.object(bench,"get",side_effect=[{"models":[tag]},{"remote_host":"outside"}]), self.assertRaises(ValueError):
            bench.verify_tag(time.monotonic()+1)
        with patch.object(bench,"get",side_effect=[{"models":[tag]},{"details":{}}]) as get:
            bench.verify_tag(time.monotonic()+1)
            self.assertEqual(get.call_args.args[0],"api/show")
            self.assertEqual(get.call_args.args[2],{"model":bench.TAG})

    def test_local_opener_does_not_follow_redirect(self):
        paths=[]
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                paths.append(self.path)
                self.send_response(302 if self.path=="/first" else 200)
                self.send_header("Location","/other")
                self.end_headers()
            def log_message(self,*_): pass
        server=HTTPServer(("127.0.0.1",0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
        try:
            with self.assertRaises(HTTPError) as rejected:
                bench.local_opener().open(f"http://127.0.0.1:{server.server_port}/first",timeout=2)
            rejected.exception.close()
            self.assertEqual(paths,["/first"])
        finally:
            server.shutdown();server.server_close();thread.join(2)

    def test_profile_preflight_failure_writes_structured_evidence(self):
        sink=io.StringIO()
        with patch.object(bench,"installed_profile_support",side_effect=ValueError("unsupported")), patch.object(bench,"measure") as measure:
            result=bench.run_profile_sweep(660,sink,progress=False)
        measure.assert_not_called()
        self.assertEqual(result["status"],"preflight_ValueError")
        self.assertEqual(result["attempted"],0)
        self.assertEqual(json.loads(sink.getvalue())["points"],[])
        self.assertNotIn("unsupported",sink.getvalue())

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
