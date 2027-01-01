import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from benchmarks.metrics import compare_reports, parse_timed_stream, percentile, summarize
from benchmarks.suite import main, workload


class BenchmarkSuiteTests(unittest.TestCase):
    def fixture(self, directory):
        with patch("socket.socket", side_effect=AssertionError("Offline benchmark must not create sockets")):
            self.assertEqual(main(["run", "--mode", "fixture", "--output", str(directory)]), 0)
        return json.loads((directory / "report.json").read_text())

    def test_fixture_both_profiles_warmups_repeats_and_reports(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / "out"
            report = self.fixture(directory)
            self.assertEqual(report["evidence"], "fixture_only_no_inference")
            self.assertFalse(report["promotion"])
            self.assertEqual(set(report["profiles"]), {"full-q4", "full-q5"})
            for row in report["profiles"].values():
                self.assertEqual(len(row["warmups"]), 2)
                self.assertEqual(len(row["samples"]), 15)
                self.assertEqual(row["summary"]["ttft_ms"]["p95"], 25)
                self.assertEqual(row["summary"]["e2e_ms"]["p99"], 75)
                self.assertIsNone(row["memory"]["peak_rss_bytes"])
                self.assertIsNone(row["memory"]["peak_vram_bytes"])
                for n, concurrency in row["concurrency"].items():
                    self.assertEqual(concurrency["attempted"], int(n)*5)
                    self.assertEqual(concurrency["completed"]+concurrency["busy"], int(n)*5)
                    self.assertEqual(concurrency["errors"], 0)
                    self.assertGreaterEqual(concurrency["completed"], 5)
            self.assertEqual(len((directory / "samples.csv").read_text().splitlines()), 95)
            self.assertIn("fixture_only_no_inference", (directory / "report.md").read_text())
            self.assertEqual(main(["run", "--mode", "fixture", "--output", str(directory)]), 2)

    def test_reproducible_seed_and_percentiles(self):
        data, warm, rows = workload(42, 5, 2, 64, (2, 4))
        self.assertEqual((data, warm, rows), workload(42, 5, 2, 64, (2, 4)))
        self.assertNotEqual(data["schedule_sha256"], workload(13, 5, 2, 64, (2, 4))[0]["schedule_sha256"])
        self.assertEqual(percentile([1, 2, 3, 4, 100], .95), 100)
        self.assertEqual(percentile([1, 2, 3, 4, 100], .50), 3)
        with self.assertRaises(ValueError):
            percentile([], .95)

    def test_comparison_pass_threshold_and_reject_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            report = self.fixture(Path(folder) / "out")
            self.assertTrue(compare_reports(report, report)["pass"])
            tuned = copy.deepcopy(report)
            for profile in tuned["profiles"].values():
                for row in profile["samples"]:
                    row["ttft_ms"] *= 1.10
                profile["summary"] = summarize(profile["samples"])
            self.assertTrue(compare_reports(report, tuned)["pass"])
            for row in tuned["profiles"]["full-q4"]["samples"]:
                row["ttft_ms"] *= 1.01
            tuned["profiles"]["full-q4"]["summary"] = summarize(tuned["profiles"]["full-q4"]["samples"])
            result = compare_reports(report, tuned)
            self.assertFalse(result["pass"])
            self.assertTrue(result["profiles"]["full-q5"]["pass"])
            with self.assertRaises(ValueError):
                compare_reports(report, tuned, max_regression=11)
            forged = copy.deepcopy(tuned)
            forged["profiles"]["full-q4"]["summary"]["ttft_ms"]["p95"] = 1
            with self.assertRaises(ValueError):
                compare_reports(report, forged)
            forged = copy.deepcopy(tuned)
            forged["mode"] = "live"
            with self.assertRaises(ValueError):
                compare_reports(report, forged)
            forged = copy.deepcopy(tuned)
            forged["profiles"]["full-q4"]["samples"].pop()
            with self.assertRaises(ValueError):
                compare_reports(report, forged)
            for field, value in (("seed", 999), ("repeat", 99), ("phase", "warmup"), ("prompt_id", "forged")):
                forged = copy.deepcopy(report)
                forged["profiles"]["full-q4"]["samples"][0][field] = value
                with self.subTest(field=field), self.assertRaises(ValueError):
                    compare_reports(report, forged)
            forged = copy.deepcopy(report)
            forged["workload"]["schedule_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                compare_reports(forged, forged)

    def test_actual_native_stream_parsing_requires_real_terminal_metrics(self):
        raw = b'data: {"content":"response","stop":false}\n\ndata: {"stop":true,"timings":{"prompt_n":10,"prompt_per_second":40,"predicted_n":5,"predicted_per_second":8}}\n\n'
        ticks = iter((1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.07))
        result = parse_timed_stream(io.BytesIO(raw), 1.0, 10.0, max_tokens=64, clock=lambda: next(ticks))
        self.assertAlmostEqual(result["ttft_ms"], 20)
        self.assertAlmostEqual(result["e2e_ms"], 70)
        self.assertEqual(result["prefill_tps"], 40)
        self.assertEqual(result["decode_tps"], 8)
        for invalid in (b'data: {"stop":true}\n', b'data: {"content":"missing terminal"}\n', raw.replace(b'"prompt_n":10', b'"prompt_n":false')):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_timed_stream(io.BytesIO(invalid), 1, 10, max_tokens=64, clock=lambda: 2)

    def test_live_without_authorization_stays_blocked(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / "blocked"
            with patch("benchmarks.suite.native_hardware", side_effect=AssertionError("No live launch without explicit flags")):
                self.assertEqual(main(["run", "--mode", "live", "--output", str(directory)]), 2)
            report = json.loads((directory / "report.json").read_text())
            self.assertEqual(report["status"], "blocked")
            self.assertFalse(report["profiles"])

    def test_cli_entry_point(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / "entry"
            result = subprocess.run([sys.executable, "-m", "benchmarks", "run", "--mode", "fixture", "--output", str(directory),
                                     "--profiles", "full-q4", "--concurrency", "2"], cwd=ROOT,
                                    capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["mode"], "fixture")
            result = subprocess.run([sys.executable, "-m", "benchmarks", "compare", str(directory/"report.json"),
                                     str(directory/"report.json")], cwd=ROOT, capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(json.loads(result.stdout)["pass"])


if __name__ == "__main__":
    unittest.main()
