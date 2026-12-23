import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quality_report import code_format, message_format, latency_stats

class QualityReportTests(unittest.TestCase):
    def test_strict_fence_format(self):
        self.assertTrue(code_format("\x60\x60\x60python\nprint(1)\n\x60\x60\x60", "python"))
        self.assertFalse(code_format("print(1)", "python"))
        self.assertFalse(code_format("\x60\x60\x60python\nprint(1)", "python"))
        self.assertFalse(code_format("\x60\x60\x60rust\nprint(1)\n\x60\x60\x60", "python"))
        self.assertFalse(code_format("\x60\x60\x60python\n\x60\x60\x60", "python"))
    def test_message_format(self):
        self.assertTrue(all(message_format("No. That is incorrect.", 8).values()))
        self.assertFalse(message_format("Too many words.", 2)["concise"])
        self.assertFalse(message_format("<|im_start|> text", 8)["no_control_tokens"])
        self.assertFalse(message_format("\x60\x60\x60python\nprint(1)", 8)["balanced_fences"])
        self.assertFalse(message_format("\U0001F600", 8)["no_emoji"])
    def test_latency_statistics(self):
        r = latency_stats([{"seconds": 1, "generated_tokens": 10}, {"seconds": 3, "generated_tokens": 30}])
        self.assertEqual(r["p50_seconds"], 2)
        self.assertEqual(r["p95_seconds"], 3)
        self.assertEqual(r["tokens_per_second"], 10)
        with self.assertRaises(ValueError):
            latency_stats([{"seconds": 0, "generated_tokens": 1}])
