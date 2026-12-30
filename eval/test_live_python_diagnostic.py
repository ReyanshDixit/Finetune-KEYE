import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from live_python_diagnostic import diagnose


def capture(text, finish="stop", typed=True):
    rows = [
        {"type": "message.start", "message_id": "m", "request_id": "r", "role": "assistant", "model": "test"},
        {"type": "message.delta", "message_id": "m", "delta": text[:4]},
        {"type": "message.delta", "message_id": "m", "delta": text[4:]},
        {"type": "message.usage", "message_id": "m", "usage": {"prompt_tokens": 5, "completion_tokens": 4,
         "cached_tokens": 0, "retrieval_tokens": 0, "compression_ratio": 1.0}},
        {"type": "message.completed", "message_id": "m", "finish_reason": finish},
    ]
    return {"events": rows} if typed else [{k: v for k, v in row.items() if k != "type"} for row in rows]


FENCE = chr(96) * 3


def fenced(code):
    return FENCE + "python\n" + code + "\n" + FENCE


class LivePythonDiagnosticTests(unittest.TestCase):
    def test_complete_and_legacy_capture(self):
        for typed in (True, False):
            result = diagnose(capture(fenced("x = 1"), typed=typed))
            self.assertEqual(result["status"], "complete_static_only")
            self.assertFalse(result["executed"])
            self.assertEqual(result["code_lines"], 1)

    def test_contract_envelope_and_ambiguous_capture(self):
        rows = capture("x = 1")["events"]
        frames = [{"event": row["type"], "data": {k: v for k, v in row.items() if k != "type"}}
                  for row in rows]
        self.assertEqual(diagnose({"frames": frames})["status"], "complete_static_only")
        self.assertEqual(diagnose({"events": rows, "frames": frames})["status"], "invalid_capture")

    def test_canonical_payloads_require_contract_fields_and_types(self):
        def frames():
            return [{"event": row["type"], "data": {k: v for k, v in row.items() if k != "type"}}
                    for row in capture("x = 1")["events"]]

        for index, field, value in (
                (0, "request_id", None), (0, "role", 2), (0, "model", None),
                (1, "delta", False), (3, "usage", {}),
                (4, "finish_reason", False), (0, "extra", "unexpected")):
            with self.subTest(index=index, field=field):
                malformed = frames()
                malformed[index]["data"][field] = value
                self.assertEqual(diagnose(malformed)["status"], "invalid_capture")
        for field in ("role", "model"):
            malformed = frames()
            del malformed[0]["data"][field]
            self.assertEqual(diagnose(malformed)["status"], "invalid_capture")
        for field, value in (("prompt_tokens", True), ("cached_tokens", -1), ("compression_ratio", float("nan")),
                             ("compression_ratio", 2), ("compression_ratio", True), ("extra", 4)):
            malformed = frames()
            malformed[3]["data"]["usage"][field] = value
            self.assertEqual(diagnose(malformed)["status"], "invalid_capture")

    def test_canonical_tool_and_error_payloads(self):
        frames = [{"event": row["type"], "data": {k: v for k, v in row.items() if k != "type"}}
                  for row in capture("x = 1")["events"]]
        frames.insert(1, {"event": "tool.status", "data": {"name": "search", "state": "done"}})
        self.assertEqual(diagnose(frames)["status"], "complete_static_only")
        frames[1]["data"]["name"] = None
        self.assertEqual(diagnose(frames)["status"], "invalid_capture")
        frames.pop(1)
        frames[-1] = {"event": "error", "data": {"code": "timeout", "message": "fixture", "retryable": True}}
        self.assertEqual(diagnose(frames)["status"], "structural_failure")
        frames[-1]["data"]["retryable"] = 1
        self.assertEqual(diagnose(frames)["status"], "invalid_capture")

    def test_mixed_layout_and_conflicting_event_rejected(self):
        rows = capture("x = 1")["events"]
        rows[1] = {"event": "message.delta", "data": {"message_id": "m", "delta": "x"}}
        self.assertEqual(diagnose(rows)["status"], "invalid_capture")
        rows = capture("x = 1")["events"]
        rows[1]["finish_reason"] = "stop"
        self.assertEqual(diagnose(rows)["status"], "invalid_capture")
        rows = capture("x = 1")["events"]
        frames = [{"event": row["type"], "data": {k: v for k, v in row.items() if k != "type"}}
                  for row in rows]
        frames[1]["type"] = "message.delta"
        self.assertEqual(diagnose(frames)["status"], "invalid_capture")

    def test_unclosed_fence_after_valid_python_block(self):
        result = diagnose(capture(fenced("x = 1") + "\n" + FENCE + "bash\n"))
        self.assertIn("unclosed_code_fence", result["structural_failures"])

    def test_truncated_well_formed_python_never_passes(self):
        result = diagnose(capture(fenced("x = 1"), finish="length"))
        self.assertIn("generation_did_not_stop_normally", result["structural_failures"])

    def test_missing_closing_fence(self):
        result = diagnose(capture(FENCE + "python\nx = 1", finish="length"))
        self.assertEqual(result["status"], "structural_failure")
        self.assertIn("unclosed_code_fence", result["structural_failures"])

    def test_cross_message_and_post_terminal_frames(self):
        mixed = capture("x = 1")
        mixed["events"][1]["message_id"] = "different"
        self.assertEqual(diagnose(mixed)["status"], "invalid_capture")
        early = capture("x = 1")
        early["events"].append(early["events"][1])
        self.assertEqual(diagnose(early)["status"], "invalid_capture")

    def test_missing_terminal_and_error_not_success(self):
        rows = capture("x = 1")["events"]
        self.assertEqual(diagnose(rows[:-1])["status"], "invalid_capture")
        rows[-1] = {"type": "error", "code": "timeout"}
        self.assertEqual(diagnose(rows)["status"], "structural_failure")

    def test_compile_without_execution_and_no_raw_output(self):
        result = diagnose(capture(fenced("raise RuntimeError('SYNTHETIC_PRIVATE_TEXT')")))
        self.assertEqual(result["status"], "complete_static_only")
        self.assertNotIn("SYNTHETIC_PRIVATE_TEXT", json.dumps(result))
        self.assertEqual(diagnose(capture(fenced("return 1")))["status"], "structural_failure")

    def test_malformed_terminal_value_is_rejected(self):
        result = diagnose(capture("x = 1", finish=["stop"]))
        self.assertEqual(result["status"], "invalid_capture")

    def test_wrong_language_and_ambiguous_blocks(self):
        self.assertEqual(diagnose(capture(FENCE + "javascript\nlet x=1\n" + FENCE))["status"],
                         "structural_failure")
        self.assertEqual(diagnose(capture(fenced("x = 1") + "\n" + fenced("y = 2")))["status"],
                         "structural_failure")

    def test_line_limit(self):
        result = diagnose(capture(fenced("x = 1\ny = 2")), max_lines=1)
        self.assertIn("code_line_limit_exceeded", result["structural_failures"])

    def test_network_review_flags_are_not_execution(self):
        code = "from requests import post as send\nasync def run():\n    send('https://example.invalid')"
        result = diagnose(capture(fenced(code)), network=True, required_calls=("MessageHandler",))
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(set(result["review_flags"]), {
            "no_observed_environment_lookup", "direct_synchronous_http_call_in_async_function",
            "no_literal_positive_http_timeout", "no_observed_enclosing_http_exception_handler",
            "one_or_more_requested_call_names_not_observed",
        })

    def test_known_static_cues_not_a_functional_pass(self):
        code = (
            "import os\nimport requests as r\ndef run():\n"
            "    token = os.environ['SYNTHETIC_KEY']\n"
            "    try:\n        r.post('https://example.invalid', timeout=5)\n"
            "    except r.RequestException:\n        return None\n"
        )
        result = diagnose(capture(fenced(code)), network=True, required_calls=("post",))
        self.assertEqual(result["status"], "complete_static_only")
        self.assertFalse(result["executed"])

    def test_cli_truncation_nonzero_without_raw_code(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.json"
            path.write_text(json.dumps(capture(fenced("secret = 'SYNTHETIC_MARKER'"), "length")))
            command = subprocess.run(
                [sys.executable, "-B", str(Path(__file__).with_name("live_python_diagnostic.py")), str(path)],
                capture_output=True, text=True,
            )
            self.assertEqual(command.returncode, 1)
            self.assertNotIn("SYNTHETIC_MARKER", command.stdout)


if __name__ == "__main__":
    unittest.main()
