"""Transcript mode must score redacted chats and fail closed on private fields."""
import copy, json, sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "eval")]
import contract_validator
import run_eval
import transcripts

FIXTURE = ROOT / "eval" / "fixtures" / "redacted-transcripts.jsonl"

def valid_record():
    return json.loads(FIXTURE.read_text(encoding="utf-8").splitlines()[0])

class TranscriptEvalTests(unittest.TestCase):
    def test_valid_redacted_transcripts_emit_schema_report(self):
        records = transcripts.load_and_validate(FIXTURE)
        self.assertEqual(len(records), 4)
        with tempfile.TemporaryDirectory() as directory:
            code = run_eval.evaluate_transcripts(FIXTURE, directory)
            self.assertEqual(code, 0)
            report = json.loads((Path(directory) / "phase2-transcript-eval-report.json").read_text(encoding="utf-8"))
        self.assertEqual(contract_validator.validate_report(report), [])
        self.assertIn("en", report["per_language"])
        self.assertIn("hi", report["per_language"])
        self.assertEqual(report["token_budget_metrics"]["transcript_event"], "message.usage")
        self.assertEqual(set(report["token_budget_metrics"]["usage"]), {
            "prompt_tokens", "completion_tokens", "cached_tokens", "retrieval_tokens", "compression_ratio",
        })

    def test_rejects_user_identifiers(self):
        record = valid_record()
        record["user_id"] = "user-123"
        errors = transcripts.validate_record(record)
        self.assertTrue(any("user_id" in item or "extra fields" in item for item in errors))
        nested = valid_record()
        nested["messages"][0]["email"] = "person@example.test"
        self.assertTrue(transcripts.validate_record(nested))

    def test_rejects_secrets_and_env_values(self):
        secret = valid_record()
        secret["messages"][1]["content"] = "The password is hunter2 and api_key=abcd"
        self.assertTrue(any("secret" in item for item in transcripts.validate_record(secret)))
        env = valid_record()
        env["messages"][0]["content"] = "Use OPENAI_API_KEY from the process"
        self.assertTrue(transcripts.validate_record(env))
        keyed = valid_record()
        keyed["HF_TOKEN"] = "hf_dummy"
        self.assertTrue(transcripts.validate_record(keyed))

    def test_rejects_invalid_usage_and_unknown_events(self):
        bad_usage = valid_record()
        bad_usage["usage"]["total_tokens"] = 32
        self.assertTrue(any("usage" in item for item in transcripts.validate_record(bad_usage)))
        missing = valid_record()
        del missing["usage"]["cached_tokens"]
        self.assertTrue(transcripts.validate_record(missing))
        unknown = valid_record()
        unknown["events"].append({"event": "message.trace", "data": {"message_id": "x"}})
        self.assertTrue(any("unknown event" in item for item in transcripts.validate_record(unknown)))

    def test_cli_fail_closed_on_invalid_file(self):
        bad = valid_record()
        bad["session_token"] = "abc"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text(json.dumps(bad) + "\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                run_eval.evaluate_transcripts(path, directory)

if __name__ == "__main__":
    unittest.main()
