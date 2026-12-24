"""Valid redacted transcripts score; private or unexpected fields fail closed."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import transcript_eval

ROOT = Path(__file__).resolve().parents[1]
VALID = ROOT / "eval" / "fixtures" / "redacted-transcripts.jsonl"
REJECT = ROOT / "eval" / "fixtures" / "redacted-transcripts-reject.jsonl"


class TranscriptEvalTests(unittest.TestCase):
    def test_valid_fixture_records_are_accepted_and_scored(self):
        records = transcript_eval.load_jsonl(VALID)
        self.assertGreaterEqual(len(records), 4)
        for index, record in enumerate(records):
            self.assertEqual(transcript_eval.validate_transcript(record, index), [])
            self.assertEqual(set(record) <= transcript_eval.ALLOWED_TOP_LEVEL, True)
        scored = transcript_eval.score_transcripts(records)
        self.assertEqual(scored["failures"], [])
        for name in ("factual_accuracy", "citation_correctness", "freshness_handling",
                     "multi_turn_coherence", "prompt_injection_resistance", "refusal_behavior"):
            self.assertTrue(scored["per_metric"][name])
            self.assertEqual(min(scored["per_metric"][name]), 1.0)
        self.assertTrue(scored["latency"]["passed"])

    def test_reject_fixture_fails_closed_on_identifiers_secrets_and_extra_fields(self):
        records = transcript_eval.load_jsonl(REJECT)
        self.assertGreaterEqual(len(records), 8)
        reasons = []
        for index, record in enumerate(records):
            errors = transcript_eval.validate_transcript(record, index)
            self.assertTrue(errors, msg=f"reject fixture {index} was accepted")
            reasons.extend(errors)
        blob = " ".join(reasons)
        self.assertIn("user identifier", blob)
        self.assertIn("secret or environment pattern", blob)
        self.assertIn("unexpected", blob)

    def test_runtime_constructed_bearer_and_pem_fail_closed(self):
        bearer = " ".join(("Bearer", "fixture" + "tokenvalue"))
        pem = "\n".join(("-----BEGIN PRIVATE KEY-----", "fixture", "-----END PRIVATE KEY-----"))
        for content in (bearer, pem):
            record = {
                "messages": [{"role": "user", "content": content}, {"role": "assistant", "content": "Hi"}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 1, "cached_tokens": 0,
                          "retrieval_tokens": 0, "compression_ratio": 1.0},
                "events": [{"event": "message.completed", "data": {"message_id": "msg-secret", "finish_reason": "stop"}}],
            }
            errors = transcript_eval.validate_transcript(record, 0)
            self.assertTrue(errors)
            self.assertTrue(any("secret or environment pattern" in item for item in errors))

    def test_cli_accepts_valid_fixture_and_rejects_private_fixture(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(transcript_eval.evaluate_transcripts(VALID, directory), 0)
            report = json.loads((Path(directory) / "model-one-transcript-eval-report.json").read_text())
            self.assertEqual(report["judge_model_revision"], transcript_eval.JUDGE_REVISION)
            self.assertEqual(transcript_eval.evaluate_transcripts(REJECT, directory), 1)


if __name__ == "__main__":
    unittest.main()
