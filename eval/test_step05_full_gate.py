import unittest
from unittest.mock import patch
from pathlib import Path
import run_eval


class FullModeEvidenceTests(unittest.TestCase):
    def test_full_mode_cannot_pass_reference_answers_off_as_live(self):
        with patch.object(run_eval, "live_blockers", return_value=["verified live adapter absent"]):
            with self.assertRaisesRegex(SystemExit, "full evaluation blocked"):
                run_eval.evaluate("full", Path("/tmp/keye-test-no-live-output"))

    def test_live_backend_limit_is_explicit(self):
        self.assertTrue(any("reference answers cannot be reported as live scoring" in item
                            for item in run_eval.live_blockers()))


if __name__ == "__main__":
    unittest.main()
