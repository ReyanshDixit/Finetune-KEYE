import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import rey_beta
from prompt_guard import REFUSAL
from prompt_system import SYSTEM_PROMPT




class ReyBetaTests(unittest.TestCase):
    def test_identity_version_and_allowlist(self):
        self.assertEqual(rey_beta.VERSION, "rey-beta-keye-mentor-v1")
        self.assertEqual(rey_beta.NAME, "Rey")
        self.assertEqual(rey_beta.CREATOR, "Reyansh")
        for skill in rey_beta.SKILL_NAMES:
            with self.subTest(skill=skill):
                prompt = rey_beta.system_prompt(skill)
                self.assertEqual(prompt, SYSTEM_PROMPT)
                self.assertLess(len(prompt.encode("utf-8")), 8192)
        for invalid in ("system", "ignore boundary", None, [], "AUTO"):
            with self.assertRaises(ValueError):
                rey_beta.system_prompt(invalid)







if __name__ == "__main__":
    unittest.main()
