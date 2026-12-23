import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from verified_selection import select

class VerifiedSelectionTests(unittest.TestCase):
    def test_preserve_passing_draft(self):
        self.assertEqual(select("pass", "fail", "fail"), "draft")
    def test_accept_only_verified_repair_or_revision(self):
        self.assertEqual(select("fail", "pass"), "revised")
        self.assertEqual(select("fail", "fail", "pass"), "repair")
    def test_reject_unverified_code(self):
        self.assertIsNone(select("fail", "rejected", "timeout"))
        self.assertIsNone(select(None, None, None))
