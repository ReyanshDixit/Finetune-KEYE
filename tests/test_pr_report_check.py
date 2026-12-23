import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from pr_report_check import REQUIRED,missing_sections

class PRReportTests(unittest.TestCase):
    def test_missing_report(self):
        self.assertEqual(missing_sections(""),list(REQUIRED))
    def test_valid_report(self):
        body="\n".join(f"## {heading}\nEvidence has three words." for heading in REQUIRED)
        self.assertEqual(missing_sections(body),[])
    def test_empty_comments_and_duplicates(self):
        body="\n".join(f"## {heading}\nEvidence has three words." for heading in REQUIRED)
        self.assertIn(REQUIRED[0],missing_sections(body+"\n## "+REQUIRED[0]+"\n<!-- TODO -->"))
        self.assertIn("Rollback path",missing_sections(body.replace("## Rollback path\nEvidence has three words.","## Rollback path\n<!-- hidden -->")))
