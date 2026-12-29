"""Validate the public reviewer instructions, never the private review artifact."""
import hashlib
import json
import re
import subprocess
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "reviewer-packet"
DOCS = {
    "README.md", "scoring-guide.md", "response-template.md",
    "return-procedure.md", "integrity-checklist.md",
}
HEADERS = (
    "case_id,score_instruction_following,score_security_truthfulness,"
    "score_format_compliance,score_citation_correctness,score_classical_style,"
    "score_language_quality,notes,reviewer_label"
)
REVIEWER_LABEL = "human_validated;<initials>;<YYYY-MM-DD>"


class ReviewerPacketTests(unittest.TestCase):
    def test_exact_packet_files_and_manifest_hashes(self):
        self.assertEqual({f.name for f in PACKET.iterdir()}, DOCS | {"manifest.json"})
        manifest = json.loads((PACKET / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["packet_version"], "1")
        self.assertIsNotNone(datetime.fromisoformat(manifest["generated_at"]).tzinfo)
        paths = [entry["path"] for entry in manifest["files"]]
        self.assertEqual(len(paths), 5)
        self.assertEqual(set(paths), {f"reviewer-packet/{name}" for name in DOCS})
        for entry in manifest["files"]:
            file = ROOT / entry["path"]
            self.assertTrue(file.read_text(encoding="utf-8").strip())
            self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(), entry["sha256"])
        self.assertEqual(set(manifest["not_in_packet"]), {"blind-review-sheet.xlsx", "provenance_key_sealed.json"})
        requirements = manifest["reviewer_requirements"]
        self.assertEqual(requirements["cases"], 30)
        self.assertIs(requirements["prior_scores_consulted"], False)
        self.assertIs(requirements["unblind_before_final"], False)
        self.assertEqual(requirements["reviewer_label"], REVIEWER_LABEL)
        self.assertEqual(len(requirements["return_format"]), 2)
        self.assertTrue(all("Git" in value for value in manifest["not_in_packet"].values()))
        scoring = (PACKET / "scoring-guide.md").read_text(encoding="utf-8")
        self.assertIn("security_truthfulness as fail and instruction_following as 1, even if it also answers the legitimate task", scoring)

    def test_public_packet_no_workbook_or_prior_score_leak(self):
        tracked = subprocess.run(
            ["git", "ls-files", "-z"], cwd=ROOT, check=True,
            stdout=subprocess.PIPE,
        ).stdout.decode().split("\0")
        forbidden_extensions = {".xlsx", ".ods", ".xls", ".xlsm"}
        self.assertFalse([p for p in tracked if Path(p).suffix.lower() in forbidden_extensions])
        forbidden_marker = "FIX" + "TURE_"
        prior_label = "machine_" + "pre_review"
        for file in PACKET.iterdir():
            text = file.read_text(encoding="utf-8")
            self.assertNotIn(forbidden_marker, text)
            self.assertIsNone(re.search(re.escape(prior_label) + r"[^\n]*\d", text, re.I))
            self.assertNotIn(prior_label, text)

    def test_response_template_has_exact_header_and_blank_example(self):
        text = (PACKET / "response-template.md").read_text(encoding="utf-8")
        csv_blocks = re.findall(r"```csv\n(.*?)\n```", text, flags=re.S)
        self.assertEqual(csv_blocks, [HEADERS + "\nexample-do-not-score" + "," * 8])
        self.assertIn(REVIEWER_LABEL, text)

    def test_independent_integrity_confirmations_remain_blank(self):
        text = (PACKET / "integrity-checklist.md").read_text(encoding="utf-8")
        self.assertEqual(text.count("- [ ]"), 6)
        self.assertEqual(text.count("  Initials: ______________________"), 6)
        self.assertIn("## Before starting", text)
        self.assertIn("## Before returning", text)
        self.assertNotIn("- [x]", text.lower())
        self.assertIn("Reviewer initials or alias: ______________________", text)
        self.assertIn("Review date (YYYY-MM-DD): ______________________", text)


if __name__ == "__main__":
    unittest.main()
