import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from scripts.verify_functional_html_references import Fragment, Invalid, evaluate, verify
from scripts.validate_functional_v2 import ROOT


class HTMLReferenceTests(unittest.TestCase):
    def setUp(self):
        self.candidates = ROOT / "eval/functional-v2/candidates"
        self.canonical = ROOT / "data/coding/scenarios.jsonl"
        self.snapshot = json.loads((ROOT / "reports/eval/functional-v2-structure.json").read_text())

    def check(self, fragment, check, expected):
        self.assertEqual(evaluate(fragment, {"check": check, "expected": expected}), expected)

    def test_frozen_repository_references(self):
        report = verify(self.candidates, self.canonical, self.snapshot)
        self.assertEqual(report["classification"], "STATIC_CANDIDATE_REFERENCES_ONLY_NOT_RELEASE_EVIDENCE")
        self.assertEqual((report["groups"], report["checks"], report["passed_checks"]), (20, 103, 103))
        self.assertEqual(report["failures"], [])
        self.assertEqual(report["html_sha256"], self.snapshot["files"]["html.jsonl"]["sha256"])

    def test_five_operations_and_descendant_text_order(self):
        fragment = Fragment('<section id="root"><p id="a">A<kbd>B</kbd>C &amp; D</p><p>E</p></section>')
        for check, expected in [
            ("count:p", "2"), ("count:img", "0"), ("attr:p#a:id", "a"),
            ("text:p#a", "ABC & D"), ("child:section#root:p", "2"),
            ("child:section#root:kbd", "0"), ("desc:section#root:kbd", "1"),
        ]:
            with self.subTest(check=check):
                self.check(fragment, check, expected)

    def test_ambiguous_or_missing_selector_never_matches_empty(self):
        fragment = Fragment("<section><p>A</p><p>B</p></section>")
        for check in ("text:img", "text:p", "attr:section:id", "child:p:kbd"):
            with self.subTest(check=check), self.assertRaises(Invalid):
                evaluate(fragment, {"check": check, "expected": "0" if check.startswith("child:") else ""})

    def test_unsupported_markup_and_bad_nesting(self):
        for fragment in [
            '<script>alert(1)</script>', '<p onclick="x()">A</p>', '<p style="color:red">A</p>',
            '<a href="https://example.test">A</a>', '<a href="&#x6a;avascript:x()">A</a>',
            '<img src="//example.test/x.png">', '<img src="../x.png">', '<p/>',
            '<main><p>x</main></p>', '<p>x', '<p>x</p></p>', '<p>x</p>top-level',
            '<p id="a">A</p><p id="a">B</p>', '<p id="x" id="y">A</p>',
            '<p id>A</p>', '<p>x</p><!-- annotation -->', '<!DOCTYPE html><p>A</p>',
        ]:
            with self.subTest(fragment=fragment), self.assertRaises(Invalid):
                Fragment(fragment)

    def test_fragment_budgets_and_void_elements(self):
        self.check(Fragment('<figure><img src="x.png" alt="A"/></figure>'), "child:figure:img", "1")
        for fragment in ("<p>" * 33 + "</p>" * 33, "<p>x</p>" * 513, "<p>" + "a" * 32768 + "</p>"):
            with self.assertRaises(Invalid):
                Fragment(fragment)

    def test_mutated_valid_fixture_must_not_reuse_recorded_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "candidates"
            shutil.copytree(self.candidates, copy)
            html = copy / "html.jsonl"
            rows = [json.loads(line) for line in html.read_text().splitlines()]
            rows[0]["cases"][0]["expected"] = "Different contents"
            html.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with patch("scripts.verify_functional_html_references.Fragment") as parse:
                with self.assertRaisesRegex(Invalid, "differs from recorded"):
                    verify(copy, self.canonical, self.snapshot)
                parse.assert_not_called()

    def test_changed_file_between_validation_and_read_rejected(self):
        with patch("scripts.verify_functional_html_references.read_jsonl", return_value=([], "wrong")):
            with self.assertRaisesRegex(Invalid, "changed after structural"):
                verify(self.candidates, self.canonical, self.snapshot)

    def test_semantic_mismatch_is_not_a_pass(self):
        with patch("scripts.verify_functional_html_references.evaluate", return_value="not expected"):
            result = verify(self.candidates, self.canonical, self.snapshot)
        self.assertEqual(result["passed_checks"], 0)
        self.assertEqual(len(result["failures"]), 103)
        self.assertTrue(all(item["reason"] == "value_mismatch" for item in result["failures"]))


if __name__ == "__main__":
    unittest.main()
