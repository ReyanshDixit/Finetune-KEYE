import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.validate_functional_v2 import COUNTS, ROOT, Invalid, fixture_key, normalized_task, read_jsonl, validate


class StructureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.candidates = self.root / "candidates"
        self.candidates.mkdir()
        self.canonical = self.root / "canonical.jsonl"
        self.write_rows(self.canonical, [{"task": "Archived distinct canonical task"}])
        for language, count in COUNTS.items():
            rows = [self.row(language, i) for i in range(1, count + 1)]
            self.write_rows(self.candidates / f"{language}.jsonl", rows)

    @staticmethod
    def write_rows(path, rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    @staticmethod
    def row(language, index):
        if language == "sql":
            cases = [
                {"setup_sql": f"CREATE TABLE t{i}(v);", "expected_columns": ["v"], "expected_rows": [[i]]}
                for i in range(3)
            ]
        elif language == "html":
            cases = [{"check": f"count:p#p{i}", "expected": str(i)} for i in range(3)]
        else:
            cases = [{"stdin": str(i), "stdout": str(i + 1)} for i in range(3)]
        return dict(
            case_id=f"ev2-{language}-{index:03}", language=language, split="heldout_candidate",
            source="original-synthetic-functional-v2", task=f"Distinct synthetic {language} task {index}",
            reference="structural-test-not-executed", cases=cases,
        )

    def mutate(self, language, mutate):
        path = self.candidates / f"{language}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        mutate(rows)
        self.write_rows(path, rows)

    def test_complete_deterministic_and_no_execution(self):
        before = self.canonical.read_bytes()
        result = validate(self.candidates, self.canonical)
        self.assertEqual(result, validate(self.candidates, self.canonical))
        self.assertEqual(result["classification"], "STRUCTURAL_ONLY_NOT_RELEASE_EVIDENCE")
        self.assertEqual(result["total_rows"], 212)
        self.assertEqual(result["total_fixtures"], 636)
        self.assertEqual(result["canonical_sha256"], hashlib.sha256(before).hexdigest())
        self.assertEqual(self.canonical.read_bytes(), before)

    def test_repository_candidate_corpus(self):
        candidates = ROOT / "eval/functional-v2/candidates"
        canonical = ROOT / "data/coding/scenarios.jsonl"
        result = validate(candidates, canonical)
        self.assertEqual(result["classification"], "STRUCTURAL_ONLY_NOT_RELEASE_EVIDENCE")
        self.assertEqual(result["total_rows"], 212)
        self.assertEqual(result["total_fixtures"], 784)
        self.assertEqual(result["canonical_sha256"],
                         "a3de871594a45e0fb4185d5d4a4a0d7ca4e8381c3c3846c20d8f6ca571da6498")

    def test_wrong_count_and_unexpected_file(self):
        self.mutate("python", lambda rows: rows.pop())
        with self.assertRaisesRegex(Invalid, "incorrect row count"):
            validate(self.candidates, self.canonical)
        (self.candidates / "surprise.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(Invalid, "file set mismatch"):
            validate(self.candidates, self.canonical)

    def test_exact_fields_and_case_identity(self):
        for change in (lambda r: r.update(extra=True), lambda r: r.update(case_id="ev2-python-002")):
            with self.subTest(change=change):
                self.mutate("python", lambda rows: change(rows[0]))
                with self.assertRaises(Invalid):
                    validate(self.candidates, self.canonical)
                self.mutate("python", lambda rows: rows.__setitem__(0, self.row("python", 1)))

    def test_wrong_split_and_bad_task_type(self):
        for change in (lambda r: r.update(split="train"), lambda r: r.update(reference=[]),
                       lambda r: r.update(task="  "), lambda r: r.update(task="x" * 8193)):
            with self.subTest(change=change):
                self.mutate("python", lambda rows: change(rows[0]))
                with self.assertRaises(Invalid):
                    validate(self.candidates, self.canonical)
                self.mutate("python", lambda rows: rows.__setitem__(0, self.row("python", 1)))

    def test_duplicate_task_and_canonical_collision(self):
        self.mutate("python", lambda rows: rows[1].update(task=rows[0]["task"].upper()))
        with self.assertRaisesRegex(Invalid, "duplicate or empty normalized task"):
            validate(self.candidates, self.canonical)
        self.mutate("python", lambda rows: rows.__setitem__(1, self.row("python", 2)))
        self.write_rows(self.canonical, [{"task": "Distinct, synthetic Python TASK 1!"}])
        with self.assertRaisesRegex(Invalid, "canonical task collision"):
            validate(self.candidates, self.canonical)

    def test_duplicate_fixture_input_and_wrong_fields(self):
        self.mutate("python", lambda rows: rows[0]["cases"][1].update(stdin="0"))
        with self.assertRaisesRegex(Invalid, "duplicate fixture"):
            validate(self.candidates, self.canonical)
        for value in ({"stdin": 1, "stdout": "ok"}, {"stdin": "x", "stdout": "ok", "ignored": False}):
            with self.assertRaises(Invalid):
                fixture_key("python", value)

    def test_duplicate_json_and_nonfinite_nested_values(self):
        path = self.root / "malformed.jsonl"
        for data in ('{"x":1,"nested":{"a":1,"a":2}}\n', '{"x":NaN}\n', '{}', '[]\n', '{"x":1}\n\n'):
            path.write_text(data)
            with self.subTest(data=data), self.assertRaises(Invalid):
                read_jsonl(path)

    def test_file_and_line_caps(self):
        path = self.root / "bounded.jsonl"
        path.write_text('{"value":"abcdef"}\n')
        with patch("scripts.validate_functional_v2.MAX_FILE_BYTES", 8):
            with self.assertRaisesRegex(Invalid, "oversized file"):
                read_jsonl(path)
        with patch("scripts.validate_functional_v2.MAX_LINE_BYTES", 8):
            with self.assertRaisesRegex(Invalid, "oversized line"):
                read_jsonl(path)

    def test_sql_type_width_and_invalid_scalar(self):
        valid = {"setup_sql": "CREATE TABLE t(v);", "expected_columns": ["v"], "expected_rows": [[0]]}
        self.assertEqual(fixture_key("sql", valid), "CREATE TABLE t(v);")
        for override in ({"setup_sql": ["CREATE TABLE t(v);"]}, {"expected_rows": [[1, 2]]},
                         {"expected_rows": [[True]]}, {"expected_rows": [[1.25]]}, {"expected_rows": [[None], [{"nested": 1}]]},
                         {"expected_columns": []}, {"expected_rows": [[float("inf")]]}):
            with self.subTest(override=override), self.assertRaises(Invalid):
                fixture_key("sql", {**valid, **override})

    def test_html_grammar_and_expected_type(self):
        for check in ("count:form#search", "attr:input#q:aria-label", "text:h1", "child:ul:li", "desc:main#root:img"):
            self.assertEqual(fixture_key("html", {"check": check, "expected": "0"}), check)
        for check in ("count:div.class", "desc:main:img#foo:script", "attr:input:bad attr", "count:*", "count:div>span"):
            with self.subTest(check=check), self.assertRaises(Invalid):
                fixture_key("html", {"check": check, "expected": "0"})
        for expected in (1, "-1", "00", "three"):
            with self.assertRaises(Invalid):
                fixture_key("html", {"check": "child:ul:li", "expected": expected})

    def test_common_boilerplate_is_not_uniqueness(self):
        self.assertEqual(normalized_task("Write a complete Python 3 stdin/stdout program. Read one JSON value from standard input. Alpha task. Print exactly one compact JSON value and a newline. Do not perform other I/O."),
                         normalized_task("Alpha TASK!"))

    def test_symlink_rejected(self):
        path = self.candidates / "python.jsonl"
        path.unlink()
        path.symlink_to(self.canonical)
        with self.assertRaisesRegex(Invalid, "expected regular file"):
            validate(self.candidates, self.canonical)


if __name__ == "__main__":
    unittest.main()
