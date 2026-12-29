"""Structural validation of synthetic coding-evaluation candidates; never executes code."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
COUNTS = {
    "python": 17, "javascript": 19, "typescript": 19, "rust": 19,
    "go": 19, "java": 20, "c": 20, "cpp": 20, "bash": 20,
    "sql": 19, "html": 20,
}
FIELDS = {"case_id", "language", "split", "source", "task", "reference", "cases"}
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_LINE_BYTES = 64 * 1024
MAX_TASK_BYTES = 8192
MAX_REFERENCE_BYTES = 32768
MAX_FIXTURE_BYTES = 16384
MAX_CASES = 32
SELECTOR = r"[a-z][a-z0-9-]{0,31}(?:#[A-Za-z0-9_-]{1,80})?"
ATTRIBUTE = r"[a-z][a-z0-9_-]{0,63}"
HTML_CHECK = re.compile(
    rf"(?:count|text):{SELECTOR}|attr:{SELECTOR}:{ATTRIBUTE}|(?:child|desc):{SELECTOR}:{SELECTOR}",
    re.ASCII,
)


class Invalid(ValueError):
    pass


def _require(ok, message):
    if not ok:
        raise Invalid(message)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(_):
    raise Invalid("non-finite JSON number")


def _bounded_text(value, cap, *, nonblank=False):
    if not isinstance(value, str) or "\x00" in value:
        return False
    try:
        size = len(value.encode("utf-8"))
    except UnicodeError:
        return False
    return size <= cap and (not nonblank or bool(value.strip()))


def normalized_task(value):
    """Remove only known common task boilerplate; comparison remains lexical."""
    value = unicodedata.normalize("NFKC", value).casefold().strip()
    prefixes = (
        "write a complete python 3 stdin/stdout program.",
        "write a complete node.js javascript stdin/stdout program (no dependencies).",
        "write a complete typescript stdin/stdout program for node.js, using explicit types, no any, and no third-party packages.",
        "write a standalone bash 4+ script using only bash builtins, reading stdin and writing stdout.",
        "write a standalone c17 program.",
        "write a standalone c++17 program.",
    )
    for prefix in prefixes:
        if value.startswith(prefix):
            value = value[len(prefix):].strip()
            break
    prefix = "read one json value from standard input."
    if value.startswith(prefix):
        value = value[len(prefix):].strip()
    suffixes = (
        "print exactly one compact json value and a newline. do not perform other i/o.",
        "print exactly one compact json value followed by newline. do not perform other i/o.",
        "use only standard-library facilities; do not read or write files or use the network. print exactly the requested output, ending each output line with a newline.",
    )
    for suffix in suffixes:
        if value.endswith(suffix):
            value = value[:-len(suffix)].strip()
            break
    return " ".join(re.findall(r"[^\W_]+", value, re.UNICODE))


def read_jsonl(path):
    """Return parsed rows and an exact SHA-256; never follow symlinks."""
    path = Path(path)
    _require(path.is_file() and not path.is_symlink(), f"{path.name}: expected regular file")
    with path.open("rb") as handle:
        data = handle.read(MAX_FILE_BYTES + 1)
    _require(0 < len(data) <= MAX_FILE_BYTES, f"{path.name}: empty or oversized file")
    _require(data.endswith(b"\n"), f"{path.name}: missing final newline")
    rows = []
    for number, line in enumerate(data.split(b"\n")[:-1], 1):
        location = f"{path.name}:{number}"
        _require(0 < len(line) <= MAX_LINE_BYTES, f"{location}: empty or oversized line")
        try:
            row = json.loads(line.decode("utf-8"), object_pairs_hook=_unique_object,
                             parse_constant=_reject_constant)
        except (UnicodeError, ValueError, RecursionError) as exc:
            raise Invalid(f"{location}: invalid JSON or duplicate key") from exc
        _require(isinstance(row, dict), f"{location}: expected JSON object")
        rows.append(row)
    return rows, hashlib.sha256(data).hexdigest()


def _sql_scalar(value):
    if value is None or type(value) is int:
        return True
    return _bounded_text(value, MAX_FIXTURE_BYTES)


def fixture_key(language, case):
    """Validate exact fixture schema and return the input/check identity."""
    _require(isinstance(case, dict), "fixture must be an object")
    if language == "sql":
        _require(set(case) == {"setup_sql", "expected_columns", "expected_rows"},
                 "SQL fixture fields must be setup_sql, expected_columns, expected_rows")
        setup, columns, rows = (case[key] for key in ("setup_sql", "expected_columns", "expected_rows"))
        _require(_bounded_text(setup, MAX_FIXTURE_BYTES, nonblank=True),
                 "SQL setup_sql must be bounded nonblank SQL text")
        _require(isinstance(columns, list) and 0 < len(columns) <= 128
                 and all(_bounded_text(c, 256, nonblank=True) for c in columns),
                 "SQL expected_columns must contain nonblank bounded strings")
        _require(isinstance(rows, list) and len(rows) <= 1024
                 and all(isinstance(r, list) and len(r) == len(columns)
                         and all(_sql_scalar(v) for v in r) for r in rows),
                 "SQL expected_rows must match column width and contain scalars")
        return setup
    if language == "html":
        _require(set(case) == {"check", "expected"}, "HTML fixture fields must be check, expected")
        check, expected = case["check"], case["expected"]
        _require(_bounded_text(check, 256, nonblank=True) and HTML_CHECK.fullmatch(check) is not None,
                 "invalid HTML check grammar")
        _require(_bounded_text(expected, MAX_FIXTURE_BYTES), "HTML expected must be bounded text")
        if check.split(":", 1)[0] in {"count", "child", "desc"}:
            _require(re.fullmatch(r"0|[1-9][0-9]{0,8}", expected, re.ASCII) is not None,
                     "HTML count expectation must be a canonical nonnegative decimal string")
        return check
    _require(set(case) == {"stdin", "stdout"}, "stdio fixture fields must be stdin, stdout")
    _require(_bounded_text(case["stdin"], MAX_FIXTURE_BYTES)
             and _bounded_text(case["stdout"], MAX_FIXTURE_BYTES),
             "stdio fixture values must be bounded text")
    return case["stdin"]


def validate(candidates, canonical):
    candidates = Path(candidates)
    _require(candidates.is_dir() and not candidates.is_symlink(), "expected real candidate directory")
    names = {p.name for p in candidates.iterdir() if p.suffix == ".jsonl"}
    _require(names == {f"{language}.jsonl" for language in COUNTS}, "candidate language file set mismatch")
    legacy, canonical_sha = read_jsonl(canonical)
    _require(all(_bounded_text(row.get("task"), MAX_TASK_BYTES, nonblank=True) for row in legacy),
             "canonical task is missing or invalid")
    legacy_tasks = {normalized_task(row["task"]) for row in legacy}
    ids, tasks, files = set(), set(), {}
    total_rows = total_fixtures = 0
    for language, expected_count in COUNTS.items():
        filename = f"{language}.jsonl"
        rows, digest = read_jsonl(candidates / filename)
        _require(len(rows) == expected_count, f"{filename}: incorrect row count")
        fixtures = 0
        for index, row in enumerate(rows, 1):
            location = f"{filename}:{index}"
            _require(set(row) == FIELDS, f"{location}: incorrect row fields")
            case_id = f"ev2-{language}-{index:03}"
            _require(row["case_id"] == case_id and row["language"] == language,
                     f"{location}: incorrect case identity or language")
            _require(case_id not in ids, f"{location}: duplicate case ID")
            ids.add(case_id)
            _require(row["split"] == "heldout_candidate"
                     and row["source"] == "original-synthetic-functional-v2",
                     f"{location}: candidate split or source mismatch")
            _require(_bounded_text(row["task"], MAX_TASK_BYTES, nonblank=True)
                     and _bounded_text(row["reference"], MAX_REFERENCE_BYTES, nonblank=True),
                     f"{location}: missing or oversized task/reference")
            task = normalized_task(row["task"])
            _require(bool(task) and task not in tasks, f"{location}: duplicate or empty normalized task")
            _require(task not in legacy_tasks, f"{location}: normalized canonical task collision")
            tasks.add(task)
            cases = row["cases"]
            _require(isinstance(cases, list) and 3 <= len(cases) <= MAX_CASES,
                     f"{location}: expected 3–32 fixture objects")
            keys = set()
            for case in cases:
                try:
                    key = fixture_key(language, case)
                    _require(key not in keys, "duplicate fixture input or check")
                except Invalid as exc:
                    raise Invalid(f"{location}: {exc}") from exc
                keys.add(key)
            fixtures += len(cases)
        files[filename] = {"rows": len(rows), "fixtures": fixtures, "sha256": digest}
        total_rows += len(rows)
        total_fixtures += fixtures
    return {
        "classification": "STRUCTURAL_ONLY_NOT_RELEASE_EVIDENCE",
        "canonical_sha256": canonical_sha, "total_rows": total_rows,
        "total_fixtures": total_fixtures, "files": files,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=ROOT / "eval/functional-v2/candidates")
    parser.add_argument("--canonical", type=Path, default=ROOT / "data/coding/scenarios.jsonl")
    args = parser.parse_args(argv)
    try:
        result = validate(args.candidates, args.canonical)
    except (Invalid, OSError, UnicodeError, RecursionError) as exc:
        print(f"Structural validation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
