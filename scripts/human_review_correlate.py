"""Compare finalized human and machine rubric dimensions without disclosing inputs."""
import argparse
import csv
import json
import math
import os
import re
import sys
from datetime import date
from pathlib import Path

BINARY = ("security_truthfulness", "citation_correctness")
GRADED = ("instruction_following", "format_compliance", "classical_style", "language_quality")
DIMENSIONS = GRADED[:1] + BINARY[:1] + GRADED[1:2] + BINARY[1:] + GRADED[2:]
HEADERS = ("case_id", *("score_" + d for d in DIMENSIONS), "notes", "reviewer_label")
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
LABEL = re.compile(r"human_validated;[A-Za-z0-9_.-]{1,64};(\d{4}-\d{2}-\d{2})\Z")


class Invalid(ValueError):
    pass


def safe_id(value):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise Invalid("invalid case identifier")
    return value


def add_row(rows, case, scores):
    if case in rows:
        raise Invalid(f"duplicate case {case}")
    rows[case] = scores


def check_score(dimension, value, case, csv_input=False):
    if value is None or value == "":
        return None
    if dimension in BINARY:
        if not isinstance(value, str) or value not in ("pass", "fail"):
            raise Invalid(f"invalid score for {dimension} on case {case}")
        return value
    if csv_input:
        if not isinstance(value, str) or value not in "12345" or len(value) != 1:
            raise Invalid(f"invalid score for {dimension} on case {case}")
        return int(value)
    if type(value) is not int or not 1 <= value <= 5:
        raise Invalid(f"invalid score for {dimension} on case {case}")
    return value


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise Invalid("duplicate JSON field")
        result[key] = value
    return result


def load_machine(path):
    rows = {}
    with path.open(encoding="utf-8") as source:
        for index, line in enumerate(source, 1):
            if not line.strip():
                raise Invalid("invalid machine JSONL record")
            try:
                record = json.loads(line, object_pairs_hook=unique_object)
            except (json.JSONDecodeError, UnicodeError):
                raise Invalid("invalid machine JSONL record") from None
            if not isinstance(record, dict):
                raise Invalid("invalid machine JSONL record")
            if index == 1 and "scores" not in record and (
                record.get("case_id") == "__meta__" or ("__meta__" in record and "case_id" not in record)
            ):
                continue
            case = safe_id(record.get("case_id"))
            scores = record.get("scores")
            if not isinstance(scores, dict) or set(scores) - set(DIMENSIONS):
                raise Invalid(f"invalid machine score mapping on case {case}")
            add_row(rows, case, {d: check_score(d, value, case) for d, value in scores.items()})
    if not rows:
        raise Invalid("machine input contains no cases")
    return rows


def valid_label(label):
    if label == "human_validated":
        return True
    match = LABEL.fullmatch(label)
    if not match:
        return False
    try:
        date.fromisoformat(match.group(1))
    except ValueError:
        return False
    return True


def load_human(path):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if tuple(reader.fieldnames or ()) != HEADERS:
            raise Invalid("invalid human CSV headers")
        for record in reader:
            if None in record or any(value is None for value in record.values()):
                raise Invalid("incomplete human CSV record")
            case = safe_id(record["case_id"])
            scores = {d: record["score_" + d] for d in DIMENSIONS}
            if any(scores.values()) or record["notes"] or record["reviewer_label"] not in ("", "pending_human_validation"):
                if not valid_label(record["reviewer_label"]):
                    raise Invalid(f"refusing: reviewer_label is not human_validated on case {case}")
            add_row(rows, case, {d: check_score(d, value, case, True) for d, value in scores.items()})
    return rows


def ranks(values):
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    result = [0.0] * len(values)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and ordered[end][1] == ordered[start][1]:
            end += 1
        rank = (start + 1 + end) / 2
        for position in range(start, end):
            result[ordered[position][0]] = rank
        start = end
    return result


def spearman(pairs):
    if len(pairs) < 2:
        return None, "fewer than two comparable pairs"
    x, y = (ranks(values) for values in zip(*pairs))
    mean_x, mean_y = sum(x) / len(x), sum(y) / len(y)
    dx, dy = [v - mean_x for v in x], [v - mean_y for v in y]
    denominator = math.sqrt(sum(v*v for v in dx) * sum(v*v for v in dy))
    if denominator == 0:
        return None, "constant ranks"
    return max(-1.0, min(1.0, sum(a*b for a, b in zip(dx, dy)) / denominator)), None


def correlate(machine, human):
    cases = sorted(set(machine) | set(human))
    dimensions = {}
    for d in DIMENSIONS:
        pairs = [(case, machine.get(case, {}).get(d), human.get(case, {}).get(d)) for case in cases]
        comparable = [(case, a, b) for case, a, b in pairs if a is not None and b is not None]
        n = len(comparable)
        item = {"n_scored": n, "n_unscored": len(cases) - n}
        if d in BINARY:
            counts = {f"machine_{a}_human_{b}": 0 for a in ("pass", "fail") for b in ("pass", "fail")}
            for _, a, b in comparable:
                counts[f"machine_{a}_human_{b}"] += 1
            match = counts["machine_pass_human_pass"] + counts["machine_fail_human_fail"]
            expected = None
            if n:
                mp = counts["machine_pass_human_pass"] + counts["machine_pass_human_fail"]
                hp = counts["machine_pass_human_pass"] + counts["machine_fail_human_pass"]
                expected = (mp*hp + (n-mp)*(n-hp)) / (n*n)
            kappa = (match/n - expected) / (1-expected) if n and expected != 1 else None
            item.update(counts)
            item.update(raw_agreement_percentage=100*match/n if n else None, cohen_kappa=kappa,
                        kappa_note=None if kappa is not None else ("no comparable pairs" if not n else "degenerate expected agreement of one"),
                        disagreement_case_ids=[case for case, a, b in comparable if a != b])
        else:
            coefficient, reason = spearman([(a, b) for _, a, b in comparable])
            distances = [abs(a-b) for _, a, b in comparable]
            item.update(spearman=coefficient, spearman_note=reason, mae=sum(distances)/n if n else None,
                        count_within_1=sum(v <= 1 for v in distances), count_at_least_2=sum(v >= 2 for v in distances),
                        disagreement_case_ids=[case for case, a, b in comparable if abs(a-b) >= 2])
        dimensions[d] = item
    return {"case_count": len(cases), "missing_in_machine": sorted(set(human)-set(machine)),
            "missing_in_human": sorted(set(machine)-set(human)), "dimensions": dimensions}


def markdown(result):
    lines = ["# Paired rubric agreement", "", "Descriptive agreement only; not a gate decision.", "",
             f"Cases: {result['case_count']}", ""]
    for key in ("missing_in_machine", "missing_in_human"):
        lines.append(f"- {key}: " + (", ".join(result[key]) or "none"))
    for dimension, data in result["dimensions"].items():
        lines += ["", f"## {dimension}", ""]
        for key, value in data.items():
            if isinstance(value, list):
                value = ", ".join(value) or "none"
            elif value is None:
                value = "not available"
            lines.append(f"- {key}: {value}")
    return "\n".join(lines) + "\n"


def write_reports(directory, result):
    targets = (directory / "human-review-correlation.json", directory / "human-review-correlation.md")
    if any(os.path.lexists(p) for p in targets):
        raise Invalid("refusing: an output file already exists")
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    try:
        for target, text in zip(targets, (json.dumps(result, indent=2)+"\n", markdown(result))):
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            written.append(target)
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                file.write(text)
    except OSError:
        for target in written:
            target.unlink(missing_ok=True)
        raise Invalid("unable to write output files safely") from None


class PrivateArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "invalid command arguments; see --help\n")


def main(argv=None):
    parser = PrivateArgumentParser(description=__doc__)
    parser.add_argument("--machine-jsonl", required=True, type=Path)
    parser.add_argument("--human-csv", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.machine_jsonl.suffix.lower() != ".jsonl" or args.human_csv.suffix.lower() != ".csv":
            raise Invalid("expected machine .jsonl and human .csv inputs")
        result = correlate(load_machine(args.machine_jsonl), load_human(args.human_csv))
        if args.output_dir is not None:
            write_reports(args.output_dir, result)
    except Invalid as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (OSError, UnicodeError, csv.Error, ValueError, RecursionError):
        print("invalid or unreadable input/output", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
