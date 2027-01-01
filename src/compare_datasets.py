"""Read-only, fail-closed comparison of two verified local dialogue datasets."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from conversation_data import SPLITS, read_splits, sha256, check_row

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / ".cache/datasets/production-multilingual-oasst"
CANDIDATE = ROOT / ".cache/datasets/production-editorial-oasst2-reviewed-v1"
REFERENCE = ROOT / "reports/oasst1-extension-manifest.json"

METRICS = ("records", "multi_turn", "assistant_turns", "language_labels", "multi_turn_language_labels")


def summarize(rows):
    """Count actual complete assistant turns and dialogues, not manifest prose."""
    multi_turn = [row for row in rows if len(check_row(row)) > 2]
    return {
        "records": len(rows),
        "multi_turn": len(multi_turn),
        "assistant_turns": sum(m["role"] == "assistant" for row in rows for m in check_row(row)),
        "language_labels": len({row["language"] for row in rows}),
        "multi_turn_language_labels": len({row["language"] for row in multi_turn}),
        "sources": dict(Counter(row["source"] for row in rows)),
    }


def is_byte_prefix(old, new):
    """Stream exact raw bytes; reformatting/reordering a row is not preservation."""
    with old.open("rb") as baseline, new.open("rb") as candidate:
        while block := baseline.read(1024 * 1024):
            if candidate.read(len(block)) != block:
                return False
    return True


def load(directory):
    manifest_hash = sha256(directory / "manifest.json")
    rows, hashes = read_splits(directory)
    return rows, hashes, manifest_hash


def verify_unchanged(directory, split_hashes, manifest_hash):
    if sha256(directory / "manifest.json") != manifest_hash:
        raise ValueError("Manifest changed during comparison")
    for split in SPLITS:
        if sha256(directory / f"{split}.jsonl") != split_hashes[split]:
            raise ValueError(f"Split changed during comparison: {split}")


def compare(baseline, candidate, reference):
    baseline, candidate, reference = Path(baseline), Path(candidate), Path(reference)
    if baseline.resolve() == candidate.resolve():
        raise ValueError("Baseline and candidate must be different directories")
    reference_hash = sha256(reference)
    if sha256(baseline / "manifest.json") != reference_hash:
        raise ValueError("Baseline manifest differs from the pinned reference")
    base_rows, base_hashes, base_manifest = load(baseline)
    new_rows, new_hashes, new_manifest = load(candidate)
    if base_manifest != reference_hash:
        raise ValueError("Baseline manifest changed while being read")
    for split in SPLITS:
        old_path = baseline / f"{split}.jsonl"
        new_path = candidate / f"{split}.jsonl"
        if not is_byte_prefix(old_path, new_path):
            raise ValueError(f"Old {split} bytes are not an exact candidate prefix")
        if new_rows[split][:len(base_rows[split])] != base_rows[split]:
            raise ValueError(f"Old {split} records changed or were reordered")
    report = {
        "baseline": str(baseline),
        "candidate": str(candidate),
        "reference_sha256": reference_hash,
        "baseline_manifest_sha256": base_manifest,
        "candidate_manifest_sha256": new_manifest,
        "split_sha256": {"baseline": base_hashes, "candidate": new_hashes},
        "splits": {
            split: {"baseline": summarize(base_rows[split]), "candidate": summarize(new_rows[split])}
            for split in SPLITS
        },
    }
    # Catch concurrent replacement/edits while reading; do not print a successful
    # comparison until both snapshots still match all previously verified hashes.
    verify_unchanged(baseline, base_hashes, base_manifest)
    verify_unchanged(candidate, new_hashes, new_manifest)
    if sha256(reference) != reference_hash:
        raise ValueError("Pinned baseline reference changed during comparison")
    return report


def safe(value):
    """Represent untrusted metadata without ANSI or bidi/terminal control text."""
    return json.dumps(str(value), ensure_ascii=True)


def table(headers, rows):
    values = [headers, *rows]
    widths = [max(len(str(row[index])) for row in values) for index in range(len(headers))]
    lines = ["  ".join(str(cell).ljust(widths[index]) for index, cell in enumerate(row)).rstrip() for row in values]
    return "\n".join([lines[0], "  ".join("-" * w for w in widths), *lines[1:]])


def delta(old, new):
    return f"{old:,} -> {new:,} ({new-old:+,})"


def format_report(report):
    lines = [
        "Verified local dataset comparison (baseline -> candidate, delta)",
        "Baseline:  " + safe(report["baseline"]),
        "Candidate: " + safe(report["candidate"]),
        "",
        table(("Split", "Records", "Multi-turn", "Assistant turns", "Language labels", "Multi-turn labels"), [
            (split, *(delta(report["splits"][split]["baseline"][metric],
                             report["splits"][split]["candidate"][metric]) for metric in METRICS))
            for split in SPLITS
        ]),
        "",
        "Source record counts by split:",
    ]
    sources = sorted({
        source for split in SPLITS for variant in ("baseline", "candidate")
        for source in report["splits"][split][variant]["sources"]
    })
    lines.append(table(("Source", "Train", "Validation", "Holdout"), [
        (safe(source), *(delta(report["splits"][split]["baseline"]["sources"].get(source, 0),
                               report["splits"][split]["candidate"]["sources"].get(source, 0))
                         for split in SPLITS))
        for source in sources
    ]))
    lines.extend(("", "Verified SHA-256 (full manifest and split file hashes):",
                   "Reference manifest: " + report["reference_sha256"],
                   "Baseline manifest:  " + report["baseline_manifest_sha256"],
                   "Candidate manifest: " + report["candidate_manifest_sha256"]))
    for split in SPLITS:
        for variant in ("baseline", "candidate"):
            lines.append(f"{split:10} {variant:9} {report['split_sha256'][variant][split]}")
    lines.extend((
        "",
        "PASS: baseline pinned manifest, split hashes/counts and group/history checks;",
        "      every old train, validation and holdout byte is preserved as an exact prefix.",
        "Multi-turn means more than one user/assistant pair. Labels are language labels, not token counts.",
        "New validation/holdout rows remain evaluation-only; do not use them for training.",
        "This is dataset integrity/coverage evidence only, not a model quality or training result.",
        "Read-only; no model loaded, training, upload or dataset write performed.",
    ))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--candidate", type=Path, default=CANDIDATE)
    parser.add_argument("--baseline-reference", type=Path, default=REFERENCE,
                        help="Pinned trusted baseline manifest; exact bytes must match baseline manifest")
    args = parser.parse_args(argv)
    try:
        print(format_report(compare(args.baseline, args.candidate, args.baseline_reference)))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        print("Comparison blocked: " + safe(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
