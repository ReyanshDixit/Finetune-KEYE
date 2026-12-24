"""Fail the build if any frozen holdout prompt appears in the training split."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import curate

DEFAULT_DIR = ROOT / "datasets" / "multilingual-v1"
MULTILINGUAL_V1_HOLDOUT = ROOT / "datasets" / "multilingual-v1" / "holdout.jsonl"

def load_split(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows

def row_prompt(row):
    if row.get("prompt") or row.get("user"):
        return row.get("prompt") or row.get("user") or ""
    messages = row.get("messages") or []
    parts = [str(m.get("content") or "") for m in messages if m.get("role") == "user"]
    return "\n".join(parts)

def keyed(row):
    item = dict(row)
    item["prompt"] = row_prompt(row)
    item.setdefault("answer", row.get("answer") or row.get("assistant") or "")
    return item

def check(train_path, holdout_path, other_holdout_path=None):
    train_path, holdout_path = Path(train_path), Path(holdout_path)
    if train_path.resolve() == holdout_path.resolve():
        raise SystemExit("training data must not be used as holdout")
    if not train_path.is_file() or not holdout_path.is_file():
        raise SystemExit("missing train or holdout split")
    train, holdout = load_split(train_path), load_split(holdout_path)
    if not train or not holdout:
        raise SystemExit("train and holdout must both contain records")
    curate.verify_no_leakage([keyed(row) for row in train], [keyed(row) for row in holdout])
    train_hashes = {row.get("content_hash") for row in train if row.get("content_hash")}
    hold_hashes = {row.get("content_hash") for row in holdout if row.get("content_hash")}
    overlap = train_hashes & hold_hashes
    if overlap:
        raise ValueError(f"leakage detected: {len(overlap)} content_hash values appear in train and holdout")
    cross = 0
    if other_holdout_path:
        other_path = Path(other_holdout_path)
        if other_path.is_file():
            other = [keyed(row) for row in load_split(other_path)]
            other_prompts = {curate.prompt_key(row) for row in other}
            leaks = [index for index, row in enumerate(train + holdout)
                     if curate.prompt_key(keyed(row)) in other_prompts]
            if leaks:
                raise ValueError(
                    "leakage detected: model-one prompt overlaps multilingual-v1 holdout "
                    f"at combined index {leaks[0]}"
                )
            cross = 0
    return {"train": len(train), "holdout": len(holdout), "leaks": 0, "cross_holdout_leaks": cross}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--against-holdout", type=Path, default=None,
                        help="Optional second holdout whose prompts must not appear in this dataset.")
    args = parser.parse_args()
    train = args.train or (args.dataset / "train.jsonl")
    holdout = args.holdout or (args.dataset / "holdout.jsonl")
    against = args.against_holdout
    if against is None and Path(args.dataset).resolve() == (ROOT / "datasets" / "model-one-v1").resolve():
        against = MULTILINGUAL_V1_HOLDOUT
    try:
        report = check(train, holdout, against)
    except ValueError as exc:
        print(f"FAIL {exc}")
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
