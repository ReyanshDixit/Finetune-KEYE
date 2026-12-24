"""Fail the build if any frozen holdout prompt appears in the training split."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import curate

DEFAULT_DIR = ROOT / "datasets" / "multilingual-v1"

def load_split(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows

def check(train_path, holdout_path):
    train_path, holdout_path = Path(train_path), Path(holdout_path)
    if train_path.resolve() == holdout_path.resolve():
        raise SystemExit("training data must not be used as holdout")
    if not train_path.is_file() or not holdout_path.is_file():
        raise SystemExit("missing train or holdout split")
    train, holdout = load_split(train_path), load_split(holdout_path)
    if not train or not holdout:
        raise SystemExit("train and holdout must both contain records")
    curate.verify_no_leakage(train, holdout)
    return {"train": len(train), "holdout": len(holdout), "leaks": 0}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--holdout", type=Path)
    args = parser.parse_args()
    train = args.train or (args.dataset / "train.jsonl")
    holdout = args.holdout or (args.dataset / "holdout.jsonl")
    try:
        report = check(train, holdout)
    except ValueError as exc:
        print(f"FAIL {exc}")
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
