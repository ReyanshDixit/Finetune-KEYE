"""Reproduce controlled API comparisons in an isolated loopback server."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

from keye_benchmark import ROOT, api_turn, cases, evaluate, request, summary

BASELINE = "4744ce45fdc47faf57c719503edfd5cf6c97215b"
TAG = "keye-v1-tuned:latest"
DIGEST = "c4b1e02e01361532fd9c22d3e99296adcb61536c6040206b57154d0c2a4c2244"


def expected_system(checkout, baseline):
    filename = "model_one_system.md" if baseline else "keye_v3.md"
    return (checkout / "services/orchestrator/prompts" / filename).read_text(encoding="utf-8").strip()


def replay(rows, baseline, limit):
    raise ValueError("Historical replay generation is retired; use the managed Gemma benchmark suite.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--split", choices=("regression", "generalization"), default="regression")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = cases(args.split)
    if args.ids:
        rows = [row for row in rows if row["id"] in args.ids]
        if len(rows) != len(args.ids):
            parser.error("unknown or duplicate case ID")
    if not 1 <= args.limit <= 1024:
        parser.error("choose a bounded generation limit")
    results = []
    with os.fdopen(os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as sink:
        for result in replay(rows, args.original, args.limit):
            print(json.dumps(result, ensure_ascii=False), file=sink, flush=True)
            results.append(result)
    print(json.dumps(summary(results), indent=2))
    if any(row["status"] in {"error", "interrupted", "fail"} for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
