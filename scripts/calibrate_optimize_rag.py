#!/usr/bin/env python3
"""Report a candidate policy from independently labeled, native scored observations."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rag_calibration import calibrate, load_observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    try:
        report = calibrate(load_observations(args.scores))
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        print(json.dumps({"status": "blocked", "reason": "invalid_or_missing_calibration_inputs"}))
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "open" else 1


if __name__ == "__main__":
    raise SystemExit(main())
