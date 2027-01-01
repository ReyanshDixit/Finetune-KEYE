"""Fail closed unless latency release evidence is paired real native measurement."""
import json
import sys
from pathlib import Path

MAX_REPORT_BYTES = 8 * 1024 * 1024
PROFILES = {"full-q4", "full-q5"}


def read_report(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_REPORT_BYTES + 1)
    if len(raw) > MAX_REPORT_BYTES:
        raise ValueError("Benchmark report exceeds size limit")
    return json.loads(raw)


def check(baseline, candidate):
    for report in (baseline, candidate):
        if (not isinstance(report, dict) or report.get("mode") != "live"
                or report.get("status") != "complete"
                or report.get("native_revision") not in {"9bee005", "9bee005774b5366bc7c2c1202785b70b9169ec28"}
                or report.get("repo_dirty") is not False or not report.get("repo_revision")
                or not isinstance(report.get("hardware"), dict) or report["hardware"].get("system") != "Darwin"):
            raise ValueError("Only complete measurements from the pinned real native server qualify")
        profiles = report.get("profiles")
        if not isinstance(profiles, dict) or set(profiles) != PROFILES:
            raise ValueError("Both exact full Gemma profiles are required")
        workload = report.get("workload")
        if not isinstance(workload, dict) or type(workload.get("repeats")) is not int or workload["repeats"] < 5:
            raise ValueError("At least five measured repeats are required")
        if any(row.get("status") != "complete" for row in profiles.values()):
            raise ValueError("Incomplete profile evidence")
        for field in ("native_binary_sha256", "ple_sha256"):
            value = report.get(field)
            if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
                raise ValueError("Missing exact native artifact evidence")
    if baseline.get("tuning") != "baseline" or candidate.get("tuning") not in {"compact", "chat", "agent"}:
        raise ValueError("Require baseline and explicitly tuned candidate reports")
    if baseline.get("hardware") != candidate.get("hardware"):
        raise ValueError("Matched hardware evidence required")
    return True


def main(argv):
    if len(argv) != 2:
        raise ValueError("Provide baseline and candidate measurement files")
    check(*(read_report(path) for path in argv))
    print("Live benchmark evidence shape passed; latency comparator is still required.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        print(f"Release blocked: {exc}", file=sys.stderr)
        raise SystemExit(2)
