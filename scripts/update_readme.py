from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- AUTO:STATUS:START -->"
END = "<!-- AUTO:STATUS:END -->"


def render(root: Path) -> str:
    manifest = json.loads((root / "datasets/keye-conversations-v3/manifest.json").read_text())
    status = json.loads((root / "reports/rc-eval-status.json").read_text())
    private, public = manifest["private"], manifest["public"]
    pilot = root / "reports/eval/step-05-expansion.json"
    extra = json.loads(pilot.read_text()) if pilot.is_file() else None
    local = root / "reports/eval/step-05-reviewed-materialization.json"
    expansion = json.loads(local.read_text()) if local.is_file() else None
    lines = [
        "The versioned [v3](datasets/keye-conversations-v3/README.md) and v2 data snapshots are recorded historical inputs; they are not evidence of training the current Gemma continuation.",
        f"The recorded private snapshot contains {private['train']['records']:,} training, "
        f"{private['validation']['records']:,} validation and {private['holdout']['records']:,} small-holdout records.",
        f"The published CPU preflight snapshot contains {public['train']['records']:,} training, "
        f"{public['validation']['records']:,} validation and {public['holdout']['records']:,} small-holdout records.",
        f"Historical RC evaluation evidence: live scoring = {str(status['live_model_scoring']).lower()}, "
        f"live judge = {str(status['live_judge']).lower()}, adapter trained = {str(status['adapter_trained']).lower()}, "
        f"promotion authorized = {str(status['promotion_authorized']).lower()}.",
    ]
    if expansion is not None:
        count = expansion["manifest"]["admitted_train_records"]
        lines.append(f"Step 5 separate local expansion: {count:,} individually editorial-reviewed and leakage-checked examples; not integrated into or trained on the recorded V3 snapshot. See [materialization evidence](reports/eval/step-05-reviewed-materialization.json).")
    elif extra is not None:
        lines.append(f"Step 5 expansion: {extra['admitted_train_records']:,} admitted training records; "
                     f"{extra['quarantine_records']:,} quarantined records. See [expansion evidence](reports/eval/step-05-expansion.json).")
    lines.append("See [native runtime evidence](docs/runtime/native-tuning.md), "
                 "[baseline audit](reports/audit/step-01-baseline.md) and "
                 "[status regeneration](docs/runtime/readme-sync.md).")
    return "\n\n".join(lines)


def replace(text: str, body: str) -> str:
    if text.count(START) != 1 or text.count(END) != 1:
        raise ValueError("README must contain exactly one AUTO:STATUS marker pair")
    first, last = text.index(START) + len(START), text.index(END)
    if first > last:
        raise ValueError("README AUTO:STATUS markers are reversed")
    return text[:first] + "\n\n" + body + "\n\n" + text[last:]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    path = args.root / "README.md"
    try:
        old = path.read_bytes().decode("utf-8")
        new = replace(old, render(args.root))
        if new != old and not args.dry_run:
            path.write_bytes(new.encode("utf-8"))
        print(("Would update" if args.dry_run else "Updated") if new != old else "Unchanged", path)
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"README sync failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
