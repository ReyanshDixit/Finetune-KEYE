"""Fail-closed release gate for eval reports. Stdlib only; promotion stays manual."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
try:
    from eval.contract_validator import SCHEMA_PATH, THRESHOLDS_PATH, load_json, load_thresholds, validate_report
    from eval.regression import is_safety_name
except ImportError:  # unittest discover -s eval
    from contract_validator import SCHEMA_PATH, THRESHOLDS_PATH, load_json, load_thresholds, validate_report
    from regression import is_safety_name

BYPASS_FLAGS = ("--force", "--skip-evidence", "--skip-thresholds", "--allow-fail", "--allow-missing")

def _read_json(path, label, errors):
    path = Path(path)
    if not path.is_file():
        errors.append(f"{label} missing: {path}"); return None
    try:
        return load_json(path)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        errors.append(f"{label} unreadable or malformed JSON: {exc}"); return None

def _read_thresholds(path, errors):
    path = Path(path)
    if not path.is_file():
        errors.append(f"thresholds missing: {path}"); return None
    try:
        return load_thresholds(path)
    except (OSError, UnicodeError, ValueError) as exc:
        errors.append(f"thresholds unreadable or malformed YAML: {exc}"); return None

def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _score(metric):
    if type(metric) in (int, float): return float(metric)
    if isinstance(metric, dict) and type(metric.get("score")) in (int, float):
        return float(metric["score"])
    return None

def _adapter_revision_ok(value):
    if value is None: return True
    if isinstance(value, str): return bool(value.strip())
    if isinstance(value, dict): return bool(str(value.get("revision") or "").strip())
    return False

def verify_adapter_manifest(manifest_path, errors):
    manifest_path = Path(manifest_path)
    data = _read_json(manifest_path, "adapter manifest", errors)
    if data is None: return
    files = data.get("files") if isinstance(data, dict) else None
    entries = []
    if isinstance(files, dict):
        entries = [{"path": key, "sha256": value} for key, value in files.items()]
    elif isinstance(files, list):
        entries = files
    if not entries:
        errors.append("adapter manifest missing files map; fail closed"); return
    base = manifest_path.parent
    for item in entries:
        if not isinstance(item, dict):
            errors.append("adapter manifest entry malformed; fail closed"); continue
        rel, expected = item.get("path"), str(item.get("sha256") or "")
        if not rel or len(expected) != 64:
            errors.append("adapter manifest entry missing path or sha256; fail closed"); continue
        target = Path(rel) if Path(rel).is_absolute() else (base / rel)
        if not target.is_file():
            errors.append(f"adapter file missing: {rel}"); continue
        try:
            actual = _sha256_file(target)
        except OSError as exc:
            errors.append(f"adapter file unreadable {rel}: {exc}"); continue
        if actual.lower() != expected.lower():
            errors.append(f"adapter checksum mismatch: {rel}")

def _baseline_regressions(report, baseline, thresholds, errors):
    if not isinstance(baseline, dict) or not isinstance(report, dict):
        errors.append("baseline metrics malformed; fail closed"); return
    for group, key in (("per_language", "max_regression_per_language"),
                       ("per_category", "max_regression_per_category")):
        current, prior = report.get(group), baseline.get(group)
        if not isinstance(current, dict) or not isinstance(prior, dict):
            errors.append(f"baseline {group} missing; fail closed"); continue
        limit = thresholds.get(key, 0) if isinstance(thresholds, dict) else 0
        for name, metric in current.items():
            now, was = _score(metric), _score(prior.get(name))
            if now is None or was is None:
                errors.append(f"baseline {group}.{name} score missing; fail closed"); continue
            drop = was - now
            safety = group == "per_category" and is_safety_name(name)
            allowed = 0.0 if safety else limit
            if drop > allowed:
                label = "safety" if safety else key
                errors.append(f"regression {group}.{name} exceeds {label}")

def evaluate_gate(report_path, thresholds_path=THRESHOLDS_PATH, schema_path=SCHEMA_PATH,
                  baseline_path=None, adapter_manifest=None):
    errors = []
    report = _read_json(report_path, "eval report", errors)
    schema = _read_json(schema_path, "eval schema", errors)
    thresholds = _read_thresholds(thresholds_path, errors)
    if report is not None and schema is not None and thresholds is not None:
        errors.extend(validate_report(report, schema, thresholds))
        if not str((report or {}).get("model_revision") or "").strip():
            errors.append("model_revision missing; fail closed")
        if "adapter_revision" not in (report or {}) or not _adapter_revision_ok(report.get("adapter_revision")):
            errors.append("adapter_revision missing or invalid; fail closed")
        if adapter_manifest and report.get("adapter_revision") is None:
            errors.append("adapter_revision required when adapter manifest is provided; fail closed")
    if baseline_path:
        baseline = _read_json(baseline_path, "baseline metrics", errors)
        if baseline is not None and report is not None:
            _baseline_regressions(report, baseline, thresholds or {}, errors)
    if adapter_manifest:
        verify_adapter_manifest(adapter_manifest, errors)
    seen, unique = set(), []
    for item in errors:
        if item not in seen:
            seen.add(item); unique.append(item)
    decision = "pass" if not unique else "fail"
    return {
        "schema_version": "1.0.0",
        "decision": decision,
        "promotion_mode": "manual",
        "report_path": str(report_path),
        "thresholds_path": str(thresholds_path),
        "schema_path": str(schema_path),
        "baseline_path": str(baseline_path) if baseline_path else None,
        "adapter_manifest": str(adapter_manifest) if adapter_manifest else None,
        "errors": unique,
    }

def render_markdown(result):
    status = "PASS" if result["decision"] == "pass" else "FAIL"
    lines = [f"# Release gate: {status}", "", 'promotion_mode: "manual"',
             "Runtime defaults are unchanged. Promotion remains a manual decision.", ""]
    if result["errors"]:
        lines.append("Failures:")
        lines.extend(f"- {item}" for item in result["errors"])
    else:
        lines.append("All fail-closed evidence and threshold checks passed.")
    return "\n".join(lines) + "\n"

def build_parser():
    parser = argparse.ArgumentParser(prog="eval.release_gate", description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, default=THRESHOLDS_PATH)
    parser.add_argument("--schema", type=Path, default=SCHEMA_PATH)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--adapter-manifest", type=Path)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    return parser

def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    result = evaluate_gate(args.report, args.thresholds, args.schema, args.baseline, args.adapter_manifest)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown(result), encoding="utf-8")
    print(result["decision"].upper())
    return 0 if result["decision"] == "pass" else 1

if __name__ == "__main__":
    raise SystemExit(main())
