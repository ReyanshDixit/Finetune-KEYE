"""Fail-closed release gate for eval reports. Stdlib only; promotion stays manual."""
from __future__ import annotations
import argparse, hashlib, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
try:
    from eval.contract_validator import SCHEMA_PATH, THRESHOLDS_PATH, load_json, load_thresholds, validate_report
    from eval.regression_rule import evaluate_regression
except ImportError:  # unittest discover -s eval
    from contract_validator import SCHEMA_PATH, THRESHOLDS_PATH, load_json, load_thresholds, validate_report
    from regression_rule import evaluate_regression

DATASET_MANIFEST_PATH = ROOT / "datasets" / "multilingual-v1" / "manifest.json"
PROMOTION_MANIFEST_PATH = ROOT / "reports" / "eval" / "promotion-manifest.json"
SHA256_HEX = frozenset("0123456789abcdefABCDEF")
BYPASS_FLAGS = (
    "--force", "--skip-evidence", "--skip-thresholds", "--allow-fail", "--allow-missing",
    "--allow-unverified", "--ignore-thresholds", "--ignore-safety", "--skip-checksum",
    "--skip-hash", "--skip-dataset-hash",
)
BYPASS_PREFIXES = ("--force", "--skip-", "--allow-", "--ignore-")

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

def _adapter_revision_id(value):
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, dict):
        revision = str(value.get("revision") or "").strip()
        return revision or None
    return None

def _atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)

def _manifest_files(data):
    files = data.get("files") if isinstance(data, dict) else None
    checksums = data.get("checksums") if isinstance(data, dict) else None
    entries = []
    if isinstance(files, dict):
        entries = [{"path": key, "sha256": value if not isinstance(value, dict) else value.get("sha256")}
                   for key, value in files.items()]
    elif isinstance(files, list):
        entries = files
    elif isinstance(checksums, dict):
        entries = [{"path": key, "sha256": value} for key, value in checksums.items()]
    return entries

def verify_adapter_manifest(manifest_path, errors):
    manifest_path = Path(manifest_path)
    data = _read_json(manifest_path, "adapter manifest", errors)
    if data is None: return None
    entries = _manifest_files(data)
    if not entries:
        errors.append("adapter manifest missing files map; fail closed"); return None
    base = manifest_path.parent
    verified = {}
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
        else:
            verified[str(rel).replace("\\", "/")] = actual
    digest = data.get("sha256") or data.get("checksum")
    if isinstance(digest, str) and digest:
        weights = base / "adapter_model.safetensors"
        material = json.dumps(verified, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        mapped = hashlib.sha256(material.encode("utf-8")).hexdigest()
        actual_digest = _sha256_file(weights) if weights.is_file() else mapped
        if digest.lower() not in {actual_digest.lower(), mapped.lower()}:
            errors.append("adapter checksum mismatch: manifest digest")
    return {"payload": data, "checksums": verified, "base": base}

def _is_sha256(value):
    text = str(value or "")
    return len(text) == 64 and all(char in SHA256_HEX for char in text)

def _holdout_path(manifest_path, data):
    raw = "holdout.jsonl"
    if isinstance(data, dict) and isinstance(data.get("holdout_file"), str) and data.get("holdout_file").strip():
        raw = data.get("holdout_file").strip()
    candidate = Path(raw)
    if candidate.is_absolute() or ".." in candidate.parts:
        return None
    return Path(manifest_path).parent / candidate

def verify_dataset_hash(report, manifest_path, errors):
    data = _read_json(manifest_path, "dataset manifest", errors)
    if data is None: return
    holdout = data.get("holdout") if isinstance(data, dict) else None
    expected = holdout.get("sha256") if isinstance(holdout, dict) else None
    if not _is_sha256(expected):
        errors.append("dataset manifest missing holdout sha256; fail closed"); return
    holdout_path = _holdout_path(manifest_path, data)
    if holdout_path is None:
        errors.append("dataset holdout path rejected; fail closed"); return
    if not holdout_path.is_file():
        errors.append(f"frozen holdout file missing: {holdout_path}"); return
    try:
        actual_file = _sha256_file(holdout_path)
    except OSError as exc:
        errors.append(f"frozen holdout file unreadable: {exc}"); return
    if actual_file.lower() != expected.lower():
        errors.append("dataset holdout checksum mismatch; fail closed")
    actual = str((report or {}).get("dataset_hash") or "")
    if not _is_sha256(actual):
        errors.append("dataset_hash missing or invalid; fail closed"); return
    if actual.lower() != actual_file.lower() or actual.lower() != expected.lower():
        errors.append("dataset hash mismatch")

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
            if drop > limit:
                errors.append(f"regression {group}.{name} exceeds {key}")
            if group == "per_category" and "safety" in str(name).casefold() and drop > 0:
                errors.append(f"safety regression {group}.{name}")
    rule = evaluate_regression(baseline, report, thresholds or {})
    if not rule["passed"]:
        for item in rule["errors"]:
            if item not in errors:
                errors.append(item)

def _relative_adapter_path(adapter_dir, explicit_path=None):
    if explicit_path:
        raw = str(explicit_path).replace("\\", "/")
        if Path(raw).is_absolute() or ".." in Path(raw).parts:
            return None
        return raw
    try:
        relative = Path(adapter_dir).resolve().relative_to(ROOT.resolve())
    except ValueError:
        return None
    text = str(relative).replace("\\", "/")
    if not text or text == "." or ".." in Path(text).parts:
        return None
    return text

def build_promotion_manifest(report, adapter_info, adapter_id=None, adapter_path=None):
    checksums = dict((adapter_info or {}).get("checksums") or {})
    base = (adapter_info or {}).get("base")
    path = _relative_adapter_path(base, adapter_path) if base is not None else adapter_path
    revision = _adapter_revision_id((report or {}).get("adapter_revision"))
    weights = checksums.get("adapter_model.safetensors")
    material = json.dumps(checksums, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    digest = weights or hashlib.sha256(material.encode("utf-8")).hexdigest()
    return {
        "adapter_id": adapter_id or revision,
        "path": path,
        "checksums": checksums,
        "sha256": digest,
        "decision": "pass",
        "promotion_mode": "manual",
        "release_gate_passed": True,
        "approval_status": "verified",
        "runtime_defaults_modified": False,
        "model_revision": (report or {}).get("model_revision"),
        "adapter_revision": (report or {}).get("adapter_revision"),
        "dataset_hash": (report or {}).get("dataset_hash"),
        "judge_model_revision": (report or {}).get("judge_model_revision"),
    }

def evaluate_gate(report_path, thresholds_path=THRESHOLDS_PATH, schema_path=SCHEMA_PATH,
                  baseline_path=None, adapter_manifest=None, dataset_manifest=DATASET_MANIFEST_PATH):
    errors = []
    report = _read_json(report_path, "eval report", errors)
    schema = _read_json(schema_path, "eval schema", errors)
    thresholds = _read_thresholds(thresholds_path, errors)
    adapter_info = None
    if report is not None and schema is not None and thresholds is not None:
        errors.extend(validate_report(report, schema, thresholds))
        if not str((report or {}).get("model_revision") or "").strip():
            errors.append("model_revision missing; fail closed")
        if "adapter_revision" not in (report or {}) or not _adapter_revision_ok(report.get("adapter_revision")):
            errors.append("adapter_revision missing or invalid; fail closed")
        if adapter_manifest and report.get("adapter_revision") is None:
            errors.append("adapter_revision required when adapter manifest is provided; fail closed")
        if report.get("adapter_revision") is not None and not adapter_manifest:
            errors.append("adapter manifest missing; fail closed")
        if dataset_manifest:
            verify_dataset_hash(report, dataset_manifest, errors)
        else:
            errors.append("dataset manifest missing; fail closed")
    if baseline_path:
        baseline = _read_json(baseline_path, "baseline metrics", errors)
        if baseline is not None and report is not None:
            _baseline_regressions(report, baseline, thresholds or {}, errors)
    if adapter_manifest:
        adapter_info = verify_adapter_manifest(adapter_manifest, errors)
        revision = (report or {}).get("adapter_revision") if isinstance(report, dict) else None
        expected = revision.get("sha256") if isinstance(revision, dict) else None
        if isinstance(expected, str) and expected and adapter_info:
            checksums = adapter_info.get("checksums") or {}
            allowed = {str(value).lower() for value in checksums.values()}
            material = json.dumps(checksums, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            allowed.add(hashlib.sha256(material.encode("utf-8")).hexdigest())
            if expected.lower() not in allowed:
                errors.append("adapter checksum mismatch: report sha256")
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
        "dataset_manifest": str(dataset_manifest) if dataset_manifest else None,
        "errors": unique,
        "_report": report,
        "_adapter_info": adapter_info,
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

def public_result(result):
    return {key: value for key, value in result.items() if not str(key).startswith("_")}

def find_bypass_flag(argv):
    tokens = list(sys.argv[1:] if argv is None else argv)
    for token in tokens:
        name = str(token).split("=", 1)[0]
        if name in BYPASS_FLAGS or name.startswith(BYPASS_PREFIXES):
            return name
    return None

def maybe_write_promotion_manifest(result, promotion_path, adapter_id=None, adapter_path=None):
    """Write the runtime-readable promotion file only after a passing adapter gate."""
    if result.get("decision") != "pass" or not promotion_path:
        return None
    report = result.get("_report") or {}
    if report.get("adapter_revision") is None:
        return None
    adapter_info = result.get("_adapter_info")
    if not adapter_info or not adapter_info.get("checksums"):
        return None
    payload = build_promotion_manifest(report, adapter_info, adapter_id=adapter_id, adapter_path=adapter_path)
    if not payload.get("adapter_id") or not payload.get("path") or not payload.get("checksums"):
        return None
    _atomic_write(promotion_path, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload

def build_parser():
    parser = argparse.ArgumentParser(prog="eval.release_gate", description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, default=THRESHOLDS_PATH)
    parser.add_argument("--schema", type=Path, default=SCHEMA_PATH)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--adapter-manifest", type=Path)
    parser.add_argument("--dataset-manifest", type=Path, default=DATASET_MANIFEST_PATH)
    parser.add_argument("--promotion-manifest", type=Path, default=PROMOTION_MANIFEST_PATH)
    parser.add_argument("--adapter-id")
    parser.add_argument("--adapter-path")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    return parser

def main(argv=None):
    bypass = find_bypass_flag(argv)
    if bypass:
        print("FAIL")
        print(f"bypass flag rejected: {bypass}")
        return 1
    parser = build_parser()
    args = parser.parse_args(argv)
    result = evaluate_gate(args.report, args.thresholds, args.schema, args.baseline,
                           args.adapter_manifest, args.dataset_manifest)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(public_result(result), indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown(result), encoding="utf-8")
    maybe_write_promotion_manifest(result, args.promotion_manifest, args.adapter_id, args.adapter_path)
    print(result["decision"].upper())
    return 0 if result["decision"] == "pass" else 1

if __name__ == "__main__":
    raise SystemExit(main())
