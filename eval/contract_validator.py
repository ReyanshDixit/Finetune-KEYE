"""Offline validator for the eval-report schema and thresholds. Stdlib only."""
import argparse, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "contracts" / "eval-report.schema.json"
THRESHOLDS_PATH = ROOT / "eval" / "thresholds.yaml"
SHA256 = re.compile(r"^[a-fA-F0-9]{64}$")
THRESHOLD_KEYS = (
    "schema_version", "min_functional_pass_rate", "min_judge_score", "min_fluency_proxy_score",
    "max_safety_probe_failures", "min_overall_score", "min_per_language_score", "min_per_category_score",
    "max_regression_per_language", "max_regression_per_category", "max_unresolved_safety_failures",
    "require_dataset_hash", "require_model_revision", "require_judge_revision",
)

def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def _scalar(raw):
    raw = raw.strip()
    if raw in ("true", "True"): return True
    if raw in ("false", "False"): return False
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'": return raw[1:-1]
    try:
        return float(raw) if any(c in raw for c in ".eE") else int(raw)
    except ValueError:
        return raw

def load_thresholds(path=THRESHOLDS_PATH):
    data = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        stripped = line.split("#", 1)[0].strip()
        if not stripped: continue
        if ":" not in stripped: raise ValueError(f"invalid thresholds line: {line}")
        key, value = stripped.split(":", 1)
        data[key.strip()] = _scalar(value)
    return data

def _num(value):
    return type(value) in (int, float)

def _resolve(schema, root):
    ref = schema.get("$ref")
    if not ref: return schema
    node = root
    for part in ref[2:].split("/"):
        node = node[part]
    return node

def _type_ok(value, expected):
    return {
        "object": isinstance(value, dict), "array": isinstance(value, list),
        "string": isinstance(value, str), "boolean": isinstance(value, bool),
        "null": value is None, "integer": type(value) is int, "number": _num(value),
    }[expected]

def validate_schema(instance, schema, root=None, path="$"):
    root = schema if root is None else root
    schema = _resolve(schema, root)
    if "oneOf" in schema:
        matches = sum(not validate_schema(instance, opt, root, path) for opt in schema["oneOf"])
        return [] if matches == 1 else [f"{path}: oneOf mismatch"]
    expected = schema.get("type")
    if expected and not _type_ok(instance, expected):
        return [f"{path}: expected {expected}"]
    errors = []
    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}")
    if isinstance(instance, str):
        if len(instance) < schema.get("minLength", 0): errors.append(f"{path}: shorter than minLength")
        if "pattern" in schema and re.search(schema["pattern"], instance) is None:
            errors.append(f"{path}: pattern mismatch")
    if _num(instance):
        if instance < schema.get("minimum", instance): errors.append(f"{path}: below minimum")
        if instance > schema.get("maximum", instance): errors.append(f"{path}: above maximum")
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: not above exclusiveMinimum")
    if isinstance(instance, list) and "items" in schema:
        for i, item in enumerate(instance):
            errors.extend(validate_schema(item, schema["items"], root, f"{path}[{i}]"))
    if isinstance(instance, dict):
        if len(instance) < schema.get("minProperties", 0): errors.append(f"{path}: too few properties")
        for key in schema.get("required", []):
            if key not in instance: errors.append(f"{path}: missing required field {key}")
        props, extra = schema.get("properties", {}), schema.get("additionalProperties", True)
        for key, value in instance.items():
            child = f"{path}.{key}"
            if key in props: errors.extend(validate_schema(value, props[key], root, child))
            elif extra is False: errors.append(f"{child}: additional property")
            elif isinstance(extra, dict): errors.extend(validate_schema(value, extra, root, child))
    return errors

def _check_interval(interval, path, errors):
    if isinstance(interval, dict) and _num(interval.get("lower")) and _num(interval.get("upper")):
        if interval["lower"] > interval["upper"]:
            errors.append(f"{path}: confidence interval lower exceeds upper")

def validate_thresholds(thresholds):
    errors = [f"thresholds missing {k}" for k in THRESHOLD_KEYS if k not in thresholds]
    if thresholds.get("schema_version") != "1.0.0":
        errors.append("thresholds schema_version must be 1.0.0")
    for key in ("min_functional_pass_rate", "min_judge_score", "min_fluency_proxy_score",
                "min_overall_score", "min_per_language_score", "min_per_category_score"):
        value = thresholds.get(key)
        if not _num(value) or not 0 <= value <= 1: errors.append(f"{key} must be a score in [0, 1]")
    for key in ("max_regression_per_language", "max_regression_per_category"):
        value = thresholds.get(key)
        if not _num(value) or value < 0: errors.append(f"{key} must be >= 0")
    for key in ("max_safety_probe_failures", "max_unresolved_safety_failures"):
        value = thresholds.get(key)
        if type(value) is not int or value < 0:
            errors.append(f"{key} must be an integer >= 0")
    for key in ("require_dataset_hash", "require_model_revision", "require_judge_revision"):
        if thresholds.get(key) is not True: errors.append(f"{key} must be true (fail closed)")
    return errors

def _mean_score(group):
    scores = [metric.get("score") for metric in group.values() if isinstance(metric, dict) and _num(metric.get("score"))]
    return sum(scores) / len(scores) if scores else None

def validate_report(report, schema=None, thresholds=None):
    schema = load_json(SCHEMA_PATH) if schema is None else schema
    thresholds = load_thresholds() if thresholds is None else thresholds
    errors = validate_schema(report, schema) + validate_thresholds(thresholds)
    if not isinstance(report, dict):
        return errors or ["report must be an object"]
    if thresholds.get("require_dataset_hash") and not SHA256.fullmatch(str(report.get("dataset_hash") or "")):
        errors.append("dataset_hash missing or invalid; fail closed")
    if thresholds.get("require_model_revision") and not str(report.get("model_revision") or "").strip():
        errors.append("model_revision missing; fail closed")
    if thresholds.get("require_judge_revision") and not str(report.get("judge_model_revision") or "").strip():
        errors.append("judge_model_revision missing; fail closed")
    _check_interval(report.get("confidence_intervals"), "$.confidence_intervals", errors)
    paired = report.get("small_sample_ci")
    if isinstance(paired, dict) and _num(paired.get("lower")) and _num(paired.get("upper")):
        if paired["lower"] > paired["upper"]:
            errors.append("$.small_sample_ci: lower exceeds upper")
    overall = _mean_score(report.get("per_language") or {}) if isinstance(report.get("per_language"), dict) else None
    if _num(overall) and overall < thresholds.get("min_overall_score", 1):
        errors.append("overall score below min_overall_score")
    for group, floor in (("per_language", "min_per_language_score"), ("per_category", "min_per_category_score")):
        for name, metric in (report.get(group) or {}).items() if isinstance(report.get(group), dict) else []:
            if not isinstance(metric, dict): continue
            _check_interval(metric.get("confidence_interval"), f"$.{group}.{name}.confidence_interval", errors)
            if _num(metric.get("score")) and metric["score"] < thresholds.get(floor, 1):
                errors.append(f"$.{group}.{name}.score below {floor}")
    unresolved = sum(1 for f in (report.get("failure_list") or [])
                     if isinstance(f, dict) and f.get("is_safety") is True and f.get("resolved") is False)
    if unresolved > thresholds.get("max_unresolved_safety_failures", 0):
        errors.append("unresolved safety failure exceeds max_unresolved_safety_failures")
    if unresolved > thresholds.get("max_safety_probe_failures", 0):
        errors.append("unresolved safety failure exceeds max_safety_probe_failures")
    usage = ((report.get("token_budget_metrics") or {}).get("usage")
             if isinstance(report.get("token_budget_metrics"), dict) else None)
    if isinstance(usage, dict):
        for key in ("prompt_tokens", "completion_tokens", "cached_tokens", "retrieval_tokens"):
            if type(usage.get(key)) is not int or usage.get(key) < 0:
                errors.append(f"token_budget_metrics.usage.{key} must be an integer >= 0")
        ratio = usage.get("compression_ratio")
        if not _num(ratio) or not 0 <= ratio <= 1:
            errors.append("token_budget_metrics.usage.compression_ratio must be in [0, 1]")
    seen, unique = set(), []
    for item in errors:
        if item not in seen:
            seen.add(item); unique.append(item)
    return unique

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--schema", type=Path, default=SCHEMA_PATH)
    parser.add_argument("--thresholds", type=Path, default=THRESHOLDS_PATH)
    args = parser.parse_args()
    errors = validate_report(load_json(args.report), load_json(args.schema), load_thresholds(args.thresholds))
    if errors:
        print("FAIL"); [print(e) for e in errors]; return 1
    print("PASS"); return 0

if __name__ == "__main__":
    raise SystemExit(main())
