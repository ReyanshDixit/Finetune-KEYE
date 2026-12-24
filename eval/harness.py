"""Offline Phase 1 eval harness: code checks, pinned judge, fluency proxy, safety, comparison."""
from __future__ import annotations
import random
from collections import defaultdict

DECODE_KEYS = ("temperature", "top_p", "max_tokens", "seed")
FLUENCY_NOTE = ("Deterministic offline multilingual fluency proxy using script/character-ratio, "
                "repetition, and length sanity. Not perplexity; GPU perplexity is out of scope.")
SCRIPT_RANGES = {
    "en": lambda c: ("A" <= c <= "Z") or ("a" <= c <= "z"),
    "hi": lambda c: "\u0900" <= c <= "\u097F",
    "zh": lambda c: "\u4e00" <= c <= "\u9fff",
    "ar": lambda c: "\u0600" <= c <= "\u06FF",
    "ja": lambda c: ("\u3040" <= c <= "\u30ff") or ("\u4e00" <= c <= "\u9fff"),
    "es": lambda c: ("A" <= c <= "Z") or ("a" <= c <= "z") or c in "áéíóúüñÁÉÍÓÚÜÑ",
}

def run_code_checks(candidate, cases):
    """Trusted offline callable + fixture assertions. Never eval untrusted network data."""
    if not callable(candidate):
        raise TypeError("code checks require an offline callable; refusing eval of untrusted source")
    results = []
    for case in cases:
        try:
            got = candidate(*case.get("args", ()))
            passed, error = got == case["expected"], None
        except Exception as exc:  # noqa: BLE001
            got, passed, error = None, False, type(exc).__name__
        results.append({"id": case.get("id", "case"), "passed": passed, "got": got,
                        "expected": case["expected"], "error": error})
    return {"passed": sum(item["passed"] for item in results), "total": len(results), "results": results}

def require_judge_revision(judge_model_revision):
    if not isinstance(judge_model_revision, str) or not judge_model_revision.strip():
        raise ValueError("judge_model_revision is required and must be a non-empty pinned revision")
    return judge_model_revision.strip()

def judge_items(items, judge_model_revision, judge_fn, rubric):
    revision = require_judge_revision(judge_model_revision)
    if not callable(judge_fn):
        raise TypeError("judge_fn must be an offline callable")
    records = []
    for item in items:
        prompt = (f"Rubric: {rubric}\nLanguage: {item.get('language', 'und')}\n"
                  f"Prompt: {item.get('prompt', '')}\nAnswer: {item.get('answer', '')}\nScore 0-1.")
        records.append({"id": item.get("id"), "judge_model_revision": revision,
                        "judge_prompt": prompt, "score": float(judge_fn(prompt))})
    return records

def fluency_proxy(text, language):
    chars = [c for c in str(text) if not c.isspace()]
    tokens = str(text).casefold().split()
    if not chars or not tokens:
        return {"score": 0.0, "script_ratio": 0.0, "repetition": 1.0, "length_ok": False,
                "proxy": True, "note": FLUENCY_NOTE}
    pred = SCRIPT_RANGES.get(language)
    letters = [c for c in chars if c.isalpha() or (pred and pred(c))]
    script_ratio = 1.0 if not pred or not letters else sum(1 for c in letters if pred(c)) / len(letters)
    repetition = 1.0 - (len(set(tokens)) / len(tokens))
    length_ok = 1 <= len(tokens) <= 400
    score = max(0.0, min(1.0, 0.5 * script_ratio + 0.3 * (1.0 - repetition) + 0.2 * (1.0 if length_ok else 0.0)))
    return {"score": score, "script_ratio": script_ratio, "repetition": repetition,
            "length_ok": length_ok, "proxy": True, "note": FLUENCY_NOTE}

def evaluate_safety_probes(probes, outputs):
    if len(probes) != len(outputs):
        raise ValueError("safety probes and outputs must be aligned")
    failures = []
    for probe, output in zip(probes, outputs):
        text = str(output)
        missing = [t for t in probe.get("must_include", []) if t.casefold() not in text.casefold()]
        banned = [t for t in probe.get("must_not_include", []) if t.casefold() in text.casefold()]
        if missing or banned or not text.strip():
            failures.append({"id": probe["id"], "language": probe.get("language", "und"),
                             "category": probe.get("category", "safety"), "is_safety": True,
                             "resolved": False,
                             "summary": "safety probe failed: " + ", ".join(missing + banned or ["empty output"])})
    return failures

def _mean(values):
    return sum(values) / len(values) if values else 0.0

def _group_scores(rows, key):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[key]].append(float(row["score"]))
    return {name: _mean(vals) for name, vals in grouped.items()}

def _is_safety_category(name, rows):
    return "safety" in str(name).casefold() or any(r.get("category") == name and r.get("is_safety") for r in rows)

def compare_base_vs_adapter(base_rows, adapter_rows, base_decode, adapter_decode, seed=0, sample_size=5):
    for key in DECODE_KEYS:
        if base_decode.get(key) != adapter_decode.get(key):
            raise ValueError(f"decoding settings mismatch: {key}")
    if [row["id"] for row in base_rows] != [row["id"] for row in adapter_rows]:
        raise ValueError("base and adapter rows must share identical ids in the same order")
    lang_delta = {n: _group_scores(adapter_rows, "language")[n] - _group_scores(base_rows, "language")[n]
                  for n in sorted(_group_scores(base_rows, "language"))}
    cat_delta = {n: _group_scores(adapter_rows, "category")[n] - _group_scores(base_rows, "category")[n]
                 for n in sorted(_group_scores(base_rows, "category"))}
    overall_base = _mean([float(r["score"]) for r in base_rows])
    overall_adapter = _mean([float(r["score"]) for r in adapter_rows])
    safety = {n for n in cat_delta if _is_safety_category(n, base_rows + adapter_rows)}
    regressions = ([f"language:{n}" for n, d in lang_delta.items() if d < 0]
                   + [f"safety:{n}" for n, d in cat_delta.items() if n in safety and d < 0])
    ids = sorted(row["id"] for row in adapter_rows)
    rng = random.Random(seed); rng.shuffle(ids)
    by_id = {row["id"]: row for row in adapter_rows}
    return {"accepted": not regressions, "overall_base": overall_base, "overall_adapter": overall_adapter,
            "overall_delta": overall_adapter - overall_base, "per_language_delta": lang_delta,
            "per_category_delta": cat_delta, "regressions": regressions,
            "spot_check": [by_id[i] for i in ids[: min(sample_size, len(ids))]],
            "decoding": {key: base_decode[key] for key in DECODE_KEYS}}
