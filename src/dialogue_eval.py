"""Model-independent paired evaluation aggregation."""
import math, statistics
from collections import Counter, defaultdict

def select_rows(rows, per_language):
    selected = []
    counts = Counter()
    for row in rows:
        lang = row["language"]
        if per_language is None or counts[lang] < per_language:
            selected.append(row)
            counts[lang] += 1
    return selected

def summarize(records, key="language"):
    by_language = defaultdict(list)
    for record in records:
        for side, outputs in record["variants"].items():
            by_language[(record[key], side)].extend(outputs)
    summary = {}
    for (lang, side), outputs in by_language.items():
        timings = sorted(t["seconds"] for t in outputs if "seconds" in t)
        reasons = Counter(t["finish_reason"] for t in outputs)
        summary.setdefault(lang, {})[side] = {
            "turns": len(outputs), "finish_reasons": dict(reasons),
            "tokens_per_second": sum(t.get("output_tokens", 0) for t in outputs) / sum(timings) if sum(timings) else None,
            "p50_seconds": statistics.median(timings) if timings else None,
            "p95_seconds": timings[math.ceil(.95 * len(timings)) - 1] if timings else None,
        }
    return summary

def comparison_order(index, compare):
    sides = ("base", "pilot", "tuned") if compare else ("base", "tuned")
    offset = index % len(sides)
    return sides[offset:] + sides[:offset]
