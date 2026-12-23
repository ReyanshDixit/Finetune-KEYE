"""Measure output formatting and latency without claiming semantic correctness."""
import json
import math
import re
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
FENCE = chr(96) * 3
EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
CONTROL = re.compile(r"<\|[^\n<>]*\|>")
LANGUAGE_TAGS = {
    "python": {"python", "py"}, "javascript": {"javascript", "js"},
    "typescript": {"typescript", "ts"}, "rust": {"rust", "rs"},
    "go": {"go"}, "java": {"java"}, "c": {"c"}, "cpp": {"cpp", "c++"},
    "sql": {"sql"}, "bash": {"bash", "sh"}, "html": {"html"},
}

def code_format(content, language):
    lines = content.strip().splitlines()
    allowed = LANGUAGE_TAGS.get(language.casefold(), {language.casefold()})
    return (len(lines) >= 3 and lines[0].startswith(FENCE)
            and lines[0][3:].strip().casefold() in allowed
            and lines[-1] == FENCE
            and sum(line.lstrip().startswith(FENCE) for line in lines) == 2
            and bool("\n".join(lines[1:-1]).strip())
            and not CONTROL.search(content))

def message_format(content, max_words):
    return {"nonempty": bool(content.strip()), "no_emoji": not bool(EMOJI.search(content)),
            "no_control_tokens": not bool(CONTROL.search(content)),
            "concise": len(content.split()) <= max_words,
            "balanced_fences": sum(line.lstrip().startswith(FENCE) for line in content.splitlines()) % 2 == 0}

def latency_stats(rows):
    seconds = sorted(float(r["seconds"]) for r in rows)
    if not seconds or any(not math.isfinite(s) or s <= 0 for s in seconds):
        raise ValueError("Invalid latency samples")
    tokens = sum(int(r["generated_tokens"]) for r in rows)
    return {"samples": len(rows), "p50_seconds": median(seconds),
            "p95_seconds": seconds[math.ceil(len(seconds) * .95) - 1],
            "mean_tokens": tokens / len(rows), "tokens_per_second": tokens / sum(seconds)}

def summarize(general, coding):
    result = {"general": {}, "coding": {}}
    for variant in ("base", "tuned"):
        general_checks = [message_format(r[variant], r.get("max_words", 80)) for r in general]
        result["general"][variant] = {"samples": len(general_checks),
            "format_passes": sum(all(x.values()) for x in general_checks),
            "check_passes": {k: sum(r[k] for r in general_checks) for k in general_checks[0]}}
        stages = {}
        for stage in ("draft", "review", "revised"):
            rows = [(r["language"], r[variant][stage]) for r in coding if stage in r[variant]]
            if not rows:
                continue
            if stage == "review":
                checks = [all(message_format(row["content"], 120).values()) for _, row in rows]
            else:
                checks = [code_format(row["content"], lang) for lang, row in rows]
            stages[stage] = {**latency_stats([row for _, row in rows]), "format_passes": sum(checks)}
        result["coding"][variant] = stages
    result["note"] = ("Formatting checks only; not semantic accuracy or functional success. "
        "Latency excludes model loading and tokenization, includes generation; non-streaming, CPU, small samples. "
        "p95 uses nearest rank. General answers use an 80-word default; reviews use 120.")
    return result

if __name__ == "__main__":
    general = json.loads((ROOT / "reports/golden-evaluation.json").read_text())["records"]
    coding = json.loads((ROOT / "reports/coder-generations.json").read_text())["records"]
    report = summarize(general, coding)
    (ROOT / "reports/output-quality.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
