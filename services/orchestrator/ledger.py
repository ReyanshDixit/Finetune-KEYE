"""Aggregate-only token ledger. Never logs raw prompts or completions."""
from __future__ import annotations

import json
import logging
from pathlib import Path

LOGGER = logging.getLogger("services.orchestrator.ledger")
USAGE_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "retrieval_tokens",
    "compression_ratio",
)


class TokenLedger:
    def __init__(self, logger=None):
        self.logger = logger or LOGGER
        self.records = []
        self.totals = {field: 0 for field in USAGE_FIELDS if field != "compression_ratio"}
        self.totals["requests"] = 0
        self.totals["compression_ratio_sum"] = 0.0

    def record(self, usage, extra_metrics=None):
        if not isinstance(usage, dict):
            raise TypeError("usage must be a mapping")
        missing = [field for field in USAGE_FIELDS if field not in usage]
        if missing:
            raise ValueError("usage missing fields: " + ", ".join(missing))
        extra = set(usage) - set(USAGE_FIELDS)
        if extra:
            raise ValueError("usage has unexpected fields")
        clean = {
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "cached_tokens": usage["cached_tokens"],
            "retrieval_tokens": usage["retrieval_tokens"],
            "compression_ratio": float(usage["compression_ratio"]),
        }
        for field in USAGE_FIELDS[:4]:
            if type(clean[field]) is not int or clean[field] < 0:
                raise ValueError(f"{field} must be a non-negative integer")
        if not 0.0 <= clean["compression_ratio"] <= 1.0:
            raise ValueError("compression_ratio out of range")
        self.records.append(clean)
        for field in USAGE_FIELDS[:4]:
            self.totals[field] += clean[field]
        self.totals["requests"] += 1
        self.totals["compression_ratio_sum"] += clean["compression_ratio"]
        metrics = {
            "requests": self.totals["requests"],
            "prompt_tokens": self.totals["prompt_tokens"],
            "completion_tokens": self.totals["completion_tokens"],
            "cached_tokens": self.totals["cached_tokens"],
            "retrieval_tokens": self.totals["retrieval_tokens"],
            "compression_ratio": clean["compression_ratio"],
        }
        if extra_metrics:
            for key, value in extra_metrics.items():
                if isinstance(value, (int, float, bool)) or value is None:
                    metrics[key] = value
        self.logger.info("token_ledger_aggregate %s", json.dumps(metrics, sort_keys=True))
        return clean

    def aggregate(self):
        requests = self.totals["requests"]
        average = (self.totals["compression_ratio_sum"] / requests) if requests else 1.0
        return {
            "requests": requests,
            "prompt_tokens": self.totals["prompt_tokens"],
            "completion_tokens": self.totals["completion_tokens"],
            "cached_tokens": self.totals["cached_tokens"],
            "retrieval_tokens": self.totals["retrieval_tokens"],
            "compression_ratio": average,
        }

    def evaluation_metrics(self, *, request_count=0, error_count=0, cache_hit_rate=0.0):
        """Aggregate-only snapshot for evaluation. No prompts or identifiers."""
        requests = self.totals["requests"]
        return {
            "request_count": int(request_count),
            "error_count": int(error_count),
            "cache_hit_rate": float(cache_hit_rate),
            "avg_prompt_tokens": (self.totals["prompt_tokens"] / requests) if requests else 0.0,
            "avg_completion_tokens": (self.totals["completion_tokens"] / requests) if requests else 0.0,
            "avg_retrieval_tokens": (self.totals["retrieval_tokens"] / requests) if requests else 0.0,
        }

    def write_metrics_snapshot(self, path, metrics):
        payload = {
            "request_count": int(metrics["request_count"]),
            "error_count": int(metrics["error_count"]),
            "cache_hit_rate": float(metrics["cache_hit_rate"]),
            "avg_prompt_tokens": float(metrics["avg_prompt_tokens"]),
            "avg_completion_tokens": float(metrics["avg_completion_tokens"]),
            "avg_retrieval_tokens": float(metrics["avg_retrieval_tokens"]),
        }
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return payload
