"""Decide whether a user turn needs web search."""
from __future__ import annotations

import re

FRESHNESS = re.compile(
    r"\b(?:latest|today|tonight|currently|news|breaking|recent|"
    r"this week|this month|this year|live score|as of|current (?!directory|thread|value|user|item|index))\b",
    re.I,
)
FACTUAL = re.compile(
    r"\b(?:price of|score of|weather (?:in|for)|stock price|election results|"
    r"president of|ceo of|release date|cite sources?|(?:give|provide|with|include) (?:me )?(?:a )?"
    r"(?:sources?|citations?|references?)|(?:search|look up) (?:the )?web|verify online)\b", re.I,
)


def independent_task(text):
    parts = re.split(r"(?<=[?!.])\s+(?:also\s+|then\s+)?|;\s*(?:also\s+)?", text, flags=re.I)
    if len(parts) < 2:
        return ""
    return " ".join(p for p in parts if not plan_query(p)["search"] and re.match(
        r"(?:explain|define|write|calculate|what is|how do|describe)\b", p, re.I
    ) and not re.search(r"\b(?:it|that|this|these|those|its|their|them|the above)\b", p, re.I))


def _force_retrieval(flag):
    if isinstance(flag, list) or (isinstance(flag, dict) and flag.get("snippets")):
        return False
    if flag in (None, False, 0, "", "false", "off"):
        return False
    return True


def plan_query(user_text, retrieval=None):
    """Return a plan describing whether search is required."""
    text = user_text if isinstance(user_text, str) else ""
    forced = _force_retrieval(retrieval)
    freshness = bool(FRESHNESS.search(text))
    explicit = re.match(r"^(?:please )?(?:search (?:the web )?(?:for )?|look up |verify online |find sources for )(.+)", text, re.I)
    factual = bool(explicit or FACTUAL.search(text))
    needed = forced or freshness or factual
    reasons = []
    if forced:
        reasons.append("retrieval_forced")
    if freshness:
        reasons.append("freshness")
    if factual:
        reasons.append("factual")
    return {
        "search": needed,
        "fetch": needed,
        "forced": forced,
        "reasons": reasons,
        "query": " ".join((explicit[1] if explicit else text).split())[:200],
    }
