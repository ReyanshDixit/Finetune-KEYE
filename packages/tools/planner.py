"""Decide whether a user turn needs web search."""
from __future__ import annotations

import re

FRESHNESS = re.compile(
    r"\b(?:latest|today|tonight|current|currently|news|breaking|recent|"
    r"this week|this month|this year|live|update[sd]?|as of)\b",
    re.I,
)
FACTUAL = re.compile(
    r"\b(?:who is|who was|what is the price|price of|release(?:d)?|"
    r"when did|when was|where is|capital of|score of|weather|"
    r"stock|election|president|ceo of)\b",
    re.I,
)
YEAR = re.compile(r"\b20(?:2[4-9]|[3-9]\d)\b")


def _force_retrieval(flag):
    if flag in (None, False, 0, "", "false", "off"):
        return False
    return True


def plan_query(user_text, retrieval=None):
    """Return a plan describing whether search is required."""
    text = user_text if isinstance(user_text, str) else ""
    forced = _force_retrieval(retrieval)
    freshness = bool(FRESHNESS.search(text) or YEAR.search(text))
    factual = bool(FACTUAL.search(text))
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
        "query": " ".join(text.split())[:200],
    }
