"""Conservative opt-in candidate query classification and bounded decomposition."""
import re
import unicodedata

from privacy import contains_sensitive
from search_budget import eligible_public_text
from tools.planner import plan_query, smalltalk_reply
from tools.web_search import _clean_query

_MAX_INPUT_CHARS = 1000
_MAX_QUERIES = 5
_FACT = re.compile(
    r"\b(?:who|when|where|which|latest|current|today|release|price|population|version|"
    r"specifications?|technical specs?|how many|how much|what (?:is|are|was|were)|"
    r"kaun|kab|kitna|kitni|kahan|kya hai|kya hain)\b|\d", re.I)
_PROCEDURAL = re.compile(
    r"^\s*(?:please\s+)?(?:how (?:to|do|can)\b|implement\b|write\b|build\b|"
    r"design\b|debug\b|fix\b|calculate\b|compute\b|solve\b|show (?:me )?how\b|"
    r"continue\b|create\b|draft\b|generate\b|explain\b|compare\b|describe\b|"
    r"analy[sz]e\b|summari[sz]e\b|recall\b)", re.I)
_DEEP = re.compile(r"\b(?:explain|compare|analy[sz]e|design|evaluate|investigate|pros and cons)\b", re.I)
_NAMED = re.compile(r"\b(?:[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,}|[A-Z]{2,}(?:-[A-Z0-9]+)?)\b")
_MULTI = re.compile(r"(?<=[?])\s+|;\s+|\s+and\s+(?=(?:who|what|when|where|which|why|how|compare|explain|analyze|design)\b)", re.I)
_SOCIAL = re.compile(r"^(?:thanks|thank you|okay|ok|bye|goodbye|yes|no)[.!?\s]*$", re.I)
_TASK_PREFIX = re.compile(
    r"^\s*(?:in (?:a |an )?(?:detailed|brief|short|concise|substantial) (?:response|answer|paragraph),\s*|"
    r"without (?:making up|inventing) [^,\n]{1,100},\s*)", re.I)
_LOCAL_ARITHMETIC = re.compile(
    r"\b(?:calculate|compute|solve|multiply|divide|subtract|add|show (?:each|the) calculation|"
    r"apply\s+(?:a\s+)?\d+(?:\.\d+)?\s*(?:%|percent|per cent))\b", re.I)
_NUMBER = re.compile(r"(?<!\w)\d+(?:[.,]\d+)?\b")
_LOCAL_RECALL = re.compile(
    r"\b(?:in (?:this|our) (?:chat|conversation|session)|from (?:our|the) earlier|"
    r"i (?:gave|told|provided) (?:you |at )?|previous (?:answer|architecture|message)|"
    r"earlier project constraints)\b", re.I)
_PUBLIC_DETAILS = re.compile(
    r"\b(?:release dates?|specifications? of|technical specs? of|versions? of|benchmark results?)\b", re.I)
_EMBEDDED_PUBLIC_FACT = re.compile(
    r"^\s*(?:please\s+)?(?:explain|describe|tell me|summari[sz]e)\s+"
    r"(?:who\s+(?:invented|created|founded|developed|discovered|owns|leads|first released)\b|"
    r"when\s+(?:was|were)\b[^.!?;]{1,100}\b(?:invented|created|founded|developed|discovered|released)\b)",
    re.I)
_LOCAL_CONCEPT = re.compile(
    r"\b(?:fictional|hypothetical|synthetic)\s+(?:[\w-]+\s+){0,3}"
    r"(?:application|app|project|system|scenario|example|fixture|test)\b", re.I)
_ARITH_EXPRESSION = re.compile(r"^\s*[-+0-9. ()*/%×÷]+[?=]?\s*$")


def classify(query, *, token_count=None):
    if not isinstance(query, str) or not query.strip() or len(query) > _MAX_INPUT_CHARS:
        return {"intent": "factual", "deep": False, "public_search": False, "valid": False}
    text = unicodedata.normalize("NFKC", query).strip()
    if smalltalk_reply(text) or _SOCIAL.fullmatch(text):
        return {"intent": "conversational", "deep": False, "public_search": False, "valid": True}
    existing = plan_query(text)
    task = _TASK_PREFIX.sub("", text, count=1)
    local_task = bool(_PROCEDURAL.search(task) or _LOCAL_RECALL.search(text)
                      or _LOCAL_CONCEPT.search(text) or _ARITH_EXPRESSION.fullmatch(text)
                      or (_LOCAL_ARITHMETIC.search(text) and len(_NUMBER.findall(text)) >= 2))
    if existing["search"] or (local_task and (_PUBLIC_DETAILS.search(text) or _EMBEDDED_PUBLIC_FACT.search(task))
                              and not _LOCAL_CONCEPT.search(text)
                              and not _LOCAL_RECALL.search(text)):
        intent = "factual"
    elif local_task:
        intent = "procedural"
    elif _FACT.search(text) or _NAMED.search(text) or _DEEP.search(text):
        intent = "factual"
    else:
        intent = "conversational"
    deep = ((type(token_count) is int and token_count > 80) or len(text.split()) > 80
            or len(_MULTI.split(text)) > 1 or bool(_DEEP.search(text)))
    public = eligible_public_text(text) and not contains_sensitive(text)
    return {"intent": intent, "deep": deep, "public_search": public, "valid": True}


def subqueries(query, *, token_count=None):
    """Never send unscreened fragments or generate arbitrary topic expansion."""
    plan = classify(query, token_count=token_count)
    if not plan["valid"] or not plan["public_search"]:
        raise ValueError("Private or invalid candidate query")
    text = " ".join(unicodedata.normalize("NFKC", query).split())
    if not plan["deep"]:
        return [_clean_query(text)]
    parts = [part.strip() for part in _MULTI.split(text) if part.strip()]
    if len(parts) > _MAX_QUERIES:
        raise ValueError("Too many candidate subqueries")
    if len(parts) == 1:
        base = text.rstrip("?.! ")
        if len(base) > 160:
            raise ValueError("Complex query needs independent public subquestions")
        parts = [base + " overview and supporting evidence", base + " limitations and trade-offs"]
    result = []
    for part in parts:
        cleaned = _clean_query(part)
        if not eligible_public_text(cleaned) or contains_sensitive(cleaned):
            raise ValueError("Private candidate subquery")
        if cleaned not in result:
            result.append(cleaned)
    if not 2 <= len(result) <= _MAX_QUERIES:
        raise ValueError("Insufficient distinct candidate subqueries")
    return result
