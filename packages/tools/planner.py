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


HINGLISH_PUBLIC_PRICE = re.compile(
    r"^\s*aaj\s+(?:petrol|diesel|gold|silver|sona|chandi)\s+(?:ki|ka|ke)\s+"
    r"(?:keemat|kimat|daam|bhaav)\s+(?:kya|kitni|kitna)\s+(?:hai|he)\s*[?!.]?\s*$",
    re.I,
)
SPANISH_CURRENT_WEATHER = re.compile(
    r"^\s*¿?\s*(?:qué|que)\s+tiempo\s+hace\s+en\s+"
    r"(?:Madrid|Sevilla|Barcelona|Valencia|Bilbao|Málaga|Bogotá|Lima|Buenos Aires|Ciudad de México)\s*\??\s*$",
    re.I,
)
LOCAL_ALGORITHM_SEARCH = re.compile(
    r"^\s*(?:please\s+)?search\s+(?:an?|the)\s+(?:sorted\s+)?"
    r"(?:array|list|tree|graph|string)\b[^?\r\n]{0,180}"
    r"\b(?:binary|linear|depth[- ]first|breadth[- ]first)\s+search\b",
    re.I,
)
EXPLICIT_WEB_CUE = re.compile(r"\b(?:web|online|internet|sources?|citations?|references?)\b", re.I)

OFFICE_ROLE = r"(?:prime min(?:i)?ster|chief executive officer|ceo|pm|president|chancellor|governor|mayor)"
ENTITY = r"(?!(?:my|our|your|this|that|a|an)\b)[\w][\w .,&'’/-]{0,90}"
OFFICEHOLDER = re.compile(
    rf"^\s*(?:you know\s+)?(?:who is|who['’]s)\s+(?:the\s+)?(?:current\s+)?(?:"
    rf"{OFFICE_ROLE}\s+(?:of|in|at|for)\s+{ENTITY}|{ENTITY}\s+(?:current\s+)?{OFFICE_ROLE}"
    r")(?:\s+(?:right now|currently|today))?\s*[?!.]?\s*$", re.I,
)
HINGLISH_OFFICEHOLDER = re.compile(
    rf"^\s*{ENTITY}\s+(?:ka|ki|ke)\s+(?:current\s+)?{OFFICE_ROLE}\s+(?:kaun|kon)\s+(?:hai|he|hain)\s*[?!.]?\s*$", re.I,
)
HISTORICAL_QUALIFIER = re.compile(r"\b(?:former|previous|past|in (?:18|19|20)\d{2}|as of (?:18|19|20)\d{2})\b", re.I)
PUBLIC_OWNERSHIP = re.compile(
    r"^\s*(?:who owns|who(?: is|['’]s) (?:the )?(?:current )?owner of) "
    r"(?P<entity>[\w][\w .,&'’()/-]{0,89}?)"
    r"(?: (?:right now|currently|today))?\s*[?!.]?\s*$", re.I,
)
COMPANY_CONTEXT = re.compile(
    r"(?:\b(?:corporation|company|social (?:media|network)|platform|publicly traded|"
    r"incorporated|limited)\b|\b(?:corp|inc|ltd|llc|plc)\.?(?:$|\s))", re.I,
)
PUBLIC_OWNERSHIP_GUIDANCE = (
    "For this ownership question, distinguish the legal owner or parent company described in the sources "
    "from a founder, executive, shareholder, or ultimate beneficial owner. Use the entity identified in "
    "the evidence; if the name is ambiguous, state the interpretation. State only what relevant retrieved "
    "evidence establishes and acknowledge if the current ownership structure is not independently verified. "
    "Do not infer personal ownership from a leadership role or self-assertion."
)


def public_ownership_query(text):
    if not isinstance(text, str) or HISTORICAL_QUALIFIER.search(text) or FOLLOWUP_PRIVATE.search(text):
        return None
    match = PUBLIC_OWNERSHIP.fullmatch(text)
    if match is None:
        return None
    entity = match["entity"].strip()
    if re.match(r"^(?:a|an|this|that|it)\b", entity, re.I):
        return None
    # X is ambiguous without qualification; search the named social-network interpretation only.
    if entity.casefold() in {"x", "twitter", "x (social network)"}:
        return "Who owns X (social network)?"
    if COMPANY_CONTEXT.search(entity) and not re.fullmatch(r"(?:the )?(?:company|corporation|platform|social network|social media)", entity, re.I):
        return " ".join(text.split())
    return None
SMALLTALK_REPLIES = {
    "hi": "Hi! How can I help?", "hey": "Hey! How can I help?", "hello": "Hello! How can I help?",
    "good morning": "Good morning! How can I help?", "good afternoon": "Good afternoon! How can I help?",
    "good evening": "Good evening! How can I help?", "how are you": "I'm here and ready to help. How are you?",
    "how are you doing": "I'm here and ready to help. How are you?",
    "namaste": "Namaste! Batao, kaise help karun?", "namaskar": "Namaskar! Batao, kaise help karun?",
    "kaise ho": "Main help ke liye ready hoon. Tum kaise ho?", "aap kaise hain": "Main help ke liye ready hoon. Aap kaise hain?",
    "kya haal hai": "Main help ke liye ready hoon. Tum batao?",
}
SEARCH_FOLLOWUP = re.compile(
    r"(?:please\s+)?(?:(?:web\s+)?search(?:\s+(?:it|that|online|the web|kar do|karo))?|"
    r"look (?:it|that) up|look up|verify online|check online)(?:\s+please)?", re.I,
)
FOLLOWUP_PRIVATE = re.compile(
    r"\b(?:my|mine|our|ours|your|me|i|mera|meri|mere|mujhe|hamara|hamari|attached|attachment|file|document|observation|image|photo|video|previous|above|private|personal|internal|confidential|patient|medical record|home address|password|secret|credentials?|token|api key)\b", re.I,
)


def smalltalk_reply(text):
    if not isinstance(text, str) or len(text) > 48 or "\n" in text or "\r" in text:
        return None
    value = " ".join(text.casefold().split()).rstrip(" ?!.।")
    return SMALLTALK_REPLIES.get(value)


def is_search_followup(text):
    return isinstance(text, str) and len(text) <= 64 and bool(SEARCH_FOLLOWUP.fullmatch(text.strip().rstrip(" ?!.।")))


def public_lookup_candidate(text):
    if (not isinstance(text, str) or not 1 <= len(text.strip()) <= 200 or "\r" in text or "\n" in text
            or FOLLOWUP_PRIVATE.search(text) or is_search_followup(text) or smalltalk_reply(text)
            or re.search(r"[?!.;]\s+\S", text.strip()) or ";" in text):
        return False
    direct = re.match(r"^\s*(?:who|what|which|where|when|how|search|look up|verify online|please search)\b", text, re.I)
    local_language_public = OFFICEHOLDER.fullmatch(text) or HINGLISH_OFFICEHOLDER.fullmatch(text) or HINGLISH_PUBLIC_PRICE.fullmatch(text) or SPANISH_CURRENT_WEATHER.fullmatch(text)
    explicit_lookup = re.match(r"^\s*(?:please\s+)?(?:search\s+|look up\s+|verify online\s+)", text, re.I)
    public_subject = (OFFICEHOLDER.fullmatch(text) or public_ownership_query(text) or FACTUAL.search(text)
                      or re.search(r"\b(?:latest news|current news|election results)\b", text, re.I))
    return bool((local_language_public or (direct and (explicit_lookup or public_subject))) and plan_query(text)["search"])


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


LOCAL_STATE_QUESTION = re.compile(
    r"^\s*(?:which|what) (?:code|value|name|label|identifier) is current(?: now)?[?!.]"
    r"(?:\s*(?:answer|reply|respond|return) (?:only|with only) [^;\r\n]{1,100})?\s*$", re.I,
)
LOCAL_STATE_UPDATE = re.compile(
    r"\b(?:replace|update|set|change)\b[^.?!\r\n]{0,100}\b(?:code|value|name|label|identifier)\b"
    r"[^.?!\r\n]{0,60}\b(?:with|to)\b", re.I,
)


LOCAL_NAMED_PROJECT = re.compile(
    r"\b(?:fictional|hypothetical|synthetic)\s+(?:[\w-]+\s+){0,4}"
    r"(?:application|app|project|system|scenario)\s+(?:named|called)\s+"
    r"([\w-]{2,64})\b", re.I)
PRIVATE_NAMED_PROJECT = re.compile(
    r"\b(?:(?:internal|private|personal|confidential)\s+(?:[\w-]+\s+){0,4}|"
    r"(?:my|our)\s+(?:[\w-]+\s+){0,4})"
    r"(?:application|app|project|system|scenario)\s+(?:(?:codename|code name|name)\s+)?"
    r"(?:is(?:\s+(?:named|called))?|named|called)\s+"
    r"(?!(?:named|called|the|my|our|internal|private)\b)([\w-]{2,64})\b", re.I)
EXPLICIT_EXTERNAL_LOOKUP = re.compile(
    r"\b(?:search\s+(?:the\s+)?(?:web|internet)|search\s+online|"
    r"look\s+up|verify\s+online|check\s+online|"
    r"cite\s+sources?|(?:give|provide|include)\s+(?:me\s+)?(?:a\s+)?"
    r"(?:sources?|citations?|references?))\b", re.I)


def _named_project_reference(prompt, history, pattern):
    if not isinstance(prompt, str) or not isinstance(history, (list, tuple)):
        return False
    matches = 0
    for row in reversed(history[-16:]):
        if not isinstance(row, dict) or row.get("role") != "user":
            continue
        content = row.get("content")
        if not isinstance(content, str):
            continue
        for match in pattern.finditer(content[:32768]):
            matches += 1
            if matches > 32:
                return True
            if re.search(r"(?<![\w-])" + re.escape(match[1]) + r"(?![\w-])", prompt, re.I):
                return True
    return False


def private_project_reference(prompt, history):
    return _named_project_reference(prompt, history, PRIVATE_NAMED_PROJECT)


def local_project_reference(prompt, history):
    return (private_project_reference(prompt, history)
            or _named_project_reference(prompt, history, LOCAL_NAMED_PROJECT))


def plan_query(user_text, retrieval=None, history=()):
    """Return a plan describing whether search is required."""
    text = user_text if isinstance(user_text, str) else ""
    if smalltalk_reply(text) is not None or private_project_reference(text, history):
        return {"search": False, "fetch": False, "forced": False, "reasons": [], "query": " ".join(text.split())[:200]}
    forced = _force_retrieval(retrieval)
    freshness = bool(FRESHNESS.search(text) or HINGLISH_PUBLIC_PRICE.fullmatch(text)
                     or SPANISH_CURRENT_WEATHER.fullmatch(text))
    explicit = re.match(r"^(?:please )?(?:search (?:the web )?(?:for )?|look up |verify online |find sources for )(.+)", text, re.I)
    if explicit and LOCAL_ALGORITHM_SEARCH.search(text) and not EXPLICIT_WEB_CUE.search(text):
        explicit = None
    if (not forced and not explicit and not EXPLICIT_EXTERNAL_LOOKUP.search(text)
            and local_project_reference(text, history)):
        return {"search": False, "fetch": False, "forced": False, "reasons": [], "query": " ".join(text.split())[:200]}
    ownership_text = explicit[1] if explicit else text
    if PUBLIC_OWNERSHIP.fullmatch(ownership_text) and FOLLOWUP_PRIVATE.search(ownership_text):
        return {"search": False, "fetch": False, "forced": False, "reasons": [], "query": " ".join(text.split())[:200]}
    ownership = public_ownership_query(ownership_text)
    current_officeholder = bool((OFFICEHOLDER.fullmatch(text) or HINGLISH_OFFICEHOLDER.fullmatch(text)) and not HISTORICAL_QUALIFIER.search(text))
    factual = bool(explicit or FACTUAL.search(text) or current_officeholder or ownership)
    local_state = (LOCAL_STATE_QUESTION.fullmatch(text)
                   and any(isinstance(item, dict) and item.get("role") == "user"
                           and LOCAL_STATE_UPDATE.search(str(item.get("content", "")))
                           for item in history[-6:]))
    if local_state and not explicit and not factual and not EXPLICIT_WEB_CUE.search(text):
        freshness = False
    needed = forced or freshness or factual
    reasons = []
    if forced:
        reasons.append("retrieval_forced")
    if freshness:
        reasons.append("freshness")
    if factual:
        reasons.append("factual")
    if ownership:
        reasons.append("public_ownership")
    return {
        "search": needed,
        "fetch": needed,
        "forced": forced,
        "reasons": reasons,
        "query": " ".join((ownership or (explicit[1] if explicit else text)).split())[:200],
    }
