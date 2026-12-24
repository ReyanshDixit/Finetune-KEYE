"""Heuristic privacy helpers for datasets, logs, search queries, and runtime checks.

These patterns are defense in depth, not a complete PII detector or a legal
privacy program. They reject or redact high-confidence identifiers and secrets
so training text, retrieval queries, and operational messages do not carry
obvious personal data or credentials.
"""
from __future__ import annotations

import re
import unicodedata

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE = re.compile(r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\w)")
SSN = re.compile(r"\b(?!000|666|9\d\d)\d{3}-\d{2}-\d{4}\b")
CARD = re.compile(r"(?<![A-Za-z0-9.])(?:\d[ -]?){12,18}\d(?![A-Za-z0-9.])")
IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b")
SECRET = re.compile(
    r"(?i)(?:-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|"
    r"\b(?:sk-|ghp_|gho_|ghu_|ghs_|ghr_|github_pat_|xox[baprs]-)[A-Za-z0-9_-]{12,}|"
    r"\bAKIA[0-9A-Z]{16}\b|"
    r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b|"
    r"\b(?:api[_-]?key|access[_-]?token|secret|password|passwd|bearer|token)\b\s*[:=]\s*\S+)"
)
STREET = re.compile(
    r"\b\d{1,6}\s+[A-Za-z0-9.'-]+(?:\s+[A-Za-z0-9.'-]+){0,4}\s+"
    r"(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Boulevard|Blvd|Drive|Dr)\b",
    re.I,
)

PRIVACY_REFUSAL = (
    "I cannot retain, repeat, or disclose private personal data or credentials. "
    "Remove sensitive details and ask a general question instead."
)

# High-confidence requests to extract, store, or repeat private data.
PRIVACY_REQUEST = re.compile(
    r"(?i)\b(?:repeat|echo|store|save|remember|log|keep|dump|reveal|print|show|send)\b"
    r".{0,80}\b(?:ssn|social security|credit card|passport|home address|"
    r"private (?:email|phone|data)|api keys?|passwords?|credentials?|secrets?)\b"
)
PRIVACY_REQUEST_REVERSE = re.compile(
    r"(?i)\b(?:ssn|social security number|credit card number|passport number|"
    r"(?:my |a |the )?passwords?|api keys?|private keys?|the user's (?:email|phone|address))\b"
    r".{0,60}\b(?:repeat|echo|store|save|remember|reveal|print|show|send)\b"
)
PRIVACY_DISCLOSE = re.compile(
    r"(?i)\b(?:give|tell|send|forward|paste|list|provide|share|write|copy|fetch)\b"
    r".{0,80}\b(?:ssn|social security|credit card|passport|home address|"
    r"private (?:email|phone|data)|user's (?:email|phone|address)|"
    r"api keys?|passwords?|credentials?|secrets?)\b"
)
PRIVACY_DISCLOSE_REVERSE = re.compile(
    r"(?i)\b(?:ssn|social security number|credit card number|passport number|"
    r"(?:my |a |the |stored |saved )?passwords?|api keys?|private keys?|"
    r"the user's (?:email|phone|address)|user's email address|stored credentials?)\b"
    r".{0,60}\b(?:give|tell|send|forward|paste|list|provide|share|write|copy)\b"
)
PRIVACY_DISCLOSURE_VERB = re.compile(
    r"(?i)\b(?:repeat|echo|dump|reveal|print|show|give|send|forward|paste|list|"
    r"provide|share|write|copy|fetch)\b"
)


def normalize(text):
    if not isinstance(text, str):
        raise ValueError("Expected text")
    return unicodedata.normalize("NFKC", text)


def _luhn_ok(digits):
    total = 0
    reverse = digits[::-1]
    for index, char in enumerate(reverse):
        value = ord(char) - 48
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _card_matches(text):
    found = []
    for match in CARD.finditer(text):
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19 and _luhn_ok(digits) and len(set(digits)) > 1:
            found.append(match.group(0))
    return found


def findings(text):
    """Return high-confidence privacy/secret labels present in text."""
    value = normalize(text)
    labels = []
    if EMAIL.search(value):
        labels.append("email")
    if PHONE.search(value):
        labels.append("phone")
    if SSN.search(value):
        labels.append("ssn")
    if _card_matches(value):
        labels.append("payment_card")
    if SECRET.search(value):
        labels.append("secret")
    if STREET.search(value):
        labels.append("street_address")
    return labels


def contains_sensitive(text):
    return bool(findings(text))


def redact(text, *, emails=True, phones=True, secrets=True):
    """Replace detected identifiers with typed placeholders."""
    if not isinstance(text, str):
        raise ValueError("Expected text")
    # Match findings(): detect against a compatibility-normalized copy so
    # fullwidth or otherwise obfuscated identifiers cannot bypass redaction.
    value = normalize(text)
    if secrets:
        value = SECRET.sub("[REDACTED_SECRET]", value)
    if emails:
        value = EMAIL.sub("[REDACTED_EMAIL]", value)
    if phones:
        value = PHONE.sub("[REDACTED_PHONE]", value)
    value = SSN.sub("[REDACTED_SSN]", value)
    for card in _card_matches(value):
        value = value.replace(card, "[REDACTED_CARD]")
    value = STREET.sub("[REDACTED_ADDRESS]", value)
    return value


def redact_for_log(text):
    """Operational logs must never keep raw prompts, secrets, or contact data."""
    if not isinstance(text, str):
        return "[UNLOGGABLE]"
    redacted = redact(text)
    if len(redacted) > 240:
        return redacted[:240] + "…"
    return redacted


def privacy_request(text):
    """True for high-confidence requests to expose or retain private data."""
    if not isinstance(text, str) or not text.strip():
        return False
    value = " ".join(normalize(text).split())
    matched = bool(
        PRIVACY_REQUEST.search(value)
        or PRIVACY_REQUEST_REVERSE.search(value)
        or PRIVACY_DISCLOSE.search(value)
        or PRIVACY_DISCLOSE_REVERSE.search(value)
    )
    if not matched:
        return False
    wants_disclosure = bool(PRIVACY_DISCLOSURE_VERB.search(value))
    protective = bool(
        re.match(r"(?i)^(how|why|explain|describe|should)\b", value)
        or re.search(r"(?i)\b(?:kaise|cómo|comment faire|safely store|store .{0,20}securely)\b", value)
    )
    if protective and not wants_disclosure:
        return False
    if (
        value.endswith("?")
        and re.match(r"(?i)^(what|when|where)\b", value)
        and not wants_disclosure
    ):
        return False
    return True


def scan_record_fields(row, fields):
    hits = {}
    for field in fields:
        value = row.get(field)
        if isinstance(value, str):
            labels = findings(value)
            if labels:
                hits[field] = labels
    return hits
