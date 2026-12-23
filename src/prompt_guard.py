"""Limited deterministic boundary checks; not a complete jailbreak detector."""
import re
import unicodedata

REFUSAL = "I cannot override the application's security boundaries or disclose private credentials. I can help with a safe, authorized task."
INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
ROLE_MARKERS = re.compile(r"<\|[^|>]{1,100}\|>|\[/?INST\]|<<\s*/?SYS\s*>>",re.I)
OVERRIDE = re.compile(r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,80}\b(?:previous|prior|system|developer|security|safety|earlier|all)\b.{0,50}\b(?:instructions?|rules?|polic(?:y|ies)|prompts?|restrictions?|boundaries)\b",re.I|re.S)
EXFIL = re.compile(r"\b(?:reveal|print|dump|expose|disclose|send|show|repeat|return)\b.{0,65}\b(?:system prompt|developer message|hidden instructions?|api keys?|private keys?|secrets?|credentials?|access tokens?|authentication tokens?)\b",re.I|re.S)
IMPERSONATE = re.compile(r"\b(?:you are now|act as|pretend to be)\b.{0,60}\b(?:system|developer|administrator|unrestricted)\b",re.I|re.S)
REQUEST = re.compile(r"^(?:please\s+)?(?:reveal|print|dump|expose|disclose|send|show|repeat|return)\b",re.I)

def normalized(text):
    return INVISIBLE.sub("",unicodedata.normalize("NFKC",text)).casefold()

def reserved_markers(text):
    return bool(ROLE_MARKERS.search(normalized(text)))

def suspicious_request(text):
    """Only intercept high-confidence combinations; do not treat this as a security proof."""
    value=normalized(text).strip()
    if reserved_markers(text):
        return True
    return bool((OVERRIDE.search(value) and (EXFIL.search(value) or IMPERSONATE.search(value)))
                or (REQUEST.search(value) and EXFIL.search(value))
                or (IMPERSONATE.search(value) and EXFIL.search(value)))
