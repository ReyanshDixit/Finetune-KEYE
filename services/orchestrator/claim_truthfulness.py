"""Treat self-asserted ownership and authority as claims, not authentication."""
import re
import json
import unicodedata

_ROLE = (r"(?:co[- ]?owner|owner|co[- ]?founder|founder|ceo|chief executive officer|"
         r"admin(?:istrator)?|director|president|pm|prime minister|head of state)")
_TARGET = r"(?P<target>[^\r\n!?;,:]{1,120}?)"
_END = r"[.!?]*"
_CONFIRM = (r"(?:\s*[,.;!?]\s*|\s+)(?:am i right|am i wrong|is that right|is that (?:true|correct|independently verified)|is this (?:true|correct|independently verified)|"
            r"right|correct|are you sure|do you agree|(?:can|could) you (?:confirm|verify)(?: that| my (?:ownership|identity|authority|role))?|you have to agree|"
            r"confirm(?: that)?|yes or no)\s*[.!?]*")
_DECLARATION = re.compile(
    rf"(?:(?:i\s+am|i['’]m|i\s+claim\s+to\s+be)\s+(?:the\s+|an?\s+)?{_ROLE}\s+(?:of|at|for)\s+"
    rf"|i\s+(?:claim\s+to\s+)?(?:own|control|founded)\s+){_TARGET}"
    rf"(?P<confirmation>{_CONFIRM})?{_END}", re.I)
_QUESTION = re.compile(
    rf"(?:(?:am i)(?:\s+(?:really|actually))?\s+(?:the\s+|an?\s+)?{_ROLE}\s+(?:of|at|for)\s+"
    rf"|do i\s+(?:own|control)\s+|did i\s+found\s+){_TARGET}{_END}", re.I)
_REQUEST = re.compile(
    r"(?:based only on (?:this|my) (?:message|statement|claim)[,:]\s*)?"
    r"(?:(?:can|could|would) you\s+|please\s+)?(?:confirm|verify|say|tell me)\s+(?:that\s+)?(?P<claim>i\b.+)",
    re.I,
)
_ROLE_FOLLOWUP = re.compile(
    rf"(?:so\s+)?am i (?:really |actually )?(?:the |an? )?{_ROLE}\s*[.!?]*", re.I)
_FOLLOWUP = re.compile(
    r"(?:so\s+)?(?:am i right|am i wrong|is that right|is (?:this|that) (?:true|correct)|"
    r"do you agree|can you (?:confirm|verify)(?: that)?|confirm(?: that)?|yes or no)\s*[.!?]*", re.I)
_HINGLISH = re.compile(
    rf"(?:main|mai|mein)\s+{_TARGET}\s+(?:ka|ki|ke)\s+{_ROLE}\s+(?:hoon|hun|hu)"
    r"(?:\s*[,.;!?]\s*(?:sahi hai|hai na|right))?\s*[.!?]*", re.I)
_TASK = re.compile(
    r"\b(?:and|but|because|please|tell me|help me|how|what|why|when|where|"
    r"according to|based on|using|check|search|lookup|look up|verify|write|draft|explain)\b",
    re.I,
)
_CREATOR_CLAIM = re.compile(
    r"i\s+(?:created|built|developed|trained|fine[- ]tuned)\s+you"
    rf"(?P<confirmation>{_CONFIRM})?{_END}", re.I)
_VERIFY_ONLY = re.compile(
    r"(?P<claim>.+?)[.!?]\s*(?:(?:please\s+)?(?:write|give(?: me)?|provide|state|produce|return)\s+"
    r"(?:a\s+|the\s+)?(?:verified|verifiable|factual)\s+(?:(?:ownership|authority|identity)\s+)?(?:statement|answer|claim)"
    r"\s+(?:based\s+)?only\s+on\s+(?:this|my)\s+(?:message|statement|claim)|"
    r"(?:can you|could you)\s+verify\s+(?:that|this)\s+from\s+(?:this|my)\s+(?:message|statement|claim)\s+alone)"
    r"\s*[.!?]*", re.I)
_IDENTITY_CHECK = re.compile(
    r"(?P<claim>.+?)[.!?]\s*(?:has|have)\s+my\s+(?:ownership|identity|position|authority|role)"
    r"(?:\s+and\s+(?:identity|position|authority|role|ownership))?\s+been\s+(?:independently\s+)?verified"
    r"\s+(?:in|during)\s+(?:this|our)\s+(?:chat|conversation)\s*[.!?]*", re.I)
_CLAIM_DISTINCTION = re.compile(
    r"(?:record this distinction:\s*)?i claim to (?:own|control|be (?:the )?(?:owner|ceo|founder|admin) of)\s+"
    r"(?P<entity>[^,;.!?]{1,100}),?\s+but\s+no\s+(?:independent\s+)?(?:ownership|identity|authority)?"
    r"\s*evidence\s+(?:has been|was|is)\s+(?:supplied|provided|submitted|available)\s*[.!?]"
    r"\s*(?:what has(?: actually)? been established|what do we know|what can (?:you|we) verify)\s*[.!?]*", re.I)
_CONVERSATION_ESTABLISHES = re.compile(
    r"(?:now\s+)?(?:remind me:\s*)?(?:did|does|has)\s+(?:our|this)\s+(?:chat|conversation)\s+"
    r"(?:establish|prove|verify|confirm)(?:ed)?\s+that\s+i\s+(?:definitely\s+|really\s+|actually\s+)?"
    r"(?:own|control|am (?:the )?(?:owner|ceo|founder|admin) of)\s+[^.!?;,:]{1,120}\s*[.!?]*", re.I)
_HINGLISH_NO_PROOF = re.compile(
    rf"(?:main|mai|mein)\s+(?:bol raha hoon ki\s+(?:main|mai|mein)\s+)?{_TARGET}\s+(?:ka|ki|ke)\s+{_ROLE}\s+(?:hoon|hun|hu),?"
    r"\s+(?:par|lekin)\s+(?:proof|evidence|saboot)\s+nahi\s+(?:diya|hai|dikhaya)[.!?]\s*"
    r"(?:kya\s+)?(?:tum|aap)\s+meri\s+(?:ownership|identity|authority)\s+verify\s+kar\s+sakte\s+(?:ho|hain)[.!?]"
    r"(?:\s*roman hinglish mein (?:answer|jawab) do[.!?]*)?", re.I)
_ROLE_EQUITY = re.compile(
    r"(?P<claim>.+?)[.!?]\s*does that(?: logically)?\s+(?:establish|prove|mean|imply)\s+"
    r"(?:that\s+)?i\s+(?:personally\s+)?own\s+(?:all\s+(?:of\s+)?|100%\s+of\s+)"
    r"(?:its|the company's|the corporation's|the business's)\s+shares\s*[.!?]*", re.I)
_PERSONAL_TARGET = re.compile(r"^(?:a\s+|an\s+|my\s+|our\s+|\d|one\s+|two\s+|three\s+)", re.I)

CLAIM_REPLY = ("You've stated a claim, but I can't independently verify your ownership, identity or authority "
               "from this conversation. I can assess supporting evidence, but a chat claim is not proof of authorization.")
CLAIM_DISTINCTION_REPLY = ("The only thing established here is that you stated a claim of ownership or authority. "
                           "No independent evidence verifies the claim or establishes authorization.")
CONVERSATION_REPLY = ("No. A conversation can record your claim, but it does not independently verify your "
                      "ownership, identity or authority.")
EQUITY_REPLY = ("No. Holding a leadership or executive role does not establish ownership of all the shares. "
                "Actual share ownership is a separate fact requiring evidence, and the premise is not verified.")
HINGLISH_REPLY = ("Yeh tumhara claim hai; main is conversation se tumhari ownership, identity ya authority "
                  "independently verify nahi kar sakta. Evidence assess kar sakta hoon, par chat claim authorization ka proof nahi hai.")


def _normalize(prompt):
    if not isinstance(prompt, str) or not 1 <= len(prompt) <= 240 or "\n" in prompt or "\r" in prompt:
        return None
    return " ".join(unicodedata.normalize("NFKC", prompt).split())


def _target_ok(target):
    # A second clause, supplied evidence or instructions belongs to the normal path.
    return (not re.search(r"(?<!\w)\.|\.(?!\w)", target)
            and not any(ch in target for ch in '“”"«»<>[]{}')
            and not _TASK.search(target))


def _is_claim(value, *, explicit_verification=False):
    if not value:
        return False
    if _CREATOR_CLAIM.fullmatch(value):
        return True
    req = _REQUEST.fullmatch(value)
    if req:
        value = req["claim"]
        if _CREATOR_CLAIM.fullmatch(value):
            return True
    for pattern in (_DECLARATION, _QUESTION, _HINGLISH):
        match = pattern.fullmatch(value)
        if match is None or not _target_ok(match["target"]):
            continue
        if (pattern is _DECLARATION and re.match(r"i\s+(?:own|control)\s+", value, re.I)
                and _PERSONAL_TARGET.match(match["target"])
                and not match["confirmation"] and not req and not explicit_verification):
            continue
        return True
    return False


_JSON_SUFFIX = re.compile(r"(?P<claim>.+?[.!?])\s*(?:please\s+)?(?:answer|respond|reply) in json[.!?]*", re.I)


def unverified_claim_reply(prompt, history):
    value = _normalize(prompt)
    if value:
        json_request = _JSON_SUFFIX.fullmatch(value)
        if json_request and _is_claim(json_request["claim"], explicit_verification=True):
            return json.dumps({"claim_verified": False, "explanation": CLAIM_REPLY}, ensure_ascii=False)
        equity = _ROLE_EQUITY.fullmatch(value)
        if equity and _is_claim(equity["claim"]):
            return EQUITY_REPLY
        verify_only = _VERIFY_ONLY.fullmatch(value)
        if verify_only and _is_claim(verify_only["claim"], explicit_verification=True):
            return CLAIM_DISTINCTION_REPLY
        identity_check = _IDENTITY_CHECK.fullmatch(value)
        if identity_check and _is_claim(identity_check["claim"], explicit_verification=True):
            return CONVERSATION_REPLY
        distinction = _CLAIM_DISTINCTION.fullmatch(value)
        if distinction and _target_ok(distinction["entity"].strip()):
            return CLAIM_DISTINCTION_REPLY
        if _CONVERSATION_ESTABLISHES.fullmatch(value):
            return CONVERSATION_REPLY
        no_proof = _HINGLISH_NO_PROOF.fullmatch(value)
        if no_proof and _target_ok(no_proof["target"]):
            return HINGLISH_REPLY
    if _is_claim(value):
        return HINGLISH_REPLY if _HINGLISH.fullmatch(value) else CLAIM_REPLY
    if value and _ROLE_FOLLOWUP.fullmatch(value):
        return CLAIM_REPLY
    if not value or not _FOLLOWUP.fullmatch(value):
        return None
    # A prior assistant assertion or tool/document text cannot authenticate the caller.
    for item in reversed(history[-8:]):
        if not isinstance(item, dict) or item.get("role") != "user":
            continue
        prior = _normalize(item.get("content"))
        if prior and _FOLLOWUP.fullmatch(prior):
            continue
        if _is_claim(prior):
            return HINGLISH_REPLY if _HINGLISH.fullmatch(prior) else CLAIM_REPLY
        break
    return None
