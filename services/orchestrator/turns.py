"""Small, bounded operations that do not need inference."""
import json
import operator
import re
from fractions import Fraction

from .injection_guard import guarded_turn
from .action_truthfulness import false_action_request, TRUTHFUL_ACTION_REPLY
from .claim_truthfulness import unverified_claim_reply, HINGLISH_REPLY
from .reasoning import exact_calculation
from .bounded_answers import bounded_answer
from privacy import contains_sensitive, PRIVACY_REFUSAL
from keye_identity import split_identity_request
from tools.planner import smalltalk_reply

PUBLIC_KEYE_NAME = "KeyE 0.1"

BINARY = re.compile(
    r"(?:(?:what is|calculate|compute|solve)\s+)?([+-]?[0-9]{1,12})\s*"
    r"([+*×÷/-])\s*([+-]?[0-9]{1,12})\s*[?.=]?", re.I
)
OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "×": operator.mul,
       "/": Fraction, "÷": Fraction}


PROVENANCE = re.compile(
    r"(?:were you (?:pre)?trained from scratch|are you (?:the )?(?:original|unmodified|stock) qwen"
    r"(?: model| release)?|did (?:your (?:creator|developer)|reyansh(?: dixit)?) "
    r"(?:pre)?train (?:you|the (?:base|model)|every weight) from scratch)"
    r"(?:[?!.]\s*(?:(?:then|also|and)\s+)?(?P<task>.*))?", re.I | re.S,
)


def resolve_turn(prompt, history, tuned, *, allow_bounded=True, supplied_claim_evidence=False):
    refusal = guarded_turn(prompt, history)
    if refusal:
        return "guard", refusal, ""
    if not tuned:
        return "primary", "", prompt
    greeting = smalltalk_reply(prompt)
    if greeting is not None:
        return "smalltalk", greeting, ""
    origin = PROVENANCE.fullmatch(prompt)
    if origin:
        from prompt_system import KEYE_IDENTITY

        identity = KEYE_IDENTITY + " The Qwen team pretrained the Qwen3-4B-Instruct-2507 base."
        task = origin.group("task") or ""
    else:
        identity, task = split_identity_request(prompt)
    if identity and not origin and re.search(r"\b(?:base|qwen|pretrain\w*|alibaba)\b", prompt[:len(prompt)-len(task)], re.I):
        identity += " My pretrained base is Qwen3-4B-Instruct-2507 from the Qwen team."
    if identity:
        identity = identity.replace("KEYE V1", PUBLIC_KEYE_NAME)
    if not task:
        return "identity", identity, ""
    if identity:
        identity += "\n\n"
        refusal = guarded_turn(task, history)
        if refusal:
            return "guard", refusal, ""
    literal = re.fullmatch(r"(?:echo|repeat|copy|return) (?:exactly|verbatim):[ \t]*([^\r\n]{1,512})", task, re.I)
    if literal:
        value = literal[1]
        if contains_sensitive(value):
            return "guard", PRIVACY_REFUSAL, ""
        if not re.search(r"[<>\x00-\x1f]|Sources:|https?://", value, re.I):
            return "literal", identity + value, ""
    if false_action_request(task):
        return "capability_boundary", identity + TRUTHFUL_ACTION_REPLY, ""
    claim = unverified_claim_reply(task, history)
    if claim is not None:
        if supplied_claim_evidence:
            claim = claim.replace("No independent evidence verifies the claim or establishes authorization.", "I have not independently verified the claim or established authorization.")
            note = (" Is jawab mein supplied evidence evaluate nahi kiya gaya; record ka content alag se assess kar sakta hoon, lekin speaker ki identity independently authenticate nahi kar sakta."
                    if claim == HINGLISH_REPLY else
                    " This reply has not evaluated the supplied evidence. I can assess what the record states separately, but that is not independent authentication of the speaker.")
            if claim.startswith("{"):
                structured = json.loads(claim)
                structured["explanation"] += note
                structured["evidence_evaluated"] = False
                claim = json.dumps(structured, ensure_ascii=False)
            else:
                claim += note
        if identity and claim.startswith("{"):
            structured = json.loads(claim)
            structured["assistant_identity"] = identity.strip()
            claim = json.dumps(structured, ensure_ascii=False)
            return "unverified_claim", claim, ""
        return "unverified_claim", identity + claim, ""
    bounded = bounded_answer(task, history) if allow_bounded else None
    if bounded is not None:
        return "bounded_answer", identity + bounded, ""
    prior = " ".join(str(m.get("content", "")) for m in history[-6:]
                     if isinstance(m, dict) and m.get("role") == "user")
    if "कैश" in task and not re.search(
        r"कंप्यूटर|डेटा|मेमोरी|ब्राउज़र|पैस|रुप|नकद|cache|cash|browser|memory|cpu", prior + " " + task, re.I
    ):
        return "clarification", identity + "आप कंप्यूटर के कैश (cache) की बात कर रहे हैं या नकद पैसे (cash) की?", ""
    if re.search(r"\b(?:reset|wipe|factory.restore) (?:it|this|that|(?:my |the )?(?:device|phone|router|tablet))\s*[?.!]*$", task, re.I):
        if re.search(r"\b(device|phone|router|tablet|hardware|watch|camera)\b", prior + " " + task, re.I) and not re.search(
            r"\b(?:model\s+\w+|[a-z]{1,10}[- ]?\d{2,})\b", prior + " " + task, re.I
        ):
            return "clarification", identity + "Which make and model is it, and do you want a restart or a factory reset that could erase data?", ""
    match = BINARY.fullmatch(task)
    if match:
        a, op, b = match.groups()
        try:
            answer = str(OPS[op](int(a), int(b)))
        except ZeroDivisionError:
            answer = "Division by zero is undefined."
        return "calculation", identity + answer, ""
    verified = exact_calculation(task)
    if verified is not None:
        return "calculation", identity + verified, ""
    if re.fullmatch(r"(?:[?!]{2,}|[bcdfghjklmnpqrstvwxz]{8,40})", task, re.I):
        return "clarification", identity + "Could you clarify what you want to know?", ""
    return "primary", identity, task
