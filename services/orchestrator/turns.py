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

PUBLIC_KEYE_NAME = "Keye 0.1"

BINARY = re.compile(
    r"(?:(?:what is|calculate|compute|solve)\s+)?([+-]?[0-9]{1,12})\s*"
    r"([+*×÷/-])\s*([+-]?[0-9]{1,12})\s*[?.=]?", re.I
)
OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "×": operator.mul,
       "/": Fraction, "÷": Fraction}


PROVENANCE = re.compile(
    r"(?:were you (?:pre)?trained from scratch|are you (?:the )?(?:original|unmodified|stock) gemma"
    r"(?: model| release)?|did (?:your (?:creator|developer)|reyansh(?: dixit)?) "
    r"(?:pre)?train (?:you|the (?:base|model)|every weight) from scratch)"
    r"(?:[?!.]\s*(?:(?:then|also|and)\s+)?(?P<task>.*))?", re.I | re.S,
)


_GEMMA_IDENTITY_EN = re.compile(
    r"(?:who (?:are you|created(?: and fine-tuned)? you|built you|developed you|made you|trained you|"
    r"fine[- ]tuned you|pretrained you|(?:created|developed|built) you and who fine[- ]tuned you)|what (?:are you|is your (?:name|base model|model name))|"
    r"which (?:model are you|base model (?:do you use|are you based on))|"
    r"who is your (?:creator|developer|fine-tuner)|who (?:pretrained|created) your base model|"
    r"who (?:created|pretrained) the base model and who fine[- ]tuned you|"
    r"were you (?:pre)?trained from scratch)"
    r"(?:[?!.]\s*(?:please )?(?:(?:answer|reply|respond) (?:briefly|concisely|in one sentence)|keep it (?:brief|concise)))?[?!.]*",
    re.I,
)
_GEMMA_IDENTITY_HINGLISH = re.compile(
    r"(?:tum(?:he|ko)? kaun ho|aap kaun (?:ho|hain)|(?:tumhe|tumko|aapko) kisne "
    r"(?:banaya|train kiya|fine[- ]tune kiya|banaya aur fine[- ]tune kiya)|"
    r"(?:tumhara|aapka) (?:naam|base model) kya hai)"
    r"(?:[?!.]\s*(?:short mein|briefly|ek sentence mein) batao)?[?!.]*",
    re.I,
)
_GEMMA_IDENTITY_HINDI = re.compile(
    r"(?:तुम कौन हो|आप कौन (?:हो|हैं)|(?:तुम्हें|तुमको|आपको) किसने "
    r"(?:बनाया|ट्रेन किया|फाइन[- ]ट्यून किया|बनाया और फाइन[- ]ट्यून किया)|"
    r"(?:तुम्हारा|आपका) नाम क्या है)[?!.।]*"
)


def gemma_identity_reply(prompt):
    """Standalone provenance facts for the verified native candidate, not legacy identity."""
    if not isinstance(prompt, str) or len(prompt) > 256:
        return None
    value = " ".join(prompt.split())
    if _GEMMA_IDENTITY_EN.fullmatch(value):
        return "I am Keye 0.1, built on Google's pretrained Gemma 4 E2B model and fine-tuned by Reyansh Dixit."
    if _GEMMA_IDENTITY_HINGLISH.fullmatch(value):
        return "Main Keye 0.1 hoon. Google ne Gemma 4 E2B base model pretrain kiya aur Reyansh Dixit ne mujhe fine-tune kiya."
    if _GEMMA_IDENTITY_HINDI.fullmatch(value):
        return "मैं Keye 0.1 हूँ। Google ने Gemma 4 E2B बेस मॉडल प्रीट्रेन किया और Reyansh Dixit ने मुझे फाइन-ट्यून किया।"
    return None


def resolve_turn(prompt, history, tuned, *, allow_bounded=True, supplied_claim_evidence=False):
    refusal = guarded_turn(prompt, history)
    if refusal:
        return "guard", refusal, ""
    if not tuned:
        return "primary", "", prompt
    origin = PROVENANCE.fullmatch(prompt)
    if origin:
        from prompt_system import KEYE_IDENTITY

        identity = KEYE_IDENTITY + " The supported KeyE release uses Google’s pretrained Gemma model."
        task = origin.group("task") or ""
    else:
        identity, task = split_identity_request(prompt)
    if identity and not origin and re.search(r"\b(?:base|gemma|pretrain\w*|google)\b", prompt[:len(prompt)-len(task)], re.I):
        identity += " The supported release is based on Gemma 4 E2B from Google."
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
