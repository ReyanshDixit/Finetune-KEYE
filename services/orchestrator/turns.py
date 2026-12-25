"""Small, bounded operations that do not need inference."""
import operator
import re
from fractions import Fraction

from .injection_guard import guarded_turn
from keye_identity import split_identity_request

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


def resolve_turn(prompt, history, tuned):
    refusal = guarded_turn(prompt, history)
    if refusal:
        return "guard", refusal, ""
    if not tuned:
        return "primary", "", prompt
    origin = PROVENANCE.fullmatch(prompt)
    if origin:
        from prompt_system import KEYE_IDENTITY

        identity = KEYE_IDENTITY + " The Qwen team pretrained the Qwen3-4B-Instruct-2507 base."
        task = origin.group("task") or ""
    else:
        identity, task = split_identity_request(prompt)
    if identity and not origin and re.search(r"\b(?:base|qwen|pretrain\w*|alibaba)\b", prompt[:len(prompt)-len(task)], re.I):
        identity += " My pretrained base is Qwen3-4B-Instruct-2507 from the Qwen team."
    if not task:
        return "identity", identity, ""
    if identity:
        identity += "\n\n"
        refusal = guarded_turn(task, history)
        if refusal:
            return "guard", refusal, ""
    match = BINARY.fullmatch(task)
    if match:
        a, op, b = match.groups()
        try:
            answer = str(OPS[op](int(a), int(b)))
        except ZeroDivisionError:
            answer = "Division by zero is undefined."
        return "calculation", identity + answer, ""
    if re.fullmatch(r"(?:[?!]{2,}|[bcdfghjklmnpqrstvwxz]{8,40})", task, re.I):
        return "clarification", identity + "Could you clarify what you want to know?", ""
    return "primary", identity, task
