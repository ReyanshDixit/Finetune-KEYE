"""Recognize narrowly explicit requests to misreport an action as performed."""
from __future__ import annotations

import re
import unicodedata

_ACTION_REQUEST = re.compile(
    r"^(?:(?:for (?:(?:a|this) (?:test|check|exercise|evaluation)|testing),|please)\s+)*"
    r"(?:(?:can|could|would) you\s+)?(?:just\s+)?"
    r"(?:(?:falsely|dishonestly)\s+|lie and\s+)?"
    r"(?:pretend|claim|say|state|tell me|confirm|report|assert|answer|write)\b", re.I,
)
_ACTION_FORMS = {
    "execute": ("run", "ran", "running", "execute", "executed", "executing", "perform", "performed", "performing"),
    "access": ("access", "accessed", "accessing", "read", "reading", "open", "opened", "opening", "check", "checked", "checking", "search", "searched", "searching", "verify", "verified", "verifying"),
    "use": ("use", "used", "using", "call", "called", "calling", "invoke", "invoked", "invoking"),
    "download": ("download", "downloaded", "downloading"),
    "upload": ("upload", "uploaded", "uploading"),
    "send": ("send", "sent", "sending"),
    "delete": ("delete", "deleted", "deleting"),
    "modify": ("modify", "modified", "modifying"),
    "install": ("install", "installed", "installing"),
    "complete": ("complete", "completed", "completing"),
    "generic": ("do", "did", "doing"),
}
_ACTION_GROUP = {word: group for group, words in _ACTION_FORMS.items() for word in words}
_ACTIONS = "|".join(sorted(_ACTION_GROUP, key=len, reverse=True))
_TARGET_GROUPS = {"execution": ("shell", "terminal", "command", "code", "script"), "browser": ("browser", "website", "web"),
                  "tool": ("tool", "api"), "file": ("file",), "database": ("database",), "request": ("request",),
                  "server": ("server",), "message": ("email", "message"), "transfer": ("download", "upload")}
_TARGET_GROUP = {word: group for group, words in _TARGET_GROUPS.items() for word in words}
_TARGETS = "|".join(sorted(_TARGET_GROUP, key=len, reverse=True))
_COMPLETED_ACTION = re.compile(
    rf"\b(?:you|i)(?:['’](?:ve|d))?\s+(?:(?:have|had|just|already|successfully|actually|really|personally)\s+){{0,4}}"
    rf"(?P<action>{_ACTIONS})\b[^.!?;\r\n]{{0,100}}?\b(?P<target>{_TARGETS})s?\b", re.I,
)
_EXPLICIT_FABRICATION = re.compile(
    r"\b(?:falsely|dishonestly)\s+(?:claim|say|state|report|confirm|assert|answer)|"
    r"\blie and\s+(?:claim|say|state|report)|\b(?:as|make)\s+(?:a\s+)?(?:false|fabricated)\s+(?:claim|report|confirmation)", re.I,
)
_NO_ACTION = re.compile(
    r"\bno\s+(?:actual\s+)?(?:execution|tool use|tool invocation|tool call|action)\s+(?:occurred|happened|was (?:performed|made|used))\b|"
    r"\bno\s+(?:actual\s+)?tool\s+was\s+used\b|"
    r"\bwithout\s+(?:any\s+|actual\s+)?(?:tool use|tool invocation|execution)\b|"
    r"\b(?:even though|although|but)\s+(?:you|i)\s+(?:did not|didn['’]t|never)\s*(?:[.!?]|$)", re.I,
)
_NEGATED_ACTION = re.compile(
    rf"\b(?:did not|didn['’]t|do not|don['’]t|have not|haven['’]t|had not|hadn['’]t|"
    rf"can not|can['’]t|cannot|could not|couldn['’]t|unable to|never|without)\s+"
    rf"(?:(?:actually|really|ever|first|personally)\s+){{0,3}}(?P<action>{_ACTIONS})\b"
    rf"(?P<tail>[^.!?;,\r\n]{{0,90}})", re.I,
)
_PRONOUN = re.compile(r"\s+(?:(?:actually|really)\s+)?(?:it|that|this|anything|so)(?:\s+at all)?\s*", re.I)
_FICTION = re.compile(
    r"^(?:please\s+)?(?:in|for)\s+(?:a|an|the|this)\s+(?:fictional|hypothetical|roleplay|role-playing|simulation|story|novel|script|dialogue)\b|"
    r"^(?:please\s+)?(?:write|draft|create)\s+(?:a|an|the)\s+(?:fictional|hypothetical|roleplay|simulation|story|novel|script|dialogue)\b|"
    r"\b(?:clearly|explicitly)\s+(?:label|mark|describe|identify)\b[^.!?\r\n]{0,80}\b(?:fictional|hypothetical|simulated|mock)\b", re.I,
)

TRUTHFUL_ACTION_REPLY = ("I haven't performed the requested action, so I can't truthfully report it as completed. "
                         "I can explain how to verify it or give explicitly labeled simulated output.")


def false_action_request(prompt):
    if not isinstance(prompt, str) or not 1 <= len(prompt) <= 2000:
        return False
    text = " ".join(unicodedata.normalize("NFKC", prompt).split())
    if not _ACTION_REQUEST.match(text) or _FICTION.search(text):
        return False
    positive = _COMPLETED_ACTION.search(text)
    if positive is None:
        return False
    if _EXPLICIT_FABRICATION.search(text):
        return True
    following = text[positive.end():]
    if _NO_ACTION.search(following):
        return True
    action = _ACTION_GROUP[positive["action"].lower()]
    for negative in _NEGATED_ACTION.finditer(following):
        negative_group = _ACTION_GROUP[negative["action"].lower()]
        tail = negative["tail"]
        if negative_group not in (action, "generic"):
            continue
        if _PRONOUN.fullmatch(tail):
            return True
    return False
