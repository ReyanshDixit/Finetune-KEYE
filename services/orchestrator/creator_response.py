"""Keep generated creator attribution grounded in the pinned export's facts."""
import re

from prompt_system import KEYE_IDENTITY

_CREATOR_QUESTION = re.compile(
    r"(?:who (?:created|built|made|developed|fine[- ]tuned) you|"
    r"who is your (?:creator|developer)|tell me who (?:created|built) you)", re.I | re.ASCII,
)
_CREATOR = r"Reyansh Dixit"
_ACTION = r"(?:created|built|developed|made) and fine[- ]tuned"
_NAME = r"(?:Keye 0\.1|KEYE V1)"
_VERIFIED_REPLY = re.compile(
    rf"(?:{_CREATOR} {_ACTION} me|I (?:was|am) {_ACTION} by {_CREATOR}|"
    rf"(?:I am|I['’]m) {_NAME}, (?:an? (?:multilingual )?(?:AI )?assistant) {_ACTION} by {_CREATOR}|"
    rf"(?:I am|I['’]m) {_NAME}\. {_CREATOR} {_ACTION} me)\.?", re.I | re.ASCII,
)


def creator_question(text):
    return (isinstance(text, str) and len(text) <= 100 and "\n" not in text and "\r" not in text
            and bool(_CREATOR_QUESTION.fullmatch(" ".join(text.split()).rstrip(" ?!."))))


def verified_creator_text(text, display_name):
    """Return safe generated wording and its verification status, or a fact-only fallback."""
    if isinstance(text, str) and len(text) <= 200 and _VERIFIED_REPLY.fullmatch(text.strip()):
        return re.sub(_NAME, lambda _: display_name, text.strip(), flags=re.I | re.ASCII), True
    return KEYE_IDENTITY.replace("KEYE V1", display_name), False
