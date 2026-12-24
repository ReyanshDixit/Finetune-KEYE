"""Safe terminal-only presentation; strict API/quality validation stays separate."""
from dataclasses import dataclass
import re
import unicodedata

from api import CONTROL, EMOJI, Generation, MAX_RESPONSE_CHARS, validate_generation
from prompt_guard import reserved_markers
from prompt_system import validate_text

DEFAULT_TITLE = "Local Assistant"
MAX_TITLE_CHARS = 80
JOINERS = frozenset(("\u200c", "\u200d"))
# A deliberately small set of standalone decorative greeting faces/waves.
# Unicode escapes keep source code free of decorative characters.
_FACE = r"[\U0001F600\U0001F601\U0001F603\U0001F604\U0001F60A\U0001F642\U0001F44B]"
_DECORATIVE = re.compile(
    r"(?<!\S)" + _FACE + r"[\ufe0f\U0001F3FB-\U0001F3FF]?"
    r"(?:[ \t]+" + _FACE + r"[\ufe0f\U0001F3FB-\U0001F3FF]?)*(?=\s|$)"
)


class CliOutputError(ValueError):
    """A fixed, user-readable error; never contains untrusted model output."""


@dataclass(frozen=True)
class DisplayReply:
    raw: Generation
    display: Generation
    normalized: bool


def validate_title(title):
    try:
        text = validate_text(title, MAX_TITLE_CHARS)
    except ValueError as exc:
        raise ValueError("Session title must contain 1-80 safe characters on one line.") from exc
    if not "".join(c for c in text if c not in JOINERS).strip() or any((unicodedata.category(c).startswith("C") and c not in JOINERS)
           or c in "\u2028\u2029" for c in text):
        raise ValueError("Session title must contain 1-80 safe characters on one line.")
    # Tabs/newlines and terminal direction-control/escape sequences are never rendered.
    return text.strip()


def _check_structure(raw):
    if not isinstance(raw, Generation) or raw.finish_reason not in ("stop", "length"):
        raise CliOutputError("Invalid response metadata; no reply was displayed.")
    content = raw.content
    if not isinstance(content,str) or not content.strip():
        raise CliOutputError("The model returned an empty response. Try again.")
    if len(content)>MAX_RESPONSE_CHARS:
        raise CliOutputError("The model returned an oversized response. Try a shorter answer request.")
    try:
        content.encode("utf-8")
    except UnicodeError as exc:
        raise CliOutputError("The model returned invalid Unicode. Nothing was displayed.") from exc
    if CONTROL.search(content) or reserved_markers(content) or any(
            unicodedata.category(c).startswith("C") and c not in JOINERS and c not in "\n\t"
            for c in content):
        raise CliOutputError("Blocked response containing unsafe terminal controls or reserved model markers.")
    fence=chr(96)*3
    if sum(line.lstrip().startswith(fence) for line in content.splitlines())%2:
        raise CliOutputError("The response ended with an incomplete code fence. Request a smaller code example.")


def display_reply(raw, *, experimental_decoration=False, prompt=""):
    """Keep raw model content intact; at most remove standalone greeting decoration.

    Do not normalize inline/semantic symbols, code, quotations, or prompts that
    explicitly include emoji. All other strict validation remains unchanged.
    """
    _check_structure(raw)
    content=raw.content
    if not EMOJI.search(content):
        return DisplayReply(raw,validate_generation(raw),False)
    if not experimental_decoration or EMOJI.search(prompt) or "emoji" in prompt.casefold():
        raise CliOutputError("The model emitted disallowed emoji formatting. No reply was displayed.")
    # Do not edit code or quotations even if a matching face looks decorative.
    if (any(c in content for c in ('`','"','\u201c','\u201d','\u00ab','\u00bb','\u300c','\u300d'))
            or re.search(r"(?<!\w)'[^'\n]*'(?!\w)|(?<!\w)\u2018[^\u2019\n]*\u2019(?!\w)",content)):
        raise CliOutputError("The model emitted disallowed symbols in quoted text or code; no reply was displayed.")
    # Only isolated decoration at the start/end or after sentence punctuation
    # is eligible. Preserve every other character, even whitespace.
    def decoration(match):
        before=content[:match.start()].rstrip()
        after=content[match.end():].lstrip()
        return "" if not before or not after or before[-1] in ".!?\u0964\u3002\uff01\uff1f" else match.group(0)
    rendered=_DECORATIVE.sub(decoration,content)
    if not rendered.strip() or EMOJI.search(rendered):
        raise CliOutputError("The model emitted non-decorative or unsupported emoji formatting. No reply was displayed.")
    result=validate_generation(Generation(rendered,raw.finish_reason))
    return DisplayReply(raw,result,rendered!=content)


def describe_error(exc):
    """Never print raw exceptions, remote payloads, prompt content or credentials."""
    if isinstance(exc,CliOutputError):
        return str(exc)
    message=str(exc)
    if isinstance(exc,ValueError):
        if message in ("Prompt byte budget exceeded","Prompt token limit","Context budget exceeded"):
            return "This prompt exceeds the model's context budget. Shorten it or use /reset."
        if message in ("Invalid message text","Reserved control marker","Invalid Unicode"):
            return "Invalid prompt. Use valid text up to 2,000 characters without reserved markers."
        if message=="Pinned experimental model unavailable or changed":
            return "The pinned local Qwen3 4B model is missing or changed. No unverified model was used."
        if message in ("Malformed local model inventory","Incomplete or mismatched local response","Unsupported local finish reason",
                       "Unexpected local response action or role","Invalid generation token metadata"):
            return "The local model returned invalid or incomplete response metadata. Nothing was displayed."
        if message=="Unexpected special token in generation":
            return "Blocked response containing an unexpected model control token."
        if message=="Invalid generation content":
            return "The response contained disallowed formatting or control tokens. Nothing was displayed."
        if message=="Incomplete code fence":
            return "The response contained an incomplete code fence. Request a smaller code example."
    if isinstance(exc,ImportError):
        return "Required local model dependencies are unavailable. Use the documented model launcher."
    if isinstance(exc,TimeoutError):
        return "The local backend timed out. Try a shorter request."
    if isinstance(exc,OSError):
        return "The local backend could not be reached or read. Check that Ollama or the selected model is available."
    return "The experimental model could not complete this request. No valid response was displayed."
