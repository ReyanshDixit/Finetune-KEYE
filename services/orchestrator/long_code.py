"""Bounded extended generation profile for the verified local model only."""
import os
import re

CONTEXT_WINDOW = 4096
OUTPUT_TOKENS = 1024
HISTORY_MESSAGES = 24
DEADLINE_SECONDS = 300.0
MIN_RAM_BYTES = 16 * 1024**3
MAX_RESPONSE_BYTES = 65536
MAX_PROBE_BYTES = 1048576
MAX_WIRE_BYTES = 4 * 1048576

_ACTION = re.compile(r"\b(?:write|implement|generate|create|build|design|provide|show|give|produce|develop|rewrite|fix|complete|continue|likho|banao)\b", re.I)
_ARTIFACT = re.compile(r"\b(?:code|program|script|function|class|module|implementation|query|algorithm|endpoint|worker pool|code block)\b", re.I)
_EXPLICIT_LONG = re.compile(r"\b(?:full|complete|detailed|long|comprehensive|extended)\s+(?:answer|response|explanation|analysis|code|program)\b", re.I)
_SHORT = re.compile(r"\b(?:one[- ]line|one sentence|short answer|briefly|in a few words|yes or no)\b", re.I)


def requested(prompt):
    if not isinstance(prompt, str) or _SHORT.search(prompt):
        return False
    return bool(_EXPLICIT_LONG.search(prompt) or (_ACTION.search(prompt) and _ARTIFACT.search(prompt)))


def host_supported(model_info):
    try:
        memory_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return False
    native_window = model_info.get("gemma4.context_length") if isinstance(model_info, dict) else None
    return memory_bytes >= MIN_RAM_BYTES and type(native_window) is int and native_window >= CONTEXT_WINDOW
