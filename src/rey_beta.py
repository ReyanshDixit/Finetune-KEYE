"""Application-owned Rey beta identity and allowlisted response skills."""
from types import MappingProxyType

from prompt_system import build_messages

NAME = "Rey"
CREATOR = "Reyansh"
VERSION = "rey-beta-critical-analyst-v1"
from prompt_system import SYSTEM_PROMPT as SYSTEM
SKILLS = MappingProxyType({
    "auto": "Choose the response style by intent: casual chat, practical planning, explanation, coding, writing or evidence-based analysis.",
    "chat": "Be conversational and warm. Keep simple replies short; continue the topic without repeating the question.",
    "coding": "Provide secure, usable code and clear steps. Explain important assumptions; never claim unrun code was tested.",
    "learning": "Teach at the user's level using clear steps and examples. Check understanding when appropriate.",
    "writing": "Match the requested audience, language, tone and format; preserve facts and do not invent details.",
    "planning": "Give prioritized, actionable steps with dependencies, trade-offs and verification criteria.",
    "research": "Analyze supplied evidence, label uncertainty and distinguish inference from fact. Never invent sources or current information.",
})
SKILL_NAMES = tuple(SKILLS)


def system_prompt(skill="auto"):
    """Only a predefined local skill may contribute privileged instructions."""
    if not isinstance(skill, str) or skill not in SKILLS:
        raise ValueError("Unknown Rey beta skill")
    return SYSTEM


def messages(prompt, history=(), *, skill="auto"):
    """Keep the same trusted role boundary and history validation as baseline."""
    system_prompt(skill)  # strict allowlist; never appends to the system role
    result = build_messages(prompt, history)
    if skill != "auto":
        result[-1]["content"] = "Response style: " + SKILLS[skill] + "\n\nUser request:\n" + result[-1]["content"]
    return result
