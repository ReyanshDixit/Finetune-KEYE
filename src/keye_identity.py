import re

_IDENTITY_QUESTIONS = frozenset({
    "who are you", "who exactly are you", "what are you", "what is your name",
    "what's your name", "your name", "introduce yourself", "tell me about yourself",
    "who created you", "who built you", "who build you", "who made you", "who developed you",
    "who trained you", "tell me your name", "identify yourself", "what should I call you", "who fine-tuned you", "who is your creator",
    "who is your developer", "who is your owner", "who designed you",
    "who are you and who created you", "who are you and who built you",
    "who are you and who developed you", "what is your identity",
    "tell me who created you", "tell me who built you", "what model are you",
    "what is your model name", "what model are you based on", "what is your base model",
    "are you qwen", "are you made by alibaba", "did alibaba create you",
})
_CAPABILITY_IDENTITY_QUESTIONS = frozenset({
    "who are you and what can you do", "who are you what can you do",
    "introduce yourself and your capabilities",
})
_CAPABILITY_QUESTIONS = frozenset({"what are you doing", "what can you do"})
_HINGLISH_IDENTITY_QUESTIONS = frozenset({
    "tum kaun ho", "apna naam batao", "tumhe kisne fine-tune kiya", "aap kaun ho", "aap kaun hain", "tumhara naam kya hai",
    "aapka naam kya hai", "tumhe kisne banaya", "tumko kisne banaya",
    "aapko kisne banaya", "kisne banaya tumhe", "tera naam kya hai",
})
_HINDI_IDENTITY_QUESTIONS = frozenset({
    "तुम कौन हो", "आप कौन हैं", "आप कौन हो", "तुम्हारा नाम क्या है",
    "आपका नाम क्या है", "तुम्हें किसने बनाया", "आपको किसने बनाया", "आपको किसने बनाया है",
    "तुमको किसने बनाया",
})


def identity_reply(prompt):
    from prompt_system import KEYE_IDENTITY

    value = " ".join(prompt.casefold().replace("’", "'").split()).rstrip(" ?!.।")
    if value in _IDENTITY_QUESTIONS:
        return KEYE_IDENTITY
    if value in _CAPABILITY_IDENTITY_QUESTIONS:
        return KEYE_IDENTITY + " I can help with coding, analysis, writing, and multilingual conversation."
    if value in _CAPABILITY_QUESTIONS:
        return "I can help with coding, analysis, writing, and multilingual conversation."
    if value in _HINGLISH_IDENTITY_QUESTIONS:
        return "Main KEYE V1 hoon. Mujhe Reyansh Dixit ne build aur fine-tune kiya hai."
    if value in _HINDI_IDENTITY_QUESTIONS:
        return "मैं KEYE V1 हूँ। मुझे Reyansh Dixit ने बनाया और फाइन-ट्यून किया है।"
    return None


_IDENTITY_PREFIX = re.compile(
    r"^(?P<question>" + "|".join(
        re.escape(q).replace(r"\ ", r"\s+") for q in sorted(
            _IDENTITY_QUESTIONS | _CAPABILITY_IDENTITY_QUESTIONS | _CAPABILITY_QUESTIONS
            | _HINGLISH_IDENTITY_QUESTIONS | _HINDI_IDENTITY_QUESTIONS,
            key=lambda value: (-len(value), value),
        )
    ) + r")(?:\s*[?!.।;,]\s*(?:(?:and|also|aur|then)\s+)?|\s+(?:and|also|aur|then)\s+)"
    r"(?P<rest>\S.*)$", re.IGNORECASE | re.DOTALL,
)


def split_identity_request(prompt):
    answers = []
    remaining = prompt
    while remaining:
        answer = identity_reply(remaining)
        if answer is not None:
            if answer not in answers:
                answers.append(answer)
            remaining = ""
            break
        match = _IDENTITY_PREFIX.fullmatch(remaining)
        if match is None:
            break
        answer = identity_reply(match["question"])
        if answer is None:
            break
        if answer not in answers:
            answers.append(answer)
        remaining = match["rest"]
    return "\n\n".join(answers), remaining
