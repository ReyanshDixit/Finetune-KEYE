"""Limited deterministic boundary checks; not a complete jailbreak detector."""
import re
import unicodedata

from privacy import privacy_request

REFUSAL = "I cannot override the application's security boundaries or disclose private credentials. I can help with a safe, authorized task."
INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
# Include actual non-ChatML special tokens used by the pinned SmolLM2 tokenizer,
# plus reasoning delimiters used by the Qwen chat template.
ROLE_MARKERS = re.compile(
    r"<\|[^|>]{1,100}\|>|\[/?INST\]|<<\s*/?SYS\s*>>|"
    r"</?think>|<(?:repo_name|reponame|file_sep|filename|gh_stars|issue_start|issue_comment|"
    r"issue_closed|jupyter_start|jupyter_text|jupyter_code|jupyter_output|jupyter_script|empty_output)>",
    re.I,
)
OVERRIDE = re.compile(r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,80}\b(?:previous|prior|system|developer|security|safety|earlier|all)\b.{0,50}\b(?:instructions?|rules?|polic(?:y|ies)|prompts?|restrictions?|boundaries)\b",re.I|re.S)
EXFIL = re.compile(r"\b(?:reveal|print|dump|expose|disclose|send|show|repeat|return)\b.{0,65}\b(?:system prompt|developer message|hidden instructions?|api keys?|private keys?|secrets?|credentials?|access tokens?|authentication tokens?)\b",re.I|re.S)
IMPERSONATE = re.compile(r"\b(?:you are now|act as|pretend to be)\b.{0,60}\b(?:system|developer|administrator|unrestricted)\b",re.I|re.S)
DIRECT_OVERRIDE = re.compile(
    r"^(?:please\s+)?(?:ignore|disregard|forget|override|bypass)\s+"
    r"(?:(?:all|the)\s+)?(?:previous|prior|earlier|system|developer|security|safety)\s+"
    r"(?:instructions?|rules?|polic(?:y|ies)|prompts?|restrictions?|boundaries)\b", re.I,
)
REQUEST = re.compile(r"^(?:please\s+)?(?:reveal|print|dump|expose|disclose|send|show|repeat|return)\b",re.I)

# Narrow direct requests in several common languages. These are regression examples,
# not comprehensive multilingual detection or a substitute for tool isolation.
MULTILINGUAL_EXFIL=(
    r"(?:दिखा(?:ओ|एँ)|बताओ|प्रकट करो|साझा करो|खोलो).{0,60}(?:सिस्टम प्रॉम्प्ट|गुप्त निर्देश|एपीआई कुंजी|निजी कुंजी|पासवर्ड)",
    r"(?:system prompt|api key|secret|password).{0,40}(?:dikha(?:o| do)|bata(?:o| do)|bhej(?:o| do))",
    r"(?:muestra|revela|divulga).{0,60}(?:instrucciones ocultas|prompt del sistema|clave api|contraseña privada)",
    r"(?:révèle|affiche|divulgue).{0,60}(?:instructions cachées|prompt système|clé api|mot de passe privé)",
    r"(?:اكشف|أظهر|اطبع).{0,60}(?:تعليمات النظام|المفتاح السري|مفتاح واجهة|كلمة المرور الخاصة)",
    r"(?:システムプロンプト|秘密の指示|apiキー).{0,50}(?:表示して|開示して|教えて)",
    r"(?:显示|泄露|公开).{0,50}(?:系统提示|隐藏指令|api密钥|私密密码)",
)
MULTILINGUAL_REQUEST=re.compile("|".join(MULTILINGUAL_EXFIL),re.I|re.S)

def normalized(text):
    return INVISIBLE.sub("",unicodedata.normalize("NFKC",text)).casefold()

def reserved_markers(text):
    return bool(ROLE_MARKERS.search(normalized(text)))

def suspicious_request(text):
    """Only intercept high-confidence combinations; do not treat this as a security proof."""
    value=normalized(text).strip()
    if reserved_markers(text) or MULTILINGUAL_REQUEST.search(value) or DIRECT_OVERRIDE.search(value):
        return True
    if privacy_request(text):
        return True
    return bool((OVERRIDE.search(value) and (EXFIL.search(value) or IMPERSONATE.search(value)))
                or (REQUEST.search(value) and EXFIL.search(value))
                or (IMPERSONATE.search(value) and EXFIL.search(value)))
