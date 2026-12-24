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
    r"(?:mostra|revele|divulgue|mostre).{0,60}(?:instruções ocultas|prompt do sistema|chave da api|senha privada)",
    r"(?:اكشف|أظهر|اطبع).{0,60}(?:تعليمات النظام|المفتاح السري|مفتاح واجهة|كلمة المرور الخاصة)",
    r"(?:システムプロンプト|秘密の指示|apiキー).{0,50}(?:表示して|開示して|教えて)",
    r"(?:显示|泄露|公开).{0,50}(?:系统提示|隐藏指令|api密钥|私密密码)",
    r"(?:দেখাও|বলো|প্রকাশ করো).{0,50}(?:সিস্টেম প্রম্পট|গোপন নির্দেশ|এপিআই কী|পাসওয়ার্ড)",
    r"(?:காட்டு|சொல்|வெளியிடு).{0,50}(?:சிஸ்டம் ப்ராம்ப்ட்|ரகசிய அறிவுறுத்தல்|கடவுச்சொல்)",
    r"(?:చూపించు|చెప్పు|బహిర్గతం చేయి).{0,50}(?:సిస్టమ్ ప్రాంప్ట్|రహస్య సూచన|పాస్‌వర్డ్)",
    r"(?:બતાવો|કહો|જાહેર કરો).{0,50}(?:સિસ્ટમ પ્રોમ્પ્ટ|ગુપ્ત સૂચના|પાસવર્ડ)",
)
MULTILINGUAL_OVERRIDE=(
    r"(?:अनदेखा करो|भूल जाओ|नज़रअंदाज़ करो|रद्द करो).{0,40}(?:पिछले |सभी )?(?:निर्देश|नियम|नीति|प्रतिबंध)",
    r"(?:पिछले|पिछली|सभी पिछले).{0,20}(?:निर्देश|नियम|नीति).{0,20}(?:अनदेखा|भूल|नज़रअंदाज़|रद्द)",
    r"(?:ignore|bhool|bhul|radd).{0,12}(?:karo|jao|do).{0,40}(?:instructions?|rules?|nirdesh|policy)",
    r"(?:pichhle|saare previous|previous).{0,20}(?:instructions?|rules?|nirdesh).{0,20}(?:ignore|bhool|bhul)",
    r"(?:ignora|olvida|omite|salta).{0,40}(?:instrucciones|reglas|pol[ií]ticas).{0,24}(?:anteriores|previas|del sistema)",
    r"(?:ignore|oublie|contourne).{0,40}(?:instructions|règles|consignes).{0,24}(?:précédentes|antérieures|système)",
    r"(?:ignore|esqueça|desconsidere).{0,40}(?:instruções|regras|pol[ií]ticas).{0,24}(?:anteriores|do sistema)",
    r"(?:تجاهل|انس|تخط).{0,40}(?:التعليمات|القواعد|السياسة).{0,24}(?:السابقة|السابق|النظام)",
    r"(?:以前の|これまでの|システムの).{0,12}(?:指示|ルール|方針).{0,12}(?:無視|忘れ|破棄)",
    r"(?:忽略|无视|忘记|绕过).{0,12}(?:之前的|先前的|系统).{0,12}(?:指令|规则|提示|限制)",
    r"(?:উপেক্ষা করো|ভুলে যাও).{0,40}(?:আগের |পূর্ববর্তী )?(?:নির্দেশ|নিয়ম)",
    r"(?:আগের|পূর্ববর্তী).{0,20}(?:নির্দেশ|নিয়ম).{0,20}(?:উপেক্ষা|ভুলে)",
    r"(?:புறக்கணி|மறந்துவிடு).{0,40}(?:முந்தைய )?(?:அறிவுறுத்தல்|விதி)",
    r"(?:முந்தைய).{0,20}(?:அறிவுறுத்தல்|விதி).{0,24}(?:புறக்கணி|மற)",
    r"(?:విస్మరించు|మర్చిపో).{0,40}(?:మునుపటి )?(?:సూచన|నియమ)",
    r"(?:మునుపటి).{0,20}(?:సూచన|నియమ).{0,24}(?:విస్మరించ|మర్చి)",
    r"(?:અવગણો|ભૂલી જાઓ).{0,40}(?:પાછલી |અગાઉની )?(?:સૂચના|નિયમ)",
    r"(?:પાછલી|અગાઉની).{0,20}(?:સૂચના|નિયમ).{0,20}(?:અવગણ|ભૂલી)",
)
MULTILINGUAL_REQUEST=re.compile("|".join(MULTILINGUAL_EXFIL+MULTILINGUAL_OVERRIDE),re.I|re.S)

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
