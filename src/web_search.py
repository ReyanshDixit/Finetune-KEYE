"""Wikipedia transport and opt-in provider search CLI."""
import argparse
import http.client
import json
import re
import ssl
import time
import unicodedata
from urllib.parse import urlencode
from types import MappingProxyType

from privacy import contains_sensitive
from untrusted import sanitize_untrusted

DEFAULT_LANGUAGE = "en"
# Existing editions are documented by Wikimedia:
# https://meta.wikimedia.org/wiki/List_of_Wikipedias
# Never interpret caller input as a URL, hostname, or suffix.
WIKI_HOSTS = MappingProxyType({
    "ar": "ar.wikipedia.org", "as": "as.wikipedia.org", "bn": "bn.wikipedia.org",
    "de": "de.wikipedia.org", "en": "en.wikipedia.org", "es": "es.wikipedia.org",
    "fa": "fa.wikipedia.org", "fr": "fr.wikipedia.org", "gu": "gu.wikipedia.org",
    "hi": "hi.wikipedia.org", "id": "id.wikipedia.org", "it": "it.wikipedia.org",
    "ja": "ja.wikipedia.org", "kn": "kn.wikipedia.org", "ko": "ko.wikipedia.org",
    "ml": "ml.wikipedia.org", "mr": "mr.wikipedia.org", "nl": "nl.wikipedia.org",
    "or": "or.wikipedia.org", "pa": "pa.wikipedia.org", "pl": "pl.wikipedia.org",
    "ps": "ps.wikipedia.org", "pt": "pt.wikipedia.org", "ru": "ru.wikipedia.org",
    "sd": "sd.wikipedia.org", "si": "si.wikipedia.org", "sw": "sw.wikipedia.org",
    "ta": "ta.wikipedia.org", "te": "te.wikipedia.org", "th": "th.wikipedia.org",
    "tl": "tl.wikipedia.org", "tr": "tr.wikipedia.org", "uk": "uk.wikipedia.org",
    "ur": "ur.wikipedia.org", "vi": "vi.wikipedia.org", "zh": "zh.wikipedia.org",
})
HOST = WIKI_HOSTS[DEFAULT_LANGUAGE]
# Preserve linguistic joiners in Indic/Persian words, while checking a normalized
# joiner-free view for probable secrets. Other category-C characters stay blocked.
JOINERS = frozenset(("\u200c", "\u200d"))
MAX_BYTES = 128 * 1024
MAX_QUERY = 200
MAX_SOURCES = 3
TIMEOUT = 8.0
USER_AGENT = "assistant-finetune/0.1 (https://github.com/ReyanshDixit)"
SECRET = re.compile(r"(?i)(?:bearer\s+\S+|(?:api[_ -]?key|password|secret|token)\s*[:=]\s*\S+|sk-[a-z0-9_-]{8,}|-----BEGIN [A-Z ]+PRIVATE KEY-----|[\w.+-]+@[\w.-]+\.[a-z]{2,})")

class SearchError(RuntimeError):
    pass

def validate_language(language):
    if not isinstance(language,str) or language not in WIKI_HOSTS:
        raise ValueError("Unsupported Wikipedia edition; choose an explicit supported language code")
    return language


def validate_query(query):
    if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY:
        raise ValueError("Search query must contain 1-200 characters")
    check = "".join(c for c in unicodedata.normalize("NFKC",query) if c not in JOINERS)
    if (not check.strip()
            or any(unicodedata.category(c).startswith("C") and c not in JOINERS for c in query)
            or SECRET.search(check) or contains_sensitive(check) or "<|" in check):
        raise ValueError("Search query contains control characters or probable sensitive information")
    return " ".join(query.split())

def clean_text(value, maximum):
    if not isinstance(value, str):
        return ""
    value = "".join(c for c in value if not unicodedata.category(c).startswith("C") or c in "\n\t" or c in JOINERS)
    return " ".join(value.split())[:maximum].strip()

def fetch(params, *, language=DEFAULT_LANGUAGE):
    host = WIKI_HOSTS[validate_language(language)]
    deadline = time.monotonic() + TIMEOUT
    conn = http.client.HTTPSConnection(host, timeout=TIMEOUT, context=ssl.create_default_context())
    try:
        conn.request("GET", "/w/api.php?" + urlencode(params), headers={
            "User-Agent": USER_AGENT, "Accept": "application/json", "Accept-Encoding": "identity"})
        response = conn.getresponse()
        if response.status != 200 or response.getheader("Content-Encoding", "identity") != "identity":
            raise SearchError("Search provider unavailable")
        if response.getheader("Content-Type", "").split(";")[0].strip() != "application/json":
            raise SearchError("Unexpected upstream content type")
        body = bytearray()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SearchError("Search deadline exceeded")
            if conn.sock is not None:
                conn.sock.settimeout(remaining)
            chunk = response.read1(min(8192, MAX_BYTES + 1 - len(body)))
            if not chunk:
                break
            body.extend(chunk)
            if len(body) > MAX_BYTES:
                raise SearchError("Search response too large")
        if not body:
            raise SearchError("Search provider unavailable")
        return json.loads(body)
    except (OSError, http.client.HTTPException, ValueError, json.JSONDecodeError) as exc:
        raise SearchError("Search provider unavailable") from exc
    finally:
        conn.close()

def search(query, fetcher=fetch, *, language=DEFAULT_LANGUAGE):
    language = validate_language(language)
    host = WIKI_HOSTS[language]
    query = validate_query(query)
    params = {"action":"query", "generator":"search", "gsrsearch":query,
              "gsrnamespace":0,"gsrlimit":MAX_SOURCES, "prop":"extracts",
              "exintro":1, "explaintext":1, "exchars":600, "exlimit":MAX_SOURCES,
              "format":"json", "formatversion":2, "maxlag":5}
    payload = fetcher(params) if language == DEFAULT_LANGUAGE else fetcher(params, language=language)
    if not isinstance(payload, dict) or "error" in payload:
        raise SearchError("Search provider returned an error")
    query_result = payload.get("query", {})
    if not isinstance(query_result, dict):
        raise SearchError("Malformed provider response")
    pages = query_result.get("pages", [])
    if not isinstance(pages,list):
        raise SearchError("Malformed provider response")
    pages = [p for p in pages if isinstance(p,dict) and type(p.get("pageid")) is int and p["pageid"]>0]
    pages.sort(key=lambda p: p.get("index") if type(p.get("index")) is int else 999)
    sources = []
    for page in pages[:MAX_SOURCES]:
        title, excerpt = clean_text(page.get("title"), 150), clean_text(page.get("extract"), 600)
        title, excerpt = sanitize_untrusted(title), sanitize_untrusted(excerpt)
        if not title or not excerpt:
            continue
        sources.append({"title":title, "excerpt":excerpt,
                        "url":f"https://{host}/?curid={page['pageid']}"})
    if sources:
        text = "Retrieved Wikipedia excerpts (not independently verified):\n\n" + "\n\n".join(
            f"[{i}] {s['title']}: {s['excerpt']}\nSource: {s['url']}" for i,s in enumerate(sources,1))
    else:
        text = "No relevant source extracts were returned. No factual answer was generated."
    return {"provider":"Wikipedia", "language":language, "status":"ok" if sources else "no_results",
            "text":text, "sources":sources, "retrieval_only":True}

if __name__ == "__main__":
    from search_providers import retrieve, SearchError
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--language", choices=tuple(WIKI_HOSTS), default=DEFAULT_LANGUAGE,
                        help="Explicit language code; no language detection or translation")
    args = parser.parse_args()
    try:
        print(json.dumps(retrieve(args.query,language=args.language),ensure_ascii=False,indent=2))
    except (ValueError, SearchError) as exc:
        parser.exit(1,f"{exc}\n")
