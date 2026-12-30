"""Wikipedia transport and opt-in provider search CLI."""
import argparse
import http.client
import json
import re
import ssl
import time
import unicodedata
from datetime import date, datetime, timezone
from difflib import SequenceMatcher
from urllib.parse import urlencode
from types import MappingProxyType

from privacy import contains_sensitive
from search_budget import budget_deadline, budget_checkpoint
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
    return _fetch(WIKI_HOSTS[validate_language(language)], params, time.monotonic() + TIMEOUT)


def _fetch(host, params, deadline, *, connections=None, tls_context=None):
    if host not in WIKI_HOSTS.values() and host != "www.wikidata.org":
        raise ValueError("Unsupported Wikimedia host")
    deadline = budget_deadline(deadline)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise SearchError("Search deadline exceeded")
    conn = connections.get(host) if connections is not None else None
    if conn is None:
        conn = http.client.HTTPSConnection(host, timeout=remaining, context=tls_context or ssl.create_default_context())
        if connections is not None:
            connections[host] = conn
    else:
        conn.timeout = remaining
        if conn.sock is not None:
            conn.sock.settimeout(remaining)
    try:
        conn.request("GET", "/w/api.php?" + urlencode(params), headers={
            "User-Agent": USER_AGENT, "Accept": "application/json", "Accept-Encoding": "identity"})
        response = conn.getresponse()
        budget_checkpoint()
        if response.status != 200 or response.getheader("Content-Encoding", "identity") != "identity":
            raise SearchError("Search provider unavailable")
        if response.getheader("Content-Type", "").split(";")[0].strip() != "application/json":
            raise SearchError("Unexpected upstream content type")
        body = bytearray()
        while True:
            budget_checkpoint()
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
        budget_checkpoint()
        return json.loads(body)
    except (OSError, http.client.HTTPException, ValueError, json.JSONDecodeError) as exc:
        raise SearchError("Search provider unavailable") from exc
    finally:
        if connections is None:
            conn.close()


def _fetch_role_rows(role_question):
    connections = {}
    context = ssl.create_default_context()
    try:
        return _role_rows(role_question, lambda host, params, deadline: _fetch(
            host, params, deadline, connections=connections, tls_context=context))
    finally:
        for conn in connections.values():
            conn.close()


_ROLE_QUESTION = re.compile(
    r"^(?:you know )?(?:who(?:['’]s| is) (?:the )?)?(?:current )?"
    r"(ceo|chief executive officer|prime min(?:i)?ster|pm) (?:of )?"
    r"([a-z0-9][a-z0-9 .&'’-]{0,79}?)(?: (?:right now|currently|now|today))?\??$", re.I)
_POSSESSIVE_ROLE = re.compile(
    r"^(?:you know )?(?:who(?:['’]s| is) (?:the )?)?"
    r"([a-z0-9][a-z0-9 .&'’-]{0,79}?)[’']s (?:current )?"
    r"(ceo|chief executive officer|prime min(?:i)?ster|pm)(?: (?:right now|currently|now|today))?\??$", re.I)
_TITLE = re.compile(r"[a-z0-9][a-z0-9 .&'’-]{0,100}$", re.I)
_QID = re.compile(r"Q[1-9][0-9]{0,15}$")


def _role_question(query):
    match = _ROLE_QUESTION.fullmatch(query)
    if match:
        role, entity = match.groups()
    else:
        match = _POSSESSIVE_ROLE.fullmatch(query)
        if not match:
            return None
        entity, role = match.groups()
    if role.lower().startswith("prime min") or role.lower() == "pm":
        return f"Prime Minister of {entity.strip()}", "P1308", "officeholder"
    return entity.strip(), "P169", "chief executive officer"


def _object(value):
    return value if isinstance(value, dict) else {}


def _role_rows(role_question, fetcher):
    title, prop, role_name = role_question
    deadline = budget_deadline(time.monotonic() + TIMEOUT)

    def call(host, **params):
        budget_checkpoint()
        if time.monotonic() >= deadline:
            raise SearchError("Search deadline exceeded")
        payload = fetcher(host, dict(params, format="json", maxlag=5), deadline)
        if not isinstance(payload, dict) or "error" in payload:
            raise SearchError("Wikimedia role lookup unavailable")
        return payload

    def page(name):
        data = call(HOST, action="query", titles=name, prop="pageprops", redirects=1, formatversion=2)
        query = _object(data.get("query"))
        result = query.get("pages")
        if not isinstance(result, list) or len(result) != 1:
            return None
        candidate = _object(result[0])
        props = _object(candidate.get("pageprops"))
        qid = props.get("wikibase_item")
        if candidate.get("ns") != 0 or candidate.get("missing") or "disambiguation" in props or not isinstance(qid, str) or not _QID.fullmatch(qid):
            return None
        page_title = candidate.get("title")
        if not isinstance(page_title, str) or not page_title.strip() or len(page_title) > 150:
            return None
        expected = name.casefold()
        for key in ("normalized", "redirects"):
            entries = query.get(key, [])
            if not isinstance(entries, list) or len(entries) > 3:
                return None
            for entry in entries:
                entry = _object(entry)
                if (isinstance(entry.get("from"), str) and entry["from"].casefold() == expected
                        and isinstance(entry.get("to"), str) and not entry.get("tofragment")):
                    expected = entry["to"].casefold()
        if page_title.casefold() != expected:
            return None
        return qid, page_title

    resolved = page(title)
    if resolved is None:
        query = call(HOST, action="query", list="search", srsearch=title, srnamespace=0,
                     srlimit=3, srinfo="suggestion", srprop="", formatversion=2)
        results = _object(query.get("query"))
        rows = results.get("search")
        exact = {_object(row).get("title") for row in rows[:3]
                 if isinstance(_object(row).get("title"), str)
                 and _object(row)["title"].casefold() == title.casefold()} if isinstance(rows, list) else set()
        suggestion = next(iter(exact)) if len(exact) == 1 else _object(results.get("searchinfo")).get("suggestion")
        if (not isinstance(suggestion, str) or not _TITLE.fullmatch(suggestion)
                or SequenceMatcher(None, title.casefold(), suggestion.casefold()).ratio() < 0.85):
            return []
        resolved = page(validate_query(suggestion))
    if resolved is None:
        return []
    qid, page_title = resolved
    if prop == "P1308" and not page_title.casefold().startswith("prime minister of "):
        return []
    claims = _object(call("www.wikidata.org", action="wbgetclaims", entity=qid, property=prop).get("claims")).get(prop)
    if not isinstance(claims, list) or len(claims) > 100:
        return []
    today = datetime.now(timezone.utc).date()
    values = {"preferred": set(), "normal": set()}
    for raw in claims:
        row = _object(raw)
        rank = row.get("rank")
        if rank not in ("preferred", "normal"):
            continue
        qualifiers = _object(row.get("qualifiers"))
        if "P582" in qualifiers or "P585" in qualifiers:
            continue
        starts = qualifiers.get("P580", [])
        if not isinstance(starts, list) or len(starts) != 1:
            continue
        start_value = _object(_object(_object(starts[0]).get("datavalue")).get("value"))
        start = start_value.get("time")
        if (not isinstance(start, str) or not re.fullmatch(r"\+\d{4}-\d{2}-\d{2}T00:00:00Z", start)
                or start_value.get("precision", 11) != 11
                or start_value.get("calendarmodel", "http://www.wikidata.org/entity/Q1985727") not in
                   ("http://www.wikidata.org/entity/Q1985727", "https://www.wikidata.org/entity/Q1985727")
                or any(start_value.get(key, 0) != 0 for key in ("before", "after", "timezone"))):
            continue
        try:
            if date.fromisoformat(start[1:11]) > today:
                continue
        except ValueError:
            continue
        snak = _object(row.get("mainsnak"))
        value = _object(_object(snak.get("datavalue")).get("value"))
        person = value.get("id")
        if snak.get("snaktype") == "value" and value.get("entity-type") == "item" and isinstance(person, str) and _QID.fullmatch(person):
            values[rank].add(person)
    candidates = values["preferred"] or values["normal"]
    if len(candidates) != 1:
        return []
    person = next(iter(candidates))
    entity = _object(_object(call("www.wikidata.org", action="wbgetentities", ids=person,
                                  languages="en", props="labels").get("entities")).get(person))
    label = _object(_object(entity.get("labels")).get("en")).get("value")
    safe_title, safe_label = (sanitize_untrusted(clean_text(value, 150)) for value in (page_title, label))
    if not safe_title or not safe_label or safe_title != page_title or safe_label != label:
        return []
    return [{"title": f"{safe_title} · Wikidata", "excerpt": f"Wikidata lists {safe_label} as {role_name} of {safe_title} in a current, non-ended statement. This community-maintained data is not independently verified.",
             "url": f"https://www.wikidata.org/wiki/{qid}#{prop}",
             "role_statement": True}]


def search(query, fetcher=fetch, *, language=DEFAULT_LANGUAGE, role_fetcher=None):
    language = validate_language(language)
    host = WIKI_HOSTS[language]
    query = validate_query(query)
    role_question = _role_question(query) if language == DEFAULT_LANGUAGE else None
    if role_question and (role_fetcher is not None or fetcher is fetch):
        sources = _role_rows(role_question, role_fetcher) if role_fetcher is not None else _fetch_role_rows(role_question)
        return {"provider": "Wikipedia", "language": language, "status": "ok" if sources else "no_results",
                "text": ("Retrieved Wikidata role statement (not independently verified):\n" + "\n".join(f"{row['excerpt']}\nSource: {row['url']}" for row in sources)) if sources else "No unambiguous current role statement was returned.",
                "sources": sources, "retrieval_only": True}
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
