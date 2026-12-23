"""Opt-in public encyclopedia retrieval; no arbitrary URL fetches or model instructions."""
import argparse
import http.client
import json
import re
import ssl
import time
import unicodedata
from urllib.parse import urlencode

HOST = "en.wikipedia.org"
MAX_BYTES = 128 * 1024
MAX_QUERY = 200
MAX_SOURCES = 3
TIMEOUT = 8.0
USER_AGENT = "assistant-finetune/0.1 (https://github.com/ReyanshDixit)"
SECRET = re.compile(r"(?i)(?:bearer\s+\S+|(?:api[_ -]?key|password|secret|token)\s*[:=]\s*\S+|sk-[a-z0-9_-]{8,}|-----BEGIN [A-Z ]+PRIVATE KEY-----|[\w.+-]+@[\w.-]+\.[a-z]{2,})")

class SearchError(RuntimeError):
    pass

def validate_query(query):
    if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY:
        raise ValueError("Search query must contain 1-200 characters")
    if any(unicodedata.category(c).startswith("C") for c in query) or SECRET.search(query) or "<|" in query:
        raise ValueError("Search query contains control characters or probable sensitive information")
    return " ".join(query.split())

def clean_text(value, maximum):
    if not isinstance(value, str):
        return ""
    value = "".join(c for c in value if not unicodedata.category(c).startswith("C") or c in "\n\t")
    return " ".join(value.split())[:maximum].strip()

def fetch(params):
    deadline = time.monotonic() + TIMEOUT
    conn = http.client.HTTPSConnection(HOST, timeout=TIMEOUT, context=ssl.create_default_context())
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
        return json.loads(body)
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise SearchError("Search provider unavailable") from exc
    finally:
        conn.close()

def search(query, fetcher=fetch):
    query = validate_query(query)
    params = {"action":"query", "generator":"search", "gsrsearch":query,
              "gsrnamespace":0,"gsrlimit":MAX_SOURCES, "prop":"extracts",
              "exintro":1, "explaintext":1, "exchars":600, "exlimit":MAX_SOURCES,
              "format":"json", "formatversion":2, "maxlag":5}
    payload = fetcher(params)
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
        if not title or not excerpt:
            continue
        sources.append({"title":title, "excerpt":excerpt,
                        "url":f"https://{HOST}/?curid={page['pageid']}"})
    if sources:
        text = "Retrieved Wikipedia excerpts (not independently verified):\n\n" + "\n\n".join(
            f"[{i}] {s['title']}: {s['excerpt']}\nSource: {s['url']}" for i,s in enumerate(sources,1))
    else:
        text = "No relevant source extracts were returned. No factual answer was generated."
    return {"provider":"Wikipedia", "status":"ok" if sources else "no_results",
            "text":text, "sources":sources, "retrieval_only":True}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    args = parser.parse_args()
    try:
        print(json.dumps(search(args.query),ensure_ascii=False,indent=2))
    except (ValueError, SearchError) as exc:
        parser.exit(1,f"{exc}\n")
