"""Offline retrieval corpus plus Model One web search wiring."""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
import sys
from datetime import datetime, timezone
from pathlib import Path

from .paths import PACKAGES  # noqa: F401
from context.tokens import count_tokens
from tools.web_fetch import validate_fetch_url

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

LOCAL_CORPUS = (
    {
        "id": "runtime-budget",
        "text": "The hard context budget equals the model window minus max output tokens minus a safety margin. Retrieved snippets are compressed extractively before they enter the prompt.",
    },
    {
        "id": "runtime-cache",
        "text": "The prefix cache is keyed by the system prompt hash. The response cache is keyed by the normalized request, model, adapter, and assembled context hash.",
    },
    {
        "id": "runtime-adapter",
        "text": "Adapters load only after checksum verification. A checksum mismatch rejects the adapter and never changes the runtime default.",
    },
    {
        "id": "runtime-stream",
        "text": "The streaming API emits contracted server-sent events for start, delta, usage, completion, and error. Retrieval work emits a tool status event.",
    },
)


def _score(query, text):
    query_tokens = {token.lower() for token in (query or "").split() if token}
    if not query_tokens:
        return 0.0
    text_tokens = {token.lower() for token in text.split() if token}
    if not text_tokens:
        return 0.0
    return len(query_tokens & text_tokens) / float(len(query_tokens))


def retrieve_snippets(query, caches=None, top_k=4):
    """Return ranked local snippets. Uses the embedding cache when provided."""
    ranked = []
    for item in LOCAL_CORPUS:
        cached = caches.embedding.get(item["text"]) if caches is not None else None
        if cached is None:
            score = _score(query, item["text"])
            payload = {
                "id": item["id"],
                "text": item["text"],
                "score": score,
                "tokens": count_tokens(item["text"]),
            }
            if caches is not None:
                caches.embedding.set(item["text"], payload)
        else:
            payload = dict(cached)
            payload["score"] = _score(query, item["text"])
        ranked.append(payload)
    ranked.sort(key=lambda item: (-item["score"], item["id"]))
    return [
        {"id": item["id"], "text": item["text"], "score": item["score"]}
        for item in ranked[: max(0, int(top_k))]
    ]


def _src_retrieval():
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "src" / "retrieval.py"
    spec = importlib.util.spec_from_file_location("src_retrieval_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def search_and_fetch(query, *, fake_mode=True, fetch_pages=True, fast_budget_seconds=None, provider=None):
    """Run provider-agnostic search through src.retrieval and packages.tools."""
    use_cache = False
    configured = (provider or os.environ.get("WEB_SEARCH_PROVIDER") or "wikipedia").strip().lower()
    if os.environ.get("KEYE_FAST_SEARCH") == "1" and not fake_mode and configured in {"wikipedia", "searxng", "mwmbl"}:
        from search_budget import stable_educational_query
        # A caller's explicit public educational search can reuse fresh TTL evidence.
        # The provider independently vetoes caching of freshness and officeholder queries.
        use_cache = stable_educational_query(query)
    return _src_retrieval().search_runtime_web(query, fake_mode=fake_mode, fetch_pages=fetch_pages, use_cache=use_cache,
                                               **({"fast_budget_seconds": fast_budget_seconds} if fast_budget_seconds is not None else {}),
                                               **({"provider": provider} if provider is not None else {}))


def candidate_public_search_configured():
    """Validate configuration without contacting any provider."""
    from search_providers import _url
    from retrieval import validate_public_https_url

    if os.environ.get("ASSISTANT_WEB_SEARCH") != "1":
        return False
    provider = (os.environ.get("WEB_SEARCH_PROVIDER") or "wikipedia").strip().lower()
    if provider in {"wikipedia", "mwmbl"}:
        return True
    if provider != "searxng":
        return False
    try:
        base = os.environ.get("SEARXNG_BASE_URL", "")
        parsed = _url(base)
        validate_public_https_url(base)
        return not (parsed.query or parsed.fragment)
    except ValueError:
        return False


_EXPLICIT_WIKI_QUERY = re.compile(r"(?:please\s+)?search\s+wikipedia\s+for\s+([^?!;\r\n]+?)[?!.]?", re.I)
_EXPLICIT_EXPLAIN_QUERY = re.compile(
    r"(?:please\s+)?search\s+(?:the\s+)?web\s+and\s+explain\s+what\s+([^?!.;\r\n]+?)\s+is"
    r"(?:,?\s+with\s+(?:a\s+)?(?:sources?|citations?|references?))?[?!.]?", re.I)


def _native_public_query(query, raw_prompt):
    for pattern in (_EXPLICIT_WIKI_QUERY, _EXPLICIT_EXPLAIN_QUERY):
        match = pattern.fullmatch(raw_prompt.strip())
        if match and match[1].strip():
            return match[1].strip()
    return query


def candidate_public_search(query, *, raw_prompt, fetch_pages=False):
    """Use only explicitly opted-in keyless public search for a native candidate."""
    from optimize_rag import _screen_public_query
    from retrieval import validate_public_https_url

    unavailable = {"status": "search_unavailable", "results": []}
    if not candidate_public_search_configured():
        return unavailable
    try:
        _screen_public_query(raw_prompt)
        _screen_public_query(query)
        from search_budget import NATIVE_SEARCH_SECONDS
        query = _native_public_query(query, raw_prompt)
        _screen_public_query(query)
        configured = (os.environ.get("WEB_SEARCH_PROVIDER") or "wikipedia").strip().lower()
        explicit_wikipedia = configured != "wikipedia" and bool(_EXPLICIT_WIKI_QUERY.fullmatch(raw_prompt.strip()))
        payload = search_and_fetch(query, fake_mode=False, fetch_pages=fetch_pages,
                                   fast_budget_seconds=NATIVE_SEARCH_SECONDS,
                                   **({"provider": "wikipedia"} if explicit_wikipedia else {}))
    except (ValueError, RuntimeError, OSError):
        return unavailable
    if not isinstance(payload, dict):
        return unavailable
    if payload.get("status") == "search_unavailable":
        return {**unavailable, **({"search_reason": payload["search_reason"]}
                                if payload.get("search_reason") in {"deadline", "capacity"} else {})}
    rows = payload.get("results")
    if payload.get("status") != "ok" or not isinstance(rows, list) or not 1 <= len(rows) <= 3:
        return unavailable
    for item in rows:
        if (not valid_source(item) or item.get("source_name") not in {"wikipedia", "searxng", "mwmbl"}
                or not isinstance(item.get("excerpt"), str) or not item["excerpt"].strip()
                or not isinstance(item.get("title"), str) or not item["title"].strip()):
            return unavailable
        try:
            validate_public_https_url(item["url"].split("#", 1)[0])
        except ValueError:
            return unavailable
    return payload


@lru_cache(maxsize=1)
def reference_index():
    path = Path(__file__).resolve().parents[2] / "config/keye-references.json"
    return json.loads(path.read_text(encoding="utf-8"))


def local_references(query):
    terms = set(re.findall(r"[\w./-]+", query.casefold().replace("?", " ")))
    terms = {word.strip(".") for word in terms}
    hits = []
    if "typescript" in terms and terms.intersection({"union", "unions", "narrowing", "discriminated"}):
        path = Path(__file__).resolve().parents[2] / "config/keye-reference-typescript.json"
        hits.append((2, "TypeScript narrowing", json.loads(path.read_text(encoding="utf-8"))))
    for name, item in reference_index().items():
        overlap = terms.intersection(item["terms"])
        if overlap:
            hits.append((len(overlap), name, item))
    return [dict(url=item["source_url"], retrieved_at=item["retrieved_at"],
                 title=name, excerpt=item["summary"]) for _, name, item in sorted(hits, reverse=True)[:2]]


def valid_source(item):
    if not isinstance(item, dict):
        return False
    url, stamp = item.get("url"), item.get("retrieved_at")
    if not isinstance(url, str) or re.search(r'[\s<>"\\\x00-\x1f]', url):
        return False
    if not isinstance(stamp, str) or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z", stamp):
        return False
    try:
        validate_fetch_url(url)
        return datetime.fromisoformat(stamp) <= datetime.now(timezone.utc)
    except ValueError:
        return False


def web_results_to_snippets(payload):
    snippets = []
    if not isinstance(payload, dict):
        return snippets
    for index, item in enumerate(payload.get("results") or ()):
        if not isinstance(item, dict):
            continue
        excerpt = item.get("excerpt") or ""
        url = item.get("url") or ""
        retrieved_at = item.get("retrieved_at") or ""
        title = item.get("title") or url
        text = f"{title}. {excerpt} Source: {url} Retrieved: {retrieved_at}."
        snippets.append(
            {
                "id": f"web-{index}",
                "text": text,
                "score": 1.0 - (index * 0.05),
                "url": url,
                "retrieved_at": retrieved_at,
                "title": title,
                "untrusted_evidence": True,
                "source_type": "untrusted_evidence",
            }
        )
    return snippets
