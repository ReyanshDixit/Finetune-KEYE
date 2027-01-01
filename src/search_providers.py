"""Bounded, opt-in excerpt retrieval shared by local search entry points."""
import base64
import binascii
import copy
import hashlib
import http.client
import ipaddress
import json
import os
import re
import socket
import ssl
import threading
import time
import unicodedata
from collections import deque
from datetime import datetime, timezone
from urllib.parse import unquote, urlencode, urlsplit

from privacy import contains_sensitive
from search_budget import budget_deadline, budget_checkpoint, budget_active, valid_payload, eligible_public_text
from retrieval import BLOCKED_HOSTS, _ENCODED_IPV4_HOST, _PinnedHTTPSConnection, _is_public_ip, html_to_text, validate_public_https_url
from untrusted import sanitize_untrusted
from web_search import MAX_BYTES, MAX_SOURCES, USER_AGENT, SearchError, clean_text, validate_language, validate_query, _role_question
from web_search import search as wikipedia

TTL = 600
FAST_TTL = 3600
RATE = 20
TIMEOUT = 5
MWMBL_ENDPOINT = "https://api.mwmbl.org/api/v2/search/"
MWMBL_INTERVAL = 1.1
_MWMBL_HOST = "api.mwmbl.org"
_NAT64_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")
_mwmbl_last = None
_cache = {}
_calls = deque()
_lock = threading.Lock()


def checked_query(query):
    query = validate_query(query)

    def screen(value):
        for _ in range(3):
            value = unicodedata.normalize("NFKC", value).replace("\u200c", "").replace("\u200d", "")
            validate_query(value)
            if re.search(r"(?i)\b(?:password|secret|api[ _-]?key|token)\s+is\s+\S+", value):
                raise ValueError("Sensitive query")
            decoded = unquote(value)
            if decoded == value:
                return value
            value = decoded
        raise ValueError("Too many encoding layers")

    for token in re.findall(r"[A-Za-z0-9+/_-]{12,}={0,2}", screen(query)):
        try:
            plain = base64.b64decode(token + "=" * (-len(token) % 4), altchars=b"-_", validate=True).decode()
        except (binascii.Error, UnicodeError):
            continue
        if plain.isprintable():
            screen(plain)
    return query


def checked_public_query(query):
    from retrieval import _ensure_tools_path
    _ensure_tools_path()
    query = checked_query(query)
    if not eligible_public_text(query):
        raise ValueError("Private query")
    view = query
    for _ in range(3):
        for token in re.findall(r"[A-Za-z0-9+/_-]{12,}={0,2}", view):
            try:
                plain = base64.b64decode(token + "=" * (-len(token) % 4), altchars=b"-_", validate=True).decode()
            except (binascii.Error, UnicodeError):
                continue
            if plain.isprintable() and not eligible_public_text(plain):
                raise ValueError("Private encoded query")
        decoded = unquote(view)
        if decoded == view:
            break
        view = decoded
    return query


def cached(key, load, *, use_cache=True, cache_if=bool, validate_cached=False, ttl=TTL):
    budget_checkpoint()
    with _lock:
        now = time.monotonic()
        while _calls and now - _calls[0] >= 60:
            _calls.popleft()
        for old in list(_cache):
            if _cache[old][0] <= now:
                del _cache[old]
        if use_cache and key in _cache:
            if not validate_cached or cache_if(_cache[key][1]):
                return copy.deepcopy(_cache[key][1]), True
            del _cache[key]
        if len(_calls) >= RATE:
            raise SearchError("Search rate limit reached")
        _calls.append(now)
    value = load()
    budget_checkpoint()
    if use_cache and cache_if(value):
        with _lock:
            budget_checkpoint()
            if len(_cache) >= 128:
                del _cache[next(iter(_cache))]
            _cache[key] = (time.monotonic() + ttl, copy.deepcopy(value))
    return value, False


def _public(address):
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.sixtofour or ip.teredo or ip.ipv4_mapped or ip.is_site_local:
            return False
    return _is_public_ip(address) and not ip.is_multicast and not ip.is_reserved and address != "168.63.129.16"


def _url(value):
    if not isinstance(value, str) or len(value) > 500 or re.search(r'[\s<>"\\\x00-\x1f\x7f]', value):
        raise ValueError("Malformed search URL")
    parsed = urlsplit(value)
    host = (parsed.hostname or "").rstrip(".").lower()
    if (parsed.scheme not in {"http", "https"} or not host or "@" in parsed.netloc
            or "%" in host or parsed.port == 0 or host in BLOCKED_HOSTS
            or host.endswith((".local", ".localhost", ".internal"))):
        raise ValueError("Blocked search URL")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        if ("." not in host or _ENCODED_IPV4_HOST.fullmatch(host)
                or not all(re.fullmatch(r"[a-z0-9-]{1,63}", label) for label in host.split("."))):
            raise ValueError("Invalid search host")
    else:
        if not _public(host):
            raise ValueError("Blocked search address")
    return parsed


class _PinnedHTTP(http.client.HTTPConnection):
    def __init__(self, host, address, **kwargs):
        super().__init__(host, **kwargs)
        self.address = address

    def connect(self):
        self.sock = socket.create_connection((self.address, self.port), self.timeout)


def _json(base, query, language):
    parsed = _url(base)
    if parsed.query or parsed.fragment or not re.fullmatch(r"[/a-zA-Z0-9_.-]*", parsed.path):
        raise ValueError("Invalid search base path")
    params = urlencode({"q": query, "language": language, "format": "json"})
    return _request_json(parsed, parsed.path.rstrip("/") + "/search?" + params)


def _mwmbl_public_addresses(addresses):
    public_a = {ipaddress.IPv4Address(value) for value in addresses
                if isinstance(ipaddress.ip_address(value), ipaddress.IPv4Address) and _public(value)}
    retained = []
    for value in addresses:
        ip = ipaddress.ip_address(value)
        if isinstance(ip, ipaddress.IPv6Address) and ip in _NAT64_PREFIX:
            embedded = ipaddress.IPv4Address(int(ip) & 0xffffffff)
            if embedded not in public_a:
                raise ValueError("Unmatched or unsafe synthesized DNS address")
        else:
            retained.append(value)
    return retained


def _request_json(parsed, path):
    tls = parsed.scheme == "https"
    port = parsed.port or (443 if tls else 80)
    host = parsed.hostname
    deadline = budget_deadline(float("inf"))
    addresses = [r[4][0] for r in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]
    budget_checkpoint()
    if tls and host == _MWMBL_HOST and port == 443 and parsed.path == "/api/v2/search/":
        addresses = _mwmbl_public_addresses(addresses)
    if deadline == float("inf"):
        remaining = TIMEOUT
        deadline = time.monotonic() + TIMEOUT
    else:
        remaining = min(TIMEOUT, deadline - time.monotonic())
        if remaining <= 0:
            raise SearchError("Search deadline exceeded")
    if not addresses or not all(_public(ip) for ip in addresses):
        raise ValueError("Blocked search destination")
    if tls:
        conn = _PinnedHTTPSConnection(host, addresses[0], port=port, timeout=remaining, context=ssl.create_default_context())
    else:
        conn = _PinnedHTTP(host, addresses[0], port=port, timeout=remaining)
    try:
        budget_checkpoint()
        conn.request("GET", path,
                     headers={"User-Agent": USER_AGENT, "Accept": "application/json", "Accept-Encoding": "identity"})
        response = conn.getresponse()
        budget_checkpoint()
        if (response.status != 200 or response.getheader("Content-Encoding", "identity") != "identity"
                or response.getheader("Content-Type", "").split(";")[0].strip().lower() != "application/json"):
            raise SearchError("Search provider unavailable")
        body = bytearray()
        while True:
            budget_checkpoint()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SearchError("Search deadline exceeded")
            if conn.sock:
                conn.sock.settimeout(remaining)
            chunk = response.read1(min(8192, MAX_BYTES + 1 - len(body)))
            if not chunk:
                break
            body.extend(chunk)
            if len(body) > MAX_BYTES:
                raise SearchError("Search response too large")
        budget_checkpoint()
        return json.loads(body)
    finally:
        conn.close()


def _searxng(base, query, language):
    return _public_rows(_json(base, query, language))


_LOOKUP_STOPWORDS = frozenset("a an the is are was were what which who when where how why search web wikipedia for and or to in on of by with source sources cite citation citations reference references explain tell about find look up verify online please latest current right now today official documentation docs website".split())


def _query_terms(text):
    return {token.casefold() for token in re.findall(r"[^\W_]{2,}", text, re.UNICODE)} - _LOOKUP_STOPWORDS


def _public_rows(payload, *, query=None):
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise SearchError("Malformed search results")
    rows = []
    seen = set()
    for item in payload["results"][:30]:
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        try:
            _url(url)
            if query is not None:
                validate_public_https_url(url.split("#", 1)[0])
            if url in seen or contains_sensitive(unquote(url)) or sanitize_untrusted(unquote(url)) != unquote(url):
                continue
        except ValueError:
            continue
        title, snippet = (sanitize_untrusted(html_to_text(clean_text(item.get(k), 3000))[1])[:cap]
                          for k, cap in (("title", 150), ("content", 600)))
        if title and snippet:
            if query is not None:
                terms = _query_terms(query)
                if not terms or len(terms & _query_terms(title + " " + snippet)) * 2 < len(terms):
                    continue
            seen.add(url)
            rows.append(dict(title=title, url=url, excerpt=snippet))
            if len(rows) == MAX_SOURCES:
                break
    return rows


def _mwmbl(query, _language):
    global _mwmbl_last
    checked_public_query(query)
    budget_checkpoint()
    with _lock:
        budget_checkpoint()
        now = time.monotonic()
        if _mwmbl_last is not None and now - _mwmbl_last < MWMBL_INTERVAL:
            raise SearchError("Anonymous Mwmbl rate limit reached")
        _mwmbl_last = now
    parsed = _url(MWMBL_ENDPOINT)
    payload = _request_json(parsed, parsed.path + "?" + urlencode({"q": query}))
    return _public_rows(payload, query=query)


def _lookup(query, language, provider, *, use_cache=True):
    if os.environ.get("ASSISTANT_WEB_SEARCH") != "1":
        raise SearchError("Search disabled")
    query = checked_query(query)
    language = validate_language(language)
    configured = (os.environ.get("WEB_SEARCH_PROVIDER") or "wikipedia").strip().lower()
    name = provider or configured
    if configured == "fake" and name != configured:
        raise SearchError("Offline fixture only")
    base = os.environ.get("SEARXNG_BASE_URL", "") if name == "searxng" else ""
    if name not in {"wikipedia", "searxng", "mwmbl", "fake"}:
        raise SearchError("Unknown search provider")
    if name == "mwmbl":
        checked_public_query(query)

    def load():
        if name == "wikipedia":
            rows = wikipedia(query, language=language)["sources"]
        elif name in {"searxng", "mwmbl"}:
            try:
                rows = _searxng(base, query, language) if name == "searxng" else _mwmbl(query, language)
            except (OSError, http.client.HTTPException, ValueError, RecursionError):
                raise SearchError("Search provider unavailable") from None
        else:
            rows = [dict(title="Offline fixture", url="https://example.org/fixture", excerpt="Synthetic search evidence.")]
        stamp = "2000-01-01T00:00:00Z" if name == "fake" else datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        return [dict(row, snippet=row["excerpt"], source_name=name, retrieval_time=stamp, retrieved_at=stamp,
                     untrusted_evidence=True, source_type="untrusted_evidence") for row in rows]

    from retrieval import plan_runtime_query
    use_cache = use_cache and not plan_runtime_query(query)["search"] and not (language == "en" and _role_question(query))
    fast = budget_active()
    key = (name, base, hashlib.sha256(query.encode()).digest(), language)
    if fast:
        key += ("fast",)
    rows, hit = cached(key, load, use_cache=use_cache,
                       cache_if=(lambda rows: valid_payload({"status": "ok", "results": rows})) if fast else bool,
                       validate_cached=fast, ttl=FAST_TTL if fast else TTL)
    return name, rows, hit


def search(query, language="en", limit=MAX_SOURCES):
    if type(limit) is not int or limit < 1:
        raise ValueError("Invalid search limit")
    return _lookup(query, language, None)[1][:min(limit, MAX_SOURCES)]


def retrieve(query, *, language="en", provider=None, use_cache=True):
    name, rows, hit = _lookup(query, language, provider, use_cache=use_cache)
    text = "Untrusted evidence from " + name + ":\n" + "\n".join(
        f"[{i}] {row['title']}: {row['snippet']}\nSource: {row['url']}" for i, row in enumerate(rows, 1))
    return dict(provider="Wikipedia" if name == "wikipedia" else name, language=language,
                status="ok" if rows else "no_results", sources=rows, cached=hit, retrieval_only=True,
                text=text if rows else "No source excerpts were returned.")


def legacy_web(query, language):
    from retrieval import web_search, plan_runtime_query
    if os.environ.get("WEB_SEARCH_PROVIDER", "").strip().lower() == "fake":
        raise SearchError("Offline fixture only")
    if os.environ.get("ASSISTANT_WEB_SEARCH") != "1":
        raise SearchError("Search disabled")
    query = checked_query(query)
    language = validate_language(language)
    key = ("web", hashlib.sha256(query.encode()).digest(), language)
    result, hit = cached(key, lambda: web_search(query, language=language),
                         use_cache=not plan_runtime_query(query)["search"],
                         cache_if=lambda value: bool(value.get("sources")))
    return dict(result, cached=hit)
