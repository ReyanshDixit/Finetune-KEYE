"""SSRF-safe HTTP(S) page fetch. Retrieved text is untrusted evidence."""
from __future__ import annotations

import html
import http.client
import ipaddress
import re
import socket
import ssl
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

MAX_URL = 500
MAX_FETCH_BYTES = 128 * 1024
MAX_REDIRECTS = 3
FETCH_TIMEOUT = 8.0
MAX_EXCERPT_TOKENS = 1200
ALLOWED_SCHEMES = frozenset({"http", "https"})
ALLOWED_CONTENT = ("text/html", "text/plain", "application/xhtml+xml")
BLOCKED_HOSTS = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata",
        "metadata.google.internal",
        "instance-data",
        "metadata.internal",
    }
)
USER_AGENT = "assistant-finetune/0.1 (https://github.com/ReyanshDixit)"
_TOKEN = re.compile(r"\S+")
_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_ENCODED_IPV4_HOST = re.compile(
    r"(?i)^(?:\d+|0x[0-9a-f]+|(?:0x[0-9a-f]+|\d+)(?:\.(?:0x[0-9a-f]+|\d+)){1,3})$"
)


class FetchError(ValueError):
    """Raised when a URL is blocked or the fetch cannot complete safely."""


class _TextExtractor(HTMLParser):
    skip_tags = frozenset({"script", "style", "noscript", "svg", "iframe", "template"})

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self._skip = 0
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self.skip_tags:
            self._skip += 1
        if tag == "title":
            self._in_title = True
        if tag in {"p", "div", "br", "li", "h1", "h2", "h3", "tr", "section", "article"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.skip_tags and self._skip:
            self._skip -= 1
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._skip:
            return
        if self._in_title:
            if not self.title:
                self.title = data.strip()
            return
        self.parts.append(data)


def count_tokens(text):
    if not isinstance(text, str) or not text.strip():
        return 0
    return len(_TOKEN.findall(text))


def cap_tokens(text, maximum=MAX_EXCERPT_TOKENS):
    tokens = _TOKEN.findall(text or "")
    if len(tokens) <= maximum:
        return " ".join(tokens)
    return " ".join(tokens[:maximum])


def html_to_text(raw):
    if not isinstance(raw, str):
        return "", ""
    parser = _TextExtractor()
    try:
        parser.feed(raw)
        parser.close()
    except Exception:
        text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", raw)
        text = re.sub(r"(?s)<[^>]+>", " ", text)
        return "", cap_tokens(" ".join(html.unescape(text).split()))
    title = " ".join(parser.title.split())
    body = cap_tokens(" ".join("".join(parser.parts).split()))
    return title, body


def _is_public_ip(address):
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif ip in _NAT64:
            ip = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
        return False
    if ip.is_multicast or ip.is_unspecified:
        return False
    return ip.is_global and str(ip) != "168.63.129.16"


def _is_ip_literal(host):
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def validate_fetch_url(url):
    if not isinstance(url, str) or not url.strip() or len(url) > MAX_URL:
        raise FetchError("invalid URL")
    parsed = urlsplit(url.strip())
    if parsed.scheme not in ALLOWED_SCHEMES:
        raise FetchError("only http and https URLs are allowed")
    if parsed.username or parsed.password:
        raise FetchError("URLs with credentials are blocked")
    host = (parsed.hostname or "").rstrip(".").casefold()
    if not host:
        raise FetchError("URL host is required")
    if host in BLOCKED_HOSTS or host.endswith(".local") or host.endswith(".internal"):
        raise FetchError("blocked host")
    if host == "localhost" or host.endswith(".localhost"):
        raise FetchError("blocked host")
    default_port = 443 if parsed.scheme == "https" else 80
    if parsed.port not in (None, default_port):
        raise FetchError("only default http and https ports are allowed")
    if _is_ip_literal(host):
        if not _is_public_ip(host):
            raise FetchError("blocked address")
    elif _ENCODED_IPV4_HOST.fullmatch(host):
        raise FetchError("blocked address")
    return parsed


def resolve_public(host, port):
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise FetchError("host could not be resolved") from exc
    addresses = []
    for info in infos:
        address = info[4][0]
        if not _is_public_ip(address):
            raise FetchError("blocked address")
        addresses.append(address)
    if not addresses:
        raise FetchError("host could not be resolved")
    return addresses


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, hostname, address, **kwargs):
        super().__init__(hostname, **kwargs)
        self._address = address

    def connect(self):
        sock = socket.create_connection((self._address, self.port), self.timeout, self.source_address)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, hostname, address, **kwargs):
        super().__init__(hostname, **kwargs)
        self._address = address

    def connect(self):
        self.sock = socket.create_connection((self._address, self.port), self.timeout, self.source_address)


def _http_get(parsed, address, timeout=FETCH_TIMEOUT):
    timeout = float(timeout)
    if timeout <= 0:
        raise FetchError("fetch deadline exceeded")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if parsed.scheme == "https":
        conn = _PinnedHTTPSConnection(
            parsed.hostname,
            address,
            port=port,
            timeout=timeout,
            context=ssl.create_default_context(),
        )
    else:
        conn = _PinnedHTTPConnection(parsed.hostname, address, port=port, timeout=timeout)
    try:
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        conn.request(
            "GET",
            path,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html,text/plain,application/xhtml+xml;q=0.9",
                "Accept-Encoding": "identity",
            },
        )
        response = conn.getresponse()
        headers = {
            key: response.getheader(key, "")
            for key in ("Content-Type", "Location", "Content-Encoding")
        }
        if headers.get("Content-Encoding", "identity") not in ("", "identity"):
            raise FetchError("compressed responses are rejected")
        body = response.read(MAX_FETCH_BYTES + 1)
        if len(body) > MAX_FETCH_BYTES:
            raise FetchError("response too large")
        return response.status, headers, body, headers.get("Location")
    except (OSError, http.client.HTTPException) as exc:
        raise FetchError("fetch failed") from exc
    finally:
        conn.close()


def _now_utc():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def fetch_page(url, *, opener=None, resolve=None, retrieved_at=None, timeout=None):
    """Fetch a public page and return title, URL, time, excerpt, and trust tags."""
    timeout = FETCH_TIMEOUT if timeout is None else float(timeout)
    if timeout <= 0:
        raise FetchError("fetch deadline exceeded")
    deadline = time.monotonic() + timeout
    current = url
    resolve = resolve or resolve_public
    for _ in range(MAX_REDIRECTS + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise FetchError("fetch deadline exceeded")
        parsed = validate_fetch_url(current)
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if opener is None:
            addresses = resolve(parsed.hostname, port)
            if not addresses:
                raise FetchError("host could not be resolved")
            status, headers, body, location = _http_get(parsed, addresses[0], timeout=remaining)
        else:
            status, headers, body, location = opener(current)
        if status in {301, 302, 303, 307, 308}:
            if not location:
                raise FetchError("redirect missing location")
            current = urljoin(current, location)
            validate_fetch_url(current)
            continue
        if status != 200:
            raise FetchError("fetch failed")
        content_type = headers.get("Content-Type", "").split(";")[0].strip().casefold()
        if content_type and content_type not in ALLOWED_CONTENT:
            raise FetchError("unexpected content type")
        if len(body) > MAX_FETCH_BYTES:
            raise FetchError("response too large")
        if isinstance(body, bytes):
            text = body.decode("utf-8", "replace")
        else:
            text = str(body)
        if content_type == "text/plain":
            title, excerpt = "", cap_tokens(" ".join(text.split()))
        else:
            title, excerpt = html_to_text(text)
        return {
            "title": title or parsed.hostname or "",
            "url": current,
            "retrieved_at": retrieved_at or _now_utc(),
            "excerpt": excerpt,
            "untrusted_evidence": True,
            "source_type": "untrusted_evidence",
        }
    raise FetchError("too many redirects")
