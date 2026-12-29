"""Render a small Markdown subset without accepting model markup as HTML."""
import re
from html import escape
from html.parser import HTMLParser
from urllib.parse import urlsplit

_ALLOWED = frozenset("p br strong em code pre ul ol li blockquote h1 h2 h3 h4 table thead tbody tr th td a hr".split())
_VOID = {"br", "hr"}
_INLINE = re.compile(
    r"`([^`\n]+)`|\[([^\[\]\n]+)\]\(([^()\s]+)\)|"
    r"(?<!\w)(\*\*|__|\*|_)(?!\s)([^*_\n]+?)(?<!\s)\4(?!\w)"
)
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


class InvalidResponseFormat(ValueError):
    pass


def normalize_response_format(value="markdown"):
    if value not in ("markdown", "text", "html"):
        raise InvalidResponseFormat("invalid_response_format")
    return value


def _safe_href(value):
    if not value or re.search(r'[\s\\\x00-\x1f\x7f]', value):
        return False
    try:
        url = urlsplit(value)
        if url.scheme == "mailto":
            return bool(url.path) and not url.netloc
        return url.scheme in ("http", "https") and bool(url.hostname) and url.username is None
    except ValueError:
        return False


class _Sanitizer(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.stack = []

    def handle_data(self, data):
        self.parts.append(escape(data, quote=False))

    def handle_starttag(self, tag, attrs):
        if tag not in _ALLOWED:
            return
        extra = ""
        if tag == "a":
            href = dict(attrs).get("href")
            if not _safe_href(href):
                return
            extra = f' href="{escape(href)}"'
        self.parts.append(f"<{tag}{extra}>")
        if tag not in _VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag in _ALLOWED and tag in self.stack:
            while self.stack:
                current = self.stack.pop()
                self.parts.append(f"</{current}>")
                if current == tag:
                    break


def sanitize_html(html):
    parser = _Sanitizer()
    try:
        parser.feed(html)
        parser.close()
    except AssertionError:
        return escape(html, quote=False)
    parser.parts.extend(f"</{tag}>" for tag in reversed(parser.stack))
    return "".join(parser.parts)


def _inline(line, html):
    def literal(value):
        return escape(value, quote=False) if html else value

    parts = []
    start = 0
    for match in _INLINE.finditer(line):
        parts.append(literal(line[start:match.start()]))
        code, label, href, marker, words = match.groups()
        if code is not None:
            parts.append(f"<code>{literal(code)}</code>" if html else code)
        elif label is not None:
            parts.append(f'<a href="{escape(href)}">{literal(label)}</a>' if html else f"{label} ({href})")
        else:
            tag = "strong" if len(marker) == 2 else "em"
            parts.append(f"<{tag}>{literal(words)}</{tag}>" if html else words)
        start = match.end()
    return "".join(parts) + literal(line[start:])


def _render(text, html):
    parts = []
    fence = None
    for raw in text.splitlines(keepends=True):
        line = raw.rstrip("\r\n")
        end = raw[len(line):]
        match = _FENCE.match(line)
        if fence:
            if match and match[1].startswith(fence) and not match[2].strip():
                fence = None
                if html:
                    parts.append("</code></pre>")
            else:
                parts.append(escape(raw, quote=False) if html else raw)
        elif match and match[2].endswith(match[1]):
            code = match[2][:-len(match[1])]
            parts.append(f"<code>{escape(code, quote=False)}</code>" if html else code + end)
        elif match:
            fence = match[1]
            if html:
                parts.append("<pre><code>")
        elif line.startswith(("    ", "\t")):
            parts.append(f"<pre><code>{escape(raw, quote=False)}</code></pre>" if html else raw)
        else:
            heading = re.match(r"^ {0,3}(#{1,6})[ \t]+", line)
            tag = f"h{min(4, len(heading[1]))}" if heading else "p"
            body = _inline(line[heading.end():] if heading else line, html)
            parts.append(f"<{tag}>{body}</{tag}>" if html and body else body + end)
    if html and fence:
        parts.append("</code></pre>")
    return "".join(parts)


def markdown_to_text(text):
    return _render(text, False)


def markdown_to_safe_html(text):
    return sanitize_html(_render(text, True))


def _validate_markdown_fences(text):
    fence = None
    for line in text.splitlines():
        match = _FENCE.match(line)
        if not match:
            continue
        marker, suffix = match.groups()
        if fence is None:
            if not suffix.endswith(marker):
                fence = marker
        elif marker.startswith(fence) and not suffix.strip():
            fence = None
    if fence is not None:
        raise ValueError("Incomplete code fence")


def format_content(text, output):
    if output == "text":
        return markdown_to_text(text)
    if output == "html":
        return markdown_to_safe_html(text)
    if output == "markdown":
        _validate_markdown_fences(text)
    return text
