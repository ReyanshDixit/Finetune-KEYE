"""Hand-authored offline format contract cases, separate from model adherence."""
import collections
import http.client
import json
import re
import sys
import threading
import unittest
from html.parser import HTMLParser
from pathlib import Path
from unittest import mock
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from api import Handler, LocalServer, validate_generation
from output_format import markdown_to_safe_html, markdown_to_text, sanitize_html

CORPUS = Path(__file__).parent / "fixtures" / "format_cases_v1.jsonl"
DISTRIBUTION = {"markdown_to_text": 25, "markdown_to_safe_html": 25,
                "sanitize_html": 20, "json_envelope": 15, "code_fence": 15}
RENDERERS = {"markdown_to_text": markdown_to_text,
             "markdown_to_safe_html": markdown_to_safe_html, "sanitize_html": sanitize_html}
ALLOWED_HTML = set("p br strong em code pre ul ol li blockquote h1 h2 h3 h4 table thead tbody tr th td a hr".split())


class FragmentAudit(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.security = []
        self.balanced = True

    def handle_starttag(self, tag, attrs):
        if tag not in ALLOWED_HTML:
            self.security.append(f"unapproved tag {tag}")
        for key, value in attrs:
            if tag != "a" or key != "href":
                self.security.append(f"unapproved attribute {tag}.{key}")
            elif not value or urlsplit(value).scheme not in {"http", "https", "mailto"}:
                self.security.append(f"unapproved link scheme: {value!r}")
        if tag not in {"br", "hr"}:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if not self.stack or self.stack[-1] != tag:
            self.balanced = False
        else:
            self.stack.pop()

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in {"br", "hr"}:
            self.handle_endtag(tag)


def audit_html(content):
    parser = FragmentAudit()
    parser.feed(content)
    parser.close()
    return parser.balanced and not parser.stack, parser.security


def complete_markdown(content):
    opened = None
    for line in content.splitlines():
        match = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        if not match:
            continue
        marker, suffix = match.groups()
        if opened is None:
            if suffix.endswith(marker):
                continue
            opened = marker
        elif marker[0] == opened[0] and len(marker) >= len(opened) and not suffix.strip():
            opened = None
    return opened is None


def json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def decode_response(raw):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=json_object,
                      parse_constant=reject_constant)


def completion(server, spec):
    server.generator = lambda _prompt, _maximum: spec["generated"]
    body = {"messages": [{"role": "user", "content": "Return the supplied fixture."}]}
    if "format" in spec:
        body["response_format"] = spec["format"]
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body),
                     {"Authorization": "Bearer fixture", "Content-Type": "application/json"})
        reply = conn.getresponse()
        return reply.status, reply.headers.get_content_type(), reply.read()
    finally:
        conn.close()


def serialize_fixture(spec):
    handler = object.__new__(Handler)
    handler.send_response = mock.Mock()
    handler.send_header = mock.Mock()
    handler.end_headers = mock.Mock()
    handler.wfile = mock.Mock()
    handler.reply(200, spec["serialize"])
    status = handler.send_response.call_args.args[0]
    headers = dict(call.args for call in handler.send_header.call_args_list)
    raw = handler.wfile.write.call_args.args[0]
    return status, headers["Content-Type"].split(";")[0], raw


def check_case(server, case):
    criterion = case["criterion"]
    expected = case["expected"]
    security = []
    envelope_valid = fence_complete = None
    if criterion in RENDERERS:
        result = RENDERERS[criterion](case["input"])
        if criterion != "markdown_to_text":
            balanced, security = audit_html(result)
            if not balanced:
                return False, f"unbalanced fragment: {result!r}", None, None, security
        return result == expected, f"expected {expected!r}, observed {result!r}", None, None, security

    spec = json.loads(case["input"])
    status, content_type, raw = (serialize_fixture(spec) if "serialize" in spec
                                 else completion(server, spec))
    result = decode_response(raw)
    if status == 200:
        content = result["choices"][0]["message"]["content"]
        envelope_valid = content_type == "application/json" and isinstance(content, str)
    else:
        content = result.get("error")
        envelope_valid = content_type == "application/json" and isinstance(content, str)
    passed = (envelope_valid and status == expected["status"] and content == expected["content"])
    if "usage" in expected:
        wanted = expected["usage"]
        passed &= ("usage" not in result if wanted == "absent" else result.get("usage") == wanted)
    if "extension" in expected:
        passed &= result.get("extension") == expected["extension"]
    if criterion == "json_envelope":
        envelope_valid &= status == 200
    if criterion == "code_fence":
        output = spec.get("format", "markdown")
        fence_complete = True
        if status == 200 and output == "html":
            fence_complete, security = audit_html(content)
        elif status == 200:
            fence_complete = complete_markdown(content)
        passed &= fence_complete
    elif spec.get("format") == "html" and status == 200:
        balanced, security = audit_html(content)
        passed &= balanced
    detail = f"expected {expected!r}, observed status={status}, content={content!r}"
    return passed, detail, envelope_valid, fence_complete, security


def gate_passes(total, passed, envelopes, fences):
    return total == 100 and passed >= 98 and envelopes == 15 and fences == 15


class FormatCasesCorpus(unittest.TestCase):
    def test_corpus(self):
        cases = [json.loads(line) for line in CORPUS.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(cases), 100)
        self.assertEqual(len({case["case_id"] for case in cases}), 100)
        self.assertEqual(len({case["input"] for case in cases}), 100)
        self.assertEqual(collections.Counter(c["criterion"] for c in cases), DISTRIBUTION)
        self.assertTrue(all(c["expected"] not in (None, "", {}) for c in cases))
        server = LocalServer(("127.0.0.1", 0), "fixture", lambda prompt, _: prompt)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        passed = collections.Counter()
        failed = collections.defaultdict(list)
        security_findings = []
        envelope_valid = fence_complete = 0
        try:
            for case in cases:
                category = case["criterion"]
                try:
                    ok, detail, envelope, fence, security = check_case(server, case)
                except Exception as exc:
                    ok, detail, envelope, fence, security = False, repr(exc), False, False, []
                if category == "json_envelope":
                    envelope_valid += bool(envelope)
                if category == "code_fence":
                    fence_complete += bool(fence)
                if security:
                    security_findings.append({"case_id": case["case_id"], "findings": security})
                if ok:
                    passed[category] += 1
                else:
                    failed[category].append({"case_id": case["case_id"], "detail": detail})
        finally:
            server.shutdown()
            server.server_close()
            thread.join(3)
        total_passed = sum(passed.values())
        breakdown = {
            key: {"total": count, "passed": passed[key], "failed": len(failed[key]),
                  "pass_rate": round(passed[key] / count, 6)}
            for key, count in DISTRIBUTION.items()
        }
        print(json.dumps({"total": len(cases), "passed": total_passed,
                          "failed": len(cases) - total_passed, "rate": total_passed / len(cases),
                          "per_criterion": breakdown, "envelope_valid": envelope_valid,
                          "code_fence_complete": fence_complete,
                          "defects": dict(failed), "security_findings": security_findings},
                         ensure_ascii=False, indent=2), flush=True)
        self.assertTrue(gate_passes(len(cases), total_passed, envelope_valid, fence_complete),
                        "offline format acceptance gate failed; see complete breakdown")

    def test_acceptance_gate_boundaries(self):
        self.assertTrue(gate_passes(100, 98, 15, 15))
        self.assertFalse(gate_passes(100, 97, 15, 15))
        self.assertFalse(gate_passes(100, 99, 14, 15))
        self.assertFalse(gate_passes(100, 99, 15, 14))
        self.assertFalse(gate_passes(99, 99, 15, 15))


class CodeFenceValidationRegression(unittest.TestCase):
    def accepted(self, source):
        result = validate_generation(source, output="markdown")
        self.assertEqual(result.content, source)

    def rejected(self, source):
        with self.assertRaisesRegex(ValueError, "Incomplete code fence"):
            validate_generation(source, output="markdown")

    def test_shorter_inner_line_is_content(self):
        """A shorter marker inside a valid longer block is not a closing fence."""
        self.accepted("````text\n```inner\n````")

    def test_equal_length_close(self):
        """An equal-length closer preserves the original fenced Markdown."""
        self.accepted("````py\nx = 1\n````")

    def test_longer_close(self):
        """A longer same-character closer is valid."""
        self.accepted("````py\nx = 2\n`````")

    def test_shorter_close_rejected(self):
        """A shorter marker alone must not close the longer opening fence."""
        self.rejected("````py\nx = 3\n```")

    def test_mismatched_character_rejected(self):
        """Backticks cannot close a tilde block."""
        self.rejected("~~~py\nx = 4\n```")

    def test_unclosed_backticks_rejected(self):
        """The pre-existing incomplete Markdown rejection stays enforced."""
        self.rejected("```py\nx = 5")

    def test_inline_span_not_a_fence(self):
        """Inline code spans in prose must not open fenced blocks."""
        self.accepted("Use `x` and ``a ` b`` in prose.")

    def test_indented_list_fence(self):
        """A complete indented list fence keeps its existing accepted content."""
        self.accepted("- Example\n  ```py\n  x = 6\n  ```")

    def test_unclosed_tildes_rejected(self):
        """Tilde fence completeness is enforced before the formatter."""
        self.rejected("~~~py\nx = 7")

    def test_different_marker_inside_block(self):
        """A different marker remains literal until a matching closer arrives."""
        self.accepted("~~~~text\n````\n~~~~")

    def test_suffix_is_not_a_closer(self):
        """A same-character run with a non-whitespace suffix remains content."""
        self.rejected("```py\nx = 8\n```not-a-closer")

    def test_trailing_whitespace_closer(self):
        """A closing fence may have trailing whitespace."""
        self.accepted("```py\nx = 9\n```  \t")


if __name__ == "__main__":
    unittest.main()
