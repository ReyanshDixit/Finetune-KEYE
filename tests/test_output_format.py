import http.client
import json
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from api import LocalServer
from output_format import markdown_to_safe_html, markdown_to_text, sanitize_html


class ReviewedFormats(unittest.TestCase):
    def test_active_elements(self):
        source = '<script>alert(1)</script><iframe src="x">safe</iframe><p onclick="x">ok'
        self.assertEqual(sanitize_html(source), 'alert(1)safe<p>ok</p>')

    def test_foreign_elements(self):
        source = '<svg><math><object><form><input><meta><link><embed><unknown>safe'
        self.assertEqual(sanitize_html(source), 'safe')

    def test_url_schemes(self):
        for href in ('javascript:x', 'java&#x73;cript:x', 'data:x', 'file:/x', 'vbscript:x', '//host', 'java\tscript:x'):
            self.assertEqual(sanitize_html(f'<a href="{href}">word</a>'), 'word')

    def test_link_attributes(self):
        source = '<a id="a" data-x="y" style="z" class="t" href="https://example.org/?a=1&amp;b=2">x</a>'
        self.assertEqual(sanitize_html(source), '<a href="https://example.org/?a=1&amp;b=2">x</a>')

    def test_unfinished_markup(self):
        self.assertEqual(sanitize_html('<p><strong>a < b & c'), '<p><strong>a &lt; b &amp; c</strong></p>')

    def test_unfinished_fence(self):
        self.assertEqual(markdown_to_safe_html('```py\nif x < y:'), '<pre><code>if x &lt; y:</code></pre>')

    def test_inline_format(self):
        self.assertEqual(markdown_to_text('## नमस्ते **world** _here_ `a_b`'), 'नमस्ते world here a_b')

    def test_literal_code(self):
        self.assertEqual(markdown_to_text('```py\n  a_b = x ** 2\n```'), '  a_b = x ** 2\n')

    def test_single_line_fence(self):
        source = "```a < b```"
        self.assertEqual(markdown_to_text(source), "a < b")
        self.assertEqual(markdown_to_safe_html(source), "<code>a &lt; b</code>")

    def test_raw_markup(self):
        self.assertEqual(markdown_to_safe_html('<script>x</script>'), '<p>&lt;script&gt;x&lt;/script&gt;</p>')

    def test_rendered_link(self):
        self.assertEqual(markdown_to_safe_html('**Hi** [x](javascript:bad)'), '<p><strong>Hi</strong> x</p>')


class CompletionFormats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = LocalServer(("127.0.0.1", 0), "fixture", lambda prompt, _: prompt)
        thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        thread.start()
        cls.addClassCleanup(thread.join, 3)
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(cls.server.shutdown)

    def post(self, prompt="**Hi**", **options):
        payload = {"messages": [{"role": "user", "content": prompt}], **options}
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(payload),
                         {"Authorization": "Bearer fixture", "Content-Type": "application/json"})
            response = conn.getresponse()
            self.assertEqual(response.headers.get_content_type(), "application/json")
            return response.status, response.read()
        finally:
            conn.close()

    def test_default_bytes(self):
        expected = b'{"id": "chatcmpl-fixed", "object": "chat.completion", "model": "candid-assistant", "choices": [{"index": 0, "message": {"role": "assistant", "content": "**Hi**"}, "finish_reason": "stop"}]}'
        with patch("api.uuid.uuid4") as generate:
            generate.return_value.hex = "fixed"
            self.assertEqual(self.post(), (200, expected))
            self.assertEqual(self.post(response_format="markdown"), (200, expected))

    def test_envelopes(self):
        for name, expected in (("text", "Hi"), ("markdown", "**Hi**"), ("html", "<p><strong>Hi</strong></p>")):
            status, raw = self.post(response_format=name)
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(raw)["choices"][0]["message"]["content"], expected)

    def test_invalid_formats(self):
        for value in (None, {}, [], False, "HTML", "json"):
            status, raw = self.post(response_format=value)
            self.assertEqual(status, 400)
            self.assertEqual(json.loads(raw), {"error": "invalid_response_format"})

    def test_fence_policy(self):
        self.assertEqual(self.post("```py\nx")[0], 503)
        status, raw = self.post("```py\nx", response_format="html")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["choices"][0]["message"]["content"], "<pre><code>x</code></pre>")
