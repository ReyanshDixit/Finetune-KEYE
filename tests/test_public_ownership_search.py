import hashlib
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "packages", ROOT / "services"):
    sys.path.insert(0, str(path))

from context.builder import ContextBuilder
from orchestrator.ollama_backend import OllamaBackend, _VISUAL_TAG, _VISUAL_DIGEST
from orchestrator.runtime import Runtime
from tools.planner import PUBLIC_OWNERSHIP_GUIDANCE, plan_query, public_lookup_candidate
from web_search import SearchError, search

PROMPT = "Who is the owner of X?"
PINNED = (ROOT / "services/orchestrator/prompts/keye_v3.md").read_text().strip()
SOURCE = {"url": "https://example.org/ownership-fixture", "title": "Synthetic Company",
          "excerpt": "A synthetic public record names a different company as the legal owner.",
          "retrieved_at": "2025-01-01T00:00:00Z"}


def runtime():
    with patch.dict(os.environ, {}, clear=True):
        backend = OllamaBackend(host="http://127.0.0.1:11434", model=_VISUAL_TAG, expected_digest=_VISUAL_DIGEST)
    backend.long_code_enabled = False
    return Runtime(model_one_mode=True, backend="ollama", fake_mode=False,
                   ollama_backend=backend, system_prompt=PINNED, builder=ContextBuilder(retrieval_token_cap=256))


class OwnershipSearchTests(unittest.TestCase):
    def test_public_intent_and_disambiguation(self):
        for text in (PROMPT, "Who owns X?", "Who owns Twitter?", "Who owns X (social network)?",
                     "Search the web for who owns X?"):
            with self.subTest(text=text):
                plan = plan_query(text)
                self.assertTrue(plan["search"])
                self.assertIn("public_ownership", plan["reasons"])
                self.assertEqual(plan["query"], "Who owns X (social network)?")
                self.assertTrue(public_lookup_candidate(text))
        for text in ("Who owns Acme Corporation?", "Who is the owner of Acme Inc. right now?"):
            self.assertIn("public_ownership", plan_query(text)["reasons"])

    def test_private_and_ambiguous_requests_not_automatically_searched(self):
        for text in ("Am I the owner of X?", "Who owns John Smith?", "Who owns an example?",
                     "Who owns my company?", "Who is the current owner of my company?",
                     "Who owns your company?", "Search the web for who owns my company?",
                     "Who owns my company currently?", "Who is your owner?", "Who owned X in 2020?"):
            with self.subTest(text=text):
                self.assertFalse(plan_query(text)["search"])
                self.assertFalse(public_lookup_candidate(text))
        self.assertFalse(plan_query("Who owns my company?", retrieval=True)["search"])

    def test_grounded_guidance_only_with_evidence_and_pinned_prompt_unchanged(self):
        model = runtime()
        with patch("orchestrator.runtime.search_and_fetch", return_value={"status": "ok", "results": [SOURCE]}) as fetch:
            req, _, context = model.assemble({"prompt": PROMPT})
            self.assertEqual(req["query"], PROMPT)
            self.assertEqual(req["raw_prompt"], PROMPT)
            self.assertEqual(hashlib.sha256(req["system_prompt"].encode()).hexdigest(), hashlib.sha256(PINNED.encode()).hexdigest())
            self.assertIn(PUBLIC_OWNERSHIP_GUIDANCE, req["prompt"])
            self.assertNotIn(SOURCE["excerpt"], req["prompt"])
            self.assertIn(PUBLIC_OWNERSHIP_GUIDANCE, context.prompt)
            fetch.assert_called_once_with("Who owns X (social network)?", fake_mode=False, fetch_pages=True)
        with patch("orchestrator.runtime.search_and_fetch", return_value={"status": "search_unavailable", "results": []}), \
             patch.object(model.primary_model, "stream", side_effect=AssertionError("no unguided answer")):
            req, _, _ = model.assemble({"prompt": PROMPT})
            self.assertNotIn(PUBLIC_OWNERSHIP_GUIDANCE, req["prompt"])
            result = model.complete({"prompt": PROMPT})
            self.assertIn("Web search is unavailable", result.text)
        with patch("orchestrator.runtime.search_and_fetch", side_effect=AssertionError("search disabled")):
            req, _, _ = model.assemble({"prompt": PROMPT, "retrieval": False})
            self.assertNotIn(PUBLIC_OWNERSHIP_GUIDANCE, req["prompt"])

    def test_self_claim_stays_local_and_unverified(self):
        model = runtime()
        with patch("orchestrator.runtime.search_and_fetch", side_effect=AssertionError("No private query")), \
             patch.object(model.primary_model, "stream", side_effect=AssertionError("no inference for self claim")):
            result = model.complete({"prompt": "Am I the owner of X?"})
            self.assertIn("verify", result.text.lower())
            self.assertNotIn("Elon Musk", result.text)


class ScopedWikimediaConnectionTests(unittest.TestCase):
    def factory(self, *, invalid_label=False):
        connections = []
        def make(host, **kwargs):
            self.assertIn(host, {"en.wikipedia.org", "www.wikidata.org"})
            self.assertTrue(kwargs["context"].check_hostname)
            conn = Mock()
            conn.sock = Mock()
            conn.requested = []
            def request(method, path, headers):
                parsed = urlsplit(path)
                self.assertEqual((method, parsed.path), ("GET", "/w/api.php"))
                conn.requested.append(parse_qs(parsed.query))
            conn.request.side_effect = request
            def response():
                response = Mock()
                params = conn.requested[-1]
                action = params["action"][0]
                response.status = 302 if invalid_label and action == "wbgetentities" else 200
                response.getheader.side_effect = lambda name, default=None: {"Content-Type": "application/json", "Content-Encoding": "identity"}.get(name, default)
                if action == "query":
                    payload = {"query": {"pages": [{"ns": 0, "title": "Synthetic Company", "pageprops": {"wikibase_item": "Q123"}}]}}
                elif action == "wbgetclaims":
                    payload = {"claims": {"P169": [{"rank": "normal", "qualifiers": {"P580": [{"datavalue": {"value": {"time": "+2020-01-01T00:00:00Z"}}}]},
                        "mainsnak": {"snaktype": "value", "datavalue": {"value": {"entity-type": "item", "id": "Q42"}}}}]}}
                else:
                    payload = {"entities": {"Q42": {"labels": {"en": {"value": "Synthetic Person"}}}}}
                response.read1.side_effect = [json.dumps(payload).encode(), b""]
                return response
            conn.getresponse.side_effect = response
            connections.append((host, conn))
            return conn
        return make, connections

    def test_reuse_only_within_request_and_host(self):
        factory, connections = self.factory()
        with patch("web_search.http.client.HTTPSConnection", side_effect=factory):
            for _ in range(2):
                result = search("Who is the CEO of Synthetic Company?")
                self.assertEqual(result["status"], "ok")
                self.assertIn("not independently verified", result["sources"][0]["excerpt"])
        self.assertEqual([host for host, _ in connections], ["en.wikipedia.org", "www.wikidata.org"] * 2)
        self.assertEqual([len(conn.requested) for _, conn in connections], [1, 2, 1, 2])
        for _, conn in connections:
            conn.close.assert_called_once()
        self.assertGreaterEqual(connections[1][1].sock.settimeout.call_count, 5)

    def test_redirect_still_rejected_and_all_connections_closed(self):
        factory, connections = self.factory(invalid_label=True)
        with patch("web_search.http.client.HTTPSConnection", side_effect=factory):
            with self.assertRaises(SearchError):
                search("Who is the CEO of Synthetic Company?")
        self.assertEqual([host for host, _ in connections], ["en.wikipedia.org", "www.wikidata.org"])
        for _, conn in connections:
            conn.close.assert_called_once()

    def test_reused_socket_failure_becomes_search_error_and_closes_scope(self):
        factory, connections = self.factory()
        def fail_on_reuse(host, **kwargs):
            conn = factory(host, **kwargs)
            if host == "www.wikidata.org":
                conn.sock.settimeout.side_effect = [None, None, None, OSError("synthetic socket closed")]
            return conn
        with patch("web_search.http.client.HTTPSConnection", side_effect=fail_on_reuse):
            with self.assertRaises(SearchError):
                search("Who is the CEO of Synthetic Company?")
        self.assertEqual([len(conn.requested) for _, conn in connections], [1, 1])
        for _, conn in connections:
            conn.close.assert_called_once()
