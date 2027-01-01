import json
import os
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src", ROOT / "packages", ROOT / "services"):
    sys.path.insert(0, str(path))
from search_budget import BudgetExpired, budget_checkpoint, budget_deadline, race_search
import search_budget
from retrieval import search_runtime_web
import search_providers
from orchestrator.runtime import Runtime
from orchestrator.ollama_backend import OllamaBackend
from tools.planner import plan_query

STAMP = "2025-01-01T00:00:00Z"


def row(url="https://example.org/source"):
    return {"url": url, "title": "Synthetic source", "excerpt": "Synthetic public evidence.", "retrieved_at": STAMP}


def result(url="https://example.org/source"):
    return {"status": "ok", "results": [row(url)]}


class FastPublicSearchTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"KEYE_FAST_SEARCH": "1", "ASSISTANT_WEB_SEARCH": "1", "WEB_SEARCH_PROVIDER": "wikipedia", "KEYE_FAST_SEARCH_SECONDARY": ""})
        self.env.start(); self.addCleanup(self.env.stop)
        self.addCleanup(self.wait_workers)

    def wait_workers(self):
        until = time.monotonic() + 1
        while time.monotonic() < until:
            if not any(t.name == "keye-bounded-public-search" for t in threading.enumerate()): return
            time.sleep(.01)
        self.fail("worker still running after synthetic test")

    def test_first_valid_only_and_global_worker_cap(self):
        with patch.object(search_budget, "SEARCH_SECONDS", .15):
            self.assertEqual(race_search([lambda: result("http://127.0.0.1/private"), lambda: result()]), result())
            self.assertEqual(race_search([lambda: {"status":"ok","results":[]}])["search_reason"], "provider")
        self.wait_workers()
        release = threading.Event(); entered = threading.Barrier(3)
        def slow():
            entered.wait(timeout=1); release.wait(timeout=1); budget_checkpoint(); return result()
        records=[]
        try:
            with patch.object(search_budget, "SEARCH_SECONDS", .08):
                caller = threading.Thread(target=lambda: records.append(race_search([slow, slow])), daemon=True); caller.start()
                entered.wait(timeout=1)
                self.assertEqual(race_search([lambda: result()])["search_reason"], "capacity")
                caller.join(.5)
                self.assertEqual(records[0]["search_reason"], "deadline")
                self.assertEqual(race_search([lambda: result()])["search_reason"], "capacity")
        finally:
            release.set()
        self.wait_workers()
        self.assertEqual(race_search([lambda: result()]), result())

    def test_priority_race_prefers_live_broad_provider_over_quick_reference(self):
        broad = result("https://numpy.org/doc/")
        fallback = result("https://en.wikipedia.org/wiki/NumPy")
        def slow_broad():
            time.sleep(.03); budget_checkpoint(); return broad
        with patch.object(search_budget, "SEARCH_SECONDS", .2):
            self.assertEqual(race_search([slow_broad, lambda: fallback], prefer_primary=True), broad)
            self.assertEqual(race_search([lambda: {"status": "no_results", "results": []}, lambda: fallback], prefer_primary=True), fallback)
        self.wait_workers()
        release = threading.Event()
        def stuck():
            release.wait(1); budget_checkpoint(); return broad
        try:
            with patch.object(search_budget, "SEARCH_SECONDS", .05):
                self.assertEqual(race_search([stuck, lambda: fallback], prefer_primary=True), fallback)
        finally:
            release.set(); self.wait_workers()

    def test_broad_provider_fallback_never_overrides_requested_official_or_role_source(self):
        calls = []
        def fixture(query, *, provider, use_cache):
            calls.append(provider)
            return {"status": "ok", "sources": [row("https://en.wikipedia.org/wiki/NumPy")] if provider == "wikipedia" else []}
        with patch.dict(os.environ, {"WEB_SEARCH_PROVIDER": "mwmbl"}), patch("search_providers.retrieve", side_effect=fixture):
            self.assertEqual(search_runtime_web("NumPy", fake_mode=False)["status"], "ok")
            self.assertEqual(sorted(calls), ["mwmbl", "wikipedia"])
            self.wait_workers(); calls.clear()
            self.assertEqual(search_runtime_web("NumPy official documentation", fake_mode=False)["status"], "search_unavailable")
            self.assertEqual(calls, ["mwmbl"])
            self.wait_workers(); calls.clear()
            self.assertEqual(search_runtime_web("Who is the CEO of Synthetic Company right now?", fake_mode=False)["status"], "ok")
            self.assertEqual(calls, ["wikipedia"])
            self.wait_workers(); calls.clear()
            self.assertEqual(search_runtime_web("m%79 private file", fake_mode=False)["status"], "search_unavailable")
            self.assertEqual(calls, [])

    def test_anonymous_quota_fallback_does_not_retry_at_provider_rate_limit(self):
        from web_search import SearchError
        with patch.dict(os.environ, {"WEB_SEARCH_PROVIDER": "mwmbl"}), \
                patch.object(search_providers, "_mwmbl_last", None), \
                patch.object(search_providers, "_request_json", side_effect=SearchError("HTTP 429")) as transport, \
                patch.object(search_providers, "wikipedia", return_value={"sources": [row("https://en.wikipedia.org/wiki/NumPy")]}) as wiki:
            for query in ("NumPy", "PyTorch"):
                output = search_runtime_web(query, fake_mode=False, use_cache=False, fast_budget_seconds=.3)
                self.assertEqual(output["status"], "ok")
                self.assertEqual(output["results"][0]["source_name"], "wikipedia")
                self.wait_workers()
            transport.assert_called_once()
            self.assertEqual(wiki.call_count, 2)

    def test_native_budget_override_is_bounded_and_isolated(self):
        with patch.object(search_budget, "SEARCH_SECONDS", .01):
            def late_valid():
                time.sleep(.05)
                budget_checkpoint()
                return result()
            self.assertEqual(race_search([late_valid])["search_reason"], "deadline")
            self.wait_workers()
            self.assertEqual(race_search([late_valid], seconds=.25), result())
        for invalid in (True, 0, -1, 3.1, float("inf"), float("nan"), "3"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                race_search([lambda: self.fail("must not dispatch")], seconds=invalid)

    def test_cancellation_prevents_new_stage_and_cache(self):
        release = threading.Event(); after=[]
        def slow():
            release.wait(1)
            try: budget_checkpoint()
            except BudgetExpired: after.append("canceled"); raise
            after.append("unexpected stage"); return result()
        with patch.object(search_budget, "SEARCH_SECONDS", .03):
            self.assertEqual(race_search([slow])["search_reason"], "deadline")
        release.set(); self.wait_workers()
        self.assertEqual(after,["canceled"])

    def test_opt_in_and_provider_configuration_preserved(self):
        calls=[]
        def retrieve_fixture(query, *, provider, use_cache):
            calls.append((query, provider, use_cache, budget_deadline(float("inf"))))
            return {"status":"ok","sources":[row()]}
        with patch("search_providers.retrieve",side_effect=retrieve_fixture):
            self.assertEqual(search_runtime_web("Python guide",fake_mode=False)["status"],"ok")
            self.assertTrue(calls[-1][2]); self.assertLess(calls[-1][3],float("inf"))
            self.assertEqual(search_runtime_web("Who is the CEO of Synthetic Company right now?",fake_mode=False)["status"],"ok")
            self.assertFalse(calls[-1][2])
            with patch.dict(os.environ,{"KEYE_FAST_SEARCH":"0"}):
                self.assertEqual(search_runtime_web("Python guide",fake_mode=False)["status"],"ok")
                self.assertEqual(calls[-1][3],float("inf"))
            with patch.dict(os.environ,{"ASSISTANT_WEB_SEARCH":"0"}):
                previous=len(calls); self.assertEqual(search_runtime_web("Python guide",fake_mode=False)["status"],"search_unavailable"); self.assertEqual(len(calls),previous)

    def test_secondary_explicit_public_https_only_and_role_not_downgraded(self):
        calls=[]
        def fake(query, *, provider, use_cache):
            calls.append(provider)
            return {"status":"ok","sources":[row()] if provider=="searxng" else []}
        with patch("search_providers.retrieve",side_effect=fake):
            for base in ("", "http://search.example.org", "https://127.0.0.1"):
                calls.clear()
                with patch.dict(os.environ,{"KEYE_FAST_SEARCH_SECONDARY":"searxng","SEARXNG_BASE_URL":base}):
                    self.assertEqual(search_runtime_web("Python guide",fake_mode=False)["status"],"search_unavailable")
                self.assertEqual(calls,["wikipedia"])
            with patch.dict(os.environ,{"KEYE_FAST_SEARCH_SECONDARY":"searxng","SEARXNG_BASE_URL":"https://search.example.org"}):
                calls.clear(); self.assertEqual(search_runtime_web("Python guide",fake_mode=False)["status"],"ok"); self.assertEqual(set(calls),{"wikipedia","searxng"})
                self.wait_workers()
                calls.clear(); self.assertEqual(search_runtime_web("Who is the CEO of Synthetic Company right now?",fake_mode=False)["status"],"search_unavailable"); self.assertEqual(calls,["wikipedia"])

    def test_stable_cache_normalized_spaces_and_fresh_role_no_cache(self):
        with search_providers._lock: search_providers._cache.clear(); search_providers._calls.clear()
        self.addCleanup(lambda: search_providers._cache.clear())
        self.addCleanup(lambda: search_providers._calls.clear())
        with patch("search_providers.wikipedia",return_value={"sources":[row()]}) as fixture:
            self.assertFalse(search_runtime_web("Python   guide",fake_mode=False)["cached"])
            self.assertTrue(search_runtime_web("Python guide",fake_mode=False)["cached"])
            self.assertEqual(fixture.call_count,1)
            self.assertFalse(search_providers.retrieve("Python guide", language="hi")["cached"])
            self.assertTrue(search_providers.retrieve("Python   guide", language="hi")["cached"])
            self.assertEqual(fixture.call_count,2)
            for _ in range(2):
                self.assertFalse(search_runtime_web("CEO Synthetic Company",fake_mode=False)["cached"])
            self.assertEqual(fixture.call_count,4)

    def test_fast_cache_hour_and_default_cache_isolated(self):
        with search_providers._lock:
            search_providers._cache.clear()
            search_providers._calls.clear()
        self.addCleanup(lambda: search_providers._cache.clear())
        self.addCleanup(lambda: search_providers._calls.clear())
        with patch("search_providers.wikipedia", return_value={"sources":[row()]}) as fixture:
            start = time.monotonic()
            self.assertFalse(search_runtime_web("Python guide",fake_mode=False)["cached"])
            key = ("wikipedia", "", __import__("hashlib").sha256(b"Python guide").digest(), "en")
            self.assertGreaterEqual(search_providers._cache[key+("fast",)][0], start+3600)
            with patch.dict(os.environ, {"KEYE_FAST_SEARCH":"0"}):
                self.assertFalse(search_runtime_web("Python guide",fake_mode=False)["cached"])
                self.assertLess(search_providers._cache[key][0], start+605)
            self.assertTrue(search_runtime_web("Python   guide",fake_mode=False)["cached"])
            with search_providers._lock:
                search_providers._cache[key+("fast",)] = (time.monotonic()-1,[row()])
            self.assertFalse(search_runtime_web("Python guide",fake_mode=False)["cached"])
            self.assertEqual(fixture.call_count,3)

    def test_invalid_empty_expired_and_preexisting_invalid_cache_never_reused(self):
        with search_providers._lock: search_providers._cache.clear(); search_providers._calls.clear()
        self.addCleanup(lambda: search_providers._cache.clear())
        self.addCleanup(lambda: search_providers._calls.clear())
        for sources in ([row("http://127.0.0.1/private")], [], [{**row(), "title":""}]):
            with patch("search_providers.wikipedia",return_value={"sources":sources}) as provider:
                for _ in range(2):
                    self.assertEqual(search_runtime_web("Python guide",fake_mode=False)["status"],"search_unavailable")
                self.assertEqual(provider.call_count,2)
                self.assertFalse(search_providers._cache)
        key=("wikipedia", "", __import__("hashlib").sha256(b"Python guide").digest(), "en", "fast")
        with search_providers._lock: search_providers._cache[key]=(time.monotonic()+60,[row("http://127.0.0.1/private")])
        with patch("search_providers.wikipedia",return_value={"sources":[row()]}) as provider:
            self.assertFalse(search_runtime_web("Python guide",fake_mode=False)["cached"])
            self.assertEqual(provider.call_count,1)
        with search_providers._lock: search_providers._cache[key]=(time.monotonic()-1,[row()])
        with patch("search_providers.wikipedia",return_value={"sources":[row()]}) as provider:
            self.assertFalse(search_runtime_web("Python guide",fake_mode=False)["cached"])
            self.assertEqual(provider.call_count,1)
        with search_providers._lock: search_providers._cache.clear()
        released=threading.Event()
        def slow(*args,**kwargs):
            released.wait(1); return {"sources":[row()]}
        with patch.object(search_budget,"SEARCH_SECONDS",.03), patch("search_providers.wikipedia",side_effect=slow):
            self.assertEqual(search_runtime_web("Python guide",fake_mode=False)["search_reason"],"deadline")
            released.set(); self.wait_workers()
            self.assertFalse(search_providers._cache)
        with patch("search_providers.wikipedia",return_value={"sources":[row()]}) as provider:
            self.assertFalse(search_runtime_web("Python guide",fake_mode=False)["cached"])
            self.assertEqual(provider.call_count,1)

    def test_orchestrator_fast_cache_only_stable_educational_queries(self):
        from orchestrator.retrieval import search_and_fetch
        with search_providers._lock: search_providers._cache.clear(); search_providers._calls.clear()
        self.addCleanup(lambda: search_providers._cache.clear())
        self.addCleanup(lambda: search_providers._calls.clear())
        with patch("search_providers.wikipedia",return_value={"sources":[row()]}) as fixture:
            self.assertFalse(search_and_fetch("Python   guide",fake_mode=False)["cached"])
            self.assertTrue(search_and_fetch("Python guide",fake_mode=False)["cached"])
            for _ in range(2):
                self.assertFalse(search_and_fetch("latest Python guide",fake_mode=False)["cached"])
            self.assertEqual(fixture.call_count,3)

    def test_runtime_timeout_fail_closed_and_privacy_routes(self):
        backend=OllamaBackend(host="http://127.0.0.1:11434",model="keye-v1-tuned:latest")
        runtime=Runtime(model_one_mode=True,backend="ollama",ollama_backend=backend)
        with patch.object(backend,"stream",side_effect=AssertionError("no model on required search miss")), patch("orchestrator.runtime.search_and_fetch",return_value={"status":"search_unavailable","results":[],"search_reason":"deadline"}) as provider:
            events="".join(runtime.stream_sse({"prompt":"Who is the CEO of Synthetic Company right now?","retrieval":True},"r","m"))
            text = "".join(json.loads(block.split("data: ", 1)[1])["delta"] for block in events.strip().split("\n\n") if block.startswith("event: message.delta\n"))
            self.assertIn("within the fast search budget",text)
            self.assertIn("I could not verify this within the time budget",text)
            self.assertNotIn("https://", text)
            statuses=[json.loads(block.split("data: ",1)[1]) for block in events.strip().split("\n\n") if block.startswith("event: tool.status\n")]
            self.assertIn({"name":"web_search","state":"started"},statuses)
            self.assertIn({"name":"web_search","state":"completed"},statuses)
            self.assertIn("event: message.completed",events)
            self.assertEqual(provider.call_count,1)
            events="".join(runtime.stream_sse({"prompt":"Who is the CEO of Synthetic Company right now?","retrieval":False},"r","m"))
            text = "".join(json.loads(block.split("data: ", 1)[1])["delta"] for block in events.strip().split("\n\n") if block.startswith("event: message.delta\n"))
            self.assertIn("Web search is unavailable",text); self.assertEqual(provider.call_count,1)
        with patch("search_providers.retrieve",side_effect=AssertionError("no outbound secret")) as provider:
            self.assertEqual(search_runtime_web("api_key=syntheticsecret",fake_mode=False)["status"],"search_unavailable")
            for query in ("my company's current revenue", "mera business ka latest revenue", "ｍｙ company revenue", "m%79 company revenue", "m\u200dy company revenue", "m%2579 company revenue", "मेरी कंपनी revenue", "mi empresa revenue"):
                with patch.dict(os.environ,{"KEYE_FAST_SEARCH_SECONDARY":"searxng","SEARXNG_BASE_URL":"https://search.example.org"}):
                    self.assertEqual(search_runtime_web(query,fake_mode=False)["status"],"search_unavailable")
            provider.assert_not_called()
        self.assertFalse(plan_query("Explain a Python list")["search"])
        self.assertFalse(plan_query("Search a sorted array using binary search")["search"])
        self.assertTrue(plan_query("What is the latest price of copper?")["search"])
