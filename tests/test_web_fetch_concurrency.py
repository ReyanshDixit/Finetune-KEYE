"""Concurrent search-hit fetches keep rank order and a shared deadline."""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages"))

from tools.web_fetch import FetchError, fetch_page
from tools.web_search import search_web


def _hit(index, url=None):
    return {
        "title": f"Hit {index}",
        "url": url or f"https://example.com/p{index}",
        "excerpt": f"search excerpt {index}",
        "retrieved_at": "2026-12-24T00:00:00Z",
        "untrusted_evidence": True,
        "source_type": "untrusted_evidence",
        "provider": "fake",
    }


def _page(url, excerpt):
    return {
        "title": f"Page {url}",
        "url": url,
        "excerpt": excerpt,
        "retrieved_at": "2026-12-24T00:00:00Z",
        "untrusted_evidence": True,
        "source_type": "untrusted_evidence",
    }


class ConcurrentFetchTests(unittest.TestCase):
    def test_four_slow_pages_finish_concurrently_and_keep_hit_order(self):
        hits = [_hit(index) for index in range(4)]

        def fetcher(url):
            time.sleep(0.15)
            return _page(url, f"fetched {url}")

        with patch("tools.web_search._search_fake", return_value=hits):
            started = time.perf_counter()
            result = search_web("latency", fake_mode=True, fetch_pages=True, fetcher=fetcher)
            elapsed = time.perf_counter() - started

        self.assertLess(elapsed, 0.4)
        self.assertGreaterEqual(0.15 * 4, 0.6)
        self.assertEqual(
            [row["url"] for row in result["results"]],
            [hit["url"] for hit in hits],
        )
        self.assertEqual(
            [row["excerpt"] for row in result["results"]],
            [f"fetched {hit['url']}" for hit in hits],
        )
        self.assertEqual(result["fetch_errors"], [])

    def test_stalled_page_does_not_block_faster_hits(self):
        hits = [
            _hit(0, "https://example.com/fast-a"),
            _hit(1, "https://example.com/stall"),
            _hit(2, "https://example.com/fast-b"),
        ]

        def fetcher(url):
            if url.endswith("/stall"):
                time.sleep(0.8)
                return _page(url, "stalled page")
            time.sleep(0.05)
            return _page(url, f"fetched {url}")

        with patch("tools.web_search._search_fake", return_value=hits):
            started = time.perf_counter()
            result = search_web(
                "latency",
                fake_mode=True,
                fetch_pages=True,
                fetcher=fetcher,
                total_fetch_timeout=0.25,
            )
            elapsed = time.perf_counter() - started

        self.assertLess(elapsed, 0.5)
        self.assertEqual(
            [row["url"] for row in result["results"]],
            [hit["url"] for hit in hits],
        )
        self.assertEqual(result["results"][0]["excerpt"], "fetched https://example.com/fast-a")
        self.assertEqual(result["results"][2]["excerpt"], "fetched https://example.com/fast-b")
        self.assertEqual(result["results"][1]["excerpt"], "search excerpt 1")
        self.assertEqual(
            result["fetch_errors"],
            [{"url": "https://example.com/stall", "reason": "fetch_timeout"}],
        )

    def test_blocked_and_failing_urls_do_not_drop_valid_hits(self):
        hits = [
            _hit(0, "https://example.com/ok"),
            _hit(1, "http://127.0.0.1/secret"),
            _hit(2, "https://example.com/missing"),
            _hit(3, "https://example.com/also-ok"),
        ]

        def fetcher(url):
            if "127.0.0.1" in url:
                return fetch_page(url)
            if url.endswith("/missing"):
                raise FetchError("fetch failed")
            time.sleep(0.04)
            return _page(url, f"fetched {url}")

        with patch("tools.web_search._search_fake", return_value=hits):
            result = search_web("latency", fake_mode=True, fetch_pages=True, fetcher=fetcher)

        self.assertEqual(
            [row["url"] for row in result["results"]],
            [hit["url"] for hit in hits],
        )
        self.assertEqual(result["results"][0]["excerpt"], "fetched https://example.com/ok")
        self.assertEqual(result["results"][3]["excerpt"], "fetched https://example.com/also-ok")
        self.assertEqual(result["results"][1]["excerpt"], "search excerpt 1")
        self.assertEqual(result["results"][2]["excerpt"], "search excerpt 2")
        reasons = {row["url"]: row["reason"] for row in result["fetch_errors"]}
        self.assertEqual(reasons["http://127.0.0.1/secret"], "blocked_url")
        self.assertEqual(reasons["https://example.com/missing"], "fetch_failed")
        self.assertNotIn("https://example.com/ok", reasons)
        self.assertNotIn("https://example.com/also-ok", reasons)

    def test_injected_fetcher_still_accepts_url_only(self):
        calls = []

        def fetcher(url):
            calls.append(url)
            return _page(url, "ok")

        hits = [_hit(0)]
        with patch("tools.web_search._search_fake", return_value=hits):
            result = search_web("latency", fake_mode=True, fetch_pages=True, fetcher=fetcher)
        self.assertEqual(calls, ["https://example.com/p0"])
        self.assertEqual(result["results"][0]["excerpt"], "ok")


if __name__ == "__main__":
    unittest.main()
