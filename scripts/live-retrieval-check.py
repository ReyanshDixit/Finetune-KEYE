#!/usr/bin/env python3
"""Opt-in live Wikipedia/web retrieval diagnostic. Not part of offline CI."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retrieval import web_search
from web_search import SearchError, search


def main():
    if os.environ.get("ASSISTANT_LIVE_RETRIEVAL") != "1":
        raise SystemExit("Set ASSISTANT_LIVE_RETRIEVAL=1 to run the live provider diagnostic")
    query = sys.argv[1] if len(sys.argv) > 1 else "OpenTelemetry"
    report = {"query": query, "wikipedia": None, "web": None}
    try:
        wiki = search(query)
        report["wikipedia"] = {
            "status": wiki.get("status"),
            "sources": len(wiki.get("sources", [])),
            "retrieval_only": wiki.get("retrieval_only"),
        }
    except (SearchError, ValueError) as exc:
        report["wikipedia"] = {"status": "error", "error": type(exc).__name__}
    try:
        web = web_search(query)
        report["web"] = {
            "status": web.get("status"),
            "sources": len(web.get("sources", [])),
            "retrieval_only": web.get("retrieval_only"),
            "sanitized": web.get("sanitized"),
        }
    except (SearchError, ValueError) as exc:
        report["web"] = {"status": "error", "error": type(exc).__name__}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    wiki_ok = report["wikipedia"] and report["wikipedia"].get("status") in {"ok", "no_results"}
    web_ok = report["web"] and report["web"].get("status") in {"ok", "no_results"}
    raise SystemExit(0 if wiki_ok or web_ok else 1)


if __name__ == "__main__":
    main()
