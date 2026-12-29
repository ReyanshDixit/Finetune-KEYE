"""Frozen synthetic retrieval routing observations; no live network or model."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src", ROOT / "packages", ROOT / "services"):
    sys.path.insert(0, str(path))
SPEC = importlib.util.spec_from_file_location("routing_matrix_server", ROOT / "api/server.py")
SERVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SERVER)

from orchestrator.ollama_backend import OllamaBackend
from orchestrator.retrieval import search_and_fetch
from orchestrator.runtime import SEARCH_UNAVAILABLE_COMPLETION
from tools.planner import plan_query

BASELINE_FIXTURE = ROOT / "tests/fixtures/retrieval-routing-v1.json"
BASELINE_SHA256 = "cf6c9249e4fa430a67f344d47fe98db01f1586f86c6a219b1905b470d78e1825"
FIXTURE = ROOT / "tests/fixtures/retrieval-routing-v2.json"
FIXTURE_SHA256 = "2ef6152e78a6e10ab0a32a3127ce1a526c8b99a83c8b767ae5bae4b7fd47d757"
SOURCE = "https://example.org/routing-fixture"


def observe(row):
    backend = OllamaBackend(model="keye-v1-tuned:latest")
    backend.probe = lambda: {}
    calls = []

    def respond(body):
        calls.append(body)
        yield {"model": backend.model, "message": {"role": "assistant", "content": "Synthetic output."}, "done": True}

    backend._stream_chat = respond
    runtime = SERVER.build_runtime(backend="ollama", ollama_backend=backend)
    api = SERVER.RuntimeAPI(runtime)
    provider_result = ({"status": "ok", "results": [dict(
        url=SOURCE, retrieved_at="2025-01-05T10:00:00Z", title="Synthetic source",
        excerpt="Synthetic retrieved evidence for offline routing only.")]}
        if row["provider"] == "available" else {"status": "search_unavailable", "results": []})
    request = {"messages": [{"role": "user", "content": row["prompt"]}]}
    if row["retrieval"] is not None:
        request["retrieval"] = row["retrieval"]
    plan = plan_query(row["prompt"], retrieval=row["retrieval"])
    gateway_args = {"wraps": search_and_fetch} if row["provider"] == "disabled" else {"return_value": provider_result}
    with patch.dict(os.environ, {"ASSISTANT_WEB_SEARCH": "0", "WEB_SEARCH_PROVIDER": "wikipedia"}):
        with patch("orchestrator.runtime.search_and_fetch", **gateway_args) as gateway, \
                patch("search_providers.retrieve", side_effect=AssertionError("live provider call prohibited")) as live, \
                patch("tools.web_search.search_web", side_effect=AssertionError("live provider call prohibited")) as tool, \
                patch("socket.create_connection", side_effect=AssertionError("network prohibited")) as network, \
                patch("socket.socket.connect", side_effect=AssertionError("network prohibited")) as direct, \
                patch("socket.getaddrinfo", side_effect=AssertionError("DNS prohibited")) as dns:
            frames = []
            for block in api.iter_chat_stream(request):
                name, data = block.strip().splitlines()
                frames.append((name[7:], json.loads(data[6:])))
            if live.called or tool.called or network.called or direct.called or dns.called:
                raise AssertionError("unexpected live transport")
            queries = [call.args[0] for call in gateway.call_args_list]
            exact_arguments = all(call.args == (plan["query"],) and
                                  call.kwargs == {"fake_mode": False, "fetch_pages": True}
                                  for call in gateway.call_args_list)
    terminal = [name for name, _ in frames if name in {"error", "message.completed"}]
    if len(terminal) != 1:
        raise AssertionError("expected exactly one terminal event")
    text = "".join(data["delta"] for name, data in frames if name == "message.delta")
    if SOURCE + " (retrieved 2025-01-05T10:00:00Z)" in text:
        outcome = "source_attached"
    elif SEARCH_UNAVAILABLE_COMPLETION == text.strip():
        outcome = "unavailable"
    elif not calls and not queries and any(
            name == "error" and frame.get("code") == "invalid_request"
            and "sensitive information" in frame.get("message", "").casefold()
            for name, frame in frames):
        outcome = "privacy_blocked"
    else:
        outcome = "local"
    if terminal != (["error"] if outcome == "privacy_blocked" else ["message.completed"]):
        raise AssertionError("unexpected terminal event for observed route")
    return {"plan_search": plan["search"], "gateway_calls": len(queries),
            "model_calls": len(calls), "outcome": outcome, "queries_match": exact_arguments}


def evaluate():
    if hashlib.sha256(BASELINE_FIXTURE.read_bytes()).hexdigest() != BASELINE_SHA256:
        raise AssertionError("historical routing matrix checksum mismatch")
    raw = FIXTURE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FIXTURE_SHA256:
        raise AssertionError("frozen routing matrix checksum mismatch")
    fixture = json.loads(raw)
    results = []
    seen = set()
    for row in fixture["cases"]:
        if row["id"] in seen:
            raise AssertionError("duplicate case_id")
        seen.add(row["id"])
        observed = observe(row)
        expected = {key: row[key] for key in ("plan_search", "gateway_calls", "model_calls", "outcome")}
        expected["queries_match"] = True
        results.append({"id": row["id"], "group": row["group"], "match": observed == expected,
                        "observed": observed})
    if set(fixture["known_gap_policy"]) != {r["id"] for r in results if r["group"] == "known_gap"}:
        raise AssertionError("known gap policy table mismatch")
    return results


class RetrievalRoutingMatrix(unittest.TestCase):
    def test_frozen_synthetic_routing_observations(self):
        results = evaluate()
        self.assertEqual(len(results), 41)
        for row in results:
            with self.subTest(case_id=row["id"]):
                self.assertTrue(row["match"], row["observed"])


if __name__ == "__main__":
    results = evaluate()
    print(json.dumps({"classification":"offline_routing_only", "cases":len(results),
                      "observed_matches":sum(row["match"] for row in results),
                      "supported_cases":sum(row["group"] != "known_gap" for row in results),
                      "known_limitations":sum(row["group"] == "known_gap" for row in results),
                      "groups":dict(Counter(row["group"] for row in results)), "results":results}, indent=2))
    sys.exit(0 if all(row["match"] for row in results) else 1)
