from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages"))
sys.path.insert(0, str(ROOT / "services"))
sys.path.insert(0, str(ROOT / "src"))

from orchestrator.local_citations import LocalCitationTail, cited_history, unsupported_retrieval_claim
from orchestrator.reasoning import CITATION_UNVERIFIED
from orchestrator.runtime import Runtime

URL = "https://example.test/fictional"
FOOTER = f"Sources: {URL} (retrieved 0000-00-00T00:00:00.000000Z)."
BODY = "I cannot access that private database. "
HISTORY = [{"role": "assistant", "content": "Earlier public answer. Sources: https://example.test/old (retrieved 2025-01-01T00:00:00Z)."}]
REQUEST = {"prompt": "Can you access a private database?", "retrieval": False}


def events(runtime, payload):
    return [(parts[0][7:], json.loads(parts[1][6:]))
            for frame in runtime.stream_sse(payload, "r", "m") for parts in [frame.splitlines()]]


def visible(frames):
    return "".join(data["delta"] for name, data in frames if name == "message.delta")


class LocalCitationTests(unittest.TestCase):
    def test_tail_split_invariance_and_nonmarker_losslessness(self):
        for body in (BODY, "İllustration: ", "Unicode résumé. ", "Sources are not data. "):
            full = body + FOOTER
            for offset in range(len(full) + 1):
                with self.subTest(body=body, offset=offset):
                    guard = LocalCitationTail(True)
                    emitted = guard.feed(full[:offset]) + guard.feed(full[offset:]) + guard.feed("", done=True)
                    self.assertEqual(emitted, body)
                    self.assertEqual(guard.take_tail(), FOOTER)
        guard = LocalCitationTail(True)
        chunks = ["Cache", " hits", " reuse work; resources: ", URL]
        self.assertEqual([guard.feed(chunk) for chunk in chunks], chunks)
        self.assertEqual(guard.feed("", done=True), "")

    def test_structured_claim_and_ordinary_literals(self):
        self.assertTrue(unsupported_retrieval_claim(BODY + FOOTER, {}))
        self.assertTrue(unsupported_retrieval_claim(FOOTER.replace("0000-00-00T00:00:00.000000Z", "2025-01-01T00:00:00Z"), {}))
        self.assertFalse(unsupported_retrieval_claim(FOOTER, {"sources": [{"url": URL}]}))
        for value in (f"Visit {URL}.", f"Sources of sample code: {URL}", f'"{FOOTER}"',
                      f"`{FOOTER}`", f"```text\n{FOOTER}\n```", f"~~~text\n{FOOTER}\n~~~"):
            self.assertFalse(unsupported_retrieval_claim(value, {}), value)
        self.assertFalse(unsupported_retrieval_claim(FOOTER, {"raw_prompt": f"Repeat verbatim: {FOOTER}"}))
        self.assertTrue(unsupported_retrieval_claim(f'Quoted "{FOOTER}" then actual. {FOOTER}', {}))
        self.assertTrue(cited_history({"messages": HISTORY}))
        self.assertFalse(cited_history({"messages": [{"role": "user", "content": HISTORY[0]["content"]}]}))
        self.assertFalse(cited_history({"messages": HISTORY, "raw_prompt": "Write code."}))

    def test_unverified_markdown_citations_fail_closed(self):
        second = FOOTER.replace(URL, "https://example.test/another")
        for prefix in ("> ", "    ", "\t"):
            for value in (prefix + FOOTER, prefix + FOOTER + "\n" + second.replace("Sources: ", ""),
                          prefix + FOOTER + "\n\n" + second):
                self.assertTrue(unsupported_retrieval_claim(value, {}), value)
                runtime, _ = self.runtime(value)
                frames = events(runtime, REQUEST)
                self.assertEqual(frames[-1][0], "error")
                self.assertNotIn(URL, visible(frames))
                self.assertIsNone(self.cache(runtime, REQUEST))
                self.assertEqual(runtime.complete(REQUEST).text, CITATION_UNVERIFIED)
        self.assertTrue(unsupported_retrieval_claim(f'"{URL} Sources: {URL} (retrieved" 2025-01-01).', {}))

    def runtime(self, text, *, finish="stop"):
        model = Mock(model="model-one", timeout_seconds=5.0)
        model.generate.return_value = {"text": text, "completion_tokens": 40, "prompt_tokens": 100, "finish_reason": finish}
        model.stream.side_effect = lambda *args, **kwargs: iter([{"kind": "delta", "text": char} for char in text] + [
            {"kind": "done", "finish_reason": finish, "prompt_tokens": 100, "completion_tokens": 40}])
        return Runtime(model_one_mode=True, backend="ollama", ollama_backend=model), model

    def cache(self, runtime, payload):
        req, _, context = runtime.assemble(payload)
        return runtime.caches.response.get(req, req["model"], req["adapter"], context.prompt)

    def test_cross_turn_cited_history_fails_closed_before_any_bogus_delta(self):
        payload = {**REQUEST, "messages": HISTORY}
        for finish in ("stop", "length"):
            runtime, model = self.runtime(BODY + FOOTER, finish=finish)
            frames = events(runtime, payload)
            self.assertEqual(visible(frames), CITATION_UNVERIFIED)
            self.assertNotIn(URL, json.dumps(frames))
            self.assertNotIn("0000-00-00", json.dumps(frames))
            self.assertIsNone(self.cache(runtime, payload))
            self.assertEqual(runtime.complete(payload).text, CITATION_UNVERIFIED)
            self.assertIsNone(self.cache(runtime, payload))
            self.assertEqual(model.stream.call_count, 1)

    def test_no_history_holds_only_suffix_and_terminates_with_explicit_error(self):
        runtime, _ = self.runtime(BODY + FOOTER)
        frames = events(runtime, REQUEST)
        self.assertEqual(visible(frames), BODY)
        self.assertEqual(frames[-1][0], "error")
        self.assertEqual(frames[-1][1]["code"], "citation_unverified")
        self.assertNotIn(URL, json.dumps(frames))
        self.assertNotIn("message.completed", [name for name, _ in frames])
        self.assertIsNone(self.cache(runtime, REQUEST))
        self.assertEqual(runtime.complete(REQUEST).text, CITATION_UNVERIFIED)

    def test_cached_bad_response_is_rejected_and_good_response_still_cached(self):
        runtime, model = self.runtime(BODY)
        req, _, context = runtime.assemble(REQUEST)
        runtime.caches.response.set(req, req["model"], req["adapter"], context.prompt,
                                    {"text": BODY + FOOTER, "usage": {}})
        self.assertEqual(visible(events(runtime, REQUEST)), BODY)
        self.assertEqual(model.stream.call_count, 1)
        self.assertEqual(self.cache(runtime, REQUEST)["text"], BODY)
        self.assertEqual(visible(events(runtime, REQUEST)), BODY)
        self.assertEqual(model.stream.call_count, 1)

    def test_cached_bad_response_is_evicted_even_when_regeneration_fails(self):
        runtime, _ = self.runtime(BODY + FOOTER)
        req, _, context = runtime.assemble(REQUEST)
        runtime.caches.response.set(req, req["model"], req["adapter"], context.prompt,
                                    {"text": BODY + FOOTER, "usage": {}})
        self.assertEqual(events(runtime, REQUEST)[-1][0], "error")
        self.assertIsNone(self.cache(runtime, REQUEST))

    def test_quoted_code_and_ordinary_urls_remain_literal(self):
        for value in (f"Visit {URL}.", f'"{FOOTER}"', f"```text\n{FOOTER}\n```"):
            runtime, _ = self.runtime(value)
            frames = events(runtime, REQUEST)
            self.assertEqual(visible(frames), value)
            self.assertEqual(frames[-1][0], "message.completed")
            self.assertEqual(runtime.complete(REQUEST).text, value)


if __name__ == "__main__":
    unittest.main()
