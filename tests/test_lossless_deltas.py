"""Lossless message.delta reconstruction for fake, cache, and SSE paths."""
from __future__ import annotations

import importlib.util
import json
import sys
import threading
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages"))
sys.path.insert(0, str(ROOT / "services"))

from orchestrator.fake_model import FakeModel
from orchestrator.runtime import Runtime
from orchestrator.sse import delta_event
from orchestrator.stream import (
    INTERNAL_COMPLETE,
    INTERNAL_DELTA,
    iter_contract_sse,
    iter_internal_stream,
    iter_text_chunks,
)

_SERVER_PATH = ROOT / "api" / "server.py"
_SPEC = importlib.util.spec_from_file_location("runtime_api_server_lossless", _SERVER_PATH)
_SERVER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SERVER)
make_server = _SERVER.make_server

USAGE = {
    "prompt_tokens": 8,
    "completion_tokens": 6,
    "cached_tokens": 0,
    "retrieval_tokens": 0,
    "compression_ratio": 1.0,
}

SAMPLES = (
    "",
    "   ",
    "alpha beta gamma delta epsilon",
    "one two three four five six seven eight nine",
    "hello\n  world",
    "def add(a, b):\n    return a + b\n",
    "- item one\n- item two\n- item three",
    "```python\nprint('hi')\n```",
    "  leading and trailing  ",
    "a\tb  c\td",
    "keep   multiple    spaces",
    "नमस्ते दुनिया यह एक परीक्षण है।",
    "Hello 世界\nsegunda línea\tऔर हिंदी",
    "first line\n\nsecond line\n",
)


def parse_sse(payload):
    frames = []
    text = payload.decode("utf-8") if isinstance(payload, (bytes, bytearray)) else payload
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        lines = block.splitlines()
        frames.append({"event": lines[0][7:], "data": json.loads(lines[1][6:])})
    return frames


def joined_deltas(events):
    return "".join(event.text for event in events if event.kind == INTERNAL_DELTA)


def sse_delta_text(frames):
    if frames and isinstance(frames[0], str):
        frames = parse_sse("".join(frames))
    return "".join(frame["data"]["delta"] for frame in frames if frame["event"] == "message.delta")


class FixedTextModel(FakeModel):
    def __init__(self, text):
        super().__init__("primary")
        self.fixed_text = text

    def generate(self, prompt, max_output_tokens, task="answer"):
        payload = super().generate(prompt, max_output_tokens, task=task)
        if task == "answer":
            payload["text"] = self.fixed_text
            payload["completion_tokens"] = max(1, len(self.fixed_text.split()) or 0)
        return payload


class LosslessDeltaUnitTests(unittest.TestCase):
    def test_chunks_concatenate_to_original_text(self):
        for sample in SAMPLES:
            with self.subTest(sample=sample):
                chunks = list(iter_text_chunks(sample, chunk_tokens=4))
                self.assertTrue(chunks)
                self.assertEqual("".join(chunks), sample)

    def test_internal_stream_reconstructs_whitespace_and_unicode(self):
        for sample in SAMPLES:
            with self.subTest(sample=sample):
                events = list(iter_internal_stream(sample, USAGE, chunk_tokens=4))
                self.assertEqual(joined_deltas(events), sample)
                complete = next(event for event in events if event.kind == INTERNAL_COMPLETE)
                self.assertEqual(complete.text, sample)

    def test_five_word_boundary_keeps_the_separating_space(self):
        text = "alpha beta gamma delta epsilon"
        chunks = list(iter_text_chunks(text, chunk_tokens=4))
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual("".join(chunks), text)
        self.assertTrue(chunks[0].endswith(" "))
        self.assertEqual(chunks[1], "epsilon")

    def test_contract_sse_json_roundtrip_keeps_newlines_and_tabs(self):
        text = "Title\n\n\tdef indented():\n\t\treturn 1\n"
        frames = list(iter_contract_sse("msg-1", text, USAGE, chunk_tokens=2))
        self.assertEqual(sse_delta_text(frames), text)
        encoded = delta_event("msg-1", "\n\tindent")
        payload = json.loads(encoded.split("data: ", 1)[1])
        self.assertEqual(payload["delta"], "\n\tindent")

    def test_chunk_tokens_of_one_still_reconstructs(self):
        text = "alpha\nbeta  gamma"
        self.assertEqual("".join(iter_text_chunks(text, chunk_tokens=1)), text)


class LosslessDeltaRuntimeTests(unittest.TestCase):
    def _runtime(self, text):
        model = FixedTextModel(text)
        return Runtime(
            primary_model=model,
            small_model=FakeModel("small"),
            fake_mode=True,
            backend="fake",
            model_one_mode=False,
            system_prompt="You are a concise assistant.",
        )

    def test_runtime_stream_and_cached_replay_are_lossless(self):
        text = "Cache replay must keep\n\tindent and  spaces."
        runtime = self._runtime(text)
        request = {"prompt": "Repeat the stored completion.", "system_prompt": "You are a concise assistant."}
        first = runtime.complete(request)
        self.assertEqual(first.text, text)
        self.assertFalse(first.cache_hit)
        streamed = list(runtime.stream(request))
        self.assertTrue(runtime.complete(request).cache_hit)
        self.assertEqual(joined_deltas(streamed), text)

        frames = list(runtime.stream_sse(request, "req-cache", "msg-cache"))
        self.assertEqual(sse_delta_text(frames), text)

    def test_http_sse_concatenation_matches_runtime_completion(self):
        text = (
            "Markdown list:\n"
            "- alpha\n"
            "- beta\n\n"
            "```python\n"
            "    return 1\n"
            "```\n"
            "नमस्ते"
        )
        runtime = self._runtime(text)
        request = {
            "messages": [{"role": "user", "content": "Show the formatted answer."}],
            "model": "primary",
        }
        expected = runtime.complete(request).text
        self.assertEqual(expected, text)
        server = make_server(port=0, runtime=runtime)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            body = json.dumps(request).encode("utf-8")
            http_request = Request(
                f"http://127.0.0.1:{server.server_port}/v1/chat/stream",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(http_request, timeout=5) as response:
                payload = response.read()
                self.assertEqual(response.status, 200)
            frames = parse_sse(payload)
            self.assertEqual(sse_delta_text(frames), expected)
            events = [frame["event"] for frame in frames]
            self.assertEqual(events[0], "message.start")
            self.assertEqual(events[-1], "message.completed")
        finally:
            server.shutdown()
            thread.join(timeout=3)
            server.server_close()


if __name__ == "__main__":
    unittest.main()
