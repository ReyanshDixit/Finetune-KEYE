import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "packages", ROOT / "services"):
    sys.path.insert(0, str(path))
from context.builder import ContextBuilder
from orchestrator.ollama_backend import ENVELOPES, ModelUnavailableError, OllamaBackend, ResponseEnvelope, _VISUAL_DIGEST, _VISUAL_TAG
from orchestrator.runtime import Runtime
from orchestrator.reasoning import CITATION_UNVERIFIED


def frame(text, *, done=False, reason="stop"):
    return {"model": _VISUAL_TAG, "done": done, "done_reason":reason, "prompt_eval_count":10,"eval_count":6,
            "message":{"role":"assistant","content":text}}


def backend_for(chunks, consumed=None):
    backend = OllamaBackend(host="http://127.0.0.1:11434",model=_VISUAL_TAG,expected_digest=_VISUAL_DIGEST)
    backend.probe = lambda: {}
    def stream(_payload):
        for index, chunk in enumerate(chunks):
            if consumed is not None:
                consumed.append(index)
            yield chunk
    backend._stream_chat=stream
    return backend


class ResponseEnvelopeTests(unittest.TestCase):
    def test_every_split_preserves_wrapped_body_but_not_tags(self):
        for tag in ENVELOPES:
            body="Answer.  \nNext line: a < b. 日本語"
            raw=f" \n<{tag.upper()}>\n {body} \n</{tag}> \t"
            for split in range(len(raw)+1):
                with self.subTest(tag=tag,split=split):
                    parser=ResponseEnvelope(True)
                    result=parser.feed(raw[:split],False)+parser.feed(raw[split:],True)
                    self.assertEqual(result,body)
            parser=ResponseEnvelope(True)
            self.assertEqual("".join(parser.feed(c,index==len(raw)-1) for index,c in enumerate(raw)),body)

    def test_first_safe_delta_precedes_provider_final_frame(self):
        consumed=[]
        chunks=[frame("<assistant_content>\n"),frame("Hello world "),frame("again</assistant_content>",done=True)]
        backend=backend_for(chunks,consumed)
        stream=backend.stream("Synthetic prompt",32)
        self.assertEqual(next(stream),{"kind":"delta","text":"Hello world"})
        self.assertEqual(consumed,[0,1])
        remainder=list(stream)
        self.assertEqual(remainder[0],{"kind":"delta","text":" again"})
        self.assertEqual(remainder[-1]["kind"],"done")
        self.assertEqual(remainder[-1]["text"],"Hello world again")

    def test_malformed_wrappers_never_emit_reserved_markers_or_complete(self):
        for chunks in (["</assistant_content>"], ["<assistant_content >bad"],
                       ["<assistant_content>safe", "</assistant_response>"],
                       ["<assistant_content>safe", "<assistant_content>nested</assistant_content>"],
                       ["<assistant_content>safe", "</assistant_content >"],
                       ["<assistant_content>safe", "</assistant_content>trailing"],
                       ["<assistant_content>safe", "</assistant_conte"],
                       ["<assistant_content>safe", "missing end"],
                       ["<assistant_content>safe", "<th", "ink>private</think></assistant_content>"],
                       ["<assistant_content>safe", "</assistant_content>", "trailing"]):
            with self.subTest(chunks=chunks):
                backend=backend_for([frame(ch,done=i==len(chunks)-1) for i,ch in enumerate(chunks)])
                emitted=[]
                with self.assertRaises(ModelUnavailableError):
                    for event in backend.stream("Synthetic prompt",32):
                        emitted.append(event)
                self.assertTrue(all(event["kind"]=="delta" for event in emitted))
                text="".join(x["text"] for x in emitted)
                for reserved in ("<assistant", "</assistant", "<think", "private", "trailing", "nested"):
                    self.assertNotIn(reserved,text.lower())

    def test_length_capped_unclosed_wrapper_not_completed(self):
        backend=backend_for([frame("<assistant_content>readable prefix"),frame("partial",done=True,reason="length")])
        emitted=[]
        with self.assertRaises(ModelUnavailableError):
            for event in backend.stream("Synthetic prompt",32): emitted.append(event)
        self.assertEqual(emitted,[{"kind":"delta","text":"readable prefix"}])

    def test_ordinary_and_requested_literal_code_preserved(self):
        chunks=["  Ordinary ","answer with ","<table> and trailing  "]
        backend=backend_for([frame(ch,done=i==len(chunks)-1) for i,ch in enumerate(chunks)])
        events=list(backend.stream("Synthetic prompt",32))
        self.assertEqual([e["text"] for e in events if e["kind"]=="delta"],chunks)
        for literal in ("<assistant_name>Rey</assistant_name>","<response_time>1s</response_time>"):
            backend=backend_for([frame(literal,done=True)])
            self.assertEqual(list(backend.stream("Synthetic prompt",32))[-1]["text"],literal)
            backend=backend_for([frame("<assistant_content>"+literal+"</assistant_content>",done=True)])
            self.assertEqual(list(backend.stream("Synthetic prompt",32))[-1]["text"],literal)
        literal="<assistant_content>literal</assistant_content>"
        backend=backend_for([frame(literal,done=True)])
        self.assertEqual(list(backend.stream("Explain <assistant_content> literally",32))[-1]["text"],literal)

    def test_document_and_source_guard_still_buffer_wrapped_content(self):
        backend=backend_for([frame("<assistant_content>unverified body"),frame("</assistant_response>",done=True)])
        runtime=Runtime(model_one_mode=True,backend="ollama",ollama_backend=backend,builder=ContextBuilder(retrieval_token_cap=256))
        request={"prompt":"Explain the attached document.","retrieval":False,"document_attachment":{
            "kind":"untrusted_local_document","text":"Synthetic data.","format":"txt","verified":False}}
        with patch.dict(os.environ,{"KEYE_DOCUMENT_CHAT":"1"}):
            stream="".join(runtime.stream_sse(request,"request","message"))
        self.assertIn("event: error",stream)
        self.assertNotIn("event: message.delta",stream)
        self.assertNotIn("unverified body",stream)
        backend=backend_for([frame("<assistant_content>Invented URL https://example.org/invented"),frame("</assistant_content>",done=True)])
        runtime=Runtime(model_one_mode=True,backend="ollama",ollama_backend=backend,builder=ContextBuilder(retrieval_token_cap=256))
        sources={"status":"ok","results":[{"url":"https://example.org/actual","title":"Synthetic source","retrieved_at":"2025-01-05T10:00:00Z","excerpt":"Synthetic evidence for a known response."}]}
        with patch("orchestrator.runtime.search_and_fetch",return_value=sources):
            stream="".join(runtime.stream_sse({"prompt":"What is the latest report?","retrieval":True},"request","message"))
        self.assertNotIn("https://example.org/invented",stream)
        self.assertIn(CITATION_UNVERIFIED,stream)


if __name__ == "__main__": unittest.main()
