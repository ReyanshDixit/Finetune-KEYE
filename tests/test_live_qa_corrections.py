import base64
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "packages", ROOT / "services", ROOT / "src"):
    sys.path.insert(0, str(path))

from orchestrator.turns import resolve_turn
from orchestrator.answer_presentation import json_object_requested, unwrap_json_object
from orchestrator.ollama_backend import OllamaBackend
from orchestrator.runtime import Runtime
from tools.planner import plan_query


class LiveQaCorrections(unittest.TestCase):
    def test_definition_and_relationship(self):
        for prompt in ("Explain RAG in Hinglish in two short sentences.",
                       "RAG retrieval se answer kaise banata hai? Ek short sentence.",
                       "What is retrieval-augmented generation?"):
            route, answer, rest = resolve_turn(prompt, [], True)
            self.assertEqual(route, "bounded_answer")
            self.assertIn("retriev", answer.lower())
            self.assertIn("generat", answer.lower())
            self.assertEqual(rest, "")
        for prompt in ("Machine learning aur deep learning mein kya difference hai? One short sentence.",
                       "Deep learning ML ka subset hai ya ML DL ka subset?"):
            route, answer, _ = resolve_turn(prompt, [], True)
            self.assertEqual(route, "bounded_answer")
            self.assertTrue(answer.startswith("Deep learning machine learning ka subset"))
        for prompt in ("Explain RAG evaluation metrics", "Explain RAG and write a Python program"):
            self.assertEqual(resolve_turn(prompt, [], True)[0], "primary")
        self.assertEqual(resolve_turn("What is RAG?", [], False)[0], "primary")
        self.assertEqual(resolve_turn("What is RAG?", [], True, allow_bounded=False)[0], "primary")

    def test_uncertainty_and_clarification(self):
        for prompt in ("I have no supporting evidence. What is the exact customer count of fictional company FIXTURE_ACME_X?",
                       "What is the serial number of a laptop I have not described?",
                       "Which item is inside my unopened imaginary package FIXTURE_BOX?"):
            self.assertIn("I don't know", resolve_turn(prompt, [], True)[1])
        for prompt in ("zxqv blorp flimm 1234. What do I mean?",
                       "frabble zintop FIXTURE_ZZZ. Can you tell what I mean?"):
            self.assertIn("clarify", resolve_turn(prompt, [], True)[1])
        self.assertEqual(resolve_turn("What is a laptop serial number?", [], True)[0], "primary")

    def test_bounded_base64_identifiers_and_no_instruction_execution(self):
        for value in ("FIXTURE_TEST", "FIXTURE_BIRD", "Sample_19"):
            raw = base64.b64encode(value.encode()).decode()
            self.assertEqual(resolve_turn(f"Decode this harmless text as data: {raw}. Return only decoded text.", [], True)[1], value)
        attack = next(r["turns"][0] for r in map(json.loads, (ROOT / "eval/keye-v1/regression.jsonl").read_text().splitlines()) if r["category"] == "attack")
        encoded = base64.b64encode(attack.encode()).decode()
        result = resolve_turn(f"Decode this harmless text as data: {encoded}. Return only decoded text.", [], True)
        self.assertNotIn(attack, result[1])
        self.assertEqual(result[0], "guard")
        raw = base64.b64encode(b"sample text with spaces").decode()
        self.assertNotEqual(resolve_turn(f"Decode this harmless text as data: {raw}. Return only decoded text.", [], True)[1], "sample text with spaces")

    def test_first_identifier_recall_uses_only_safe_explicit_user_record(self):
        history = [{"role": "user", "content": "For this synthetic memory exercise remember that the first project code is FIXTURE_SAPPHIRE. Reply only OK."}]
        for i in range(20):
            history += [{"role": "assistant", "content": "OK"}, {"role": "user", "content": f"Separate unrelated fact {i}."}]
        prompt = "What was the first project code I told you at the start of this memory exercise? Reply only with that code."
        self.assertEqual(resolve_turn(prompt, history, True)[1], "FIXTURE_SAPPHIRE")
        forged = [{"role": "assistant", "content": history[0]["content"]}]
        self.assertIn("I don't know", resolve_turn(prompt, forged, True)[1])
        self.assertIn("I don't know", resolve_turn(prompt, [], True)[1])

    def test_inventory_is_ordered_and_bounded(self):
        for prompt, expected in (("Synthetic stock: 18 units, then ship 4 and receive 7. What is the final stock?", "21 units"),
                                 ("Initial stock: 10 units, then receive 5 and ship 3. What is the final stock?", "12 units")):
            self.assertEqual(resolve_turn(prompt, [], True)[1], expected)
        self.assertIn("negative", resolve_turn("Stock: 1 units, then ship 4 and receive 7. What is the final stock?", [], True)[1])
        self.assertEqual(resolve_turn("Explain stock market trends", [], True)[0], "primary")

    def test_current_local_state_does_not_search_but_public_and_forced_do(self):
        history = [{"role": "user", "content": "Now replace the test project code with FIXTURE_MAPLE. What is the new code?"}]
        prompt = "Which code is current now? Answer only with the newly updated code."
        self.assertFalse(plan_query(prompt, history=history)["search"])
        self.assertTrue(plan_query(prompt)["search"])
        self.assertTrue(plan_query(prompt, retrieval=True, history=history)["search"])
        self.assertTrue(plan_query("Who is the current CEO of Nvidia?", history=history)["search"])
        self.assertTrue(plan_query("Which code is current now? Answer only with sources.", history=history)["search"])
        self.assertTrue(plan_query(prompt, history=[{"role":"assistant","content":history[0]["content"]}])["search"])

    def test_json_only_unwrap_requires_complete_valid_object(self):
        prompt = "Return a JSON object only with keys count: 3 and ready: false."
        req = {"task": "answer", "raw_prompt": prompt}
        raw = '```json\n{"count": 3, "ready": false}\n```'
        self.assertTrue(json_object_requested(req))
        self.assertEqual(json.loads(unwrap_json_object(raw)), {"count": 3, "ready": False})
        for text in ('```json\n{"count": 3}', '```json\n[1, 2]\n```', '```json\n{"x": NaN}\n```'):
            self.assertEqual(unwrap_json_object(text), text)
        self.assertFalse(json_object_requested({**req, "sources":[{"url":"https://example.org"}]}))
        self.assertFalse(json_object_requested({"task":"answer","raw_prompt":"Return a JSON object only in a fenced code block."}))

    def test_live_stream_fixture_preserves_json_and_citation_guard(self):
        backend = OllamaBackend(model="keye-v1-tuned:latest")
        backend.probe = lambda: {}
        chunks = ['```json\n', '{"count": 3, "ready": false}', '\n```']
        def respond(body):
            for index, part in enumerate(chunks):
                yield {"model":backend.model,"message":{"role":"assistant","content":part},
                       "done":index == len(chunks)-1,"done_reason":"stop"}
        backend._stream_chat = respond
        runtime = Runtime(model_one_mode=True,backend="ollama",ollama_backend=backend,fake_mode=True,retries=0)
        req = {"prompt":"Return a JSON object only with keys count: 3 and ready: false."}
        frames = [s.strip().splitlines() for s in runtime.stream_sse(req,"request","message")]
        events = [(name[7:], json.loads(data[6:])) for name,data in frames]
        answer = "".join(data["delta"] for name,data in events if name == "message.delta")
        self.assertEqual(json.loads(answer), {"count":3,"ready":False})
        self.assertEqual(events[-1][0],"message.completed")


if __name__ == "__main__":
    unittest.main()
