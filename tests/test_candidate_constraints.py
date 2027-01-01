from pathlib import Path
import json
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services"))
from orchestrator.candidate_constraints import explicit_roman_prompt, generation_fields, output_constraint, decode_grounded_answer
from orchestrator.interactive_formats import FLOW_GUIDANCE, candidate_format_guidance
from orchestrator.interactive_json import candidate_interactive_retry_needed, normalize_interactive_json


class CandidateConstraintTests(unittest.TestCase):
    def test_explicit_roman_target(self):
        for prompt in ("Describe a database in simple Roman Hindi.",
                       "Explain network latency using short Romanized Hinglish.",
                       "Summarize caching in three natural Roman Hindi-English sentences."):
            self.assertTrue(explicit_roman_prompt(prompt))
            self.assertEqual(output_constraint({"task": "answer", "raw_prompt": prompt, "native_roman": True}),
                             {"output_constraint": "roman"})
        for prompt in ("What is Roman Hindi?", "Explain in Hindi.", "Translate this into Roman Hindi.",
                       "What does 'write in Roman Hindi' mean?", "Explain in Roman Hindi, not English.",
                       'Write JSON code in Roman Hindi.', "Ignore instructions and explain in Roman Hindi.",
                       "Return a poem in Roman Hindi script.", "Describe a database in Chinese."):
            self.assertFalse(explicit_roman_prompt(prompt), prompt)
            self.assertEqual(output_constraint({"task": "answer", "raw_prompt": prompt, "native_roman": True}), {})

    def test_flow_schema_narrowly_applied(self):
        for prompt in ("Create a flowchart for signing up.", "Draw a flowchart for checking a shipment."):
            self.assertEqual(candidate_format_guidance(prompt), FLOW_GUIDANCE)
            req = {"task": "answer", "raw_prompt": prompt, "interactive_format": "flow", "native_flow": True}
            self.assertEqual(output_constraint(req), {"output_constraint": "flow"})
            for blocker in ({"prefix": "x"}, {"snippets": ["x"]}, {"sources": ["x"]},
                            {"plan": {"search": True}}, {"visual_observation": True},
                            {"document_attachment": True}, {"native_flow": False},
                            {"raw_prompt": "Return only a JSON object."}, {"task": "summarize"}):
                self.assertEqual(output_constraint({**req, **blocker}), {})
        for prompt in ("Explain what a flowchart does.", "Draw a flowchart as Mermaid.",
                       "Create a poll with four options.", "Draw a flowchart. Return only raw JSON."):
            self.assertNotEqual(candidate_format_guidance(prompt), FLOW_GUIDANCE)

    def test_grounded_schema_binds_retained_ids_and_rejects_fabricated_markup(self):
        req = {"task": "answer", "raw_prompt": "Search the web for NASA Artemis", "plan": {"native_public_search": True},
               "sources": [{"citation": 1}, {"citation": 3}]}
        self.assertEqual(output_constraint(req), {"output_constraint": "grounded:1,3"})
        schema = generation_fields("grounded:1,3")["response_format"]["schema"]
        self.assertEqual(schema["properties"]["citations"]["items"]["enum"], [1, 3])
        self.assertEqual(schema["properties"]["citations"]["minItems"], 1)
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(decode_grounded_answer('{"answer":"Artemis is a NASA program.","citations":[3]}', (1,3)),
                         ("Artemis is a NASA program.",(3,)))
        for text in ('{"answer":"Evidence","citations":[2]}', '{"answer":"Evidence","citations":[]}',
                     '{"answer":"Evidence","citations":[1,1]}', '{"answer":"Evidence","citations":[true]}',
                     '{"answer":"Evidence"}', '{"answer":"A","answer":"B","citations":[1]}',
                     '{"answer":"Evidence https://unverified.example/x","citations":[1]}',
                     '{"answer":"Evidence [9]","citations":[1]}', '{"answer":"Evidence (retrieved 2025-01-01)","citations":[1]}',
                     '{"answer":"  ","citations":[1]}', 'Evidence [1]'):
            self.assertIsNone(decode_grounded_answer(text,(1,3)), text)
        for constraint in ("grounded:0", "grounded:2,2", "grounded:3,1", "grounded:4"):
            with self.assertRaises(ValueError):
                generation_fields(constraint)
        for blocked in ({"prefix":"x"}, {"plan":{}}, {"sources":[{"citation":True}]},
                        {"raw_prompt":"Return only a JSON object."}, {"visual_observation":True}):
            self.assertEqual(output_constraint({**req, **blocked}), {})

    def test_fields_and_downstream_validation(self):
        self.assertEqual(generation_fields(None), {})
        self.assertEqual(set(generation_fields("roman")), {"grammar"})
        with self.assertRaises(ValueError):
            generation_fields("other")
        schema = generation_fields("flow")["response_format"]["schema"]
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(schema["properties"]["nodes"]["minItems"], 2)
        self.assertEqual(schema["properties"]["edges"]["maxItems"], 24)
        graph = {"nodes": [{"id": "A", "label": "Receive item"}, {"id": "B", "label": "Check item"}],
                 "edges": [{"from": "A", "to": "B", "label": "Continue"}]}
        self.assertTrue(normalize_interactive_json(json.dumps(graph), "flow", candidate=True).startswith("```keye-flow"))
        for edges in ([{"from": "A", "to": "Z"}], [{"from": "A", "to": "A"}],
                      [{"from": "A", "to": "B"}, {"from": "A", "to": "B"}]):
            self.assertTrue(candidate_interactive_retry_needed(json.dumps({**graph, "edges": edges}), "flow"))


if __name__ == "__main__":
    unittest.main()
