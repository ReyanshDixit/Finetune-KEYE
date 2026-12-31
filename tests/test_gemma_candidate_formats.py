import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))

from orchestrator.interactive_formats import (
    candidate_format_guidance, requested_choice_count, FLOW_GUIDANCE, POLL_GUIDANCE,
)
from orchestrator.interactive_json import (
    candidate_interactive_retry_needed, choice_selection_context, normalize_interactive_json,
)


POLL = "Create an interaction poll asking which programming language to learn next, with exactly four options."
NATIVE = "Quiz me on AI engineering. Return only one closed Markdown code fence with language keye-choice and valid JSON containing exactly a question string and an options array of three plain strings. Do not give the answer yet."
CHOICE = {"question": "Which language should I study next?", "options": ["Python", "Java", "Rust", "Go"]}
FLOW = {"nodes": [{"id": "a", "label": "Start"}, {"id": "b", "label": "Stop"}], "edges": [{"from": "a", "to": "b"}]}


def fence(label, value):
    return "```" + label + "\n" + json.dumps(value, ensure_ascii=False) + "\n```"


class CandidateFormatsTests(unittest.TestCase):
    def test_direct_english_hinglish_and_hindi_requests(self):
        for prompt, count in (
            (POLL, 4), (NATIVE, 3),
            ("Mujhe ek interactive poll bana do, teen options rakho.", 3),
            ("मेरे लिए एक इंटरैक्टिव पोल बनाओ, चार विकल्प रखो।", 4),
            ("एक पोल बनाओ, ३ विकल्प रखो।", 3),
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(candidate_format_guidance(prompt), POLL_GUIDANCE)
                self.assertEqual(requested_choice_count(prompt), count)
        for prompt in ("Mere liye ek simple flowchart bana do.", "मेरे लिए एक सरल फ्लोचार्ट बनाओ।"):
            self.assertEqual(candidate_format_guidance(prompt), FLOW_GUIDANCE)
        self.assertIn("not a copy", POLL_GUIDANCE)
        self.assertIn("language and script", POLL_GUIDANCE)
        self.assertIn("language and script", FLOW_GUIDANCE)

    def test_scope_conflicts_counts_and_answer_reveal(self):
        for prompt in (
            "Mujhe ek poll bana do, chhe options rakho.",
            "एक पोल बनाओ, छह विकल्प रखो।",
            "एक पोल बनाओ छः विकल्प",
            "एक पोल बनाओ छ: विकल्प",
            "Ek poll banao with four options and three options",
            "Mujhe ek poll bana do teen options and four options.",
            "एक पोल बनाओ, तीन विकल्प और चार विकल्प।",
            "एक पोल बनाओ, ७ विकल्प रखो।",
            "एक पोल बनाओ, चार या छह विकल्प रखो।",
            "Mujhe ek poll bana do. JSON mein dena.",
            "एक पोल बनाओ। JSON में दो।",
            "Mujhe ek poll bana do aur flowchart banao.",
            "एक पोल बनाओ और फ्लोचार्ट बनाओ।",
            "Mujhe ek poll bana do; sahi answer batao.",
            "Create a poll and return raw JSON only.",
            "Create a poll. Output code.",
            "Create a poll application.",
            "Explain what a poll is.",
            NATIVE.replace("three plain strings", "six plain strings"),
            NATIVE.replace("three plain strings", "fifty plain strings"),
            NATIVE + " Return only SVG.",
            NATIVE + " Include an answer key.",
        ):
            with self.subTest(prompt=prompt):
                self.assertIsNone(candidate_format_guidance(prompt))
        self.assertIsNotNone(candidate_format_guidance("Create a poll asking which app is useful."))

    def test_exact_complete_raw_json_candidate_only(self):
        for kind, body, label in (("choice", CHOICE, "keye-choice"), ("flow", FLOW, "keye-flow")):
            raw = json.dumps(body, ensure_ascii=False)
            self.assertEqual(normalize_interactive_json(raw, kind), raw)
            candidate = normalize_interactive_json(raw, kind, candidate=True)
            self.assertTrue(candidate.startswith("```" + label + "\n"))
            self.assertEqual(json.loads(candidate.split("\n")[1]), body)
            self.assertFalse(candidate_interactive_retry_needed(raw, kind))
            self.assertEqual(normalize_interactive_json(raw, None, candidate=True), raw)
            for malformed in (raw[:-1], raw + "\nextra", "[" + raw + "]"):
                self.assertEqual(normalize_interactive_json(malformed, kind, candidate=True), malformed)
                self.assertTrue(candidate_interactive_retry_needed(malformed, kind))

    def test_numbered_lists_and_multilingual_labels(self):
        hindi = "तुम कौन सी भाषा सीखना चाहोगे?\n1. हिंदी\n2. अंग्रेज़ी\n3. फ़्रेंच"
        roman = "Tum kaunsi language seekhna chahte ho?\nA. Python\nB. Java\nC. Rust"
        for raw in (hindi, roman):
            result = normalize_interactive_json(raw, "choice", expected_count=3, candidate=True)
            self.assertTrue(result.startswith("```keye-choice\n"))
            self.assertFalse(candidate_interactive_retry_needed(raw, "choice", expected_count=3))
        for raw in (hindi.replace("2.", "3."), hindi + "\nसही उत्तर: हिंदी",
                    roman.replace("Rust", "Python"), roman.replace("Rust", "https://example.org")):
            self.assertEqual(normalize_interactive_json(raw, "choice", candidate=True), raw)
            self.assertTrue(candidate_interactive_retry_needed(raw, "choice"))
        self.assertTrue(candidate_interactive_retry_needed(hindi, "choice", expected_count=4))

    def test_prompt_echo_not_rendered_or_fabricated(self):
        echo = fence("keye-choice", {**CHOICE, "question": POLL})
        result = normalize_interactive_json(echo, "choice", candidate=True, raw_prompt=POLL)
        self.assertEqual(result, echo.replace("keye-choice", "json"))
        self.assertTrue(candidate_interactive_retry_needed(echo, "choice", raw_prompt=POLL))
        self.assertEqual(normalize_interactive_json(POLL, "choice", candidate=True, raw_prompt=POLL), POLL)
        self.assertTrue(candidate_interactive_retry_needed(POLL, "choice", raw_prompt=POLL))
        legitimate = fence("keye-choice", CHOICE)
        self.assertEqual(normalize_interactive_json(legitimate, "choice", candidate=True, raw_prompt=POLL), legitimate)
        self.assertFalse(candidate_interactive_retry_needed(legitimate, "choice", raw_prompt=POLL))

    def test_wrong_count_annotations_duplicate_fields_and_flow_edges(self):
        for raw in (
            fence("keye-choice", {**CHOICE, "options": CHOICE["options"][:3]}),
            fence("keye-choice", {**CHOICE, "options": ["Python (correct)", "Java", "Rust", "Go"]}),
            '```keye-choice\n{"question":"Q?","question":"Next?","options":["A","B","C","D"]}\n```',
        ):
            self.assertEqual(normalize_interactive_json(raw, "choice", expected_count=4, candidate=True),
                             raw.replace("keye-choice", "json"))
            self.assertTrue(candidate_interactive_retry_needed(raw, "choice", expected_count=4))
        invalid = fence("keye-flow", {**FLOW, "edges": [{"from": "a", "to": "missing"}]})
        self.assertEqual(normalize_interactive_json(invalid, "flow", candidate=True), invalid.replace("keye-flow", "json"))
        self.assertTrue(candidate_interactive_retry_needed(invalid, "flow"))

    def test_exact_selection_echo_detected_without_inventing_feedback(self):
        previous = fence("keye-choice", CHOICE)
        messages = [{"role": "user", "content": POLL}, {"role": "assistant", "content": previous}]
        selection = choice_selection_context("Rust", messages, candidate=True)
        self.assertEqual(selection, {**CHOICE, "answer": "Rust"})
        for raw in (json.dumps(CHOICE), fence("keye-choice", {**selection, "answer": "Go"}), previous):
            self.assertTrue(candidate_interactive_retry_needed(raw, "choice_selection", selection))
            self.assertEqual(normalize_interactive_json(raw, "choice_selection", selection, candidate=True),
                             "You selected Rust. The model did not provide an explanation.")
        prose = "Rust is useful for systems programming."
        self.assertFalse(candidate_interactive_retry_needed(prose, "choice_selection", selection))
        self.assertEqual(normalize_interactive_json(prose, "choice_selection", selection, candidate=True), prose)
        self.assertIsNone(choice_selection_context("Ruby", messages, candidate=True))


if __name__ == "__main__":
    unittest.main()
