import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "packages", ROOT / "services"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from context.builder import ContextBudgetExceeded, ContextBuilder
from context.history import history_pair_to_drop
from orchestrator.gemma_backend import NativeGemmaBackend, pinned_prompt, CONTEXT, OUTPUT
from orchestrator.runtime import Runtime
from optimize_security import SecurityAudit


def pair(user, reply):
    return [{"role": "user", "content": user}, {"role": "assistant", "content": reply}]


def session():
    facts = "CedarAtlas uses PostgreSQL and Redis. Launch city Pune, delivery deadline 18 March, project reference CA-4719."
    history = pair(facts, "Noted.")
    for i in range(3):
        history += pair("Describe library systems and operational checks.", "Detailed unrelated material. " * 85)
    history += pair("Calculate membership discount and tax for CedarAtlas.", "The final amount is Rs 2407.20.")
    for i in range(4):
        history += pair("Write another technical architecture explanation.", "Long unrelated paragraph. " * 85)
    query = "Recall the exact CedarAtlas project facts at the beginning of this conversation and the final amount from our earlier discount and tax calculation."
    return history, facts, query


class NativeHistoryBudgetTests(unittest.TestCase):
    def test_native_builder_preserves_old_relevant_facts_and_complete_pairs(self):
        history, facts, query = session()
        original = [dict(row) for row in history]
        result = ContextBuilder(last_n_turns=24, relevant_history=True).build(
            system_prompt="Pinned policy", current_user=query, history=history,
            query=query, model_context_window=2048, max_output_tokens=512, safety_margin=16)
        self.assertIn(facts, result.prompt)
        self.assertIn("Rs 2407.20", result.prompt)
        self.assertEqual(result.messages[0], {"role": "system", "content": "Pinned policy"})
        self.assertEqual(result.messages[-1], {"role": "user", "content": query})
        self.assertEqual([row["role"] for row in result.messages[1:]],
                         ["user" if i % 2 == 0 else "assistant" for i in range(len(result.messages)-1)])
        self.assertGreater(result.dropped_turns, 0)
        self.assertEqual(result.dropped_turns % 2, 0)
        self.assertEqual(result.compressed_turns, 0)
        self.assertLessEqual(result.prompt_tokens, result.hard_budget)
        self.assertEqual(history, original)

    def test_exact_token_preflight_retains_relevant_pairs_and_pins(self):
        history, facts, query = session()
        rows = [{"role": "system", "content": "Pinned prompt"}] + history + [{"role": "user", "content": query}]
        def preflight(_method, path, payload, _deadline):
            if path == "/apply-template":
                return {"prompt": "\n".join(row["content"] for row in payload["messages"])}
            return {"tokens": [1] * (len(payload["content"]) // 2)}
        backend = NativeGemmaBackend(Mock(), 60000, "fixture-key")
        backend._json = Mock(side_effect=preflight)
        result, dropped = backend._fit_native_context(rows, 512, 10.0)
        self.assertGreater(dropped, 0)
        self.assertLessEqual(dropped, 8)
        self.assertEqual(result[0], rows[0])
        self.assertEqual(result[-1], rows[-1])
        self.assertIn(facts, [row["content"] for row in result])
        self.assertIn("The final amount is Rs 2407.20.", [row["content"] for row in result])
        self.assertLessEqual(backend._json.call_count, 18)
        self.assertEqual(len(rows), 20)

    def test_preflight_rejects_oversized_pinned_content_without_generation(self):
        rows = [{"role": "system", "content": "Pinned"}, {"role": "user", "content": "Current"}]
        backend = NativeGemmaBackend(Mock(), 60000, "fixture-key")
        backend._json = Mock(side_effect=[{"prompt": "formatted"}, {"tokens": [1] * 2048}])
        with self.assertRaises(ContextBudgetExceeded):
            backend._fit_native_context(rows, 512, 10.0)
        self.assertEqual(backend._json.call_count, 2)

    def test_native_stream_reports_context_pruning_with_existing_tool_event_contract(self):
        history, facts, query = session()
        history = history[:2] + history[4:]
        backend = NativeGemmaBackend(Mock(), 60000, "fixture-key")
        backend.stream = Mock(return_value=iter([
            {"kind": "delta", "text": "The project uses PostgreSQL."},
            {"kind": "done", "finish_reason": "stop", "prompt_tokens": 1000, "completion_tokens": 10, "context_trimmed_pairs": 1},
        ]))
        with tempfile.TemporaryDirectory() as folder:
            audit = SecurityAudit(Path(folder) / "security_audit.jsonl", b"x" * 32)
            runtime = Runtime(backend="gemma-native", fake_mode=False, primary_model=backend,
                              model_context_window=CONTEXT, max_output_tokens=OUTPUT,
                              model_one_mode=True, candidate_security_audit=audit, system_prompt=pinned_prompt(),
                              builder=ContextBuilder(last_n_turns=24, relevant_history=True))
            with patch.object(runtime, "_collect_snippets", return_value=([], [], None, {"search": False, "fetch": False, "reasons": []})):
                request = {"messages": history + [{"role": "user", "content": query}], "retrieval": False}
                result = "".join(runtime.stream_sse(request, "r", "m"))
            self.assertEqual(result.count('"name":"context_history_trimmed"'), 1)
            self.assertIn(facts, str(backend.stream.call_args.kwargs["messages"]))
            self.assertIn('"finish_reason":"stop"', result)

    def test_no_partial_pair_drop_from_malformed_history(self):
        self.assertIsNone(history_pair_to_drop([{"role": "assistant", "content": "orphan"}], "question"))


if __name__ == "__main__":
    unittest.main()
