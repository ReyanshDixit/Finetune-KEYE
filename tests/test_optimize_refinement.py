import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

from src import optimize_refinement as ref


class RefinementTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.coordinator = ref.RefinementCoordinator(self.root, enabled=True)
        self.holdout = frozenset(["a" * 64])

    def observe(self, **extras):
        fields = {"consent": True, "correct": False, "style": False,
                  "latency_seconds": 9, "context_tokens": 2048,
                  "failed_regressions": ("identity", "coding", "safety")}
        fields.update(extras)
        return self.coordinator.observe(str(uuid4()), **fields)

    def test_opt_in_and_input_validation(self):
        self.assertEqual(self.observe(consent=False), {"status": "disabled"})
        self.assertEqual(ref.RefinementCoordinator(self.root).observe(str(uuid4()), consent=True),
                         {"status": "disabled"})
        for fields in ({"latency_seconds": float("nan")}, {"correct": 1},
                       {"style": "yes"}, {"failed_regressions": ("untrusted",)}):
            with self.assertRaises(ValueError):
                self.observe(**fields)
        self.assertEqual(self.coordinator.candidates(), [])

    def test_exact_window_and_dedupe(self):
        identifier = str(uuid4())
        self.coordinator.observe(identifier, consent=True, correct=False)
        self.assertEqual(self.coordinator.observe(identifier, consent=True), {"status": "duplicate"})
        for _ in range(498):
            self.assertEqual(self.observe()["status"], "recorded")
        result = self.observe()
        self.assertEqual(result["status"], "window_complete")
        self.assertEqual(len(result["patterns"]), 5)
        self.assertEqual(len(self.coordinator.candidates()), 5)
        self.assertEqual(result["patterns"][0], {"pattern": "correctness", "count": 500})
        output = self.coordinator.export_quarantine()
        data = [json.loads(r) for r in output.read_text().splitlines()]
        self.assertTrue(all(not r["training_eligible"] and r["split"] == "quarantine" for r in data))
        self.assertFalse(identifier in output.read_text())

    def test_unknown_outcome_and_long_context_not_counted(self):
        with patch.object(ref, "WINDOW", 2):
            self.observe(correct=None, style=None, latency_seconds=90, context_tokens=4096,
                         failed_regressions=())
            result = self.observe(correct=None, style=True, latency_seconds=1,
                                  failed_regressions=())
        self.assertEqual(result["patterns"], [])
        self.assertEqual(self.coordinator.candidates(), [])

    def test_review_and_hash_gate(self):
        with patch.object(ref, "WINDOW", 1):
            self.observe()
        row = self.coordinator.candidates()[0]
        for options in ({"verified": False, "independent_review": True, "holdout_digests": self.holdout},
                        {"verified": True, "independent_review": True, "holdout_digests": frozenset([row["digest"]])},
                        {"verified": True, "independent_review": True, "holdout_digests": frozenset()}):
            with self.assertRaises(ValueError):
                self.coordinator.review(row["digest"], **options)
        self.coordinator.review(row["digest"], verified=True, independent_review=True,
                                holdout_digests=self.holdout)
        self.assertTrue(self.coordinator.candidates()[0]["reviewed"])
        prompt = self.root / "prompt"
        prompt.write_text("not the pinned prompt")
        callbacks = dict(train=Mock(), merge=Mock(), quantize=Mock(), regression=Mock(), rollback=Mock())
        result = self.coordinator.run_candidate(system_prompt=prompt, holdout_digests=self.holdout, **callbacks)
        self.assertEqual(result["status"], "blocked_prompt_hash")
        callbacks["train"].assert_not_called()

    def test_candidate_callback_order_and_failed_regression_rollback(self):
        with patch.object(ref, "WINDOW", 1):
            self.observe()
        row = self.coordinator.candidates()[0]
        self.coordinator.review(row["digest"], verified=True, independent_review=True,
                                holdout_digests=self.holdout)
        prompt = self.root / "prompt"
        prompt.write_text("fixture prompt")
        calls = []
        callbacks = dict(
            train=lambda rows, cfg: (calls.append(("train", len(rows), cfg["epochs"])), "trained")[1],
            merge=lambda path: (calls.append(("merge", path)), "merged")[1],
            quantize=lambda path, quant: (calls.append(("quantize", path, quant)), "candidate")[1],
            regression=lambda path: {k: k != "safety" for k in ref.REGRESSIONS},
            rollback=lambda path: calls.append(("rollback", path)))
        with patch.object(ref, "EXPECTED_PROMPT_SHA256", hashlib.sha256(prompt.read_bytes()).hexdigest()), \
                patch.object(ref, "MIN_EXAMPLES", 1):
            kwargs = dict(system_prompt=prompt, holdout_digests=self.holdout, gpu_ready=True, approved=True)
            result = self.coordinator.run_candidate(**kwargs, **callbacks)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(self.coordinator.run_candidate(**kwargs, **callbacks)["status"], "already_attempted")
        self.assertEqual(calls, [("train", 1, 3), ("merge", "trained"),
                                 ("quantize", "merged", "Q4_K_M"), ("rollback", "candidate")])

    def test_candidate_lease_blocks_distinct_attempts_and_stale_running(self):
        with patch.object(ref, "WINDOW", 1):
            self.observe()
        row = self.coordinator.candidates()[0]
        self.coordinator.review(row["digest"], verified=True, independent_review=True,
                                holdout_digests=self.holdout)
        prompt = self.root / "prompt"
        prompt.write_text("fixture prompt")
        other = ref.RefinementCoordinator(self.root, enabled=True)
        second_train = Mock()
        common = dict(system_prompt=prompt, gpu_ready=True, approved=True,
                      merge=lambda p: p, quantize=lambda p, _: p,
                      regression=lambda p: dict.fromkeys(ref.REGRESSIONS, True), rollback=lambda p: None)
        def train(rows, cfg):
            result = other.run_candidate(holdout_digests=frozenset(["b" * 64]),
                                         train=second_train, **common)
            self.assertEqual(result["status"], "blocked_candidate_lease")
            return "candidate"
        with patch.object(ref, "EXPECTED_PROMPT_SHA256", hashlib.sha256(prompt.read_bytes()).hexdigest()), \
                patch.object(ref, "MIN_EXAMPLES", 1):
            self.assertEqual(self.coordinator.run_candidate(holdout_digests=self.holdout,
                                                            train=train, **common)["status"], "review_required")
            with ref.closing(self.coordinator._connect()) as db, db:
                db.execute("INSERT INTO attempts VALUES ('stale', 'running')")
            result = other.run_candidate(holdout_digests=frozenset(["c" * 64]),
                                         train=second_train, **common)
            self.assertEqual(result["status"], "blocked_candidate_lease")
            second_train.assert_not_called()

    def test_interrupt_rolls_back_and_failed_rollback_keeps_lease(self):
        with patch.object(ref, "WINDOW", 1):
            self.observe()
        row = self.coordinator.candidates()[0]
        self.coordinator.review(row["digest"], verified=True, independent_review=True,
                                holdout_digests=self.holdout)
        prompt = self.root / "prompt"
        prompt.write_text("fixture prompt")
        rollback = Mock(side_effect=KeyboardInterrupt)
        callbacks = dict(train=lambda rows, cfg: "candidate", merge=Mock(side_effect=KeyboardInterrupt),
                         quantize=Mock(), regression=Mock(), rollback=rollback)
        with patch.object(ref, "EXPECTED_PROMPT_SHA256", hashlib.sha256(prompt.read_bytes()).hexdigest()), patch.object(ref, "MIN_EXAMPLES", 1):
            common = dict(system_prompt=prompt, gpu_ready=True, approved=True)
            with self.assertRaises(KeyboardInterrupt):
                self.coordinator.run_candidate(holdout_digests=self.holdout, **common, **callbacks)
            rollback.assert_called_once_with("candidate")
            result = self.coordinator.run_candidate(holdout_digests=frozenset(["b" * 64]), **common, **callbacks)
            self.assertEqual(result["status"], "blocked_candidate_lease")

    def test_rejects_world_readable_or_repo_state(self):
        sub = self.root / "open"
        sub.mkdir(mode=0o755)
        with self.assertRaises(ValueError):
            ref.RefinementCoordinator(sub)
        with self.assertRaises(ValueError):
            ref.RefinementCoordinator(Path(ref.__file__).resolve().parents[1] / "private-state")


if __name__ == "__main__":
    unittest.main()
