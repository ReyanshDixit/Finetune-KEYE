import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from training import t4_fp16_experiment as pilot
from training import t4_fp16_scale_probe as probe
from test_t4_fp16_experiment import diagnostic_torch, mock_stack, Number, Scaler, Vector


class ScaleProbeTests(unittest.TestCase):
    def test_separate_configuration_and_no_default_execution(self):
        self.assertEqual(probe.validate_config(), probe.CONFIG_SHA256)
        self.assertEqual(pilot.validate_config(), pilot.CONFIG_SHA256)
        self.assertNotEqual(pilot.RUN_ROOT, probe.RUN_ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_bytes(probe.CONFIG.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                probe.validate_config(path)
            with patch.object(probe, "RUN_ROOT", Path(tmp)), contextlib.redirect_stderr(io.StringIO()):
                base = ["--execute", "--acknowledge", pilot.ACK, "--weights-dir", tmp,
                        "--run-id", "probe", "--probe-scales"]
                for argv in (["--probe-scales"], base + ["--resume"],
                             base + ["--pause-after", "2"], base + ["--diagnose-gradients"]):
                    with self.subTest(argv=argv), self.assertRaises(SystemExit):
                        pilot.main(argv)
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["config.json"])

    def test_probe_executes_only_with_separate_root_two_step_prefix(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(probe, "RUN_ROOT", Path(tmp)), \
             patch.dict(pilot.os.environ, {"CUDA_VISIBLE_DEVICES": "0"}), patch.object(pilot, "execute") as run:
            root = Path(tmp).resolve()
            with patch.object(probe, "RUN_ROOT", root):
                pilot.main(["--execute", "--acknowledge", pilot.ACK, "--weights-dir", tmp,
                            "--run-id", "probe", "--probe-scales"])
                args, target, _ = run.call_args.args
                self.assertEqual(target, root / "probe")
                self.assertEqual(args.pause_after, 2)
                self.assertTrue(args.probe_scales)
                self.assertFalse(args.resume)
                self.assertFalse(args.diagnose_gradients)

    def test_pre_optimizer_boundary_never_clips_steps_or_updates(self):
        for gradient, expected in ((Vector([2.]), "FINITE"), (Vector([float("inf")]), "NONFINITE")):
            with self.subTest(expected=expected):
                torch, optimizer, param, log = mock_stack()
                diagnostic_torch(torch)
                param.grad = gradient
                optimizer.register_step_pre_hook = Mock()
                record = probe.no_step_window(torch, optimizer, Scaler(log), [param],
                        [([1, 2], [-100, 2])] * 16, lambda _: Number(1.),
                        lambda: None, lambda: None, contextlib.nullcontext)
                self.assertEqual(probe.classification(record), expected)
                self.assertEqual(record["completed_updates_before_window"], 2)
                self.assertEqual(record["attempted_window"], 3)
                self.assertNotIn("clip", log)
                self.assertNotIn("step", log)
                self.assertNotIn("update", log)
                optimizer.register_step_pre_hook.return_value.remove.assert_called_once()
                self.assertEqual(optimizer.state[param]["step"].value, 0)

    def test_missing_or_disagreeing_guard_rejected(self):
        record = {"scaled": {"classification": "MISSING"}, "unscaled": {"classification": "MISSING"},
                  "gradient_guard_failed": True}
        with self.assertRaisesRegex(RuntimeError, "missing"):
            probe.classification(record)
        with self.assertRaisesRegex(RuntimeError, "disagrees"):
            probe.classification({**record, "scaled": {"classification": "FINITE"},
                                  "unscaled": {"classification": "FINITE"}})

    def test_probe_does_not_silently_accept_missing_boundary(self):
        optimizer = Mock()
        with patch.object(pilot, "effective_update"), self.assertRaisesRegex(RuntimeError, "did not stop"):
            probe.no_step_window(None, optimizer, None, [], [], None, None, None, None)
        hook = optimizer.register_step_pre_hook.call_args.args[0]
        with self.assertRaisesRegex(RuntimeError, "forbidden"):
            hook()

    def test_paired_decisions_require_matching_forward(self):
        candidate = {"scale": 1024, "weighted_loss": 1., "microbatches": [{"loss": 1.}],
                     "scaled": {"classification": "FINITE"}, "unscaled": {"classification": "FINITE"},
                     "gradient_guard_failed": False}
        baseline = {**candidate, "scale": 65536}
        self.assertEqual(probe.check_pair(candidate, baseline), "BASELINE_FAILURE_NOT_REPRODUCED")
        failed = {**baseline, "scaled": {"classification": "NONFINITE"},
                  "unscaled": {"classification": "NONFINITE"}, "gradient_guard_failed": True}
        self.assertEqual(probe.check_pair(candidate, failed), "SCALE_SENSITIVITY_OBSERVED")
        with self.assertRaisesRegex(RuntimeError, "unmatched"):
            probe.check_pair(candidate, {**baseline, "weighted_loss": 2.})
        with self.assertRaisesRegex(RuntimeError, "order"):
            probe.check_pair(baseline, candidate)
        with self.assertRaisesRegex(RuntimeError, "conservative"):
            probe.check_pair({**failed, "scale": 1024}, baseline)

    def test_fresh_checkpoint_hash_mismatch_aborts_before_probe(self):
        with patch.object(pilot, "checkpoint_metadata", return_value={"files": {
            "adapter/adapter_model.safetensors": "wrong"}}), \
             patch.object(probe, "no_step_window") as arm, self.assertRaisesRegex(RuntimeError, "observed hash"):
            probe.execute_probe(Path("/tmp/test"), None, None, None, [], None, {}, [], [], None, lambda: None,
                                lambda: None, contextlib.nullcontext)
        arm.assert_not_called()

    def test_full_paired_flow_restores_identical_state_and_writes_diagnostic_only(self):
        from types import SimpleNamespace
        checkpoint = {"files": {"adapter/adapter_model.safetensors": probe.ADAPTER_SHA256},
                      "metrics": [{"scale_after": 65536}], "cursor": 32}
        params = ["adapter"]
        optimizer, model = Mock(), Mock()
        model.buffers.return_value = ["rotary"]
        optimizer.state_dict.return_value = {"step": 2}
        torch = SimpleNamespace(is_tensor=lambda _: False, amp=SimpleNamespace(
            GradScaler=lambda _, init_scale=65536: SimpleNamespace(
                is_enabled=lambda: True, get_scale=lambda: init_scale)))
        encoded = [([1, 2], [-100, 2])] * 48
        order = list(range(48))
        losses = [1.] * 16

        def arm(_, __, scaler, *args):
            scale = scaler.get_scale()
            finite = scale == 1024
            state = "FINITE" if finite else "NONFINITE"
            return {"scale": scale, "weighted_loss": 1., "microbatches": losses,
                    "scaled": {"classification": state}, "unscaled": {"classification": state},
                    "gradient_guard_failed": not finite}

        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(pilot, "checkpoint_metadata", return_value=checkpoint), \
             patch.object(pilot, "restore_state") as restore, \
             patch.object(pilot, "check_optimizer_state"), \
             patch.object(probe, "rng_fingerprint", return_value="same-rng"), \
             patch.object(probe, "no_step_window", side_effect=arm):
            run = Path(tmp)
            probe.execute_probe(run, torch, None, optimizer, params, model, {}, encoded, order, None,
                                lambda: None, lambda: None, contextlib.nullcontext)
            result = json.loads((run / "result.json").read_bytes())
            self.assertEqual(result["decision"], "SCALE_SENSITIVITY_OBSERVED")
            self.assertEqual(result["status"], "PROBE_RECORDED")
            self.assertEqual(result["probe_optimizer_updates"], 0)
            self.assertEqual(result["updates"], 2)
            self.assertEqual(restore.call_count, 2)
            self.assertEqual(result["arms"][0]["matched_state"], result["arms"][1]["matched_state"])
            self.assertEqual(result["matched_fixture_indices"], order[32:])
            self.assertEqual(set(path.name for path in run.iterdir()),
                             {"result.json", "scale-1024.json", "scale-65536.json"})
            optimizer.step.assert_not_called()

    def test_candidate_guard_failure_aborts_before_second_arm(self):
        from types import SimpleNamespace
        checkpoint = {"files": {"adapter/adapter_model.safetensors": probe.ADAPTER_SHA256},
                      "metrics": [{"scale_after": 65536}], "cursor": 32}
        optimizer, model = Mock(), Mock()
        optimizer.state_dict.return_value = {"step": 2}
        model.buffers.return_value = []
        torch = SimpleNamespace(is_tensor=lambda _: False, amp=SimpleNamespace(
            GradScaler=lambda _, init_scale=65536: SimpleNamespace(
                is_enabled=lambda: True, get_scale=lambda: init_scale)))
        stats = {"scale": 1024, "scaled": {"classification": "NONFINITE"},
                 "unscaled": {"classification": "NONFINITE"}, "gradient_guard_failed": True}
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(pilot, "checkpoint_metadata", return_value=checkpoint), \
             patch.object(pilot, "restore_state"), patch.object(pilot, "check_optimizer_state"), \
             patch.object(probe, "rng_fingerprint", return_value="rng"), \
             patch.object(probe, "no_step_window", return_value=stats) as arm, \
             self.assertRaisesRegex(RuntimeError, "no second arm"):
            run = Path(tmp)
            probe.execute_probe(run, torch, None, optimizer, ["adapter"], model, {},
                                [([1, 2], [-100, 2])] * 48, list(range(48)), None,
                                lambda: None, lambda: None, contextlib.nullcontext)
            self.assertEqual(arm.call_count, 1)
            self.assertEqual([path.name for path in run.iterdir()], ["scale-1024.json"])

    def test_watchdog_never_accepts_pilot_completion_as_probe_result(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(probe, "RUN_ROOT", Path(tmp).resolve()), \
             patch.dict(pilot.os.environ, {"CUDA_VISIBLE_DEVICES": "0"}), \
             patch.object(pilot.multiprocessing, "get_context") as ctx:
            process = ctx.return_value.Process.return_value
            process.is_alive.return_value = False
            process.exitcode = 0
            run = Path(tmp).resolve() / "probe"
            def fake_worker():
                pilot.atomic_json(run / "result.json", {"updates": 2, "status": "PAUSED"})
            process.start.side_effect = fake_worker
            result = pilot.main(["--execute", "--acknowledge", pilot.ACK, "--weights-dir", tmp,
                                 "--run-id", "probe", "--probe-scales"])
            self.assertEqual(result, 1)
            self.assertEqual(json.loads((run / "run.json").read_bytes())["status"], "FAILED")


if __name__ == "__main__":
    unittest.main()
