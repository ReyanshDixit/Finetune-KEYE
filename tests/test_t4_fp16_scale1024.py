import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from training import t4_fp16_experiment as pilot
from training import t4_fp16_scale_probe as probe


class Scale1024Tests(unittest.TestCase):
    def test_pin_and_separate_root(self):
        self.assertEqual(pilot.validate_scale1024_config(), pilot.SCALE1024_SHA256)
        self.assertEqual(pilot.validate_config(), pilot.CONFIG_SHA256)
        self.assertEqual(probe.validate_config(), probe.CONFIG_SHA256)
        self.assertNotIn(pilot.SCALE1024_ROOT, (pilot.RUN_ROOT, probe.RUN_ROOT))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "modified.json"
            path.write_bytes(pilot.SCALE1024_CONFIG.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "hash"):
                pilot.validate_scale1024_config(path)

    def test_only_scaler_initialization_differs(self):
        torch = Mock()
        scaler = torch.amp.GradScaler.return_value
        scaler.is_enabled.return_value = True
        scaler.get_scale.return_value = 1024.
        self.assertIs(pilot.initial_scaler(torch), scaler)
        torch.amp.GradScaler.assert_called_once_with("cuda")
        torch.amp.GradScaler.reset_mock()
        self.assertIs(pilot.initial_scaler(torch, True), scaler)
        torch.amp.GradScaler.assert_called_once_with("cuda", init_scale=1024)
        scaler.get_scale.return_value = 65536.
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            pilot.initial_scaler(torch, True)
        scaler.is_enabled.return_value = False
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            pilot.initial_scaler(torch)

    def test_explicit_fresh_mode_only(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot, "SCALE1024_ROOT", Path(tmp).resolve()), \
             patch.dict(pilot.os.environ, {"CUDA_VISIBLE_DEVICES": "0"}), contextlib.redirect_stderr(io.StringIO()), \
             patch.object(pilot, "execute") as run:
            args = ["--execute", "--acknowledge", pilot.ACK, "--weights-dir", tmp, "--run-id", "trial", "--scale1024"]
            for bad in (["--scale1024"], args + ["--resume"], args + ["--probe-scales"],
                        args + ["--diagnose-gradients"], args + ["--pause-after", "2"]):
                with self.assertRaises(SystemExit):
                    pilot.main(bad)
            run.assert_not_called()
            pilot.main(args)
            settings, target, _ = run.call_args.args
            self.assertTrue(settings.scale1024)
            self.assertEqual(settings.pause_after, 3)
            self.assertFalse(settings.resume or settings.probe_scales or settings.diagnose_gradients)
            self.assertEqual(target, Path(tmp).resolve() / "trial")

    def valid_result(self):
        metric = {"loss": 1., "scale_before": 1024., "scale_after": 1024.,
                  "optimizer_updates": 1, "elapsed_seconds": 1., "tokens_per_second": 8192.,
                  "input_tokens": 8192, "memory": {"free_bytes": 2*1024**3, "total_bytes": 15*1024**3,
                  "peak_allocated_bytes": 10*1024**3, "peak_reserved_bytes": 12*1024**3,
                  "other_or_context_bytes": 1024**3}}
        return {**pilot.MARKER, "status": "COMPLETE", "updates": 3,
                "identity": {"initial_scale": 1024, "scale1024_config_sha256": pilot.SCALE1024_SHA256},
                "metrics": [metric]*3, "baseline_eval": [1.]*4, "final_eval": [2.]*4,
                "paired_loss_delta": [1.]*4}

    def test_completion_requires_three_fixed_scale_updates_and_paired_eval(self):
        result = self.valid_result()
        pilot.validate_scale1024_result(result)
        for invalid in ({"status": "PAUSED"}, {"updates": 2}, {"NON_PROMOTABLE": False},
                        {"metrics": result["metrics"][:2]}, {"identity": {}},
                        {"metrics": [{**result["metrics"][0], "scale_after": 2048.}]*3},
                        {"baseline_eval": None}, {"final_eval": [float("nan")]*4},
                        {"paired_loss_delta": [0.]*4}):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(RuntimeError, "invalid"):
                pilot.validate_scale1024_result({**result, **invalid})

    def test_watchdog_rejects_unmarked_or_invalid_result(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot, "SCALE1024_ROOT", Path(tmp).resolve()), \
             patch.dict(pilot.os.environ, {"CUDA_VISIBLE_DEVICES": "0"}), \
             patch.object(pilot.multiprocessing, "get_context") as ctx:
            process = ctx.return_value.Process.return_value
            process.is_alive.return_value = False
            process.exitcode = 0
            path = Path(tmp).resolve() / "trial"
            process.start.side_effect = lambda: pilot.atomic_json(path/"result.json", {"status": "COMPLETE", "updates": 3})
            self.assertEqual(pilot.main(["--execute", "--acknowledge", pilot.ACK, "--weights-dir", tmp,
                                         "--run-id", "trial", "--scale1024"]), 1)
            args = ctx.return_value.Process.call_args.kwargs["args"]
            self.assertTrue(args[-1])
            self.assertLessEqual(args[3], pilot.SCALE1024_WALL_SECONDS)


if __name__ == "__main__":
    unittest.main()
