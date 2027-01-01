import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("keye_start_test_module", ROOT / "api/start_keye.py")
_START = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_START)
FULL_BACKBONES = _START.FULL_BACKBONES
launch_environment = _START.launch_environment
main = _START.main
read_config = _START.read_config


class KeyEStartTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.home = Path(self.folder.name).resolve()
        self.model = self.home / ".local/share/keye-model"
        self.model.mkdir(parents=True)
        for name in (*FULL_BACKBONES.values(), "llama-server", "keye-e2b-ple-BF16-streamed.gguf"):
            (self.model / name).write_bytes(b"fixture")

    def test_default_full_q4_and_q5_alternate(self):
        env = launch_environment("full-q4", {}, self.home, {})
        self.assertEqual(env["KEYE_GEMMA_BACKBONE"], str(self.model / FULL_BACKBONES["full-q4"]))
        self.assertEqual(env["KEYE_GEMMA_FULL_Q4"], env["KEYE_GEMMA_BACKBONE"])
        self.assertEqual(env["KEYE_GEMMA_FULL_Q5"], str(self.model / FULL_BACKBONES["full-q5"]))
        self.assertEqual(Path(env["KEYE_GEMMA_STATE_DIR"]).stat().st_mode & 0o777, 0o700)

    def test_full_q5_precedence_and_selected_alternate(self):
        configured = self.home / "configured.gguf"
        override = self.home / "override.gguf"
        configured.write_bytes(b"x")
        override.write_bytes(b"y")
        env = launch_environment("full-q5", {"KEYE_GEMMA_FULL_Q5": str(override)}, self.home,
                                 {"full-q5": str(configured)})
        self.assertEqual(env["KEYE_GEMMA_BACKBONE"], str(override))
        self.assertEqual(env["KEYE_GEMMA_FULL_Q5"], str(override))
        env = launch_environment("full-q5", {"KEYE_GEMMA_BACKBONE": str(configured),
                                             "KEYE_GEMMA_FULL_Q5": str(override)}, self.home, {})
        self.assertEqual(env["KEYE_GEMMA_BACKBONE"], str(configured))
        self.assertEqual(env["KEYE_GEMMA_FULL_Q5"], str(configured))

    def test_missing_optional_other_profile_does_not_use_pilot(self):
        (self.model / FULL_BACKBONES["full-q5"]).unlink()
        env = launch_environment("full-q4", {}, self.home, {})
        self.assertNotIn("KEYE_GEMMA_FULL_Q5", env)
        with self.assertRaisesRegex(ValueError, "Missing KEYE_GEMMA_FULL_Q5"):
            launch_environment("full-q4", {}, self.home, {"full-q5": str(self.model / FULL_BACKBONES["full-q5"])})
        with self.assertRaisesRegex(ValueError, "Missing KEYE_GEMMA_BACKBONE"):
            launch_environment("full-q5", {}, self.home, {})
        with self.assertRaisesRegex(ValueError, "no pilot"):
            launch_environment("pilot-q4", {}, self.home, {})

    def test_verify_only_requires_no_server_or_state(self):
        (self.model / "llama-server").unlink()
        env = launch_environment("full-q4", {}, self.home, {}, verify_only=True)
        self.assertNotIn("KEYE_GEMMA_SERVER", env)
        self.assertNotIn("KEYE_GEMMA_STATE_DIR", env)
        self.assertFalse((self.home / ".local/state/keye-gemma").exists())

    def test_config_owner_only_and_strict_json(self):
        config = self.home / "launcher.json"
        config.write_text(json.dumps({"full-q4": str(self.model / FULL_BACKBONES["full-q4"])}))
        config.chmod(0o600)
        self.assertIn("full-q4", read_config(config))
        config.chmod(0o644)
        with self.assertRaisesRegex(ValueError, "owner-only"):
            read_config(config)
        config.chmod(0o600)
        for value in ('{"full-q4": "a", "full-q4": "b"}', '{"command": "echo"}', '[1]', '{"ple": 1}', '{"ple": "\\u0000"}', '{'):
            config.write_text(value)
            with self.assertRaises(ValueError):
                read_config(config)
        config.unlink()
        self.assertEqual(read_config(config, optional=True), {})
        with self.assertRaisesRegex(ValueError, "does not exist"):
            read_config(config)

    def test_symlink_and_relative_paths_fail(self):
        symlink = self.home / "link"
        symlink.symlink_to(self.model / FULL_BACKBONES["full-q4"])
        with self.assertRaisesRegex(ValueError, "non-symlink"):
            read_config(symlink)
        for value in (str(symlink), "relative.gguf"):
            with self.assertRaisesRegex(ValueError, "absolute, non-symlink"):
                launch_environment("full-q4", {"KEYE_GEMMA_BACKBONE": value}, self.home, {}, verify_only=True)

    def test_state_cannot_be_group_readable(self):
        state = self.home / "state"
        state.mkdir(mode=0o755)
        with self.assertRaisesRegex(ValueError, "owner-only"):
            launch_environment("full-q4", {}, self.home, {"state": str(state)})

    def test_install_uses_pinned_frontend_and_execs_full_runtime(self):
        root = self.home / "repo"
        root.mkdir()
        args = ["start", "--profile", "full-q5", "--install"]
        with (
            patch.object(_START, "ROOT", root),
            patch.dict(os.environ, {"HOME": str(self.home)}, clear=True),
            patch.object(sys, "argv", args),
            patch.object(_START.shutil, "which", return_value="npm"),
            patch.object(_START.subprocess, "run") as install,
            patch.object(_START.os, "chdir") as chdir,
            patch.object(_START.os, "execve") as execute,
        ):
            main()
        install.assert_called_once_with(["npm", "--prefix", "apps/web", "ci"], cwd=root, check=True)
        chdir.assert_called_once_with(root)
        executable, command, env = execute.call_args.args
        self.assertEqual(executable, sys.executable)
        self.assertEqual(command, [sys.executable, "-B", "-m", "api.keye_chat", "--profile", "full-q5"])
        self.assertEqual(env["KEYE_GEMMA_BACKBONE"], str(self.model / FULL_BACKBONES["full-q5"]))
        self.assertEqual(env["KEYE_GEMMA_FULL_Q4"], str(self.model / FULL_BACKBONES["full-q4"]))

    def test_verify_mode_never_installs_or_starts_runtime(self):
        root = self.home / "repo"
        root.mkdir()
        with (
            patch.object(_START, "ROOT", root),
            patch.dict(os.environ, {"HOME": str(self.home)}, clear=True),
            patch.object(sys, "argv", ["start", "--verify-only"]),
            patch.object(_START.subprocess, "run") as install,
            patch.object(_START.os, "chdir"),
            patch.object(_START.os, "execve") as execute,
        ):
            main()
        install.assert_not_called()
        self.assertEqual(execute.call_args.args[1][-3:], ["--profile", "full-q4", "--verify-only"])

    def test_real_one_command_verify_rejects_wrong_private_artifacts(self):
        env = {key: value for key, value in os.environ.items() if not key.startswith("KEYE_GEMMA_")}
        env.update(HOME=str(self.home), PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run(["bash", "run.sh", "start", "--verify-only"], cwd=ROOT, env=env,
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Native artifact size mismatch", result.stderr)
        self.assertNotIn("Frontend dependencies", result.stderr)
        result = subprocess.run([sys.executable, "-B", "-m", "api.start_keye", "--profile", "pilot-q4"],
                                cwd=ROOT, env=env, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 2)
        self.assertIn("invalid choice", result.stderr)
