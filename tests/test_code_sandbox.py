import json
import os
import re
from pathlib import Path
import stat
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import code_sandbox

PIN = "sha256:" + "a" * 64
OTHER_PIN = "sha256:" + "b" * 64


def inspection(image=PIN, env=None, volumes=None):
    config = {"Env": ["PATH=/usr/local/bin:/usr/bin", "PYTHON_VERSION=3.11.0"] if env is None else env,
              "Volumes": volumes}
    return subprocess.CompletedProcess([], 0, stdout=json.dumps({"id": image, "config": config}))


class SandboxTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.sock_path = str(Path(self.temp.name) / "docker.sock")
        self.local_socket = code_sandbox.local_socket
        self.socket_patch = patch("code_sandbox.local_socket", return_value=self.sock_path)
        self.socket_patch.start()
        self.addCleanup(self.socket_patch.stop)
        self.env_patch = patch.dict(os.environ, {"KEYE_CODER_DOCKER_SOCKET": self.sock_path,
                                                "KEYE_CODER_IMAGE_ID": PIN,
                                                "DOCKER_HOST": "tcp://example.invalid:2375",
                                                "DOCKER_CONTEXT": "remote",
                                                "FAKE_TOKEN": "private-test-only"}, clear=True)
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)
        self.which_patch = patch("code_sandbox.shutil.which", return_value="/test/docker")
        self.which_patch.start()
        self.addCleanup(self.which_patch.stop)

    def test_missing_cli_and_unpinned_image_do_not_run_docker(self):
        with patch("code_sandbox.subprocess.run") as run:
            with patch("code_sandbox.shutil.which", return_value=None):
                self.assertEqual(code_sandbox.preflight()["reason"], "docker_cli_unavailable")
            for tag in ("", "assistant-finetune:local", "sha256:short"):
                with patch.dict(os.environ, {"KEYE_CODER_IMAGE_ID": tag}):
                    self.assertEqual(code_sandbox.preflight()["reason"], "immutable_image_id_required")
            run.assert_not_called()

    def test_non_socket_and_remote_socket_uri_rejected(self):
        for path in ("tcp://example.invalid:2375", "/dev/null"):
            with patch.dict(os.environ, {"KEYE_CODER_DOCKER_SOCKET": path}):
                with self.assertRaises(code_sandbox.SandboxUnavailable):
                    self.local_socket()
        with patch("code_sandbox.Path") as path:
            path.return_value.is_absolute.return_value = True
            resolved = MagicMock()
            path.return_value.resolve.return_value = resolved
            resolved.stat.return_value = SimpleNamespace(st_mode=stat.S_IFSOCK)
            resolved.__str__.return_value = self.sock_path
            self.assertEqual(self.local_socket(), self.sock_path)

    def test_inspection_fails_closed_for_mismatch_declared_volumes_and_secrets(self):
        cases = ((inspection(image=OTHER_PIN), "unsafe_or_mismatched_pinned_image"),
                 (inspection(volumes={"/data": {}}), "unsafe_or_mismatched_pinned_image"),
                 (inspection(env=["API_KEY=fixture-only"]), "unsafe_image_environment"),
                 (inspection(env=["PATH=x", "PATH=y"]), "unsafe_image_environment"),
                 (inspection(env=["MALFORMED"]), "unsafe_image_environment"),
                 (subprocess.CompletedProcess([], 1, stdout=""), "pinned_image_inspection_failed"),
                 (subprocess.CompletedProcess([], 0, stdout="[]"), "pinned_image_inspection_failed"))
        for result, reason in cases:
            with self.subTest(reason=reason), patch("code_sandbox.subprocess.run", return_value=result) as run:
                self.assertEqual(code_sandbox.execute("def f(): return 1", ["assert f()==1"]),
                                 {"status": "infrastructure_error", "reason": reason})
                self.assertEqual(run.call_count, 1)

    def test_preflight_uses_local_socket_clean_config_and_no_execution(self):
        with patch("code_sandbox.subprocess.run", return_value=inspection()) as run:
            report = code_sandbox.preflight()
        self.assertEqual(report, {"status": "configured", "image_id": PIN,
                                 "classification": "configuration_only_not_execution_evidence"})
        (args,), kwargs = run.call_args
        self.assertEqual(args[:2], ["/test/docker", "--config"])
        self.assertEqual(args[3:5], ["--host", "unix://" + self.sock_path])
        self.assertEqual(args[5:7], ["image", "inspect"])
        self.assertEqual(args[8], '{"id":{{json .Id}},"config":{{json .Config}}}')
        self.assertEqual(args[-1], PIN)
        self.assertEqual(set(kwargs["env"]), {"PATH", "HOME", "LC_ALL"})
        self.assertFalse(Path(args[2]).exists())

    def test_command_pins_image_and_bounds_isolation(self):
        def completed(args, env, program, timeout):
            marker = re.search(r"KEYE_CODER_COMPLETE:[0-9a-f]{32}", program).group().encode() + b"\n"
            return subprocess.CompletedProcess(args, 0, stdout=marker)
        with patch("code_sandbox.subprocess.run", return_value=inspection()), patch("code_sandbox.run_candidate", side_effect=completed) as launch:
            result = code_sandbox.execute("def f(): return 1", ["assert f()==1"])
        self.assertEqual(result, {"status": "pass", "test_count": 1})
        args, env, program, timeout = launch.call_args.args
        mapping = {flag: args[args.index(flag) + 1] for flag in ("--network", "--pull", "--user", "--tmpfs", "--memory", "--memory-swap", "--pids-limit", "--cpus", "--ipc", "--entrypoint", "--log-driver", "--workdir", "--security-opt", "--cap-drop")}
        self.assertEqual(mapping, {"--network":"none", "--pull":"never", "--user":"65534:65534", "--tmpfs":"/tmp:rw,noexec,nosuid,nodev,size=8m", "--memory":"128m", "--memory-swap":"128m", "--pids-limit":"32", "--cpus":"0.5", "--ipc":"none", "--entrypoint":"/usr/local/bin/python", "--log-driver":"none", "--workdir":"/tmp", "--security-opt":"no-new-privileges", "--cap-drop":"ALL"})
        self.assertIn("--read-only", args)
        self.assertIn("--no-healthcheck", args)
        self.assertEqual(args[-5:], [PIN, "-I", "-B", "-S", "-"])
        self.assertTrue(all(flag not in args for flag in ("--privileged", "--mount", "-v", "--volume", "-e", "--env", "--env-file")))
        self.assertEqual(timeout, 12)
        self.assertEqual(set(env), {"PATH", "HOME", "LC_ALL"})
        self.assertIn("<candidate>", program)
        self.assertLess(program.index("<tests>"), program.index("KEYE_CODER_COMPLETE:"))
        self.assertIn("_runner_os.dup2(_runner_sink, 1)", program)

    def test_timeout_cleanup_same_local_daemon_and_unconfirmed_cleanup_fails(self):
        for cleanup_status, expected in ((0, {"status":"timeout"}),
                                         (1, {"status":"infrastructure_error", "reason":"container_cleanup_unconfirmed"})):
            with self.subTest(cleanup_status=cleanup_status), patch("code_sandbox.subprocess.run", side_effect=[
                inspection(), subprocess.CompletedProcess([], cleanup_status)]) as run, patch("code_sandbox.run_candidate", side_effect=subprocess.TimeoutExpired("docker", 12)) as launch:
                self.assertEqual(code_sandbox.execute("def f(): return 1", ["assert f()==1"]), expected)
                execute_args = launch.call_args.args[0]
                cleanup_args = run.call_args_list[1].args[0]
                self.assertEqual(cleanup_args[:5], execute_args[:5])
                self.assertEqual(cleanup_args[5:7], ["rm", "-f"])
                self.assertEqual(cleanup_args[-1], execute_args[execute_args.index("--name")+1])

    def test_missing_daemon_or_command_error_is_infrastructure(self):
        with patch("code_sandbox.subprocess.run", side_effect=FileNotFoundError):
            self.assertEqual(code_sandbox.preflight()["status"], "infrastructure_error")
        with patch("code_sandbox.subprocess.run", side_effect=[inspection(), OSError]) as run, patch("code_sandbox.run_candidate", side_effect=OSError):
            self.assertEqual(code_sandbox.execute("def f(): return 1", ["assert f()==1"]), {"status":"infrastructure_error", "reason":"container_cleanup_unconfirmed"})
            self.assertEqual(run.call_args_list[1].args[0][5:7], ["rm", "-f"])
        for rc, status in ((1,"fail"), (125,"infrastructure_error"), (126,"infrastructure_error"), (127,"infrastructure_error")):
            with patch("code_sandbox.subprocess.run", side_effect=[inspection(), subprocess.CompletedProcess([], 1)]), patch("code_sandbox.run_candidate", return_value=subprocess.CompletedProcess([], rc, stdout=b"")):
                self.assertEqual(code_sandbox.execute("def f(): return 1", ["assert f()==1"])["status"], status)

    def test_private_attribute_early_exit_rejected_and_missing_marker_fails(self):
        with patch("code_sandbox.subprocess.run") as run:
            for code in ("import random; random._os._exit(0)", "from random import _os", "from random import *", "import random._os"):
                self.assertEqual(code_sandbox.execute(code, ["assert False"])["status"], "rejected")
            run.assert_not_called()
        for output in (b"", b"wrong marker", b"KEYE_CODER_COMPLETE:0000\n"):
            with patch("code_sandbox.subprocess.run", return_value=inspection()), patch("code_sandbox.run_candidate", return_value=subprocess.CompletedProcess([], 0, stdout=output)):
                self.assertEqual(code_sandbox.execute("def f(): return 1", ["assert f()==1"]), {"status":"fail", "reason":"trusted_completion_marker_missing"})

    def test_output_limit_kills_client_and_requires_container_cleanup(self):
        proc = MagicMock()
        proc.poll.return_value = None
        proc.stdout.fileno.return_value = 12
        with patch("code_sandbox.subprocess.Popen", return_value=proc), patch("code_sandbox.select.select", return_value=([proc.stdout], [], [])), patch("code_sandbox.os.read", return_value=b"x" * 129) as read:
            with self.assertRaises(code_sandbox.OutputLimitExceeded):
                code_sandbox.run_candidate(["docker"], {}, "fixture", 12)
            read.assert_called_once_with(12, 129)
            proc.kill.assert_called_once()
            proc.wait.assert_called_once_with(timeout=2)
            proc.stdout.close.assert_called_once()
        with patch("code_sandbox.subprocess.run", side_effect=[inspection(), subprocess.CompletedProcess([], 0)]), patch("code_sandbox.run_candidate", side_effect=code_sandbox.OutputLimitExceeded):
            self.assertEqual(code_sandbox.execute("def f(): return 1", ["assert f()==1"]), {"status":"fail", "reason":"container_output_limit"})

    def test_invalid_input_never_starts_preflight(self):
        with patch("code_sandbox.subprocess.run") as run:
            for tests in (None, "assert True", [None], [], [""], ["a"*8001]):
                self.assertEqual(code_sandbox.execute("def f(): return 1", tests)["status"], "rejected")
            for timeout in (0, float("inf"), 61, True, 10**1000):
                self.assertEqual(code_sandbox.execute("def f(): return 1", ["assert f()==1"], timeout)["status"], "infrastructure_error")
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
