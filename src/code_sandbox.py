"""Isolated Python execution with no user mounts or network; never execute on the host."""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import re
import select
import shutil
import stat
import subprocess
import tempfile
import time
import uuid

FENCE=chr(96)*3
SAFE_IMPORTS={"math","re","itertools","collections","functools","heapq","string","statistics","operator","bisect","decimal","fractions","random"}
FORBIDDEN={"eval","exec","compile","open","input","__import__","globals","locals","vars","getattr","setattr","delattr","breakpoint","help","exit","quit"}
MAX_OUTPUT_BYTES = 128
PIN_RE = re.compile(r"sha256:[0-9a-f]{64}\Z")
SAFE_IMAGE_ENV = {
    "PATH", "LANG", "GPG_KEY", "PYTHON_VERSION", "PYTHON_SHA256",
    "PYTHON_PIP_VERSION", "PYTHON_SETUPTOOLS_VERSION", "PYTHON_GET_PIP_URL",
    "PYTHON_GET_PIP_SHA256", "PYTHONUNBUFFERED", "PIP_DISABLE_PIP_VERSION_CHECK",
    "TOKENIZERS_PARALLELISM",
}

class SandboxUnavailable(RuntimeError):
    pass


class OutputLimitExceeded(RuntimeError):
    pass


def static_safe(code):
    if not isinstance(code, str) or len(code) > 8000:
        return False
    try:
        tree=ast.parse(code)
    except (SyntaxError,ValueError,RecursionError):
        return False
    for node in ast.walk(tree):
        if isinstance(node,ast.Import) and any(x.name.split(".")[0] not in SAFE_IMPORTS or any(part.startswith("_") for part in x.name.split(".")) for x in node.names):
            return False
        if isinstance(node,ast.ImportFrom) and (node.level or node.module.split(".")[0] not in SAFE_IMPORTS or any(part.startswith("_") for part in node.module.split(".")) or any(x.name == "*" or x.name.startswith("_") for x in node.names)):
            return False
        if isinstance(node,ast.Name) and (node.id in FORBIDDEN or node.id.startswith("__") or node.id=="SystemExit"):
            return False
        if isinstance(node,ast.Attribute) and node.attr.startswith("_"):
            return False
    return True


def python_code(text):
    if not isinstance(text,str) or len(text)>8000:
        return None
    stripped=text.strip()
    if stripped.startswith(FENCE):
        lines=stripped.splitlines()
        if lines[0] not in (FENCE+"python",FENCE) or lines[-1]!=FENCE:
            return None
        return "\n".join(lines[1:-1])
    return stripped


def local_socket():
    value = os.environ.get("KEYE_CODER_DOCKER_SOCKET", "/var/run/docker.sock")
    path = Path(value)
    if not path.is_absolute() or any(ord(c) < 32 for c in value):
        raise SandboxUnavailable("local_unix_socket_required")
    try:
        resolved = path.resolve(strict=True)
        if any(ord(c) < 32 for c in str(resolved)) or not stat.S_ISSOCK(resolved.stat().st_mode):
            raise SandboxUnavailable("local_unix_socket_required")
    except (OSError, RuntimeError, ValueError) as exc:
        if isinstance(exc, SandboxUnavailable):
            raise
        raise SandboxUnavailable("local_unix_socket_unavailable") from None
    return str(resolved)


def docker_preflight(config):
    docker = shutil.which("docker")
    if not docker:
        raise SandboxUnavailable("docker_cli_unavailable")
    image = os.environ.get("KEYE_CODER_IMAGE_ID", "")
    if not PIN_RE.fullmatch(image):
        raise SandboxUnavailable("immutable_image_id_required")
    prefix = [docker, "--config", config, "--host", "unix://" + local_socket()]
    env = {"PATH": os.defpath, "HOME": config, "LC_ALL": "C"}
    try:
        probe = subprocess.run(prefix + ["image", "inspect", "--format", '{"id":{{json .Id}},"config":{{json .Config}}}', image],
                               env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, text=True, timeout=5)
        if probe.returncode or not isinstance(probe.stdout, str) or len(probe.stdout)>65536:
            raise SandboxUnavailable("pinned_image_inspection_failed")
        record = json.loads(probe.stdout)
        cfg = record.get("config")
        if record.get("id") != image or not isinstance(cfg, dict) or cfg.get("Volumes") not in (None, {}):
            raise SandboxUnavailable("unsafe_or_mismatched_pinned_image")
        entries = cfg.get("Env")
        if entries is None:
            entries = []
        if not isinstance(entries, list):
            raise SandboxUnavailable("unsafe_image_environment")
        keys = set()
        for item in entries:
            if not isinstance(item, str) or "=" not in item:
                raise SandboxUnavailable("unsafe_image_environment")
            key = item.split("=", 1)[0]
            if key not in SAFE_IMAGE_ENV or key in keys:
                raise SandboxUnavailable("unsafe_image_environment")
            keys.add(key)
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, AttributeError):
        raise SandboxUnavailable("pinned_image_inspection_failed") from None
    return prefix, env, image


def infrastructure(reason):
    return {"status": "infrastructure_error", "reason": reason}


def preflight():
    try:
        with tempfile.TemporaryDirectory(prefix="keye-coder-cli-") as config:
            _, _, image = docker_preflight(config)
            return {"status": "configured", "image_id": image,
                    "classification": "configuration_only_not_execution_evidence"}
    except SandboxUnavailable as exc:
        return infrastructure(str(exc))
    except OSError:
        return infrastructure("sandbox_configuration_unavailable")


def cleanup(prefix, env, name):
    try:
        result = subprocess.run(prefix + ["rm", "-f", name], env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def run_candidate(args, env, program, timeout):
    deadline = time.monotonic() + timeout
    with tempfile.TemporaryFile() as source:
        source.write(program.encode("utf-8"))
        source.seek(0)
        process = subprocess.Popen(args, stdin=source, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, env=env)
        output = bytearray()
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([process.stdout], [], [], remaining)[0]:
                    raise subprocess.TimeoutExpired(args, timeout)
                chunk = os.read(process.stdout.fileno(), MAX_OUTPUT_BYTES + 1 - len(output))
                if not chunk:
                    break
                output.extend(chunk)
                if len(output) > MAX_OUTPUT_BYTES:
                    raise OutputLimitExceeded("container_output_limit")
            rc = process.wait(timeout=max(0, deadline - time.monotonic()))
            return subprocess.CompletedProcess(args, rc, stdout=bytes(output))
        except BaseException:
            try:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=2)
            except (OSError, subprocess.SubprocessError):
                raise SandboxUnavailable("docker_client_termination_unconfirmed") from None
            raise
        finally:
            process.stdout.close()


def execute(code,tests,timeout=12):
    plain=python_code(code)
    if plain is None or not plain or not static_safe(plain):
        return {"status":"rejected","reason":"unsupported_or_unsafe_code"}
    if (not isinstance(tests, (list, tuple)) or not 1 <= len(tests) <= 20
            or any(not static_safe(t) or not t.strip() for t in tests) or sum(len(t) for t in tests) > 64000):
        return {"status":"rejected","reason":"invalid_test_fixture"}
    if type(timeout) not in (int, float) or not 0 < timeout <= 60 or not math.isfinite(timeout):
        return infrastructure("invalid_timeout")
    name="assistant-finetune-code-test-"+uuid.uuid4().hex
    token = ("KEYE_CODER_COMPLETE:" + uuid.uuid4().hex + "\n").encode("ascii")
    program=("import os as _runner_os\n"
             "_runner_fd = _runner_os.dup(1)\n"
             "_runner_sink = _runner_os.open(_runner_os.devnull, _runner_os.O_WRONLY)\n"
             "_runner_os.dup2(_runner_sink, 1)\n_runner_os.dup2(_runner_sink, 2)\n_runner_os.close(_runner_sink)\n"
             "scope = {}\ntry:\n"
             f"    exec(compile({plain!r}, '<candidate>', 'exec'), scope)\n"
             f"    exec(compile({chr(10).join(tests)!r}, '<tests>', 'exec'), scope)\n"
             "except BaseException:\n    raise RuntimeError('Candidate or test did not complete')\n"
             f"_runner_os.write(_runner_fd, {token!r})\n_runner_os.close(_runner_fd)\n")
    try:
        with tempfile.TemporaryDirectory(prefix="keye-coder-cli-") as config:
            prefix, env, image = docker_preflight(config)
            args=prefix+["run","--rm","--name",name,"--pull","never","--network","none","--read-only","--cap-drop","ALL",
                         "--security-opt","no-new-privileges","--pids-limit","32","--memory","128m","--memory-swap","128m","--cpus","0.5",
                         "--user","65534:65534","--tmpfs","/tmp:rw,noexec,nosuid,nodev,size=8m","--workdir","/tmp",
                         "--ipc","none","--no-healthcheck","--log-driver","none","--ulimit","core=0:0","--ulimit","nofile=64:64",
                         "--entrypoint","/usr/local/bin/python","-i",image,"-I","-B","-S","-"]
            try:
                result = run_candidate(args, env, program, timeout)
            except subprocess.TimeoutExpired:
                if not cleanup(prefix, env, name):
                    return infrastructure("container_cleanup_unconfirmed")
                return {"status":"timeout"}
            except KeyboardInterrupt:
                cleanup(prefix, env, name)
                raise
            except OutputLimitExceeded:
                if not cleanup(prefix, env, name):
                    return infrastructure("container_cleanup_unconfirmed")
                return {"status":"fail", "reason":"container_output_limit"}
            except (OSError, subprocess.SubprocessError, SandboxUnavailable):
                if not cleanup(prefix, env, name):
                    return infrastructure("container_cleanup_unconfirmed")
                return infrastructure("docker_execution_unavailable")
            if result.returncode==0:
                if result.stdout != token:
                    return {"status":"fail", "reason":"trusted_completion_marker_missing"}
                return {"status":"pass","test_count":len(tests)}
            if result.returncode in (125,126,127) or result.returncode < 0:
                if not cleanup(prefix, env, name):
                    return {"status":"infrastructure_error","exit_code":result.returncode,
                            "reason":"container_cleanup_unconfirmed"}
                return {"status":"infrastructure_error","exit_code":result.returncode}
            return {"status":"fail","exit_code":result.returncode}
    except SandboxUnavailable as exc:
        return infrastructure(str(exc))
    except OSError:
        return infrastructure("sandbox_configuration_unavailable")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preflight", action="store_true", required=True)
    p.parse_args()
    report = preflight()
    print(json.dumps(report, sort_keys=True))
    raise SystemExit(0 if report["status"] == "configured" else 1)
