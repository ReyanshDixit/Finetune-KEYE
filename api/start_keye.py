import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FULL_BACKBONES = {
    "full-q4": "keye-gemma-e2b-full-Q4_K_M.gguf",
    "full-q5": "keye-gemma-e2b-full-Q5_K_M.gguf",
}
CONFIG_KEYS = {"server", "full-q4", "full-q5", "ple", "state"}
MAX_CONFIG_BYTES = 8192


def unique_config(pairs):
    config = {}
    for key, value in pairs:
        if key in config:
            raise ValueError("Launcher configuration contains duplicate keys")
        config[key] = value
    return config


def read_config(path, *, optional=False):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        if optional:
            return {}
        raise ValueError("Launcher configuration does not exist") from None
    except OSError:
        raise ValueError("Launcher configuration must be a non-symlink local file") from None
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_mode & 0o077 or info.st_size > MAX_CONFIG_BYTES):
            raise ValueError("Launcher configuration must be an owner-only regular file (chmod 600)")
        try:
            raw = stream.read(MAX_CONFIG_BYTES + 1)
            if len(raw) > MAX_CONFIG_BYTES:
                raise ValueError("Launcher configuration is too large")
            config = json.loads(raw, object_pairs_hook=unique_config)
        except (UnicodeError, json.JSONDecodeError):
            raise ValueError("Launcher configuration must contain valid JSON") from None
    if (not isinstance(config, dict) or not set(config) <= CONFIG_KEYS
            or any(not isinstance(value, str) or not value or "\x00" in value
                   for value in config.values())):
        raise ValueError("Launcher configuration accepts only server, full-q4, full-q5, ple and state paths")
    return config


def local_path(value, field):
    path = Path(value).expanduser()
    if not path.is_absolute() or path.is_symlink():
        raise ValueError(f"{field} must be an absolute, non-symlink local path")
    return path


def launch_environment(profile, env, home, config, *, verify_only=False):
    if profile not in FULL_BACKBONES:
        raise ValueError("Start accepts only full-q4 or full-q5; no pilot or fallback")
    model_dir = home / ".local/share/keye-model"
    profile_env = {"full-q4": "KEYE_GEMMA_FULL_Q4", "full-q5": "KEYE_GEMMA_FULL_Q5"}
    values = {
        "KEYE_GEMMA_BACKBONE": env.get(profile_env[profile], config.get(profile, str(model_dir / FULL_BACKBONES[profile]))),
        "KEYE_GEMMA_PLE": config.get("ple", str(model_dir / "keye-e2b-ple-BF16-streamed.gguf")),
        "KEYE_GEMMA_SERVER": config.get("server", str(model_dir / "llama-server")),
        "KEYE_GEMMA_STATE_DIR": config.get("state", str(home / ".local/state/keye-gemma")),
    }
    result = dict(env)
    fields = ("KEYE_GEMMA_BACKBONE", "KEYE_GEMMA_PLE") if verify_only else tuple(values)
    for field in fields:
        path = local_path(env.get(field, values[field]), field)
        if field == "KEYE_GEMMA_STATE_DIR":
            if path.resolve().is_relative_to(ROOT):
                raise ValueError("Runtime state must be outside the repository")
            path.mkdir(mode=0o700, parents=True, exist_ok=True)
            info = path.stat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise ValueError("Runtime state must be an owner-only directory (chmod 700)")
        elif not path.is_file():
            raise ValueError(f"Missing {field}; supply the exact private artifact or set the launcher configuration")
        result[field] = str(path)
    if not verify_only:
        result[profile_env[profile]] = result["KEYE_GEMMA_BACKBONE"]
        for other in FULL_BACKBONES.keys() - {profile}:
            field = profile_env[other]
            raw = env.get(field, config.get(other, str(model_dir / FULL_BACKBONES[other])))
            path = local_path(raw, field)
            if path.is_file():
                result[field] = str(path)
            elif field in env or other in config:
                raise ValueError(f"Missing {field}; correct the configured alternate profile path")
    return result


def main():
    parser = argparse.ArgumentParser(description="Start the full fine-tuned KeyE prototype on this Mac")
    parser.add_argument("--profile", choices=tuple(FULL_BACKBONES), default="full-q4")
    parser.add_argument("--config", type=Path, help="Absolute local owner-only JSON configuration")
    parser.add_argument("--verify-only", action="store_true", help="Check private artifact digests without starting a server")
    parser.add_argument("--install", action="store_true", help="Install locked frontend dependencies if missing")
    parser.add_argument("--tuning", choices=("baseline", "compact", "local-long", "chat", "agent"),
                        help="Opt in to hardware-gated native inference tuning")
    args = parser.parse_args()
    if args.verify_only and args.install:
        parser.error("--verify-only does not install dependencies")
    try:
        home = Path.home()
        config_path = local_path(str(args.config or home / ".config/keye/launcher.json"), "Launcher configuration")
        if config_path.resolve().is_relative_to(ROOT):
            raise ValueError("Launcher configuration must stay outside the repository")
        config = read_config(config_path, optional=args.config is None)
        env = launch_environment(args.profile, os.environ, home, config, verify_only=args.verify_only)
        if args.tuning is not None:
            env["KEYE_NATIVE_TUNING"] = args.tuning
        command = [sys.executable, "-B", "-m", "api.keye_chat", "--profile", args.profile]
        if args.verify_only:
            command.append("--verify-only")
        elif not (ROOT / "apps/web/node_modules/vite/bin/vite.js").is_file():
            if not args.install:
                raise ValueError("Frontend dependencies missing; first run ./run.sh start --install")
            if shutil.which("npm") is None:
                raise ValueError("Install Node.js and npm before starting KeyE")
            subprocess.run(["npm", "--prefix", "apps/web", "ci"], cwd=ROOT, check=True)
        os.chdir(ROOT)
        os.execve(sys.executable, command, env)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc) if isinstance(exc, ValueError) else "Launcher setup failed; check local paths and frontend dependencies")


if __name__ == "__main__":
    main()
