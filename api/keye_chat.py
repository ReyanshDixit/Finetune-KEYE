import argparse
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
from contextlib import contextmanager

from .server import ROOT, build_runtime, make_server
from .model_profiles import NativeProfileController, FULL_PROFILES
from orchestrator.gemma_backend import (BACKEND, OUTPUT, PROFILES,
                                         NativeGemmaBackend, pinned_prompt,
                                         private_state, required_path, verify_artifacts)
from orchestrator.models import load_catalog
from orchestrator.ollama_backend import ModelUnavailableError
from orchestrator.retrieval import candidate_public_search_configured


@contextmanager
def verified_runtime(profile="pilot-q4", backbone=None):
    src = str(ROOT / "src")
    if src not in sys.path:
        sys.path.append(src)
    from optimize_security import SecurityAudit

    for name in ("KEYE_OPTIMIZE_RAG", "KEYE_OPTIMIZE_RAG_AUTO", "KEYE_OPTIMIZE_RAG_DEEP",
                 "KEYE_OPTIMIZE_REFINEMENT", "KEYE_VISUAL_CHAT", "KEYE_DOCUMENT_CHAT",
                 "KEYE_NATIVE_OCR", "KEYE_VISION_ENABLED", "KEYE_VISION_FRAMES_ENABLED"):
        os.environ[name] = "0"
    for name in ("KEYE_PRIVATE_MOBILE_HOST", "KEYE_PRIVATE_MOBILE_PORT", "KEYE_FAST_SEARCH_SECONDARY"):
        os.environ.pop(name, None)
    server = required_path("KEYE_GEMMA_SERVER")
    if backbone is None:
        backbone = required_path("KEYE_GEMMA_BACKBONE")
    ple = required_path("KEYE_GEMMA_PLE")
    state = private_state()
    prompt = pinned_prompt()
    provider = NativeGemmaBackend.start(state=state, server=server, backbone=backbone, ple=ple, profile=profile)
    try:
        catalog = load_catalog()
        catalog["by_id"]["model-one"].update(
            display_name="KeyE 0.1 (Gemma candidate)", base_model="Gemma 4 E2B",
            adapter=provider.adapter_id, backend=BACKEND,
            context_window=provider.context_window, max_output_tokens=OUTPUT,
            supports_tools=False,
            supports_web_search=candidate_public_search_configured(),
        )
        audit = SecurityAudit(state / "security_audit.jsonl", secrets.token_bytes(32))
        runtime = build_runtime(
            backend=BACKEND, fake_mode=False, primary_model=provider,
            model_context_window=provider.context_window, max_output_tokens=OUTPUT,
            catalog=catalog, system_prompt=prompt, candidate_security_audit=audit,
        )
        yield runtime
    finally:
        provider.close()
        if provider.process.poll() is None:
            raise RuntimeError("Native process cleanup could not be confirmed; restart required")


@contextmanager
def managed_runtime(profile):
    names = {"full-q4": "KEYE_GEMMA_FULL_Q4", "full-q5": "KEYE_GEMMA_FULL_Q5"}
    configured = all(os.environ.get(name) for name in names.values())
    if profile in names and os.environ.get(names[profile]):
        if required_path(names[profile]) != required_path("KEYE_GEMMA_BACKBONE"):
            raise ModelUnavailableError("Selected backbone does not match configured full profile", retryable=False)
    if not configured or profile not in FULL_PROFILES:
        with verified_runtime(profile) as runtime:
            yield runtime, None
        return
    paths = {name: required_path(env_name) for name, env_name in names.items()}
    other = next(name for name in FULL_PROFILES if name != profile)
    verify_artifacts(paths[other], required_path("KEYE_GEMMA_PLE"), other)
    manager = NativeProfileController(paths, verified_runtime)
    try:
        yield manager.switch(profile), manager
    finally:
        manager.close()


def configure_public_search():
    os.environ.setdefault("ASSISTANT_WEB_SEARCH", "1")
    os.environ.setdefault("WEB_SEARCH_PROVIDER", "mwmbl")
    os.environ.setdefault("KEYE_FAST_SEARCH", "1")
    os.environ.setdefault("KEYE_AGENTIC_RETRIEVAL", "1")


def mobile_host(value):
    if len(value) > 253 or not re.fullmatch(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.){2,}ts\.net", value):
        raise argparse.ArgumentTypeError("expected one exact Tailscale .ts.net hostname, not a URL or wildcard")
    return value


def terminate(_signum, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description="Run the unpromoted local Gemma candidate")
    parser.add_argument("--profile", choices=tuple(PROFILES), default="pilot-q4")
    parser.add_argument("--verify-only", action="store_true", help="Check exact model files and exit without starting a server")
    parser.add_argument("--private-mobile-host", type=mobile_host)
    parser.add_argument("--private-mobile-https-port", type=int, choices=(443, 8443), default=443)
    args = parser.parse_args()
    if args.private_mobile_host or args.private_mobile_https_port != 443:
        parser.error("Private mobile serving is not verified for this Gemma candidate")
    if args.verify_only:
        try:
            selected = verify_artifacts(required_path("KEYE_GEMMA_BACKBONE"),
                                        required_path("KEYE_GEMMA_PLE"), args.profile)
        except (OSError, ModelUnavailableError) as exc:
            parser.error(f"Artifact verification failed: {exc}")
        print(f"Verified {args.profile} backbone {selected.digest} and pinned PLE. Not runtime evaluation.")
        return
    configure_public_search()
    signal.signal(signal.SIGTERM, terminate)
    web_root = ROOT / "apps/web"
    if not (web_root / "node_modules/vite/bin/vite.js").is_file():
        parser.error("Install the frontend dependencies with npm --prefix apps/web ci")
    try:
        with managed_runtime(args.profile) as (runtime, profiles), make_server(port=8191, runtime=runtime, profiles=profiles) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                print(f"Gemma candidate backbone {runtime.primary_model.expected_digest}. Experimental; not promoted. "
                      "http://127.0.0.1:4288/", flush=True)
                subprocess.run(["npm", "run", "dev", "--", "--mode", "keye",
                                "--port", "4288", "--strictPort"], cwd=web_root, check=True)
            finally:
                server.shutdown()
    except KeyboardInterrupt:
        pass
    except ModelUnavailableError as exc:
        print(f"Gemma startup blocked: {exc.message}", file=sys.stderr, flush=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
