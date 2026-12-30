"""Run the existing private Q4_K_M export without changing Ollama's model registry."""
import argparse
import hashlib
import os
import re
import subprocess
import threading
from pathlib import Path

from .server import ROOT, build_runtime, make_server
from orchestrator.ollama_backend import OllamaBackend
from orchestrator.long_code import host_supported

TAG = "keye-v1-tuned:latest"
DIGEST = "c4b1e02e01361532fd9c22d3e99296adcb61536c6040206b57154d0c2a4c2244"
GGUF = "c8bde83fc841d77fb08ee4a6f51fb184e1bb61bd08287359a370fa4ca2111d9d"
TEMPLATE = "64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326"


def verified_runtime():
    backend = OllamaBackend(host="http://127.0.0.1:11434", model=TAG,
                            timeout_seconds=100, expected_digest=DIGEST)
    backend.probe()
    info = backend._request_json("POST", "/api/show", {"model": TAG})
    blob = Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama/models") / "blobs" / ("sha256-" + GGUF)
    if (f"FROM {blob}" not in info["modelfile"].splitlines()
            or info["details"]["quantization_level"] != "Q4_K_M"
            or info["model_info"].get("tokenizer.ggml.eos_token_id") != 151645
            or hashlib.sha256(info["template"].encode()).hexdigest() != TEMPLATE):
        raise RuntimeError("unexpected Ollama export, tokenizer or template")
    with blob.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != GGUF:
            raise RuntimeError("invalid KEYE model blob")
    backend.long_code_enabled = host_supported(info.get("model_info")) and backend.cpu_profile is None
    from orchestrator.injection_guard import load_system_prompt
    system = load_system_prompt(ROOT / "services/orchestrator/prompts/keye_v3.md")
    return build_runtime(backend="ollama", ollama_backend=backend, system_prompt=system)


def configure_public_search():
    os.environ.setdefault("ASSISTANT_WEB_SEARCH", "1")
    os.environ.setdefault("WEB_SEARCH_PROVIDER", "wikipedia")


def mobile_host(value):
    if len(value) > 253 or not re.fullmatch(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.){2,}ts\.net", value):
        raise argparse.ArgumentTypeError("expected one exact Tailscale .ts.net hostname, not a URL or wildcard")
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--private-mobile-host", type=mobile_host)
    parser.add_argument("--private-mobile-https-port", type=int, choices=(443, 8443), default=443)
    args = parser.parse_args()
    if args.private_mobile_https_port != 443 and not args.private_mobile_host:
        parser.error("--private-mobile-https-port requires --private-mobile-host")
    configure_public_search()
    runtime = verified_runtime()
    web_root = ROOT / "apps/web"
    if args.private_mobile_host:
        os.environ["KEYE_PRIVATE_MOBILE_HOST"] = args.private_mobile_host
        os.environ["KEYE_PRIVATE_MOBILE_PORT"] = str(args.private_mobile_https_port)
        subprocess.run(["npm", "run", "build", "--", "--mode", "keye-mobile"], cwd=web_root, check=True)
        command = ["node", "node_modules/vite/bin/vite.js", "preview", "--mode", "keye-mobile", "--port", "4288", "--strictPort"]
    else:
        command = ["npm", "run", "dev", "--", "--mode", "keye", "--port", "4288", "--strictPort"]
    with make_server(port=8191, runtime=runtime) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            port = "" if args.private_mobile_https_port == 443 else f":{args.private_mobile_https_port}"
            url = f"https://{args.private_mobile_host}{port}/ (requires private Serve)" if args.private_mobile_host else "http://127.0.0.1:4288/"
            print(f"Verified {TAG} ({GGUF}). Experimental. {url}", flush=True)
            subprocess.run(command, cwd=web_root, check=True)
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()
