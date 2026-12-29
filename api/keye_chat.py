"""Run the existing private Q4_K_M export without changing Ollama's model registry."""
import hashlib
import os
import subprocess
import threading
from pathlib import Path

from .server import ROOT, build_runtime, make_server
from orchestrator.ollama_backend import OllamaBackend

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
    from orchestrator.injection_guard import load_system_prompt
    system = load_system_prompt(ROOT / "services/orchestrator/prompts/keye_v3.md")
    return build_runtime(backend="ollama", ollama_backend=backend, system_prompt=system)


def configure_public_search():
    os.environ.setdefault("ASSISTANT_WEB_SEARCH", "1")
    os.environ.setdefault("WEB_SEARCH_PROVIDER", "wikipedia")


def main():
    configure_public_search()
    with make_server(port=8191, runtime=verified_runtime()) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            print(f"Verified {TAG} ({GGUF}). Experimental. http://127.0.0.1:4288/", flush=True)
            subprocess.run(["npm", "run", "dev", "--", "--mode", "keye", "--port", "4288", "--strictPort"],
                           cwd=ROOT / "apps/web", check=True)
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()
