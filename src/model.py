"""Load an exact, audited-format public base model; local paths only during training."""
from pathlib import Path
import hashlib
import json
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
BASE_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
BASE = ROOT / "artifacts" / "base"
ADAPTER = ROOT / "artifacts" / "adapter"
SYSTEM = "Be concise, candid, and accurate. Correct false premises respectfully. Ask clarifying questions only when necessary. State uncertainty and avoid unnecessary filler or emoji. Do not disclose private data or invent facts."
FILES = ["model.safetensors", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "merges.txt", "vocab.json"]

def messages(user, assistant=None):
    result = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    if assistant is not None:
        result.append({"role": "assistant", "content": assistant})
    return result

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as infile:
        for block in iter(lambda: infile.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def download():
    snapshot_download(repo_id=BASE_ID, revision=REVISION, local_dir=BASE, allow_patterns=FILES, token=False)
    manifest = {}
    for name in FILES:
        path = BASE / name
        if not path.is_file():
            raise RuntimeError(f"Missing model file {name}")
        manifest[name] = {"sha256": digest(path), "bytes": path.stat().st_size}
    report = {"repo_id": BASE_ID, "revision": REVISION, "files": manifest}
    (ROOT / "reports" / "base-model.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("Pinned base snapshot downloaded; SHA-256 manifest saved.")

def load():
    report = json.loads((ROOT / "reports" / "base-model.json").read_text())
    if report["repo_id"] != BASE_ID or report["revision"] != REVISION or set(report["files"]) != set(FILES):
        raise RuntimeError("Unexpected snapshot metadata")
    for name in FILES:
        path = BASE / name
        if not path.is_file() or digest(path) != report["files"][name]["sha256"]:
            raise RuntimeError(f"Base integrity check failed: {name}")
    tokenizer = AutoTokenizer.from_pretrained(str(BASE), trust_remote_code=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(BASE), trust_remote_code=False, local_files_only=True, use_safetensors=True, dtype="float32")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, model

if __name__ == "__main__":
    download()
