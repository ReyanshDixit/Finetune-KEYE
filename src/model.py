"""Load an exact, audited-format public base model; local paths only during training."""
from pathlib import Path
import hashlib
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
from fetch import BASE_ID, REVISION, BASE, FILES, WEIGHT_SHA256, fetch

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "artifacts" / "adapter"
SYSTEM = "Be concise, candid, and accurate. Correct false premises respectfully. Ask clarifying questions only when necessary. State uncertainty and avoid unnecessary filler or emoji. Do not disclose private data or invent facts."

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

def load():
    report = json.loads((ROOT / "reports" / "base-model.json").read_text())
    if report["repo_id"] != BASE_ID or report["revision"] != REVISION or set(report["files"]) != set(FILES):
        raise RuntimeError("Unexpected snapshot metadata")
    if report["files"]["model.safetensors"]["sha256"] != WEIGHT_SHA256:
        raise RuntimeError("Base checkpoint must match the pinned upstream SHA-256")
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
    fetch()
