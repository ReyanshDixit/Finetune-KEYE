"""Load an exact, audited-format public base model; local paths only during training."""

if __name__ == "__main__":
    raise SystemExit('Historical non-Gemma model command is retired. Use ./run.sh start for managed Gemma or ./run.sh candidate-train for the audited candidate trainer.')
from pathlib import Path
import hashlib
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
from fetch import BASE_ID, REVISION, BASE, FILES, WEIGHT_SHA256, fetch

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "artifacts" / "adapter"
from prompt_system import SYSTEM_PROMPT as SYSTEM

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
    raise RuntimeError('Historical non-Gemma model command is retired. Use ./run.sh start for managed Gemma or ./run.sh candidate-train for the audited candidate trainer.')

if __name__ == "__main__":
    fetch()
