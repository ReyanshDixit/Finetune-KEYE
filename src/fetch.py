"""Fetch only allowlisted files from a pinned public HF snapshot and verify repository object hashes."""

if __name__ == "__main__":
    raise SystemExit('Historical non-Gemma model command is retired. Use ./run.sh start for managed Gemma or ./run.sh candidate-train for the audited candidate trainer.')
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
BASE = ROOT / "artifacts" / "base"
FILES = ["model.safetensors", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "merges.txt", "vocab.json"]
WEIGHT_SHA256 = "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
CURL = ["curl", "--fail", "--silent", "--show-error", "--location", "--proto", "=https", "--proto-redir", "=https", "--retry", "2", "--max-time", "900"]

def hashfile(path, algorithm, prefix=b""):
    h = hashlib.new(algorithm)
    h.update(prefix)
    with path.open("rb") as inp:
        for block in iter(lambda: inp.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def fetch():
    raise RuntimeError('Historical non-Gemma model command is retired. Use ./run.sh start for managed Gemma or ./run.sh candidate-train for the audited candidate trainer.')
if __name__=="__main__":
    fetch()
