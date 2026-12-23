"""Fetch only allowlisted files from a pinned public HF snapshot and verify repository object hashes."""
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
    BASE.mkdir(parents=True, exist_ok=True)
    tree = json.loads(subprocess.check_output(CURL + [f"https://huggingface.co/api/models/{BASE_ID}/tree/{REVISION}"]))
    specs = {x["path"]: x for x in tree if x["path"] in FILES and x["type"] == "file"}
    if set(specs) != set(FILES) or specs["model.safetensors"]["lfs"]["oid"] != WEIGHT_SHA256:
        raise RuntimeError("Unexpected pinned repository metadata")
    def get(name):
        spec = specs[name]
        target = BASE / name
        def verify(path):
            if not path.is_file() or path.stat().st_size != spec["size"]:
                return False
            if "lfs" in spec:
                return hashfile(path, "sha256") == spec["lfs"]["oid"]
            return hashfile(path, "sha1", f"blob {spec['size']}\0".encode()) == spec["oid"]
        if not verify(target):
            part = BASE / (name+".part")
            subprocess.run(CURL + ["--output",str(part),f"https://huggingface.co/{BASE_ID}/resolve/{REVISION}/{name}"],check=True)
            if not verify(part):
                raise RuntimeError(f"Upstream content hash mismatch: {name}")
            part.replace(target)
        print(f"Verified {name} ({spec['size']} bytes)",flush=True)
        return name, {"sha256":hashfile(target,"sha256"), "bytes":spec["size"]}
    with ThreadPoolExecutor(max_workers=4) as executor:
        manifest=dict(executor.map(get,FILES))
    report={"repo_id":BASE_ID,"revision":REVISION,"files":manifest,"weight_sha256_verified_from_repository":WEIGHT_SHA256}
    (ROOT/"reports/base-model.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print("All pinned file hashes verified.",flush=True)
if __name__=="__main__":
    fetch()
