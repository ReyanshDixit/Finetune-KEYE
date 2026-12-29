"""Export a narrow private Space bundle; never publish or include user datasets/secrets."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MODEL_SPECS={
    "general":("base-model.json","training.json","adapter",
        "HuggingFaceTB/SmolLM2-135M-Instruct","12fd25f77366fa6b3b4b768ec3050bf629380bac",
        "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"),
    "coding":("coder-base-model.json","coder-training.json","coder-adapter",
        "Qwen/Qwen2.5-Coder-0.5B-Instruct","ea3f2471cf1b1f0db85067f1ef93848e38e88c25",
        "f9523886352217ded3aeeef552b381af79d568c6d49a4b9e423288cea56b0a44"),
}
FILES=("README.md","LICENSE","adapter_config.json","adapter_model.safetensors")

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def build_manifest(root=ROOT):
    manifest={}
    for mode,(base_report,train_report,folder,base_id,revision,weight_hash) in MODEL_SPECS.items():
        base=json.loads((root/"reports"/base_report).read_text())
        train=json.loads((root/"reports"/train_report).read_text())
        adapter=root/"artifacts"/folder
        if base["repo_id"]!=base_id or base["revision"]!=revision or base["files"]["model.safetensors"]["sha256"]!=weight_hash:
            raise ValueError("Invalid pinned base provenance")
        if digest(adapter/"adapter_model.safetensors")!=train["adapter_sha256"]:
            raise ValueError("Adapter checksum mismatch")
        manifest[mode]={"base":base_id,"revision":revision,
                       "base_files":{name:meta["sha256"] for name,meta in base["files"].items()},
                       "adapter_files":{name:digest(adapter/name) for name in FILES}}
    return manifest

def export(destination,root=ROOT):
    dest=Path(destination)
    if dest.exists():
        raise FileExistsError("Destination must not exist")
    manifest=build_manifest(root)
    dest.mkdir(parents=True)
    for filename in ("app.py","runtime.py","README.md","requirements.txt"):
        shutil.copyfile(root/"deploy/space"/filename,dest/filename)
    for name in ("web_search.py","search_providers.py","token_chunks.py","prompt_guard.py","prompt_system.py","privacy.py","untrusted.py","retrieval.py"):
        shutil.copyfile(root/"src"/name,dest/name)
    (dest / "prompts").mkdir()
    shutil.copyfile(root / "src/prompts/keye_system_v1.md", dest / "prompts/keye_system_v1.md")
    for mode,(_,_,folder,*_) in MODEL_SPECS.items():
        adapter=dest/"adapters"/mode;adapter.mkdir(parents=True)
        for filename in FILES:
            shutil.copyfile(root/"artifacts"/folder/filename,adapter/filename)
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    return dest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    a=p.parse_args()
    print(export(a.destination))
