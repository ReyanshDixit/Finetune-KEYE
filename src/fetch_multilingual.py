"""Pinned multilingual model and training-only Aya corpus, with object integrity checks."""
import json
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from fetch import CURL, hashfile

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"artifacts/multilingual-base"
BASE_ID="Qwen/Qwen3-0.6B"
REVISION="c1899de289a04d12100db370d81485cdf75e47ca"
WEIGHT_SHA="f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
SIZE=1503300328
FILES=("LICENSE","config.json","generation_config.json","merges.txt","model.safetensors","tokenizer.json","tokenizer_config.json","vocab.json")
AYA_REVISION="f9ea04583f02a8f86404ff6c58bf75fe637df8a2"
AYA_SHA="51baa85043b569ba117f41516b32d1b0e4e2647fb203a08933f98a556fb1fb06"
AYA_SIZE=137195800
AYA_PATH=ROOT/".cache/datasets/aya-train.parquet"
AYA_URL=f"https://huggingface.co/datasets/CohereLabs/aya_dataset/resolve/{AYA_REVISION}/data/train-00000-of-00001.parquet"

def download_ranges(url,dest,size,sha,segments):
    if dest.is_file() and dest.stat().st_size==size and hashfile(dest,"sha256")==sha:return
    dest.parent.mkdir(parents=True,exist_ok=True)
    def segment(i):
        start=size*i//segments;end=size*(i+1)//segments-1
        p=dest.with_name(dest.name+f".part{i}")
        status=subprocess.check_output(CURL+["--max-filesize",str(end-start+1),"--range",f"{start}-{end}",
            "-o",str(p),"-w","%{http_code}",url],text=True)
        if status!="206" or p.stat().st_size!=end-start+1:raise RuntimeError("Invalid range transfer")
        print(f"{dest.name} segment {i+1}/{segments}",flush=True)
        return p
    with ThreadPoolExecutor(max_workers=segments) as pool:
        parts=list(pool.map(segment,range(segments)))
    tmp=dest.with_name(dest.name+".partial")
    with tmp.open("wb") as out:
        for p in parts:
            with p.open("rb") as f:
                while chunk:=f.read(1024*1024):out.write(chunk)
    if tmp.stat().st_size!=size or hashfile(tmp,"sha256")!=sha:raise RuntimeError("Object SHA-256 mismatch")
    tmp.replace(dest)
    for p in parts:p.unlink()
    print(f"Verified {dest.name} ({size} bytes)",flush=True)

def fetch_model():
    BASE.mkdir(parents=True,exist_ok=True)
    tree=json.loads(subprocess.check_output(CURL+[f"https://huggingface.co/api/models/{BASE_ID}/tree/{REVISION}"]))
    specs={x["path"]:x for x in tree if x["path"] in FILES and x["type"]=="file"}
    if set(specs)!=set(FILES) or specs["model.safetensors"]["lfs"]["oid"]!=WEIGHT_SHA or specs["model.safetensors"]["size"]!=SIZE:
        raise RuntimeError("Unexpected model revision")
    for name in FILES:
        spec=specs[name];path=BASE/name;url=f"https://huggingface.co/{BASE_ID}/resolve/{REVISION}/{name}"
        if name=="model.safetensors":download_ranges(url,path,SIZE,WEIGHT_SHA,8)
        else:
            tmp=BASE/(name+".partial");subprocess.run(CURL+["-o",str(tmp),url],check=True)
            if tmp.stat().st_size!=spec["size"] or (hashfile(tmp,"sha256")!=spec["lfs"]["oid"] if "lfs" in spec else hashfile(tmp,"sha1",f"blob {spec['size']}\0".encode())!=spec["oid"]):
                raise RuntimeError(f"Object digest mismatch: {name}")
            tmp.replace(path)
    files={name:{"sha256":hashfile(BASE/name,"sha256"),"bytes":(BASE/name).stat().st_size} for name in FILES}
    (ROOT/"reports/multilingual-base-model.json").write_text(json.dumps({"repo_id":BASE_ID,"revision":REVISION,"files":files},indent=2)+"\n")
    print("Multilingual model verified",flush=True)
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("target",choices=("model","aya"));a=p.parse_args()
    if a.target=="model":fetch_model()
    else:download_ranges(AYA_URL,AYA_PATH,AYA_SIZE,AYA_SHA,4)
