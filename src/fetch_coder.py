"""Download the pinned Qwen coding model, with verified upstream object digests."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
from fetch import CURL, hashfile

ROOT=Path(__file__).resolve().parents[1]
BASE_ID="Qwen/Qwen2.5-Coder-0.5B-Instruct"
REVISION="ea3f2471cf1b1f0db85067f1ef93848e38e88c25"
BASE=ROOT/"artifacts/coder-base"
FILES=["model.safetensors","config.json","generation_config.json","tokenizer.json","tokenizer_config.json","merges.txt","vocab.json","LICENSE"]
WEIGHT_SHA256="f9523886352217ded3aeeef552b381af79d568c6d49a4b9e423288cea56b0a44"
SIZE=988097824

def fetch():
    BASE.mkdir(parents=True,exist_ok=True)
    tree=json.loads(subprocess.check_output(CURL+[f"https://huggingface.co/api/models/{BASE_ID}/tree/{REVISION}"]))
    specs={r["path"]:r for r in tree if r["path"] in FILES and r["type"]=="file"}
    if set(specs)!=set(FILES) or specs["model.safetensors"]["lfs"]["oid"]!=WEIGHT_SHA256:
        raise RuntimeError("Unexpected revision metadata")
    def verify(path,spec):
        return path.is_file() and path.stat().st_size==spec["size"] and (hashfile(path,"sha256")==spec["lfs"]["oid"] if "lfs" in spec else hashfile(path,"sha1",f"blob {spec['size']}\0".encode())==spec["oid"])
    def fetch_file(name):
        p=BASE/name; spec=specs[name]
        if not verify(p,spec):
            url=f"https://huggingface.co/{BASE_ID}/resolve/{REVISION}/{name}"
            temp=BASE/(name+".part")
            if name=="model.safetensors":
                if spec["size"]!=SIZE:
                    raise RuntimeError("Unexpected weights size")
                segments=8
                def fetch_segment(i):
                    start=SIZE*i//segments
                    end=SIZE*(i+1)//segments-1
                    part=BASE/f"weights.part{i}"
                    result=subprocess.check_output(CURL+["--max-filesize",str(end-start+1),"--range",f"{start}-{end}","-o",str(part),"-w","%{http_code}",url],text=True)
                    if result!="206" or part.stat().st_size!=end-start+1:
                        raise RuntimeError("Invalid range transfer")
                    print(f"Coding model segment {i+1}/{segments} downloaded",flush=True)
                    return part
                with ThreadPoolExecutor(max_workers=segments) as pool:
                    parts=list(pool.map(fetch_segment,range(segments)))
                with temp.open("wb") as out:
                    for part in parts:
                        with part.open("rb") as inp:
                            while chunk:=inp.read(1024*1024):
                                out.write(chunk)
                if not verify(temp,spec):
                    raise RuntimeError("Coding model weight digest mismatch")
                for part in parts:
                    part.unlink()
            else:
                subprocess.run(CURL+["-o",str(temp),url],check=True)
            if not verify(temp,spec):
                raise RuntimeError(f"Invalid repository object: {name}")
            temp.replace(p)
        print(f"Verified {name}",flush=True)
        return name,{"sha256":hashfile(p,"sha256"),"bytes":p.stat().st_size}
    with ThreadPoolExecutor(max_workers=3) as pool:
        files=dict(pool.map(fetch_file,FILES))
    (ROOT/"reports/coder-base-model.json").write_text(json.dumps({"repo_id":BASE_ID,"revision":REVISION,"files":files},indent=2,sort_keys=True)+"\n")
    print("Coding base weights verified",flush=True)

if __name__=="__main__":
    fetch()
