"""Pinned training-only Aya corpus, verified by exact object digest."""
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from fetch import CURL, hashfile

ROOT=Path(__file__).resolve().parents[1]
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

if __name__ == "__main__":
    download_ranges(AYA_URL,AYA_PATH,AYA_SIZE,AYA_SHA,4)
