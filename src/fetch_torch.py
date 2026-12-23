"""Fetch the official Linux/x86_64 CPython 3.11 CPU wheel with verified range chunks."""
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/".cache/wheels/torch-2.16.0+cpu-cp311-cp311-manylinux_2_28_x86_64.whl"
URL="https://download-r2.pytorch.org/whl/cpu/torch-2.16.0%2Bcpu-cp311-cp311-manylinux_2_28_x86_64.whl"
SIZE=223004469
SHA256="b6f70dde4aad8e4f92eddc17631408b6498ae9b0305829fa52fa7a17d0758a4c"

def valid(path):
    if not path.is_file() or path.stat().st_size!=SIZE:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()==SHA256

def download():
    DEST.parent.mkdir(parents=True,exist_ok=True)
    if valid(DEST):
        print("Verified official CPU wheel already present")
        return
    parts=8
    def segment(i):
        start=SIZE*i//parts
        end=SIZE*(i+1)//parts-1
        target=DEST.with_suffix(f".part{i}")
        result=subprocess.check_output(["curl","--fail","--silent","--show-error","--location","--proto","=https","--proto-redir","=https","--retry","2","--max-time","600","--max-filesize",str(end-start+1),"--range",f"{start}-{end}","--output",str(target),"-w","%{http_code}",URL],text=True)
        if result!="206" or target.stat().st_size!=end-start+1:
            raise RuntimeError(f"Invalid wheel segment {i}")
        print(f"Downloaded segment {i+1}/{parts}",flush=True)
        return target
    with ThreadPoolExecutor(max_workers=parts) as pool:
        chunks=list(pool.map(segment,range(parts)))
    tmp=DEST.with_suffix(".pending")
    with tmp.open("wb") as output:
        for path in chunks:
            with path.open("rb") as data:
                while block:=data.read(1024*1024):
                    output.write(block)
    if not valid(tmp):
        raise RuntimeError("Official wheel SHA-256 mismatch")
    tmp.replace(DEST)
    for path in chunks:
        path.unlink()
    print("Official CPU PyTorch wheel SHA-256 verified",flush=True)

if __name__=="__main__":
    download()
