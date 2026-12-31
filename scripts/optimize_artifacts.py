import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path

import optimize_inference as opt

MANIFEST = "candidate-export-manifest.json"
EXPECTED = {
    "keye-e2b-backbone-Q4_K_M.gguf": (1499917184, "bd8bb0fce19eb9c29a7da09bd4714683b4d486514106b0b205184a174c027a9a"),
    "keye-e2b-backbone-Q5_K_M.gguf": (1700555648, "26428d0d0497dbfbe6999f771ce33c02ccb7b3a952481010a33cde534ccec9e6"),
    "keye-e2b-ple-BF16-streamed.gguf": (4697622144, "bfee8cb485904b0743e1ea3f37f61f3ea54accf713abb9c14017074c45386cc9"),
}
PLE = "keye-e2b-ple-BF16-streamed.gguf"
PLE_TENSOR_SHA256 = "3744312fd5dab49236b8c03ea050d4c6bd471a915a2001b783a9823d25a6a7d0"
RELEASE_SHA256 = "62927c0cfcea705df8f2186c2ccf180957b825a90ab811f158c3c24f7a341894"


def directory(value):
    original = Path(value).expanduser()
    if original.is_symlink():
        raise ValueError("symlinked artifact directory rejected")
    p = opt.private_path(original)
    return p


def regular_open(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("expected regular artifact file")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def manifest_at(source):
    with regular_open(source / MANIFEST) as f:
        data = f.read(1048577)
    if len(data) > 1048576:
        raise ValueError("oversized candidate manifest")
    manifest = json.loads(data)
    if not isinstance(manifest, dict):
        raise ValueError("invalid candidate manifest")
    cfg = opt.read_json(opt.CONFIG)
    if (manifest.get("status") != "exploratory_split_with_exact_bf16_ple"
            or manifest.get("promotion") is not False
            or manifest.get("upstream_weight_verified") is not False
            or manifest.get("source_revision") != cfg["training_revision"]
            or manifest.get("adapter_sha256") != cfg["adapter_sha256"]
            or manifest.get("llama_revision") != cfg["llama_revision"]
            or manifest.get("official_release_sha256") != RELEASE_SHA256):
        raise ValueError("wrong exploratory candidate lineage")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("candidate manifest file metadata missing")
    for name, (size, digest) in EXPECTED.items():
        entry = files.get(name)
        if (not isinstance(entry, dict) or type(entry.get("bytes")) is not int
                or entry["bytes"] != size or entry.get("sha256") != digest):
            raise ValueError("candidate manifest differs from pinned evidence: " + name)
    if files[PLE].get("tensor_sha256") != PLE_TENSOR_SHA256:
        raise ValueError("PLE source tensor digest mismatch")
    return data


def copy_or_verify(path, expected, output=None):
    size, digest = expected
    with regular_open(path) as f:
        initial = os.fstat(f.fileno())
        if initial.st_size != size:
            raise ValueError("artifact size mismatch: " + path.name)
        h = hashlib.sha256()
        written = 0
        writer = None if output is None else output.open("xb")
        try:
            while chunk := f.read(8 * 1024 * 1024):
                written += len(chunk)
                if written > size:
                    raise ValueError("artifact grew during read")
                h.update(chunk)
                if writer is not None:
                    writer.write(chunk)
            if writer is not None:
                writer.flush()
                os.fsync(writer.fileno())
        finally:
            if writer is not None:
                writer.close()
        final = os.fstat(f.fileno())
        if (written != size or h.hexdigest() != digest or
                (initial.st_size, initial.st_mtime_ns) != (final.st_size, final.st_mtime_ns)):
            raise ValueError("artifact checksum mismatch: " + path.name)


def verify_import(source):
    source = directory(source)
    manifest_at(source)
    if set(p.name for p in source.iterdir()) != set(EXPECTED) | {MANIFEST}:
        raise ValueError("artifact destination is not the exact private split set")
    for name, expected in EXPECTED.items():
        copy_or_verify(source / name, expected)
    return source


def import_artifacts(source, dest):
    source, dest = directory(source), directory(dest)
    if source == dest:
        raise ValueError("source and destination must differ")
    if dest.exists():
        verify_import(dest)
        return {"status": "already_verified", "promotion": False}
    if not source.is_dir() or not dest.parent.is_dir():
        raise ValueError("download directory or destination parent missing")
    manifest = manifest_at(source)
    total = sum(x[0] for x in EXPECTED.values())
    if shutil.disk_usage(dest.parent).free < total + 2**30:
        raise ValueError("insufficient disk reserve")
    stage = Path(tempfile.mkdtemp(prefix=".keye-artifacts-", dir=dest.parent))
    try:
        for name, expected in EXPECTED.items():
            copy_or_verify(source / name, expected, stage / name)
            (stage / name).chmod(0o400)
        (stage / MANIFEST).write_bytes(manifest)
        (stage / MANIFEST).chmod(0o400)
        verify_import(stage)
        if dest.exists():
            raise ValueError("destination appeared during import")
        stage.rename(dest)
        return {"status": "imported_exact_exploratory_split", "files": len(EXPECTED), "promotion": False}
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="private directory containing files downloaded from Colab")
    parser.add_argument("--destination", default="~/keye-artifacts")
    args = parser.parse_args()
    try:
        print(json.dumps(import_artifacts(args.source, args.destination), indent=2))
        return 0
    except (ValueError, OSError, TypeError) as error:
        print(json.dumps({"status": "blocked", "reason": str(error), "promotion": False}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
