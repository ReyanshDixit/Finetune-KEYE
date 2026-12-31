#!/usr/bin/env python3
import argparse
import fcntl
import hashlib
from importlib.machinery import PathFinder
from http.client import HTTPException
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

URL = 'https://huggingface.co/unsloth/gemma-4-E2B-it-unsloth-bnb-4bit/resolve/0ae102ac289cc3f17500a607ad817849778b8ba7/model-00002-of-00003.safetensors'
START = 86968
LENGTH = 4697620480
TOTAL = 4986348677
RAW_SHA = '3744312fd5dab49236b8c03ea050d4c6bd471a915a2001b783a9823d25a6a7d0'
GGUF_SHA = 'bfee8cb485904b0743e1ea3f37f61f3ea54accf713abb9c14017074c45386cc9'
GGUF_LENGTH = 4697622144
Q4_SHA = 'bd8bb0fce19eb9c29a7da09bd4714683b4d486514106b0b205184a174c027a9a'
LLAMA_REV = '9bee005774b5366bc7c2c1202785b70b9169ec28'
CHUNK = 64 * 1024 * 1024
BLOCK = 1024 * 1024
WALL = 90 * 60
RETRIES = 3
RAW = 'ple-bf16.raw'
PARTIAL = RAW + '.partial'
OUTPUT = 'keye-e2b-ple-BF16-streamed.gguf'
ROOT = Path(__file__).resolve().parents[1]


def private_directory(path):
    path = Path(path).expanduser().absolute()
    if path.resolve() != path or path == ROOT or ROOT in path.parents:
        raise ValueError('private non-symlink directory outside repository required')
    if not path.exists():
        path.mkdir(mode=0o700)
    s = path.stat()
    if not stat.S_ISDIR(s.st_mode) or s.st_uid != os.getuid() or s.st_mode & 0o077:
        raise ValueError('owner-only recovery directory required')
    return path


def regular(path, flags=os.O_RDONLY, *, private=True):
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        s = os.fstat(fd)
        if not stat.S_ISREG(s.st_mode) or s.st_uid != os.getuid() or s.st_nlink != 1 or (private and s.st_mode & 0o077):
            raise ValueError('owner-only regular artifact required')
        return fd
    except BaseException:
        os.close(fd)
        raise


def exact(path, size, digest, *, private=True, deadline=None):
    with os.fdopen(regular(path, private=private), 'rb') as f:
        s = os.fstat(f.fileno())
        if s.st_size != size:
            raise ValueError('artifact checksum mismatch')
        h = hashlib.sha256()
        left = size
        while left:
            if deadline is not None:
                remaining(deadline)
            block = f.read(min(BLOCK, left))
            if not block:
                raise ValueError('artifact truncated during verification')
            h.update(block)
            left -= len(block)
        if f.read(1) or h.hexdigest() != digest:
            raise ValueError('artifact checksum mismatch')
        after = os.fstat(f.fileno())
        if (s.st_size, s.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError('artifact changed during verification')


class PublicRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        host = target.hostname or ''
        if target.scheme != 'https' or target.username or target.password or target.port not in (None, 443) or not (
                host in {'huggingface.co', 'hf.co'} or host.endswith(('.huggingface.co', '.hf.co'))):
            raise ValueError('untrusted public download redirect')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError('recovery wall time exhausted')
    return seconds


def fetch_range(opener, offset, amount, deadline):
    if not 0 <= offset < LENGTH or not 1 <= amount <= min(CHUNK, LENGTH - offset):
        raise ValueError('range outside pinned tensor')
    lo, hi = START + offset, START + offset + amount - 1
    request = Request(URL, headers={'Range': f'bytes={lo}-{hi}', 'Accept-Encoding': 'identity'})
    with opener.open(request, timeout=min(30, remaining(deadline))) as result:
        if (result.status != 206 or result.headers.get('Content-Range') != f'bytes {lo}-{hi}/{TOTAL}'
                or result.headers.get('Content-Length') != str(amount)
                or result.headers.get('Content-Encoding', 'identity').lower() != 'identity'):
            raise ValueError('response does not match exact pinned range')
        data = bytearray()
        while len(data) < amount:
            remaining(deadline)
            block = result.read(min(BLOCK, amount - len(data)))
            if not block:
                raise OSError('truncated range response')
            data.extend(block)
        remaining(deadline)
        if result.read(1):
            raise ValueError('oversized range response')
        return data


def publish(source, dest):
    os.link(source, dest, follow_symlinks=False)
    source.unlink()


def download(directory, *, opener=None, clock_budget=WALL):
    if not 0 < clock_budget <= WALL:
        raise ValueError('invalid wall budget')
    directory = private_directory(directory)
    final, partial = directory / RAW, directory / PARTIAL
    deadline = time.monotonic() + clock_budget
    opener = opener or build_opener(PublicRedirects())
    lock = regular(directory / '.ple-recovery.lock', os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if final.exists() or final.is_symlink():
            exact(final, LENGTH, RAW_SHA, deadline=deadline)
            return {'status': 'already_verified_raw', 'bytes': LENGTH, 'promotion': False}
        fd = regular(partial, os.O_RDWR | os.O_CREAT)
        with os.fdopen(fd, 'r+b', buffering=0) as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            offset = handle.seek(0, os.SEEK_END)
            if offset > LENGTH:
                raise ValueError('partial exceeds tensor length')
            if shutil.disk_usage(directory).free < LENGTH - offset + 2 * CHUNK:
                raise ValueError('insufficient recovery disk space')
            while offset < LENGTH:
                amount = min(CHUNK, LENGTH - offset)
                for attempt in range(RETRIES):
                    try:
                        data = fetch_range(opener, offset, amount, deadline)
                        break
                    except (OSError, URLError, HTTPException, ValueError):
                        if attempt == RETRIES - 1:
                            raise
                        time.sleep(min(2 ** attempt, remaining(deadline)))
                remaining(deadline)
                if handle.seek(0, os.SEEK_END) != offset:
                    raise ValueError('partial changed concurrently')
                view = memoryview(data)
                while view:
                    wrote = handle.write(view)
                    if not wrote:
                        raise OSError('partial write failed')
                    view = view[wrote:]
                handle.flush()
                os.fsync(handle.fileno())
                offset += amount
                print(json.dumps({'status': 'partial', 'bytes': offset, 'total': LENGTH}), flush=True)
        exact(partial, LENGTH, RAW_SHA, deadline=deadline)
        publish(partial, final)
        return {'status': 'verified_raw', 'bytes': LENGTH, 'sha256': RAW_SHA, 'promotion': False}
    finally:
        os.close(lock)


def verified_writer_source(llama):
    base = llama / 'gguf-py'
    git = ['git', '-C', str(llama)]
    if base.is_symlink() or not base.is_dir():
        raise ValueError('invalid pinned gguf-py directory')
    status = subprocess.check_output(git + ['status', '--porcelain', '--untracked-files=all', '--ignored', '--', 'gguf-py'], timeout=15)
    if status.strip():
        raise ValueError('untracked, ignored, or modified gguf-py content')
    listing = subprocess.check_output(git + ['ls-tree', '-r', '-z', LLAMA_REV, '--', 'gguf-py'], timeout=15)
    expected = {}
    for entry in listing.split(b'\0'):
        if not entry:
            continue
        metadata, name = entry.split(b'\t', 1)
        mode, kind, digest = metadata.split()
        path = Path(os.fsdecode(name))
        if mode not in (b'100644', b'100755') or kind != b'blob' or path.is_absolute() or '..' in path.parts or path.parts[0] != 'gguf-py':
            raise ValueError('invalid pinned gguf-py tree')
        expected[path] = digest.decode('ascii')
    actual = set()
    for directory, dirs, files in os.walk(base, followlinks=False):
        directory = Path(directory)
        for name in dirs:
            path = directory / name
            if path.is_symlink() or not path.is_dir():
                raise ValueError('symlink or invalid directory in gguf-py')
        for name in files:
            path = directory / name
            relative = path.relative_to(llama)
            info = path.lstat()
            if relative not in expected or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 16 * 1024 * 1024:
                raise ValueError('unexpected or invalid gguf-py file')
            with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as handle:
                raw = handle.read(16 * 1024 * 1024 + 1)
            digest = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
            if digest != expected[relative]:
                raise ValueError('gguf-py file differs from pinned blob')
            actual.add(relative)
    if actual != set(expected) or Path('gguf-py/gguf/__init__.py') not in actual:
        raise ValueError('incomplete pinned gguf-py tree')
    return base


def rebuild(directory, q4, llama):
    directory = private_directory(directory)
    raw, dest = directory / RAW, directory / OUTPUT
    if dest.exists() or dest.is_symlink():
        exact(dest, GGUF_LENGTH, GGUF_SHA)
        return {'status': 'already_verified_ple', 'promotion': False}
    exact(raw, LENGTH, RAW_SHA)
    q4 = Path(q4).expanduser().absolute()
    exact(q4, 1499917184, Q4_SHA, private=False)
    llama = Path(llama).expanduser().resolve()
    for args, expected in [(['rev-parse', 'HEAD'], LLAMA_REV),
                           (['status', '--porcelain', '--untracked-files=no'], '')]:
        result = subprocess.check_output(['git', '-C', str(llama), *args], text=True, timeout=15).strip()
        if result != expected:
            raise ValueError('pinned clean llama.cpp source required')
    remote = subprocess.check_output(['git', '-C', str(llama), 'remote', 'get-url', 'origin'], text=True, timeout=15).strip()
    if remote not in {'https://github.com/ggml-org/llama.cpp', 'https://github.com/ggml-org/llama.cpp.git'}:
        raise ValueError('official pinned llama.cpp source required')
    base = verified_writer_source(llama)
    if any(name == 'gguf' or name.startswith('gguf.') for name in sys.modules):
        raise ValueError('unexpected preloaded gguf module')
    entrypoint = base / 'gguf' / '__init__.py'
    spec = PathFinder.find_spec('gguf', [str(base)])
    if spec is None or Path(spec.origin or '') != entrypoint:
        raise ValueError('unexpected gguf entry point')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(base))
    import gguf
    import numpy as np
    if Path(gguf.__file__) != entrypoint:
        raise ValueError('unexpected gguf reader source')
    reader = gguf.GGUFReader(str(q4))
    writer = gguf.GGUFWriter(path=None, arch='gemma4', use_temp_file=False)
    fields = [(k, f) for k, f in reader.fields.items() if k.startswith(('general.', 'gemma4.'))]
    if not any(k == 'general.file_type' for k, _ in fields):
        raise ValueError('source metadata missing file type')
    file_type = next(pair for pair in fields if pair[0] == "general.file_type")
    fields = [pair for pair in fields if pair[0] != "general.file_type"]
    index = next((i for i, pair in enumerate(fields) if pair[0] == "gemma4.final_logit_softcapping"), None)
    if index is None or index == 0 or fields[index - 1][0] != "gemma4.attention.value_length":
        raise ValueError("source metadata order mismatch")
    fields.insert(index, file_type)
    for key, field in fields:
        if key == 'general.architecture':
            continue
        value = 32 if key == 'general.file_type' else field.contents()
        writer.add_key_value(key, value, field.types[0], field.types[1] if len(field.types) > 1 else None)
    writer.add_tensor_info('per_layer_token_embd.weight', (262144, 8960), np.dtype('<u2'), LENGTH,
                           raw_dtype=gguf.GGMLQuantizationType.BF16)
    fd, name = tempfile.mkstemp(prefix='.ple-rebuild-', dir=directory)
    os.close(fd)
    temp = Path(name)
    try:
        try:
            writer.write_header_to_file(temp)
            writer.write_kv_data_to_file()
            writer.write_ti_data_to_file()
        finally:
            writer.close()
        with temp.open('ab') as out:
            padding = (-out.tell()) % writer.data_alignment
            out.write(bytes(padding))
            if out.tell() != GGUF_LENGTH - LENGTH:
                raise ValueError('Q4 metadata does not reproduce original PLE header length')
        digest = hashlib.sha256(temp.read_bytes())
        with os.fdopen(regular(raw), 'rb') as handle:
            while block := handle.read(BLOCK):
                digest.update(block)
        if digest.hexdigest() != GGUF_SHA:
            raise ValueError('Q4 metadata does not reproduce original PLE checksum')
        if shutil.disk_usage(directory).free < GGUF_LENGTH + CHUNK:
            raise ValueError('insufficient rebuild disk space')
        with temp.open('ab') as out, os.fdopen(regular(raw), 'rb') as handle:
            shutil.copyfileobj(handle, out, BLOCK)
            out.flush()
            os.fsync(out.fileno())
        exact(temp, GGUF_LENGTH, GGUF_SHA)
        publish(temp, dest)
        return {'status': 'verified_rebuilt_ple', 'sha256': GGUF_SHA, 'promotion': False}
    finally:
        if temp.exists():
            temp.unlink()


def main():
    parser = argparse.ArgumentParser(description='Recover exact public PLE tensor; no promotion or manifest reconstruction.')
    parser.add_argument('--directory', required=True)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('download')
    build = sub.add_parser('rebuild')
    build.add_argument('--q4', required=True)
    build.add_argument('--llama', required=True)
    args = parser.parse_args()
    try:
        result = download(args.directory) if args.action == 'download' else rebuild(args.directory, args.q4, args.llama)
        print(json.dumps(result, sort_keys=True))
        return 0
    except (OSError, ValueError, HTTPException, ImportError, subprocess.SubprocessError) as error:
        print(json.dumps({'status': 'blocked', 'reason': type(error).__name__ + ': ' + str(error).split('?')[0], 'promotion': False}), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
