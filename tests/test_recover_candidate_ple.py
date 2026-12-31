import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import recover_candidate_ple as ple
sys.path.pop(0)


class Response(io.BytesIO):
    def __init__(self, body, headers, status=206):
        super().__init__(body)
        self.headers = headers
        self.status = status


class Opener:
    def __init__(self, data, *, mutate=None):
        self.data = data
        self.mutate = mutate
        self.requests = []

    def open(self, request, timeout):
        lo, hi = map(int, request.get_header('Range').split('=')[1].split('-'))
        self.requests.append((lo, hi))
        body = self.data[lo - ple.START:hi - ple.START + 1]
        headers = {'Content-Range': f'bytes {lo}-{hi}/{ple.TOTAL}', 'Content-Length': str(len(body))}
        if self.mutate:
            return self.mutate(body, headers)
        return Response(body, headers)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name).resolve()
        self.data = b'0123456789'
        self.patcher = patch.multiple(ple, START=20, LENGTH=len(self.data), TOTAL=100,
                                      RAW_SHA=hashlib.sha256(self.data).hexdigest(), CHUNK=4, BLOCK=2)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def partial(self, value):
        path = self.directory / ple.PARTIAL
        path.write_bytes(value)
        path.chmod(0o600)
        return path

    def test_resume_and_bounded_exact_final(self):
        self.partial(self.data[:3])
        opener = Opener(self.data)
        result = ple.download(self.directory, opener=opener)
        self.assertEqual(result['status'], 'verified_raw')
        self.assertEqual(opener.requests, [(23, 26), (27, 29)])
        self.assertEqual((self.directory / ple.RAW).read_bytes(), self.data)
        self.assertFalse((self.directory / ple.PARTIAL).exists())
        self.assertEqual(ple.download(self.directory, opener=opener)['status'], 'already_verified_raw')

    def test_bad_range_and_truncated_response_preserve_partial(self):
        path = self.partial(self.data[:3])
        for mutate in (lambda b, h: Response(b, h, 200),
                       lambda b, h: Response(b, {**h, 'Content-Range': 'bytes 0-3/100'}),
                       lambda b, h: Response(b[:-1], h),
                       lambda b, h: Response(b + b'X', h)):
            with self.subTest(mutate=mutate), patch.object(ple.time, 'sleep'):
                with self.assertRaises((OSError, ValueError)):
                    ple.download(self.directory, opener=Opener(self.data, mutate=mutate))
                self.assertEqual(path.read_bytes(), self.data[:3])

    def test_wrong_previous_bytes_never_promoted(self):
        path = self.partial(b'X23')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            ple.download(self.directory, opener=Opener(self.data))
        self.assertFalse((self.directory / ple.RAW).exists())
        self.assertEqual(len(path.read_bytes()), len(self.data))

    def test_bounds_deadline_and_no_clobber(self):
        with self.assertRaises(ValueError):
            ple.fetch_range(Opener(self.data), 8, 4, time.monotonic() + 10)
        with self.assertRaises(TimeoutError):
            ple.fetch_range(Opener(self.data), 1, 2, time.monotonic() - 1)
        dest = self.directory / ple.RAW
        dest.write_bytes(b'unrelated')
        dest.chmod(0o600)
        with self.assertRaises(ValueError):
            ple.download(self.directory, opener=Opener(self.data))
        self.assertEqual(dest.read_bytes(), b'unrelated')

    def test_writer_source_rejects_ignored_or_tampered_files(self):
        llama = self.directory / 'llama'
        package = llama / 'gguf-py' / 'gguf'
        package.mkdir(parents=True)
        entry = package / '__init__.py'
        content = b'pass\n'
        entry.write_bytes(content)
        digest = hashlib.sha1(b'blob 5\0' + content).hexdigest().encode()
        listing = b'100644 blob ' + digest + b'\tgguf-py/gguf/__init__.py\0'
        with patch.object(ple.subprocess, 'check_output', side_effect=[b'!! gguf-py/gguf/evil.pyc\n']):
            with self.assertRaisesRegex(ValueError, 'untracked'):
                ple.verified_writer_source(llama)
        with patch.object(ple.subprocess, 'check_output', side_effect=[b'', listing]):
            self.assertEqual(ple.verified_writer_source(llama), llama / 'gguf-py')
        entry.write_bytes(b'evil\n')
        with patch.object(ple.subprocess, 'check_output', side_effect=[b'', listing]):
            with self.assertRaisesRegex(ValueError, 'pinned blob'):
                ple.verified_writer_source(llama)
        entry.unlink()
        entry.symlink_to(self.directory / 'target')
        with patch.object(ple.subprocess, 'check_output', side_effect=[b'', listing]):
            with self.assertRaisesRegex(ValueError, 'unexpected or invalid'):
                ple.verified_writer_source(llama)

    def test_symlink_and_hardlink_rejected(self):
        target = self.directory / 'unrelated'
        target.write_bytes(b'keep')
        target.chmod(0o600)
        partial = self.directory / ple.PARTIAL
        partial.symlink_to(target)
        with self.assertRaises(OSError):
            ple.download(self.directory, opener=Opener(self.data))
        partial.unlink()
        os.link(target, partial)
        with self.assertRaises(ValueError):
            ple.download(self.directory, opener=Opener(self.data))
        self.assertEqual(target.read_bytes(), b'keep')


if __name__ == '__main__':
    unittest.main()
