import subprocess
import sys
import unittest
from pathlib import Path


class KeyeMobileLauncherTest(unittest.TestCase):
    def test_exact_private_hostname(self):
        script = """
import argparse
from api.keye_chat import mobile_host
assert mobile_host("keye.tailnet-example.ts.net") == "keye.tailnet-example.ts.net"
for invalid in ("https://keye.tailnet-example.ts.net", "*.ts.net", ".ts.net", "foo.ts.net",
                "127.0.0.1", "example.com", "a.b.ts.net:443", "a..ts.net", "-a.b.ts.net", "A.b.ts.net"):
    try:
        mobile_host(invalid)
    except argparse.ArgumentTypeError:
        continue
    raise AssertionError(invalid)
"""
        subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1], check=True)
