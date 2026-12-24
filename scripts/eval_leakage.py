"""Fail if any multilingual-v1 holdout prompt appears in train."""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.argv = [str(ROOT / "datasets" / "check_leakage.py"), *sys.argv[1:]]
runpy.run_path(str(ROOT / "datasets" / "check_leakage.py"), run_name="__main__")
