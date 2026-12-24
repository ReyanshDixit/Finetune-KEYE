"""Run the Phase 1 smoke evaluation on the frozen holdout."""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.argv = [str(ROOT / "eval" / "run_eval.py"), "--mode", "smoke", *sys.argv[1:]]
runpy.run_path(str(ROOT / "eval" / "run_eval.py"), run_name="__main__")
