"""Exploratory prompt-only comparison on earlier wrong-language dialogues."""
import json
import time
from pathlib import Path
from production_dialogue_eval import CASES, SYSTEM, SETTINGS, MODEL, api, checks, digest
from prompt_system import SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT/"reports/production-dialogue-baseline.json"
OUTPUT = ROOT/"reports/production-prompt-ablation.json"
SELECTED = (6, 9)  # Spanish and Chinese failures; not a fresh confirmatory suite.

def main():
    raise RuntimeError("Historical prompt-variant experiment retired; the exact canonical analyst prompt is mandatory")
if __name__ == "__main__":
    main()
