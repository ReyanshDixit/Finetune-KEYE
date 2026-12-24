"""Exploratory no-training ablation of prompt and repetition penalty."""
import json
import time
import torch
from multilingual import ROOT, SYSTEM, load_base
from diagnose_multilingual import CASES, MAX_NEW

CONDITIONS = ("baseline","language_prompt","repetition_penalty")

def run():
    raise RuntimeError("Historical prompt-variant experiment retired; the exact canonical analyst prompt is mandatory")

if __name__=="__main__":run()
