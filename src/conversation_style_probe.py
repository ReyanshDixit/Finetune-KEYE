"""Replay known live chat failures with one additional prompt instruction.

Exploratory fixed-history probe, not model promotion or a semantic benchmark.
"""
import json
import time
from pathlib import Path
from prompt_system import SYSTEM_PROMPT, build_messages
from ollama_runtime import MODEL,DIGEST,CONTEXT,MAX_TOKENS
from qwen3_capacity import api
from quality_report import message_format

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/conversation-style-probe.json"
HISTORY=[{"role":"user","content":"Hi, how are you?"},
         {"role":"assistant","content":"Hello! I'm functioning well, thank you for asking. How can I assist you today?"}]
CASES=[
    ("greeting","Hi, how are you?",[],HISTORY[1]["content"]),
    ("hinglish","Accha, Hinglish mein batao tum kaise ho?",HISTORY,
     "Accha! Main bahut naya hai, lekin khush hoon. Tum kaise ho? 😊"),
    ("fact","Google kab bana? Ek line mein jawab do.",HISTORY,"Google ne koi ek line mein nahi banaya."),
]
def main():
    raise RuntimeError("Historical prompt-variant experiment retired; the exact canonical analyst prompt is mandatory")
if __name__=="__main__": main()
