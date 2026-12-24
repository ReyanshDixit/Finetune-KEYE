"""In-memory bounded conversation and explicit, local-only checkpoint selection."""
import json
from pathlib import Path
MODES=("general","candidate","coding","multilingual-base","multilingual","qwen3-4b","auto")
FALLBACK="general"

def choose_auto(path):
    try:record=json.loads(Path(path).read_text())
    except (OSError,ValueError):return FALLBACK
    mode=record.get("model")
    if mode not in ("general","candidate","coding","multilingual-base","multilingual"):
        return FALLBACK
    if record.get("scope")!="local-experimental" or not record.get("evidence"):
        return FALLBACK
    return mode

class History:
    def __init__(self,max_turns=3,max_chars=2400):
        if max_turns<1 or max_chars<1:raise ValueError("History bounds")
        self.turns=[];self.max_turns=max_turns;self.max_chars=max_chars
    def add(self,user,assistant):
        if len(user)+len(assistant)>self.max_chars:return
        self.turns.append((user,assistant))
        while len(self.turns)>self.max_turns or sum(len(u)+len(a) for u,a in self.turns)>self.max_chars:
            self.turns.pop(0)
    def messages(self):
        return [message for u,a in self.turns for message in ({"role":"user","content":u},{"role":"assistant","content":a})]
    def drop_oldest(self,count):
        if type(count) is not int or not 0<=count<=len(self.turns):raise ValueError("Invalid history trim")
        del self.turns[:count]
    def clear(self):self.turns.clear()
