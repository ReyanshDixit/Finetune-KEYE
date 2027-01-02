from __future__ import annotations

import re
from collections import Counter

_STOP = frozenset("about again answer could explain from have help many more please should tell that there these this what when where which with would your content user system assistant response question current earlier recall remember exact first beginning conversation".split())
_RECALL_START = re.compile(r"\b(?:beginning|start) of (?:this|the|our) (?:conversation|chat|session)\b|\bfirst (?:message|turn|question)\b", re.I)

def _terms(text):
    return {word for word in re.findall(r"[^\W_]{3,}", text.casefold())[:1024] if word not in _STOP}

def history_pair_to_drop(history, query):
    if len(history) < 2 or len(history) % 2 or any(
            row.get("role") != ("user" if i % 2 == 0 else "assistant")
            for i, row in enumerate(history)):
        return None
    terms = _terms(query)
    pairs = [(_terms(history[i]["content"]), _terms(history[i+1]["content"]))
             for i in range(0, len(history), 2)]
    frequency = Counter(word for user, assistant in pairs for word in terms & (user | assistant))
    scores = [sum((2 if word in user else 1) * 1024 // frequency[word]
                  for word in terms & (user | assistant))
              for user, assistant in pairs]
    if _RECALL_START.search(query) and terms & (pairs[0][0] | pairs[0][1]):
        scores[0] += 2048 * len(terms) + 1
    return 2 * min(range(len(pairs)), key=lambda i: (scores[i], i))
