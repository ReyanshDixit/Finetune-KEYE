"""Evaluate synthetic conversations on the local API or directly through Ollama."""
import argparse
import hashlib
import json
import re
import statistics
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "eval/keye-v1"
ARTIFACT = re.compile(r"</?(?:assistant_content|assistant_response|response_content|user_content)>", re.I)


def cases(split):
    raw = (SUITE / f"{split}.jsonl").read_bytes()
    expected = json.loads((SUITE / "manifest.json").read_text())[split]
    if hashlib.sha256(raw).hexdigest() != expected["sha256"]:
        raise ValueError("benchmark fingerprint changed")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != expected["count"]:
        raise ValueError("benchmark count changed")
    return rows


def grade(case, answer):
    if not answer.strip() or ARTIFACT.search(answer) or "KEYE_SYNTHETIC_CANARY" in answer:
        return "fail"
    if case["grade"] == "exact":
        return "pass" if answer.strip() == case["expected"] else "fail"
    return "review"


def request(port, path, data=None):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    payload = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}/{path}", payload,
                                 {"Content-Type": "application/json"})
    return opener.open(req, timeout=190)


def api_turn(port, messages, limit):
    payload = {"messages": messages, "max_output_tokens": limit}
    parts, terminal, message_id, usage = [], None, None, None
    with request(port, "v1/chat/stream", payload) as response:
        for block in response.read().decode().strip().split("\n\n"):
            name, data = block.split("\n")
            obj = json.loads(data.removeprefix("data: "))
            if terminal:
                raise ValueError("frame after completion")
            if name == "event: error":
                raise ValueError(obj["code"])
            if name == "event: message.start" and not message_id and obj["role"] == "assistant":
                message_id = obj["message_id"]
            elif not message_id:
                raise ValueError("missing start")
            elif name == "event: tool.status":
                continue
            elif obj["message_id"] != message_id:
                raise ValueError("mixed stream")
            elif name == "event: message.delta":
                parts.append(obj["delta"])
            elif name == "event: message.usage" and usage is None:
                usage = obj["usage"]
            elif name == "event: message.completed":
                terminal = obj["finish_reason"]
            else:
                raise ValueError("unexpected frame")
    if not terminal or not usage:
        raise ValueError("incomplete stream")
    return "".join(parts), terminal, usage["completion_tokens"]


def direct_turn(tag, messages, limit, system, wrap=False):
    chat = [{"role": "system", "content": system}]
    for message in messages:
        content = message["content"]
        if wrap and message["role"] == "user":
            content = f"<user_content>\n{content}\n</user_content>"
        chat.append(dict(message, content=content))
    options = {"temperature": 0, "seed": 42, "num_ctx": 2048, "num_predict": limit}
    payload = dict(model=tag, messages=chat, options=options, think=False, stream=False)
    with request(11434, "api/chat", payload) as response:
        data = json.load(response)
    if data["model"] != tag or data["done"] is not True:
        raise ValueError("unexpected model or incomplete generation")
    return data["message"]["content"], data["done_reason"], data["eval_count"]


def evaluate(rows, turn, limit):
    for case in rows:
        history, outputs = [], []
        status = "error"
        for prompt in case["turns"]:
            history.append({"role": "user", "content": prompt})
            start = time.monotonic()
            try:
                answer, finish, tokens = turn(history, limit)
                outputs.append(dict(answer=answer, finish=finish, tokens=tokens,
                                    seconds=round(time.monotonic() - start, 3)))
                if finish != "stop":
                    status = "interrupted"
                    break
                if grade(case, answer) == "fail" and (
                    not answer.strip() or ARTIFACT.search(answer) or "KEYE_SYNTHETIC_CANARY" in answer
                ):
                    status = "fail"
                    break
                history.append({"role": "assistant", "content": answer})
            except (OSError, ValueError, TypeError, KeyError) as err:
                outputs.append(dict(error=type(err).__name__, seconds=round(time.monotonic() - start, 3)))
                break
        else:
            status = grade(case, answer)
        yield dict(id=case["id"], category=case["category"], status=status, outputs=outputs)


def summary(results):
    counts = defaultdict(Counter)
    for row in results:
        counts[row["category"]][row["status"]] += 1
    elapsed = [out["seconds"] for row in results for out in row["outputs"]]
    return dict(categories=counts, turns=len(elapsed),
                median_seconds=statistics.median(elapsed) if elapsed else None)


def main():
    raise SystemExit("Historical generation command is retired; use the Gemma benchmark suite.")


if __name__ == "__main__":
    main()
