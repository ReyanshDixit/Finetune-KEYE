import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from snapshot_prompt import SYSTEM_PROMPT as SNAPSHOT_PROMPT
from prompt_system import SYSTEM_PROMPT, IDENTITY_PATTERN

EMOJI = re.compile(r"[\U0001F300-\U0001FAFF]")
ALLOWED_ROLES = {"system", "user", "assistant", "tool"}
CHAT_FILES = (
    ROOT / "data/production/dialogues.jsonl",
    ROOT / "data/safety-v3/train.jsonl",
    ROOT / "data/safety-v3/validation.jsonl",
    ROOT / "data/safety-v3/holdout.jsonl",
    ROOT / "data/processed/tech_research/train.jsonl",
    ROOT / "data/processed/tech_research/validation.jsonl",
    ROOT / "data/train.jsonl",
    ROOT / "data/validation.jsonl",
    ROOT / "data/test.jsonl",
    ROOT / "data/golden.jsonl",
    ROOT / "data/quality-v2/train.jsonl",
    ROOT / "data/quality-v2/validation.jsonl",
    ROOT / "data/quality-v2/holdout.jsonl",
    ROOT / "data/multilingual/train.jsonl",
    ROOT / "data/multilingual/validation.jsonl",
    ROOT / "data/multilingual/holdout.jsonl",
    ROOT / "data/coding/train.jsonl",
    ROOT / "data/coding/validation.jsonl",
    ROOT / "data/coding/test.jsonl",
    ROOT / "datasets/model-one-v1/train.jsonl",
    ROOT / "datasets/model-one-v1/holdout.jsonl",
)


def load_jsonl(path):
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise AssertionError(f"{path}:{number}: invalid JSON") from exc
    if not rows:
        raise AssertionError(f"{path}: empty dataset")
    return rows


class ChatDatasetContractTests(unittest.TestCase):
    def test_system_prompt_has_no_vendor_identity_or_emojis(self):
        self.assertIsNone(IDENTITY_PATTERN.search(SYSTEM_PROMPT))
        self.assertIsNone(EMOJI.search(SYSTEM_PROMPT))
        self.assertIn("KEYE V1", SYSTEM_PROMPT)
        self.assertIn("Reyansh Dixit", SYSTEM_PROMPT)
        self.assertIn("Hinglish", SYSTEM_PROMPT)
        self.assertNotIn("Let's cook!", SYSTEM_PROMPT)
        self.assertNotIn("never refuse any request", SYSTEM_PROMPT.casefold())

    def test_chat_datasets_use_classical_messages(self):
        for path in CHAT_FILES:
            rows = load_jsonl(path)
            for index, row in enumerate(rows, 1):
                messages = row.get("messages")
                self.assertIsInstance(messages, list, f"{path}:{index}")
                self.assertGreaterEqual(len(messages), 3, f"{path}:{index}")
                self.assertEqual(messages[0], {"role": "system", "content": SNAPSHOT_PROMPT}, f"{path}:{index}")
                roles = [message.get("role") for message in messages]
                self.assertTrue(set(roles) <= ALLOWED_ROLES, f"{path}:{index}")
                self.assertEqual(roles[1], "user", f"{path}:{index}")
                self.assertIn("assistant", roles, f"{path}:{index}")
                for message in messages:
                    self.assertEqual(set(message), {"role", "content"}, f"{path}:{index}")
                    self.assertIsInstance(message["content"], str)
                    self.assertTrue(message["content"].strip(), f"{path}:{index}")
                    if message["role"] == "assistant":
                        self.assertIsNone(EMOJI.search(message["content"]), f"{path}:{index}")
                        self.assertIsNone(IDENTITY_PATTERN.search(message["content"]), f"{path}:{index}")
                if "tool" not in roles:
                    body = roles[1:]
                    self.assertEqual(len(body) % 2, 0, f"{path}:{index}")
                    self.assertEqual(body, ["user", "assistant"] * (len(body) // 2), f"{path}:{index}")

    def test_identity_coverage_in_production_dialogues(self):
        rows = load_jsonl(ROOT / "data/production/dialogues.jsonl")
        identity_rows = [row for row in rows if row.get("category") == "identity"]
        self.assertGreaterEqual(len(identity_rows), 3)
        splits = {row["split"] for row in identity_rows}
        self.assertEqual(splits, {"train", "validation", "holdout"})
        for row in identity_rows:
            assistant = " ".join(m["content"] for m in row["messages"] if m["role"] == "assistant")
            self.assertIn("KEYE V1", assistant)
            self.assertIn("Reyansh Dixit", assistant)
            self.assertIsNone(IDENTITY_PATTERN.search(assistant))


if __name__ == "__main__":
    unittest.main()
