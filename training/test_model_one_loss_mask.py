"""Assistant-only loss masking on model-one-v1 multi-turn and tool-use rows."""
import json
import unittest
from pathlib import Path

from loss_mask import END, IGNORE_INDEX, START, encode_assistant_only, supervised_positions

ROOT = Path(__file__).resolve().parents[1]
HOLDOUT = ROOT / "datasets" / "model-one-v1" / "holdout.jsonl"


class TinyTokenizer:
    eos_token_id = 2
    all_special_ids = [1, 2]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids, offsets, cursor = [], [], 0
        while cursor < len(text):
            if text.startswith(START, cursor):
                end, token = cursor + len(START), 1
            elif text.startswith(END, cursor):
                end, token = cursor + len(END), 2
            else:
                end, token = cursor + 1, ord(text[cursor]) + 3
            ids.append(token)
            offsets.append((cursor, end))
            cursor = end
        return type("Encoded", (), {"input_ids": ids, "offset_mapping": offsets})()


def load_rows():
    return [json.loads(line) for line in HOLDOUT.read_text(encoding="utf-8").splitlines() if line.strip()]


class ModelOneLossMaskTests(unittest.TestCase):
    def test_multiturn_and_tool_rows_supervise_only_assistant_spans(self):
        rows = load_rows()
        multi = next(row for row in rows if row["task_category"] == "multi_turn_conversation")
        tool = next(row for row in rows if row["task_category"] == "tool_use_search_fetch")
        tokenizer = TinyTokenizer()
        for row in (multi, tool):
            rendered = "".join(
                f"{START}{message['role']}\n{message['content']}{END}\n" for message in row["messages"]
            )
            encoded = tokenizer(rendered, return_offsets_mapping=True)
            input_ids, labels = encode_assistant_only(tokenizer, row["messages"])
            self.assertEqual(input_ids, list(encoded.input_ids))
            supervised = supervised_positions(labels)
            supervised_text = "".join(
                rendered[encoded.offset_mapping[i][0]:encoded.offset_mapping[i][1]] for i in supervised
            )
            for message in row["messages"]:
                if message["role"] == "assistant":
                    self.assertIn(message["content"], supervised_text)
                    self.assertIn(END, supervised_text)
                else:
                    self.assertNotIn(START + message["role"] + "\n" + message["content"], supervised_text)
            self.assertTrue(any(label == IGNORE_INDEX for label in labels))
            assistant_eos = sum(1 for message in row["messages"] if message["role"] == "assistant")
            supervised_eos = sum(1 for i in supervised if input_ids[i] == tokenizer.eos_token_id)
            self.assertEqual(supervised_eos, assistant_eos)


if __name__ == "__main__":
    unittest.main()
