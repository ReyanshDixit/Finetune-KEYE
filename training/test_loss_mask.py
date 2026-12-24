"""Prove assistant-only loss masks system and user tokens and supervises the answer plus closing token."""
import unittest
from types import SimpleNamespace

from loss_mask import END, IGNORE_INDEX, START, encode_assistant_only, supervised_positions

class TinyTokenizer:
    eos_token = END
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
        return SimpleNamespace(input_ids=ids, offset_mapping=offsets)

def decode_piece(tokenizer_text, offsets, index):
    left, right = offsets[index]
    return tokenizer_text[left:right]

class LossMaskTests(unittest.TestCase):
    def test_system_and_user_masked_assistant_and_closing_supervised(self):
        messages = [
            {"role": "system", "content": "Sys"},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Yo"},
        ]
        tokenizer = TinyTokenizer()
        rendered = "".join(f"{START}{m['role']}\n{m['content']}{END}\n" for m in messages)
        encoded = tokenizer(rendered, return_offsets_mapping=True)
        input_ids, labels = encode_assistant_only(tokenizer, messages)
        self.assertEqual(input_ids, list(encoded.input_ids))
        self.assertEqual(len(input_ids), len(labels))

        expected_supervised = [ord(c) + 3 for c in "Yo"] + [tokenizer.eos_token_id]
        selected = [value for value in labels if value != IGNORE_INDEX]
        self.assertEqual(selected, expected_supervised)

        supervised = supervised_positions(labels)
        supervised_text = "".join(decode_piece(rendered, encoded.offset_mapping, i) for i in supervised)
        self.assertEqual(supervised_text, "Yo" + END)

        masked_text = "".join(
            decode_piece(rendered, encoded.offset_mapping, i)
            for i, value in enumerate(labels) if value == IGNORE_INDEX
        )
        self.assertIn(START + "system\nSys", masked_text)
        self.assertIn(START + "user\nHi", masked_text)
        self.assertNotIn("Yo", masked_text)

        for index, (token, label) in enumerate(zip(input_ids, labels)):
            piece = decode_piece(rendered, encoded.offset_mapping, index)
            if label == IGNORE_INDEX:
                self.assertNotEqual(piece, "Y")
                self.assertNotEqual(piece, "o")
            else:
                self.assertEqual(label, token)

    def test_closing_token_is_supervised_and_prompt_eos_is_not(self):
        messages = [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "U"},
            {"role": "assistant", "content": "A"},
        ]
        tokenizer = TinyTokenizer()
        input_ids, labels = encode_assistant_only(tokenizer, messages)
        eos_positions = [i for i, token in enumerate(input_ids) if token == tokenizer.eos_token_id]
        self.assertEqual(len(eos_positions), 3)
        self.assertEqual(labels[eos_positions[0]], IGNORE_INDEX)
        self.assertEqual(labels[eos_positions[1]], IGNORE_INDEX)
        self.assertEqual(labels[eos_positions[2]], tokenizer.eos_token_id)

if __name__ == "__main__":
    unittest.main()
