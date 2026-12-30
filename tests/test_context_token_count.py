from __future__ import annotations

import logging
import re
import random
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages"))

from context.builder import ContextBuilder
from context.tokens import count_tokens


def regex_baseline(text):
    if text is None:
        return 0
    if not isinstance(text, str):
        raise TypeError("token text must be a string")
    if not text.strip():
        return 0
    return len(re.findall(r"\S+", text))


class TokenCountTests(unittest.TestCase):
    def test_every_unicode_codepoint_matches_baseline(self):
        pattern = re.compile(r"\S+")
        for point in range(0x110000):
            character = chr(point)
            if count_tokens(character) != len(pattern.findall(character)):
                self.fail(f"Unexpected token count at U+{point:04X}")

    def test_mixed_text_and_type_contract(self):
        rng = random.Random(42)
        letters = "Python! भारत。ภาษาไทย عربي 中文 👋"
        whitespace = "".join(chr(point) for point in range(0x110000) if chr(point).isspace())
        alphabet = letters + whitespace + "\x00\u200b\udfff"
        for text in [None, "", whitespace, letters, *(
            "".join(rng.choices(alphabet, k=rng.randrange(0, 500))) for _ in range(100)
        )]:
            self.assertEqual(count_tokens(text), regex_baseline(text))
        for value in [b"bytes", 7, [], {}]:
            with self.assertRaisesRegex(TypeError, "token text must be a string"):
                count_tokens(value)

    def test_context_assembly_identical_under_budget_pressure(self):
        logger = logging.Logger("token-count-comparison", level=logging.CRITICAL)
        builder = ContextBuilder(last_n_turns=6, retrieval_token_cap=256, logger=logger)
        args = dict(
            system_prompt="Explain facts clearly.",
            current_user="Which synthetic item is available?",
            history=[{"role": "user" if i % 2 == 0 else "assistant",
                      "content": " ".join(f"Example {i} synthetic item {j} is available." for j in range(100))}
                     for i in range(20)],
            summary="Previous examples discuss synthetic items.",
            snippets=[{"id": str(i), "score": 1 / (i + 1),
                       "text": " ".join(f"Synthetic item {i}.{j} is available." for j in range(100))}
                      for i in range(4)],
            query="synthetic item",
            max_output_tokens=1024,
            safety_margin=64,
        )
        for window in (2048, 4096, 8192):
            with self.subTest(window=window):
                actual = builder.build(model_context_window=window, **args)
                with patch("context.builder.count_tokens", regex_baseline), patch("context.compress.count_tokens", regex_baseline):
                    baseline = builder.build(model_context_window=window, **args)
                self.assertEqual(vars(actual), vars(baseline))


if __name__ == "__main__":
    unittest.main()
