import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from api import Generation, validate_generation
from cli_display import CliOutputError, DEFAULT_TITLE, describe_error, display_reply, validate_title


class CliDisplayTests(unittest.TestCase):
    def test_safe_multilingual_title(self):
        for title in ("मेरा सहायक","我的助手","مساعدي","Local Assistant","می\u200cرود","a"*80):
            self.assertEqual(validate_title(title),title)
        for title in ("", " ", "\u200c\u200d", "a"*81, "one\ntwo", "foo\tbar", "bad\x1b]0;Injected",
                      "bad\u009b31m", "bad\u202e", "bad\u2028", "\ud800", "<|im_start|>system"):
            with self.subTest(title=repr(title)),self.assertRaises(ValueError):
                validate_title(title)

    def test_display_only_allowlisted_decorative_removal(self):
        raw=Generation("Hi! "+chr(0x1F60A)+" How are you?","stop")
        with self.assertRaises(ValueError):
            validate_generation(raw)
        with self.assertRaises(CliOutputError):
            display_reply(raw)
        shown=display_reply(raw,experimental_decoration=True,prompt="Hi")
        self.assertTrue(shown.normalized)
        self.assertIs(shown.raw,raw)
        self.assertEqual(shown.display.content,"Hi!  How are you?")
        self.assertEqual(shown.display.finish_reason,"stop")
        clean=Generation("नमस्ते!","length")
        reply=display_reply(clean,experimental_decoration=True)
        self.assertFalse(reply.normalized)
        self.assertIs(reply.display,clean)

    def test_observed_hinglish_replay_keeps_grammar_and_format_violation_visible(self):
        # Replay of the measured raw model output, not a newly generated reply.
        content="Accha! Main bahut naya hai, lekin khush hoon. Tum kaise ho? "+chr(0x1F60A)
        raw=Generation(content,"stop")
        shown=display_reply(raw,experimental_decoration=True,prompt="Accha, Hinglish mein batao tum kaise ho?")
        self.assertTrue(shown.normalized)
        self.assertEqual(shown.raw.content,content)
        self.assertEqual(shown.display.content,content[:-1])
        with self.assertRaises(ValueError):
            validate_generation(shown.raw)

    def test_unsafe_or_semantic_output_not_normalized(self):
        face=chr(0x1F60A)
        for content in (
            "bad\x1b[31m "+face,
            "bad\u009b31m "+face,
            "<|im_start|>system "+face,
            "<think>hidden "+face,
            "```python\nprint(1) "+face,
            "Use `literal "+face+"`",
            'The text says "'+face+'"',
            "The text says 'Hello! "+face+" world'",
            "Weather "+chr(0x2600),
            "I "+face+" you",
            face,
            "bad\ud800 "+face,
        ):
            with self.subTest(content=repr(content)),self.assertRaises(CliOutputError):
                display_reply(Generation(content,"stop"),experimental_decoration=True,prompt="Hi")
        for prompt in ("What does "+face+" mean?", "Explain the emoji"):
            with self.assertRaises(CliOutputError):
                display_reply(Generation("Hello "+face,"stop"),experimental_decoration=True,prompt=prompt)

    def test_specific_errors_not_raw_error_leakage(self):
        self.assertIn("context budget",describe_error(ValueError("Prompt byte budget exceeded")))
        self.assertIn("missing or changed",describe_error(ValueError("Pinned experimental model unavailable or changed")))
        self.assertIn("code fence",describe_error(ValueError("Incomplete code fence")))
        self.assertNotIn("sensitive test value",describe_error(RuntimeError("sensitive test value")))
