import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from playground_state import History,choose_auto

class PlaygroundStateTests(unittest.TestCase):
    def test_history_bounded_and_roles(self):
        h=History(2,40)
        h.add("One","First");h.add("Two","Second");h.add("Three","Third")
        self.assertEqual([m["content"] for m in h.messages()],["Two","Second","Three","Third"])
        self.assertEqual([m["role"] for m in h.messages()],["user","assistant","user","assistant"])
        h.clear();self.assertEqual(h.messages(),[])
    def test_auto_scope(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"default.json";self.assertEqual(choose_auto(p),"general")
            p.write_text(json.dumps({"model":"multilingual-base","scope":"local-experimental","evidence":"baseline.json"}))
            self.assertEqual(choose_auto(p),"multilingual-base")
            p.write_text(json.dumps({"model":"multilingual","scope":"production","evidence":"none"}))
            self.assertEqual(choose_auto(p),"general")
