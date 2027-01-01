import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import checkpoint_integrity as q
from gemma4_candidate import MODEL, PIN
from loss_mask import START, END, render_chat, assistant_spans
from test_loss_mask import TinyTokenizer




class RefinementQLoRATests(unittest.TestCase):


    def test_checkpoint_requires_complete_identity_integrity_and_cursor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); cp=root/"checkpoint-5"; (cp/"adapter").mkdir(parents=True)
            (cp/"adapter/adapter_model.safetensors").write_bytes(b"fixture")
            (cp/"adapter/adapter_config.json").write_text("{}")
            (cp/"state.pt").write_bytes(b"not a real optimizer")
            ident={"config_sha256":"a"*64,"dataset_sha256":"b"*64}
            meta={"identity":ident,"next_epoch":0,"next_index":80,"steps":5,"losses":[.8]*5,
                  "token_count":900,"elapsed_seconds":1.0,"peak_vram_gb":2.0,
                  "files":q._adapter_files(cp,cp/"checkpoint.json")}
            (cp/"checkpoint.json").write_text(json.dumps(meta))
            self.assertEqual(q.checkpoint_metadata(cp,ident)["next_index"],80)
            (root/".checkpoint-6.partial-x").mkdir()
            self.assertEqual(Path(q.resolve_resume_checkpoint(root)),cp)
            with self.assertRaises(ValueError):
                q.checkpoint_metadata(cp,{"config_sha256":"wrong"})
            (cp/"state.pt").write_bytes(b"tamper")
            with self.assertRaises(ValueError):
                q.checkpoint_metadata(cp,ident)


    def test_manifest_parent_fingerprint_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/"adapter_model.safetensors").write_bytes(b"fixture")
            m=root/"adapter_manifest.json"
            q.write_adapter_manifest(root,m,"d"*64,"c"*64,MODEL,PIN,42,None,
                                     parent_weights_sha256="a"*64)
            self.assertEqual(q.verify_adapter_manifest(m)["parent_weights_sha256"],"a"*64)
            self.assertEqual(q.verify_adapter_manifest(m)["files"]["adapter_model.safetensors"],hashlib.sha256(b"fixture").hexdigest())


if __name__ == "__main__":
    unittest.main()
