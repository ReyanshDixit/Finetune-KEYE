import subprocess
import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from export_deployment import export,build_manifest,digest

class DeploymentTests(unittest.TestCase):
    def test_allowlist_and_checksum(self):
        with tempfile.TemporaryDirectory() as folder:
            dest=Path(folder)/"bundle"
            export(dest)
            self.assertEqual({p.name for p in dest.iterdir()},
                {"app.py","runtime.py","README.md","requirements.txt","web_search.py","search_providers.py","token_chunks.py","prompt_guard.py","prompt_system.py","privacy.py","untrusted.py","retrieval.py","prompts","adapters","manifest.json"})
            prompt = Path("prompts/keye_system_v1.md")
            self.assertEqual(list((dest / "prompts").iterdir()), [dest / prompt])
            self.assertEqual((dest / prompt).read_bytes(), (Path(__file__).resolve().parents[1] / "src" / prompt).read_bytes())
            subprocess.run(
                [sys.executable, "-I", "-c",
                 "import sys; sys.path.insert(0,'.'); import prompt_system as p; "
                 "assert p.classical_messages('hi')[0] == p.build_messages('hi')[0]; "
                 "assert 'snapshot_prompt' not in sys.modules"],
                cwd=dest, check=True,
            )
            manifest=json.loads((dest/"manifest.json").read_text())
            self.assertEqual(manifest,build_manifest())
            for mode in manifest:
                path=dest/"adapters"/mode/"adapter_model.safetensors"
                self.assertEqual(digest(path),manifest[mode]["adapter_files"][path.name])
            with self.assertRaises(FileExistsError):export(dest)
