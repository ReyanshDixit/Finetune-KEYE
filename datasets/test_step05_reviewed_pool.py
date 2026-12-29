import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from step05_reviewed_pool import materialize, verify_review_manifest, external_holdout_rows, SOURCE_SHA256, SOURCE_REVISION, LICENSE


class MaterializeGateTests(unittest.TestCase):
    def test_incomplete_review_never_writes_training_data(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            source = base / 'source.jsonl'
            raw = json.dumps({'instruction':'Fixture only task example', 'response':'Fixture only response', 'category':'general_qa','context':''}).encode()
            source.write_bytes(raw + b'\n')
            cid = {'source_row':0,'content_sha256':hashlib.sha256(raw).hexdigest(),'category':'general_qa'}
            candidates = base / 'candidates.jsonl'
            candidates.write_text(json.dumps(cid) + '\n')
            decisions = base / 'decisions.jsonl'
            decisions.write_text('')
            orig, orig_reviews = base / 'originals.jsonl', base / 'original-decisions.jsonl'
            orig.write_text(''); orig_reviews.write_text('')
            output = base / 'output'
            with patch('step05_reviewed_pool.SOURCE_SHA256', hashlib.sha256(source.read_bytes()).hexdigest()), patch('step05_reviewed_pool.private_rows', return_value=[]), patch('step05_reviewed_pool.public_rows', return_value=[]), patch('step05_reviewed_pool.external_holdout_rows', return_value=[]), patch('step05_reviewed_pool.verify_review_manifest', return_value={'reviewed_dolly_rows':1,'original_rows_reviewed':0}):
                with self.assertRaisesRegex(ValueError, 'coverage'):
                    materialize(source,candidates,decisions,orig,orig_reviews,base,output)
                self.assertFalse(output.exists())
                decisions.write_text(json.dumps({**cid,'verdict':'accept','reason':'unit fixture','fact_verification':'not_needed'})+'\n')
                with self.assertRaisesRegex(ValueError, 'admission blocked'):
                    materialize(source,candidates,decisions,orig,orig_reviews,base,output)
                self.assertFalse(output.exists())
                decisions.write_text(json.dumps({**cid,'verdict':'accept','reason':'unit fixture','fact_verification':'unverified'})+'\n')
                with self.assertRaisesRegex(ValueError, 'verified editorial'):
                    materialize(source,candidates,decisions,orig,orig_reviews,base,output)
                self.assertFalse(output.exists())

    def test_review_manifest_binds_exact_files(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder); candidate=base / "candidates"; manifest=base / "manifest.json"
            candidate.write_text("fixture")
            manifest.write_text(json.dumps({"source_sha256":SOURCE_SHA256,"source_revision":SOURCE_REVISION,"license":LICENSE,"review_kind":"individual_model_editorial_with_independent_verifier_and_critic","human_review_claimed":False,"files":{"candidates":{"sha256":hashlib.sha256(candidate.read_bytes()).hexdigest()}}}))
            verify_review_manifest(manifest,{"candidates":candidate})
            candidate.write_text("changed")
            with self.assertRaisesRegex(ValueError,"file hash mismatch"):
                verify_review_manifest(manifest,{"candidates":candidate})

    def test_external_holdout_is_mandatory_and_hash_bound(self):
        import zipfile
        with self.assertRaisesRegex(ValueError,"external frozen holdout archive required"):
            external_holdout_rows(None)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"archive.zip"
            with zipfile.ZipFile(path,"w") as archive:
                archive.writestr("analyst-tech-merged-v1/holdout.jsonl","{}\n")
            with self.assertRaisesRegex(ValueError,"hash or count mismatch"):
                external_holdout_rows(path)

    def test_threshold_cannot_be_lowered(self):
        p=Path('/nonexistent')
        with self.assertRaisesRegex(ValueError, 'bounds'):
            materialize(p,p,p,p,p,p,p,minimum=1)


if __name__ == '__main__':
    unittest.main()
