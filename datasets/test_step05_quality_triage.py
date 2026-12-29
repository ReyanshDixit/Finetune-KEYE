import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from step05_quality_triage import triage


class QualityTriageTests(unittest.TestCase):
    def test_recorded_accounting_and_no_admission(self):
        root = Path(__file__).resolve().parents[1]
        report = json.loads((root / 'reports/eval/step-05-quality-triage.json').read_text())
        index = (root / 'datasets/keye-step-05/dolly-candidate-index.jsonl').read_bytes()
        self.assertEqual(hashlib.sha256(index).hexdigest(), report['index_sha256'])
        ids = {json.loads(line)['source_row'] for line in index.splitlines()}
        kept, removed = set(report['remaining_source_rows']), {r['source_row'] for r in report['excluded_rows']}
        self.assertFalse(kept & removed)
        self.assertEqual(kept | removed, ids)
        self.assertEqual(len(kept), 2322)
        self.assertEqual(len(removed), 178)
        self.assertEqual(sum(report['excluded_by_reason'].values()), 178)
        self.assertEqual(report['admitted_train_records'], 0)
        self.assertFalse(report['individual_semantic_review_verified'])

    def test_cap_and_invalid_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            lines = [json.dumps({'instruction': f'Classify: {i}'}).encode() for i in range(2)]
            src = base / 'source.jsonl'
            src.write_bytes(b'\n'.join(lines) + b'\n')
            idx = base / 'index.jsonl'
            idx.write_text('\n'.join(json.dumps({'source_row': i, 'content_sha256': hashlib.sha256(line).hexdigest()}) for i, line in enumerate(lines)))
            digest = hashlib.sha256(idx.read_bytes()).hexdigest()
            with patch('step05_quality_triage.SOURCE_SHA256', hashlib.sha256(src.read_bytes()).hexdigest()):
                result = triage(src, idx, digest, 1)
                self.assertEqual(result['remaining_review_candidates'], 1)
                self.assertEqual(result['excluded_by_reason'], {'template_family_cap': 1})
                with self.assertRaisesRegex(ValueError, 'index digest'):
                    triage(src, idx, 'wrong', 1)


if __name__ == '__main__':
    unittest.main()
