import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location('step05_import_human_scores', Path(__file__).resolve().parents[1] / 'scripts/step05_import_human_scores.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class HumanImportTests(unittest.TestCase):
    def test_import_requires_complete_labels_and_applies_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            judge, ratings = base / 'judge.json', base / 'ratings.csv'
            rows = [{'id': str(i), 'control_label': None, 'candidate': 'one\ntwo' if i == 0 else 'one', 'judge_label': 'PASS'} for i in range(30)]
            judge.write_text(json.dumps({'judge_model_revision': 'fixture-only', 'supplied_response_model_revision': 'fixture-only', 'rows': rows}))
            fields = ['Case ID', 'Human rating (0 or 1)', 'Reviewer alias']
            with ratings.open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                for i in range(30):
                    writer.writerow(dict(zip(fields, [str(i), '' if i == 0 else '1', 'synthetic-test-fixture'])))
            with self.assertRaisesRegex(ValueError, 'human rating'):
                MODULE.review(ratings, judge)
            with ratings.open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                for i in range(30):
                    writer.writerow(dict(zip(fields, [str(i), '0' if i == 0 else '1', 'synthetic-test-fixture'])))
            report = MODULE.review(ratings, judge)
            self.assertEqual(report['human_agreement']['agreement'], 1.0)
            self.assertEqual(report['raw_judge_human_agreement']['agreement'], 29 / 30)
            rows[1]['judge_label'] = 'ABSTAIN'
            judge.write_text(json.dumps({'judge_model_revision': 'fixture-only', 'supplied_response_model_revision': 'fixture-only', 'rows': rows}))
            with self.assertRaisesRegex(ValueError, 'abstained'):
                MODULE.review(ratings, judge)


if __name__ == '__main__':
    unittest.main()
