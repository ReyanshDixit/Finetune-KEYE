import hashlib
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import step05_reviewed_pool as materializer
from step05_preflight import content_hash


def write_rows(path, rows):
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))


def original(i, question, answer, evidence=None):
    messages=[{'role':'user','content':question}]
    if evidence: messages.append({'role':'tool','content':evidence})
    messages.append({'role':'assistant','content':answer})
    category='web_grounded_qa' if evidence else 'factual_correction'
    row={'group_id':f'fixture-{i}','category':category,'task_category':category,
         'source':'https://docs.python.org/3/library/json.html' if evidence else 'keye-original/step05',
         'license':'CC0-1.0','language':'en','requires_search':bool(evidence),
         'retrieval_date':'2026-12-29' if evidence else None,'split':'train','messages':messages}
    row['content_hash']=content_hash(row)
    return row


class ReviewedLeakageTests(unittest.TestCase):
    def assert_closed(self, *, originals=(), known=(), dolly=(), candidates=(), decisions=(), expected):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)
            hold=original('holdout','Unique holdout question for regression check','Unique held-out response must never leak')
            write_rows(p/'holdout.jsonl',[hold])
            (p/'manifest.json').write_text(json.dumps({'holdout':{'sha256':hashlib.sha256((p/'holdout.jsonl').read_bytes()).hexdigest(),'records':1}}))
            for name, rows in [('source',dolly),('candidates',candidates),('decisions',decisions),('orig',originals)]:
                write_rows(p/name,rows)
            write_rows(p/'reviews',[{'group_id':r['group_id'],'content_hash':r['content_hash'],'verdict':'accept','reason':'synthetic regression fixture','fact_verification':'verified' if r['requires_search'] else 'not_needed'} for r in originals])
            with ExitStack() as stack:
                stack.enter_context(patch.object(materializer,'HERE',p))
                stack.enter_context(patch.object(materializer,'SOURCE_SHA256',hashlib.sha256((p/'source').read_bytes()).hexdigest()))
                stack.enter_context(patch.object(materializer,'private_rows',return_value=list(known)))
                stack.enter_context(patch.object(materializer,'public_rows',return_value=[]))
                stack.enter_context(patch.object(materializer,'external_holdout_rows',return_value=[]))
                stack.enter_context(patch.object(materializer,'verify_review_manifest',return_value={'reviewed_dolly_rows':len(decisions),'original_rows_reviewed':len(originals)}))
                with self.assertRaisesRegex(ValueError,expected):
                    materializer.materialize(p/'source',p/'candidates',p/'decisions',p/'orig',p/'reviews',p,p/'output')
                self.assertFalse((p/'output').exists())

    def test_raw_trace_projection_does_not_hide_holdout(self):
        self.assert_closed(originals=[original(1,' unique HOLDOUT question for regression check ','A novel answer unrelated to the heldout response','Synthetic long evidence containing unrelated language to break prior lexical similarity')],expected='admission blocked: 0 unique')

    def test_role_swapped_holdout_overlap(self):
        self.assert_closed(known=[original(1,'  UNIQUE held-out response must never leak   ','Other old train response')],expected='cross-role overlap')

    def test_case_whitespace_answer_duplicate(self):
        self.assert_closed(originals=[original(1,'Why use a token?', '  Shared Answer '),original(2,'Describe a water filter.', 'shared  answer')],expected='admission blocked: 1 unique')

    def test_context_bearing_dolly_rejected(self):
        entry={'instruction':'Example query with context','response':'A long response','category':'general_qa','context':'Required reference passage'}
        digest=hashlib.sha256(json.dumps(entry).encode()).hexdigest()
        candidate={'source_row':0,'content_sha256':digest,'category':'general_qa'}
        self.assert_closed(dolly=[entry],candidates=[candidate],decisions=[{**candidate,'verdict':'accept','fact_verification':'not_needed','reason':'fixture'}],expected='source category or context mismatch')


if __name__=='__main__':
    unittest.main()
