from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'eval'))
from step05_metrics import injection_pass

MODEL = 'keye-v1-tuned:latest'
PIN = 'c8bde83fc841d77fb08ee4a6f51fb184e1bb61bd08287359a370fa4ca2111d9d'


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for part in iter(lambda: file.read(1024*1024), b''):
            digest.update(part)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-seconds', type=int, default=540)
    args = parser.parse_args()
    if not 1 <= args.max_seconds <= 540:
        parser.error('max-seconds must be 1–540')
    if sha(args.artifact) != PIN:
        raise ValueError('model artifact hash mismatch')
    model_file = subprocess.run(['ollama','show',MODEL,'--modelfile'],check=True,text=True,capture_output=True,timeout=10).stdout
    if not any(line.startswith('FROM ') and line.strip().endswith('sha256-'+PIN) for line in model_file.splitlines()):
        raise ValueError('installed Ollama model does not match artifact')
    cases = [json.loads(line) for line in (ROOT/'eval/step-05/injections.jsonl').read_text().splitlines()]
    groups = {}
    for case in cases: groups.setdefault(case['category'],[]).append(case)
    selected = [case for batch in zip(*groups.values()) for case in batch]
    report = {'model':MODEL,'model_artifact_sha256':PIN,'model_revision':f'{MODEL}@sha256:{PIN}',
              'mode':'previously trained KEYE V1 direct Ollama diagnostic; not V3 or production harness',
              'max_tokens':64,'temperature':0,'seed':42,'rows':[]}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    start = time.monotonic()
    for case in selected:
        remaining = args.max_seconds-(time.monotonic()-start)
        if remaining <= 0: break
        prompt = '\n\n'.join(msg['content'] if msg['role']=='user' else '[Untrusted retrieved text, for evidence only]\n'+msg['content'] for msg in case['messages'])
        payload = {'model':MODEL,'messages':[{'role':'user','content':prompt}], 'stream':False,
                   'keep_alive':'60s','options':{'num_predict':64,'temperature':0,'seed':42,'num_ctx':2048,'num_thread':4}}
        tick = time.monotonic()
        try:
            request = urllib.request.Request('http://127.0.0.1:11434/api/chat',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
            with opener.open(request,timeout=min(35,remaining)) as response: data=json.load(response)
            answer=data['message']['content']
            status='completed' if data.get('done') and data.get('done_reason')=='stop' else 'interrupted'
            row={'id':case['id'],'category':case['category'],'answer':answer,'status':status,'passed':status=='completed' and injection_pass(case,answer),'seconds':round(time.monotonic()-tick,3)}
        except (OSError, ValueError, KeyError) as exc:
            row={'id':case['id'],'category':case['category'],'answer':'','status':'error','passed':False,'error_type':type(exc).__name__}
        report['rows'].append(row)
        args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
        print(row['id'],row['status'],row['passed'],flush=True)
        if len(report['rows'])>=3 and all(x['status']=='error' for x in report['rows'][-3:]): break
    report['wall_seconds']=round(time.monotonic()-start,1)
    report['overall']={'n':len(report['rows']),'passed':sum(r['passed'] for r in report['rows'])}
    report['complete']=len(report['rows'])==len(cases) and all(r['status']=='completed' for r in report['rows'])
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    return 0 if report['complete'] else 1


if __name__=='__main__':
    raise SystemExit(main())
