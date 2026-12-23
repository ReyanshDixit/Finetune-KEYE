#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export ASSISTANT_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
name="assistant-finetune-smoke-$$"
docker run --rm -d --name "$name" --network bridge --cpus=4 --memory=6g --pids-limit=256 \
  --security-opt=no-new-privileges --cap-drop=ALL --user "$(id -u):$(id -g)" \
  -e ASSISTANT_API_KEY -e ASSISTANT_DOCKER_LOCAL_ONLY=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e HOME=/tmp -e HF_HOME=/tmp/hf -p 127.0.0.1:18089:8089 -v "$PWD:/work:ro" -w /work \
  assistant-finetune:local python src/api.py --host 0.0.0.0 >/dev/null
trap 'docker stop "$name" >/dev/null 2>&1 || true; unset ASSISTANT_API_KEY' EXIT
python3 - <<'PY'
import json,os,time,urllib.request,urllib.error
from pathlib import Path
url="http://127.0.0.1:18089"
until=time.monotonic()+90
while True:
    try:
        with urllib.request.urlopen(url+"/healthz",timeout=3) as r:
            health=r.status
        break
    except OSError:
        if time.monotonic()>=until:
            raise RuntimeError("Real-model API did not become healthy")
        time.sleep(1)
assert health==200
body=json.dumps({"model":"candid-assistant","messages":[{"role":"user","content":"What is a compiler? Answer in one sentence."}],"max_tokens":48}).encode()
def call(key):
    req=urllib.request.Request(url+"/v1/chat/completions",data=body,headers={"Content-Type":"application/json","Authorization":"Bearer "+key})
    start=time.monotonic()
    try:
        with urllib.request.urlopen(req,timeout=60) as response:
            return response.status,json.loads(response.read()),time.monotonic()-start
    except urllib.error.HTTPError as response:
        return response.code,json.loads(response.read()),time.monotonic()-start
bad_status,bad,_=call("invalid-smoke-token")
assert bad_status==401 and bad["error"]=="unauthorized"
status,result,elapsed=call(os.environ["ASSISTANT_API_KEY"])
assert status==200 and result["choices"][0]["message"]["role"]=="assistant"
assert result["choices"][0]["message"]["content"].strip()
report={"health_status":health,"invalid_key_status":bad_status,"chat_status":status,
        "reply":result["choices"][0]["message"]["content"],"request_seconds":elapsed,
        "note":"Real trained adapter served locally; smoke tests API behavior, not semantic accuracy."}
Path("reports/api-smoke.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
PY
