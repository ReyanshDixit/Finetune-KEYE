import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile
import time

REPO = "ReyanshDixit/Finetune-KEYE"
BRANCH = "optimize-v2"
INTERVAL = 1800
MAX_BYTES = 262144
CHECKS = ("colab", "ci", "rag", "speed", "security")
STATES = {"pass", "fail", "unknown"}


def _read(path):
    try:
        fd = os.open(path, os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
        with os.fdopen(fd,"rb") as f:
            info=os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid() or info.st_mode&0o077:
                return None
            raw = f.read(MAX_BYTES+1)
        if len(raw)>MAX_BYTES:
            return None
        return json.loads(raw)
    except (OSError, ValueError):
        return None


def _cmd(args):
    try:
        result = subprocess.run(args, check=True, capture_output=True, text=True, timeout=15)
        return result.stdout if len(result.stdout)<=MAX_BYTES else None
    except (OSError, subprocess.SubprocessError):
        return None


def github(pr_number=None):
    if pr_number is None:
        result = _cmd(["gh","pr","list","--repo",REPO,"--head",BRANCH,"--state","open",
                       "--limit","1","--json","number,headRefOid,statusCheckRollup,isDraft"])
    else:
        result = _cmd(["gh","pr","view",str(pr_number),"--repo",REPO,
                       "--json","number,headRefOid,statusCheckRollup,isDraft,state,headRefName,baseRefName"])
    if result is None:
        return "unknown", None, None
    try:
        rows = json.loads(result)
        if pr_number is not None:
            if (not isinstance(rows,dict) or rows.get("number")!=pr_number
                    or rows.get("headRefName")!=BRANCH or rows.get("baseRefName")!="main"):
                return "unknown",None,None
            if rows.get("state") in {"MERGED","CLOSED"}:
                return "terminal",rows.get("headRefOid"),pr_number
            if rows.get("state")!="OPEN":
                return "unknown",None,None
            prs=[rows]
        else:
            prs=rows
        if not prs:
            return "unknown", None, None
        pr = prs[0]
        sha = pr["headRefOid"]
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            return "unknown", None, None
        checks = pr["statusCheckRollup"]
        required=[c for c in checks if not (c.get("name")=="rc-full-eval" and c.get("conclusion")=="SKIPPED")]
        if any(c.get("conclusion") in {"FAILURE","TIMED_OUT","CANCELLED","ACTION_REQUIRED"} for c in required):
            return "fail", sha, pr["number"]
        names=[c.get("name") for c in required]
        if (names.count("validate")>=2 and "smoke" in names and "GitGuardian Security Checks" in names
                and all(c.get("conclusion") == "SUCCESS" for c in required)):
            return "pass", sha, pr["number"]
        return "unknown", sha, pr["number"]
    except (ValueError, KeyError, TypeError):
        return "unknown", None, None


def evidence(path, head, now):
    obj = _read(path)
    if (not isinstance(obj,dict) or not head or obj.get("head_sha") != head
            or obj.get("status") not in STATES or type(obj.get("observed_at")) is not int
            or not 0<=now-obj["observed_at"]<=24*3600):
        return "unknown"
    return obj["status"]


def security(path, now):
    try:
        fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
        with os.fdopen(fd,"rb") as handle:
            info=os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid() or info.st_mode&0o077 or info.st_nlink!=1 or info.st_size>4*1024*1024:
                return "unknown",None
            data=handle.read(4*1024*1024+1)
        if len(data)>4*1024*1024:
            return "unknown",None
        count=0
        for line in data.splitlines():
            event=json.loads(line)
            if (not isinstance(event,dict) or set(event)!={"timestamp","stage","input_hash","detected_pattern","action_taken"}
                or event["stage"] not in {"input","output","evidence"} or event["action_taken"]!="blocked"
                or not isinstance(event["detected_pattern"],str) or not re.fullmatch(r"[a-z_]{1,40}",event["detected_pattern"])
                or not isinstance(event["input_hash"],str) or not re.fullmatch(r"[0-9a-f]{64}",event["input_hash"])):
                return "unknown",None
            parsed=dt.datetime.fromisoformat(event["timestamp"].replace("Z","+00:00"))
            if parsed.tzinfo is None:
                return "unknown",None
            stamp=parsed.timestamp()
            if stamp>now:
                return "unknown",None
            if now-stamp<=3600:
                count+=1
        return "pass", count
    except (OSError, ValueError, TypeError, AttributeError):
        return "unknown", None


def atomic(path, value):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".monitor-")
    try:
        with os.fdopen(fd,"w") as f:
            json.dump(value,f,sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def once(directory, now=None, *, pr_number=None, audit_file=None):
    now = int(time.time()) if now is None else now
    ci, head, pr = github(pr_number) if pr_number is not None else github()
    terminal=ci=="terminal"
    if terminal:
        ci="unknown"
    sec, count = security(audit_file or directory/"security_audit.jsonl",now)
    statuses = {"colab":evidence(directory/"colab-evidence.json",head,now),
                "ci":ci,"rag":evidence(directory/"rag-evidence.json",head,now),
                "speed":evidence(directory/"speed-evidence.json",head,now),"security":sec}
    result = {"timestamp":now,"head_sha":head,"pr":pr,"checks":statuses,
              "security_events_last_hour":count,
              "monitor_health":all(v=="pass" for v in statuses.values()), "go":False,
              "production_gate":"independent_release_verifier_required","terminal_pr":terminal}
    atomic(directory/"status_latest.json",result)
    history = directory/"history.jsonl"
    if history.is_symlink():
        raise ValueError("symlink history")
    if history.exists() and history.stat().st_size>MAX_BYTES:
        raise ValueError("history cap reached; archive manually")
    fd=os.open(history,os.O_WRONLY|os.O_APPEND|os.O_CREAT|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"a") as f:
        f.write(json.dumps(result,sort_keys=True)+"\n")
    return result


def issue(result, directory):
    if result["checks"]["ci"]!="fail" or not result["head_sha"]:
        return False
    key=hashlib.sha256(("ci:"+result["head_sha"]).encode()).hexdigest()[:16]
    title=f"Optimize v2 CI failure [{key}]"
    out=_cmd(["gh","issue","list","--repo",REPO,"--state","all","--search",title,
              "--limit","20","--json","title"])
    if out is None:
        return False
    try:
        if any(x.get("title")==title for x in json.loads(out)):
            return False
    except (ValueError, TypeError):
        return False
    receipt=directory/f"issue-{key}.json"
    if receipt.exists():
        return False
    atomic(receipt,{"state":"attempted","sha":result["head_sha"]})
    created=_cmd(["gh","issue","create","--repo",REPO,"--title",title,"--body",
                  f"Hosted checks failed on candidate commit {result['head_sha']}. Inspect the PR checks. No private logs or credentials included."])
    if created:
        atomic(receipt,{"state":"created","sha":result["head_sha"]})
        return True
    return False


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--directory",type=Path,default=Path("runs/monitoring"))
    p.add_argument("--cycles",type=int,default=1)
    p.add_argument("--create-issues",action="store_true")
    p.add_argument("--pr",type=int)
    p.add_argument("--audit-file",type=Path)
    a=p.parse_args()
    if a.pr is not None and a.pr<1:
        raise ValueError("invalid PR number")
    if not 1<=a.cycles<=48:
        raise ValueError("cycle count must be 1..48")
    a.directory.mkdir(parents=True,exist_ok=True,mode=0o700)
    if a.directory.is_symlink() or a.directory.stat().st_mode&0o077:
        raise ValueError("private monitoring directory required")
    import fcntl
    fd=os.open(a.directory/".monitor.lock",os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for i in range(a.cycles):
            result=once(a.directory,pr_number=a.pr,audit_file=a.audit_file)
            print(json.dumps(result),flush=True)
            if result["terminal_pr"]:
                break
            if a.create_issues:
                issue(result,a.directory)
            if i+1<a.cycles:
                time.sleep(INTERVAL)
    finally:
        os.close(fd)


if __name__=="__main__":
    main()
