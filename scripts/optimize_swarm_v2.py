import argparse
import json
from pathlib import Path
import time

from scripts import optimize_swarm as v1

ROLES = {"inference": "inference_optimization", "rag": "retrieval_pipeline",
         "security": "candidate_security", "dataset": "dataset_expansion"}
ACTIONS = {"inspect", "implement", "test", "review", "preserve_artifact",
           "await_evidence", "complete"}
EXTRA = {"files_modified", "tests_run", "tests_passed", "next_action"}
BLOCKED_SECONDS = 900


def initial():
    return {"version": 2, "agents": [
        {"agent_id": role, "current_task": task, "progress_percentage": 0,
         "blockers": [], "state": "pending", "generation": 1,
         "heartbeat": 0, "blocked_since": None, "replacement_requested": False,
         "files_modified": 0, "tests_run": 0, "tests_passed": 0,
         "next_action": "inspect"} for role, task in ROLES.items()]}


def validate(data):
    if set(data) != {"version", "agents"} or data["version"] != 2:
        raise ValueError("invalid v2 envelope")
    agents = data["agents"]
    if not isinstance(agents, list) or len(agents) != 4:
        raise ValueError("invalid worker count")
    mapped = []
    for a in agents:
        if not isinstance(a, dict) or set(a) != v1.FIELDS | EXTRA:
            raise ValueError("invalid worker fields")
        role = a["agent_id"]
        if role not in ROLES or a["current_task"] != ROLES[role]:
            raise ValueError("invalid worker role")
        for field in ("files_modified", "tests_run", "tests_passed"):
            if not v1._number(a[field]) or a[field] > 100000:
                raise ValueError("invalid count")
        if a["tests_passed"] > a["tests_run"] or a["next_action"] not in ACTIONS:
            raise ValueError("invalid worker evidence")
        oldrole = list(v1.ROLES)[list(ROLES).index(role)]
        mapped.append({**{k: a[k] for k in v1.FIELDS},
                       "agent_id": oldrole, "current_task": v1.ROLES[oldrole]})
    v1.validate({"version": 1, "agents": mapped})
    return data


def read(path):
    with path.open("rb") as f:
        raw = f.read(v1.MAX_BYTES + 1)
    if len(raw) > v1.MAX_BYTES:
        raise ValueError("status file exceeds cap")
    return validate(json.loads(raw, object_pairs_hook=v1._unique))


def save(path, data):
    import os
    import tempfile
    raw = (json.dumps(validate(data), indent=2, sort_keys=True) + "\n").encode()
    if len(raw) > v1.MAX_BYTES:
        raise ValueError("status file exceeds cap")
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".swarm-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def change(path, role, generation, state, progress, blockers=(), *,
           files=0, tests=0, passed=0, action="test", now=None):
    now = int(time.time()) if now is None else now
    with v1.locked(path):
        data = read(path)
        a = next(x for x in data["agents"] if x["agent_id"] == role)
        if a["generation"] != generation or a["state"] in {"complete", "failed"}:
            raise ValueError("stale or terminal lease")
        if now < a["heartbeat"] or progress < a["progress_percentage"]:
            raise ValueError("regressed heartbeat or progress")
        if any(new < a[old] for new, old in ((files,"files_modified"),(tests,"tests_run"),(passed,"tests_passed"))):
            raise ValueError("regressed work evidence")
        previous = a["state"]
        a.update(state=state, progress_percentage=progress, blockers=list(blockers),
                 heartbeat=now, files_modified=files, tests_run=tests,
                 tests_passed=passed, next_action=action,
                 blocked_since=(a["blocked_since"] if previous == "blocked" else now)
                 if state == "blocked" else None,
                 replacement_requested=a["replacement_requested"] if state == previous == "blocked" else False)
        save(path, data)


def check(path, now=None):
    now = int(time.time()) if now is None else now
    with v1.locked(path):
        data = read(path)
        requests = []
        for a in data["agents"]:
            if (a["state"] == "blocked" and a["generation"] < v1.MAX_ATTEMPTS
                    and not a["replacement_requested"] and now - a["blocked_since"] >= BLOCKED_SECONDS):
                a["replacement_requested"] = True
                requests.append({"agent_id": a["agent_id"], "generation": a["generation"],
                                 "idempotency_key": f'{a["agent_id"]}:{a["generation"]}',
                                 "blockers": a["blockers"]})
        if requests:
            save(path, data)
        return {"requests": requests, "status": data}


def replace(path, role, generation, now=None):
    now = int(time.time()) if now is None else now
    with v1.locked(path):
        data = read(path)
        a = next(x for x in data["agents"] if x["agent_id"] == role)
        if (a["generation"] != generation or a["state"] != "blocked"
                or not a["replacement_requested"] or generation >= v1.MAX_ATTEMPTS
                or now < a["heartbeat"]):
            raise ValueError("replacement unauthorized")
        a.update(state="pending", generation=generation+1, blockers=[], heartbeat=now,
                 blocked_since=None, replacement_requested=False, next_action="inspect")
        save(path, data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file", type=Path, default=Path("runs/swarm_status_v2.json"))
    subs = p.add_subparsers(dest="command", required=True)
    subs.add_parser("init")
    subs.add_parser("show")
    poll = subs.add_parser("poll")
    poll.add_argument("--duration", type=int, default=1200)
    r = subs.add_parser("replace")
    r.add_argument("role", choices=ROLES)
    r.add_argument("generation", type=int)
    u = subs.add_parser("update")
    u.add_argument("role", choices=ROLES)
    u.add_argument("generation", type=int)
    u.add_argument("state", choices=v1.STATES)
    u.add_argument("progress", type=int)
    u.add_argument("--blocker", choices=v1.BLOCKERS, action="append", default=[])
    for field in ("files", "tests", "passed"):
        u.add_argument("--"+field, type=int, default=0)
    u.add_argument("--action", choices=ACTIONS, default="test")
    a = p.parse_args()
    path = a.file
    if a.command == "init":
        with v1.locked(path):
            if path.exists():
                raise ValueError("refusing to overwrite existing status")
            save(path, initial())
    elif a.command == "show":
        print(json.dumps(read(path), indent=2))
    elif a.command == "update":
        change(path, a.role, a.generation, a.state, a.progress, a.blocker,
               files=a.files, tests=a.tests, passed=a.passed, action=a.action)
    elif a.command == "replace":
        replace(path, a.role, a.generation)
    else:
        if not 1 <= a.duration <= 1200:
            raise ValueError("poll budget exceeded")
        deadline = time.monotonic()+a.duration
        while True:
            result = check(path)
            print(json.dumps(result), flush=True)
            if all(x["state"] in {"complete", "failed"} for x in result["status"]["agents"]):
                break
            remaining = deadline-time.monotonic()
            if remaining<=0:
                break
            time.sleep(min(60, remaining))


if __name__ == "__main__":
    main()
