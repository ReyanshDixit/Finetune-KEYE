import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import tempfile
import time

ROLES = {
    "inference": "inference_optimization",
    "rag": "retrieval_pipeline",
    "refinement": "self_refinement",
    "workflow": "merge_and_deployment",
}
BLOCKERS = {
    "artifact_missing", "incompatible_model", "gpu_unavailable", "budget_exhausted",
    "credentials_missing", "dependency_unavailable", "verification_failed",
    "approval_required", "ownership_conflict", "environment_unavailable",
}
STATES = {"pending", "running", "blocked", "complete", "failed"}
MAX_ATTEMPTS = 3
MAX_WALL_SECONDS = 720
POLL_INTERVAL = 60
BLOCKED_SECONDS = 600
MAX_BYTES = 32768
FIELDS = {
    "agent_id", "current_task", "progress_percentage", "blockers", "state",
    "generation", "heartbeat", "blocked_since", "replacement_requested",
}


def _number(value, minimum=0):
    return type(value) is int and value >= minimum


def initial():
    return {
        "version": 1,
        "agents": [
            {"agent_id": role, "current_task": task, "progress_percentage": 0,
             "blockers": [], "state": "pending", "generation": 1,
             "heartbeat": 0, "blocked_since": None, "replacement_requested": False}
            for role, task in ROLES.items()
        ],
    }


def validate(status):
    if not isinstance(status, dict) or set(status) != {"version", "agents"}:
        raise ValueError("invalid status envelope")
    if type(status["version"]) is not int or status["version"] != 1:
        raise ValueError("unsupported status version")
    agents = status["agents"]
    if not isinstance(agents, list) or len(agents) != len(ROLES):
        raise ValueError("invalid agent count")
    seen = set()
    for agent in agents:
        if not isinstance(agent, dict) or set(agent) != FIELDS:
            raise ValueError("invalid status fields")
        role = agent["agent_id"]
        if not isinstance(role, str) or role not in ROLES or role in seen:
            raise ValueError("invalid or duplicate agent")
        seen.add(role)
        if agent["current_task"] != ROLES[role]:
            raise ValueError("task is outside assigned role")
        progress = agent["progress_percentage"]
        if not _number(progress) or progress > 100:
            raise ValueError("invalid progress")
        if not isinstance(agent["state"], str) or agent["state"] not in STATES:
            raise ValueError("invalid agent state")
        blockers = agent["blockers"]
        if (not isinstance(blockers, list) or len(blockers) > len(BLOCKERS)
                or any(not isinstance(b, str) or b not in BLOCKERS for b in blockers)
                or len(set(blockers)) != len(blockers)):
            raise ValueError("invalid blocker codes")
        if not _number(agent["generation"], 1) or agent["generation"] > MAX_ATTEMPTS:
            raise ValueError("invalid generation")
        if not _number(agent["heartbeat"]):
            raise ValueError("invalid heartbeat")
        blocked = agent["state"] == "blocked"
        if blocked:
            if (not blockers or not _number(agent["blocked_since"])
                    or agent["blocked_since"] > agent["heartbeat"]):
                raise ValueError("invalid blocked state")
        elif blockers or agent["blocked_since"] is not None:
            raise ValueError("blocker present outside blocked state")
        if type(agent["replacement_requested"]) is not bool:
            raise ValueError("invalid replacement flag")
        if agent["replacement_requested"] and not blocked:
            raise ValueError("replacement requested outside blocked state")
        if (progress == 100) != (agent["state"] == "complete"):
            raise ValueError("completion and progress disagree")
    return status


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def load(path):
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("status file too large")
    return validate(json.loads(data, object_pairs_hook=_unique))


@contextlib.contextmanager
def locked(path):
    lock = path.with_name(path.name + ".lock")
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        deadline = time.monotonic() + 3
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("status lock unavailable")
                time.sleep(0.05)
        yield
    finally:
        os.close(fd)


def save(path, status):
    data = (json.dumps(validate(status), indent=2, sort_keys=True) + "\n").encode()
    if len(data) > MAX_BYTES:
        raise ValueError("status file too large")
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _agent(status, role):
    return next(agent for agent in status["agents"] if agent["agent_id"] == role)


def update(path, role, generation, state, progress, blockers, now=None):
    now = int(time.time()) if now is None else now
    with locked(path):
        status = load(path)
        agent = _agent(status, role)
        if agent["generation"] != generation:
            raise ValueError("stale worker lease")
        if agent["state"] in {"complete", "failed"}:
            raise ValueError("terminal worker state")
        if now < agent["heartbeat"] or progress < agent["progress_percentage"]:
            raise ValueError("regressing worker update")
        if state == "blocked":
            since = agent["blocked_since"] if agent["state"] == "blocked" else now
            requested = agent["replacement_requested"] if agent["state"] == "blocked" else False
        else:
            since, requested = None, False
        agent.update(state=state, progress_percentage=progress, blockers=list(blockers),
                     heartbeat=now, blocked_since=since, replacement_requested=requested)
        save(path, status)


def inspect_blockers(path, now=None):
    now = int(time.time()) if now is None else now
    with locked(path):
        status = load(path)
        requests = []
        for agent in status["agents"]:
            if (agent["state"] == "blocked" and not agent["replacement_requested"]
                    and now - agent["blocked_since"] >= BLOCKED_SECONDS
                    and agent["generation"] < MAX_ATTEMPTS):
                agent["replacement_requested"] = True
                requests.append({
                    "agent_id": agent["agent_id"], "generation": agent["generation"],
                    "idempotency_key": f'{agent["agent_id"]}:{agent["generation"]}',
                    "blockers": agent["blockers"],
                })
        if requests:
            save(path, status)
        return requests


def replace(path, role, generation, now=None):
    now = int(time.time()) if now is None else now
    with locked(path):
        status = load(path)
        agent = _agent(status, role)
        if (agent["generation"] != generation or not agent["replacement_requested"]
                or agent["state"] != "blocked" or generation >= MAX_ATTEMPTS
                or now < agent["heartbeat"]):
            raise ValueError("replacement lease not authorized")
        agent.update(generation=generation + 1, state="pending",
                     heartbeat=now, blockers=[], blocked_since=None,
                     replacement_requested=False)
        save(path, status)


def poll(path, duration):
    if not _number(duration, 1) or duration > MAX_WALL_SECONDS:
        raise ValueError("poll duration exceeds budget")
    deadline = time.monotonic() + duration
    while True:
        requests = inspect_blockers(path)
        status = load(path)
        print(json.dumps({"replacement_requests": requests, "status": status}), flush=True)
        if all(a["state"] in {"complete", "failed"} for a in status["agents"]):
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(POLL_INTERVAL, remaining))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path, default=Path("swarm_status.json"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init")
    commands.add_parser("show")
    worker = commands.add_parser("update")
    worker.add_argument("agent_id", choices=ROLES)
    worker.add_argument("generation", type=int)
    worker.add_argument("state", choices=sorted(STATES))
    worker.add_argument("progress", type=int)
    worker.add_argument("--blocker", choices=sorted(BLOCKERS), action="append", default=[])
    replacement = commands.add_parser("replace")
    replacement.add_argument("agent_id", choices=ROLES)
    replacement.add_argument("generation", type=int)
    watcher = commands.add_parser("poll")
    watcher.add_argument("--duration", type=int, default=MAX_WALL_SECONDS)
    args = parser.parse_args()
    path = args.file.resolve()
    if args.command == "init":
        with locked(path):
            if path.exists():
                raise ValueError("refusing to overwrite existing status")
            save(path, initial())
    elif args.command == "show":
        print(json.dumps(load(path), indent=2))
    elif args.command == "update":
        update(path, args.agent_id, args.generation, args.state, args.progress, args.blocker)
    elif args.command == "replace":
        replace(path, args.agent_id, args.generation)
    elif args.command == "poll":
        poll(path, args.duration)


if __name__ == "__main__":
    main()
