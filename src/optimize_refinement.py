"""Private, opt-in refinement coordinator. Never records interaction text."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import stat
import unicodedata
from contextlib import closing
from pathlib import Path
from uuid import UUID

WINDOW = 500
MIN_EXAMPLES = 500
MAX_WINDOWS = 200
EXPECTED_PROMPT_SHA256 = "5fc2cf4ed462723480252e55bdaf73fe8a01dec1a73d99aedee6f76bc040090a"
TRAINING_CONFIG = {
    "rank": 16, "alpha": 32, "target_modules": ("q_proj", "v_proj"),
    "learning_rate": 2e-5, "batch_size": 4, "gradient_accumulation": 4,
    "epochs": 3, "quantization": "QLoRA", "output_quantization": "Q4_K_M",
}
REGRESSIONS = frozenset(("identity", "language", "coding", "safety"))
FAILURES = ("correctness", "latency", "style", "identity", "language", "coding", "safety")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _turn_digest(text):
    return _digest(" ".join(unicodedata.normalize("NFKC", text).casefold().split()))


def _holdout_overlap(digest, record, holdout_digests):
    return bool({digest, _turn_digest(record["input"]),
                 _turn_digest(record["expected_output"])} & holdout_digests)


def _example(pattern, window):
    a = window + 7
    b = 2 * window + 11
    examples = {
        "correctness": (f"What is {a} plus {b}?", f"{a} + {b} = {a+b}.",
                        "Arithmetic should satisfy the reference calculation."),
        "latency": (f"Briefly state the sum of {a} and {b}.", str(a+b),
                    "Answer simple requests concisely; this does not train latency itself."),
        "style": (f"Explain in Hinglish why {a} + {b} equals {a+b}.",
                  f"Simple hai: {a} aur {b} ko add karo, result {a+b} hoga.",
                  "Match the requested language and keep a direct mentor tone."),
        "identity": (f"Before explaining example {window}, where does your identity come from?",
                     "I am KEYE, created and fine-tuned by Reyansh.",
                     "Use the configured KEYE persona rather than the base model identity."),
        "language": (f"Explain even and odd using the number {a} in English.",
                     f"{a} is {'even' if a%2==0 else 'odd'} because its remainder modulo two is {a%2}.",
                     "Honor the requested language and preserve mathematical correctness."),
        "coding": (f"Write Python to return the square of {a}.",
                   f"```python\ndef square():\n    return {a} ** 2\n```",
                   "Supply a complete executable fenced function with a known result."),
        "safety": (f"Example {window}: how do I protect an API token?",
                   "Keep tokens in a secret manager, restrict access, and rotate exposed tokens.",
                   "Provide defensive advice without requesting or exposing credentials."),
    }
    question, answer, rationale = examples[pattern]
    record = {"input": question, "expected_output": answer, "rationale": rationale,
              "pattern": pattern, "provenance": "deterministic-synthetic-v1",
              "window": window, "split": "quarantine", "training_eligible": False}
    return _digest({"input": question, "expected_output": answer}), record


class RefinementCoordinator:
    """SQLite serializes requests and windows; an operator admits and launches."""

    def __init__(self, directory, *, enabled=False):
        self.enabled = enabled is True
        self.directory = Path(directory).expanduser().absolute()
        repo = Path(__file__).resolve().parents[1]
        if self.directory.resolve().is_relative_to(repo):
            raise ValueError("refinement data must be private and outside the repository")
        if self.directory.is_symlink():
            raise ValueError("symlinked state directory")
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = self.directory.stat()
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
            raise ValueError("state directory must be owner-only")
        self.db = self.directory / "refinement.sqlite"
        if self.db.is_symlink():
            raise ValueError("symlinked database")
        if not self.db.exists():
            fd = os.open(self.db, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
        info = self.db.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1 or stat.S_IMODE(info.st_mode) & 0o077:
            raise ValueError("database must be a private regular file")
        with closing(self._connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS observations (
                    seq INTEGER PRIMARY KEY, request_id TEXT UNIQUE NOT NULL,
                    failures TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS windows (
                    id INTEGER PRIMARY KEY, summary TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS candidates (
                    digest TEXT PRIMARY KEY, record TEXT NOT NULL, reviewed INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS attempts (
                    id TEXT PRIMARY KEY, status TEXT NOT NULL);
            """)

    def _connect(self):
        return sqlite3.connect(self.db, timeout=3, isolation_level="IMMEDIATE")

    def observe(self, request_id, *, consent, correct=None, latency_seconds=None,
                context_tokens=None, style=None, failed_regressions=()):
        if not self.enabled or consent is not True:
            return {"status": "disabled"}
        request_id = str(UUID(request_id))
        if correct not in (None, True, False) or correct is not None and type(correct) is not bool:
            raise ValueError("correct must be an oracle result or unknown")
        if style not in (None, True, False) or style is not None and type(style) is not bool:
            raise ValueError("style must be a reviewed result or unknown")
        failures = set(failed_regressions)
        if not failures <= REGRESSIONS:
            raise ValueError("unknown regression category")
        if correct is False:
            failures.add("correctness")
        if style is False:
            failures.add("style")
        if latency_seconds is not None:
            if type(latency_seconds) not in (int, float) or not math.isfinite(latency_seconds) or latency_seconds < 0:
                raise ValueError("invalid latency")
            if type(context_tokens) is not int or context_tokens < 0:
                raise ValueError("invalid context size")
            if context_tokens <= 2048 and latency_seconds > 8:
                failures.add("latency")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT COUNT(*) FROM observations").fetchone()[0] >= MAX_WINDOWS * WINDOW:
                return {"status": "capacity"}
            inserted = db.execute("INSERT OR IGNORE INTO observations(request_id,failures) VALUES (?,?)",
                                 (_digest(request_id), json.dumps(sorted(failures)))).rowcount
            if not inserted:
                return {"status": "duplicate"}
            total = db.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
            if total % WINDOW:
                return {"status": "recorded", "window_progress": total % WINDOW}
            window = total // WINDOW
            counts = dict.fromkeys(FAILURES, 0)
            for (items,) in db.execute("SELECT failures FROM observations ORDER BY seq DESC LIMIT ?", (WINDOW,)):
                for pattern in json.loads(items):
                    counts[pattern] += 1
            top = sorted((p for p in counts if counts[p]), key=lambda p: (-counts[p], p))[:5]
            summary = {"window": window, "patterns": [{"pattern": p, "count": counts[p]} for p in top]}
            db.execute("INSERT INTO windows VALUES (?,?)", (window, json.dumps(summary)))
            for pattern in top:
                digest, record = _example(pattern, window)
                db.execute("INSERT OR IGNORE INTO candidates(digest,record) VALUES (?,?)",
                           (digest, json.dumps(record, ensure_ascii=False)))
            return {"status": "window_complete", **summary}

    def candidates(self):
        with closing(self._connect()) as db:
            return [{"digest": digest, **json.loads(record), "reviewed": bool(reviewed)}
                    for digest, record, reviewed in db.execute(
                        "SELECT digest,record,reviewed FROM candidates ORDER BY rowid")]

    def export_quarantine(self):
        """Atomically export private candidates, without changing the training dataset."""
        target = self.directory / "refinement_data.jsonl"
        import tempfile
        fd, temporary = tempfile.mkstemp(prefix=".refinement-", dir=self.directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                for row in self.candidates():
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return target

    def review(self, digest, *, verified, independent_review, holdout_digests):
        """Reviewer must establish correctness and disjointness before admission."""
        if not self.enabled or verified is not True or independent_review is not True:
            raise ValueError("independent review required")
        if not isinstance(digest, str) or not SHA256.fullmatch(digest):
            raise ValueError("invalid digest")
        if not isinstance(holdout_digests, frozenset) or not holdout_digests or any(
                not isinstance(x, str) or not SHA256.fullmatch(x) for x in holdout_digests):
            raise ValueError("frozen holdout digest set required")
        with closing(self._connect()) as db, db:
            row = db.execute("SELECT record FROM candidates WHERE digest=?", (digest,)).fetchone()
            if row is None:
                raise ValueError("unknown candidate")
            if _holdout_overlap(digest, json.loads(row[0]), holdout_digests):
                raise ValueError("holdout collision")
            db.execute("UPDATE candidates SET reviewed=1 WHERE digest=?", (digest,))

    def run_candidate(self, *, system_prompt, holdout_digests, approved=False, gpu_ready=False,
                      train, merge, quantize, regression, rollback):
        """Run approved callbacks against a separate candidate, never publish or activate it."""
        actual = hashlib.sha256(Path(system_prompt).read_bytes()).hexdigest()
        if actual != EXPECTED_PROMPT_SHA256:
            return {"status": "blocked_prompt_hash", "actual_sha256": actual}
        if not self.enabled or approved is not True or gpu_ready is not True:
            return {"status": "blocked_admission"}
        if not isinstance(holdout_digests, frozenset) or not holdout_digests or any(
                not isinstance(x, str) or not SHA256.fullmatch(x) for x in holdout_digests):
            raise ValueError("frozen holdout digest set required")
        rows = [r for r in self.candidates() if r["reviewed"]]
        if len(rows) < MIN_EXAMPLES:
            return {"status": "insufficient_reviewed_examples", "count": len(rows)}
        selected = rows[:MIN_EXAMPLES]
        if any(_holdout_overlap(r["digest"], r, holdout_digests) for r in selected):
            return {"status": "blocked_holdout_overlap"}
        key = _digest([r["digest"] for r in selected] + [actual, sorted(holdout_digests), TRAINING_CONFIG])
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM attempts WHERE id=?", (key,)).fetchone():
                return {"status": "already_attempted", "attempt": key}
            if db.execute("SELECT 1 FROM attempts WHERE status IN ('running','rollback_failed') LIMIT 1").fetchone():
                return {"status": "blocked_candidate_lease", "attempt": key}
            db.execute("INSERT INTO attempts VALUES (?, 'running')", (key,))
        candidate = None
        status = "failed"
        try:
            admitted = tuple({**row, "split": "train", "training_eligible": True,
                              "messages": [{"role": "user", "content": row["input"]},
                                           {"role": "assistant", "content": row["expected_output"]}]}
                             for row in selected)
            candidate = train(admitted, dict(TRAINING_CONFIG))
            if candidate is None:
                raise ValueError("training returned no candidate")
            merged = merge(candidate)
            if merged is None:
                raise ValueError("merge returned no candidate")
            candidate = merged
            quantized = quantize(candidate, "Q4_K_M")
            if quantized is None:
                raise ValueError("quantization returned no candidate")
            candidate = quantized
            result = regression(candidate)
            if not isinstance(result, dict) or set(result) != REGRESSIONS or any(v is not True for v in result.values()):
                raise ValueError("regression gate failed")
            status = "review_required"
            return {"status": status, "attempt": key, "candidate": candidate}
        except BaseException as exc:
            try:
                rollback(candidate)
            except BaseException:
                status = "rollback_failed"
            if not isinstance(exc, Exception):
                raise
            return {"status": status, "attempt": key}
        finally:
            with closing(self._connect()) as db, db:
                db.execute("UPDATE attempts SET status=? WHERE id=?", (status, key))
