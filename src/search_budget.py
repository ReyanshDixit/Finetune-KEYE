"""Bounded opt-in foreground search racing with cooperative transport deadlines."""
from contextvars import ContextVar
from datetime import datetime, timezone
from queue import Empty, Queue
from threading import BoundedSemaphore, Event, Thread
from time import monotonic
import re
import unicodedata
from urllib.parse import unquote

_PRIVATE_INTENT = re.compile(r"\b(?:my|mine|our|ours|your|yours|personal|private|internal|confidential|attached|attachment|patient|medical record|home address|password|credentials?|mera|meri|mere|hamara|hamari|hamare|humara|humari|humare|mujhe|apna|apni|apne|mi|mis|nuestro|nuestra|mon|ma|mes|notre|nos|mein|meine|unser|unsere|meu|minha|nosso|nossa)\b|(?:मेरा|मेरी|मेरे|हमारा|हमारी|हमारे|निजी|आंतरिक|गोपनीय)", re.I)
_STABLE_EDUCATIONAL = re.compile(r"\b(?:definition|meaning|syntax|grammar|algorithm|tutorial|guide|concept|example|documentation)\b", re.I)

def eligible_public_text(query):
    if not isinstance(query, str):
        return False
    from tools.planner import FOLLOWUP_PRIVATE
    view = query
    for _ in range(3):
        view = unicodedata.normalize("NFKC", view).replace("\u200c", "").replace("\u200d", "")
        if _PRIVATE_INTENT.search(view) or FOLLOWUP_PRIVATE.search(view):
            return False
        decoded = unquote(view)
        if decoded == view:
            return True
        view = decoded
    return False

def stable_educational_query(query):
    return eligible_public_text(query) and bool(_STABLE_EDUCATIONAL.search(query))

SEARCH_SECONDS = 1.4
NATIVE_SEARCH_SECONDS = 3.0
MAX_WORKERS = 2
_slots = BoundedSemaphore(MAX_WORKERS)
_budget = ContextVar("public_search_budget", default=None)


class BudgetExpired(Exception):
    pass


def budget_deadline(default):
    active = _budget.get()
    if active is None:
        return default
    deadline, canceled = active
    if canceled.is_set() or monotonic() >= deadline:
        raise BudgetExpired("Search deadline exceeded")
    return min(deadline, default)


def budget_checkpoint():
    budget_deadline(float("inf"))


def budget_active():
    return _budget.get() is not None


def valid_payload(payload):
    from tools.web_fetch import validate_fetch_url
    if not isinstance(payload, dict) or payload.get("status") != "ok" or not isinstance(payload.get("results"), list):
        return False
    rows = payload["results"]
    if not 1 <= len(rows) <= 3:
        return False
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("excerpt"), str) or not row["excerpt"].strip()
                or not isinstance(row.get("title"), str) or not row["title"].strip()):
            return False
        url, stamp = row.get("url"), row.get("retrieved_at")
        if (not isinstance(url, str) or re.search(r'[\s<>"\\\x00-\x1f]', url)
                or not isinstance(stamp, str) or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z", stamp)):
            return False
        try:
            validate_fetch_url(url)
            if datetime.fromisoformat(stamp) > datetime.now(timezone.utc):
                return False
        except ValueError:
            return False
    return True


def race_search(jobs, *, seconds=None, prefer_primary=False):
    """At most two jobs globally; no pending work queue or retries after cancellation."""
    if seconds is not None and (type(seconds) not in (int, float) or not 0 < seconds <= NATIVE_SEARCH_SECONDS):
        raise ValueError("Invalid bounded search deadline")
    deadline = monotonic() + (SEARCH_SECONDS if seconds is None else seconds)
    canceled = Event()
    results = Queue(maxsize=MAX_WORKERS)
    started = 0
    expired = False
    primary_finished = False
    fallback = None

    def run(index, job):
        token = _budget.set((deadline, canceled))
        result = None
        timeout = False
        try:
            budget_checkpoint()
            payload = job()
            budget_checkpoint()
            if valid_payload(payload):
                result = payload
        except BudgetExpired:
            timeout = True
        except Exception:
            pass
        finally:
            _budget.reset(token)
            _slots.release()
            results.put_nowait((index, result, timeout))

    try:
        for index, job in enumerate(list(jobs)[:MAX_WORKERS]):
            if not _slots.acquire(blocking=False):
                break
            try:
                Thread(target=run, args=(index, job), daemon=True, name="keye-bounded-public-search").start()
            except RuntimeError:
                _slots.release()
                break
            started += 1
        if not started:
            return {"status": "search_unavailable", "results": [], "search_reason": "capacity"}
        for _ in range(started):
            remaining = deadline - monotonic()
            if remaining <= 0:
                expired = True
                break
            try:
                index, result, timeout = results.get(timeout=remaining)
            except Empty:
                expired = True
                break
            if monotonic() >= deadline:
                expired = True
                break
            if not prefer_primary:
                if result is not None:
                    return result
            elif index == 0:
                primary_finished = True
                if result is not None:
                    return result
                if fallback is not None:
                    return fallback
            elif result is not None:
                fallback = result
                if primary_finished:
                    return fallback
            expired = expired or timeout
        if prefer_primary and fallback is not None:
            return fallback
        return {"status": "search_unavailable", "results": [], "search_reason": "deadline" if expired else "provider"}
    finally:
        canceled.set()
