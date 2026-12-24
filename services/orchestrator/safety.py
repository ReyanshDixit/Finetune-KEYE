"""Timeouts, bounded retries, and a closed/open/half-open circuit breaker."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout


class TimeoutExceeded(TimeoutError):
    """Raised when a call exceeds its deadline."""


class RetryLimitExceeded(RuntimeError):
    """Raised when bounded retries are exhausted."""


class CircuitOpenError(RuntimeError):
    """Raised when the circuit breaker is open."""


class CircuitBreaker:
    def __init__(self, failure_threshold=3, reset_timeout=1.0, clock=None):
        if type(failure_threshold) is not int or failure_threshold <= 0:
            raise ValueError("failure_threshold must be a positive integer")
        if not isinstance(reset_timeout, (int, float)) or reset_timeout <= 0:
            raise ValueError("reset_timeout must be positive")
        self.failure_threshold = failure_threshold
        self.reset_timeout = float(reset_timeout)
        self.clock = clock or time.monotonic
        self.state = "closed"
        self.failures = 0
        self.opened_at = None
        self.probe_in_flight = False

    def allow(self):
        if self.state == "open":
            if self.opened_at is not None and (self.clock() - self.opened_at) >= self.reset_timeout:
                self.state = "half-open"
                self.probe_in_flight = False
            else:
                return False
        if self.state == "half-open":
            if self.probe_in_flight:
                return False
            self.probe_in_flight = True
        return True

    def record_success(self):
        self.state = "closed"
        self.failures = 0
        self.opened_at = None
        self.probe_in_flight = False

    def record_failure(self):
        self.failures += 1
        self.probe_in_flight = False
        if self.state == "half-open" or self.failures >= self.failure_threshold:
            self.state = "open"
            self.opened_at = self.clock()


def call_with_timeout(fn, timeout_seconds, *args, **kwargs):
    if not isinstance(timeout_seconds, (int, float)) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fn, *args, **kwargs)
    try:
        return future.result(timeout=timeout_seconds)
    except FuturesTimeout as exc:
        future.cancel()
        raise TimeoutExceeded("call exceeded timeout") from exc
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def call_with_retry(fn, retries, retry_on=(Exception,)):
    if type(retries) is not int or retries < 0:
        raise ValueError("retries must be a non-negative integer")
    attempts = retries + 1
    last_error = None
    for attempt in range(attempts):
        try:
            return fn()
        except retry_on as exc:
            last_error = exc
            if attempt + 1 >= attempts:
                break
    if last_error is not None:
        raise last_error
    raise RetryLimitExceeded("retry limit exceeded")
