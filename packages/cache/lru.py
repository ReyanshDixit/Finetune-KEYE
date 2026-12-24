"""Bounded LRU cache with TTL eviction and hit/miss counters."""
from __future__ import annotations

import time
from collections import OrderedDict


class LruTtlCache:
    def __init__(self, max_entries=128, ttl_seconds=300, clock=None):
        if type(max_entries) is not int or max_entries <= 0:
            raise ValueError("max_entries must be a positive integer")
        if not isinstance(ttl_seconds, (int, float)) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self.max_entries = max_entries
        self.ttl_seconds = float(ttl_seconds)
        self.clock = clock or time.monotonic
        self._data = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def _expired(self, expires_at):
        return self.clock() >= expires_at

    def _purge_expired(self):
        expired = [key for key, (_, expires_at) in self._data.items() if self._expired(expires_at)]
        for key in expired:
            del self._data[key]
            self.evictions += 1

    def get(self, key):
        self._purge_expired()
        item = self._data.get(key)
        if item is None:
            self.misses += 1
            return None
        value, expires_at = item
        if self._expired(expires_at):
            del self._data[key]
            self.evictions += 1
            self.misses += 1
            return None
        self._data.move_to_end(key)
        self.hits += 1
        return value

    def set(self, key, value):
        self._purge_expired()
        if key in self._data:
            del self._data[key]
        self._data[key] = (value, self.clock() + self.ttl_seconds)
        self._data.move_to_end(key)
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)
            self.evictions += 1

    def delete(self, key):
        self._purge_expired()
        if key in self._data:
            del self._data[key]
            return True
        return False

    def clear(self):
        self._data.clear()

    def __len__(self):
        self._purge_expired()
        return len(self._data)

    def stats(self):
        return {
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "size": len(self),
            "max_entries": self.max_entries,
        }
