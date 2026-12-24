"""Prefix, response, and embedding/retrieval caches."""
from __future__ import annotations

from .keys import context_hash, embedding_cache_key, prefix_cache_key, response_cache_key
from .lru import LruTtlCache


class PrefixCache:
    def __init__(self, max_entries=64, ttl_seconds=3600, clock=None):
        self._cache = LruTtlCache(max_entries=max_entries, ttl_seconds=ttl_seconds, clock=clock)

    def get(self, system_prompt):
        return self._cache.get(prefix_cache_key(system_prompt))

    def set(self, system_prompt, value):
        self._cache.set(prefix_cache_key(system_prompt), value)

    def stats(self):
        return self._cache.stats()


class ResponseCache:
    def __init__(self, max_entries=128, ttl_seconds=300, clock=None):
        self._cache = LruTtlCache(max_entries=max_entries, ttl_seconds=ttl_seconds, clock=clock)

    def key_for(self, request, model, adapter, assembled_prompt):
        return response_cache_key(request, model, adapter, context_hash(assembled_prompt))

    def get(self, request, model, adapter, assembled_prompt):
        return self._cache.get(self.key_for(request, model, adapter, assembled_prompt))

    def set(self, request, model, adapter, assembled_prompt, value):
        self._cache.set(self.key_for(request, model, adapter, assembled_prompt), value)

    def stats(self):
        return self._cache.stats()


class EmbeddingCache:
    def __init__(self, max_entries=256, ttl_seconds=600, clock=None):
        self._cache = LruTtlCache(max_entries=max_entries, ttl_seconds=ttl_seconds, clock=clock)

    def get(self, text):
        return self._cache.get(embedding_cache_key(text))

    def set(self, text, value):
        self._cache.set(embedding_cache_key(text), value)

    def stats(self):
        return self._cache.stats()


class CacheBundle:
    def __init__(self, clock=None, prefix_ttl=3600, response_ttl=300, embedding_ttl=600):
        self.prefix = PrefixCache(ttl_seconds=prefix_ttl, clock=clock)
        self.response = ResponseCache(ttl_seconds=response_ttl, clock=clock)
        self.embedding = EmbeddingCache(ttl_seconds=embedding_ttl, clock=clock)

    def aggregate_stats(self):
        prefix = self.prefix.stats()
        response = self.response.stats()
        embedding = self.embedding.stats()
        return {
            "prefix_hits": prefix["hits"],
            "prefix_misses": prefix["misses"],
            "response_hits": response["hits"],
            "response_misses": response["misses"],
            "embedding_hits": embedding["hits"],
            "embedding_misses": embedding["misses"],
            "hits": prefix["hits"] + response["hits"] + embedding["hits"],
            "misses": prefix["misses"] + response["misses"] + embedding["misses"],
        }
