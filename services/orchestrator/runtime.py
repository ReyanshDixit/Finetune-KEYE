"""Offline-capable orchestrator runtime with caches, budget, and ledger."""
from __future__ import annotations

import logging

from .paths import PACKAGES  # noqa: F401
from cache.stores import CacheBundle
from context.builder import ContextBuilder
from context.tokens import count_tokens

from .adapters import AdapterRegistry
from .fake_model import FakeModel, TransientModelError
from .ledger import TokenLedger
from .routing import ModelRouter
from .safety import (
    CircuitBreaker,
    CircuitOpenError,
    TimeoutExceeded,
    call_with_retry,
    call_with_timeout,
)
from .stream import iter_internal_stream

LOGGER = logging.getLogger("services.orchestrator.runtime")


class RuntimeResult:
    def __init__(self, text, usage, route, cache_hit, context, fallback_used=False):
        self.text = text
        self.usage = usage
        self.route = route
        self.cache_hit = cache_hit
        self.context = context
        self.fallback_used = fallback_used


class Runtime:
    def __init__(
        self,
        *,
        small_model=None,
        primary_model=None,
        fallback_model=None,
        caches=None,
        builder=None,
        ledger=None,
        breaker=None,
        adapters=None,
        timeout_seconds=2.0,
        retries=1,
        fake_mode=True,
        logger=None,
        model_context_window=512,
        max_output_tokens=32,
        safety_margin=16,
        default_adapter_id="default",
    ):
        self.small_model = small_model or FakeModel("small")
        self.primary_model = primary_model or FakeModel("primary")
        self.fallback_model = fallback_model
        self.router = ModelRouter(
            self.small_model, self.primary_model, fallback_model=self.fallback_model
        )
        self.caches = caches or CacheBundle()
        self.builder = builder or ContextBuilder()
        self.ledger = ledger or TokenLedger()
        self.breaker = breaker or CircuitBreaker()
        self.adapters = adapters
        self.timeout_seconds = timeout_seconds
        self.retries = retries
        self.fake_mode = fake_mode
        self.logger = logger or LOGGER
        self.model_context_window = model_context_window
        self.max_output_tokens = max_output_tokens
        self.safety_margin = safety_margin
        self.default_adapter_id = default_adapter_id
        self.warning_metrics = []

    def _request_dict(self, request):
        if not isinstance(request, dict):
            raise TypeError("request must be a mapping")
        prompt = request.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt is required")
        return {
            "prompt": prompt,
            "system_prompt": request.get("system_prompt")
            or "You are a concise assistant.",
            "messages": list(request.get("messages") or ()),
            "summary": request.get("summary") or "",
            "snippets": list(request.get("snippets") or ()),
            "query": request.get("query") or prompt,
            "task": request.get("task") or "answer",
            "model": request.get("model") or "primary",
            "adapter": request.get("adapter") or self.default_adapter_id,
            "max_output_tokens": request.get("max_output_tokens", self.max_output_tokens),
            "model_context_window": request.get(
                "model_context_window", self.model_context_window
            ),
            "safety_margin": request.get("safety_margin", self.safety_margin),
        }

    def _maybe_summarize(self, req):
        history = req["messages"]
        if req["summary"] or len(history) <= self.builder.last_n_turns:
            return req["summary"]
        older = history[: -self.builder.last_n_turns] if self.builder.last_n_turns else history
        blob = " ".join(
            item["content"] if isinstance(item, dict) else str(item) for item in older
        )
        generated = self.router.generate(blob, max_output_tokens=16, task="summarize")
        return generated["text"]

    def assemble(self, request):
        req = self._request_dict(request)
        prefix = self.caches.prefix.get(req["system_prompt"])
        if prefix is None:
            prefix = {
                "system_prompt": req["system_prompt"],
                "tokens": count_tokens(req["system_prompt"]),
            }
            self.caches.prefix.set(req["system_prompt"], prefix)
        query_embedding = self.caches.embedding.get(req["query"])
        if query_embedding is None:
            self.caches.embedding.set(req["query"], {"kind": "query", "tokens": count_tokens(req["query"])})
        for snippet in req["snippets"]:
            text = snippet if isinstance(snippet, str) else snippet.get("text", "")
            if self.caches.embedding.get(text) is None:
                self.caches.embedding.set(text, {"kind": "snippet", "tokens": count_tokens(text)})
        summary = self._maybe_summarize(req)
        context = self.builder.build(
            system_prompt=req["system_prompt"],
            current_user=req["prompt"],
            history=req["messages"],
            summary=summary,
            snippets=req["snippets"],
            query=req["query"],
            model_context_window=req["model_context_window"],
            max_output_tokens=req["max_output_tokens"],
            safety_margin=req["safety_margin"],
        )
        if context.warning_metrics:
            self.warning_metrics.extend(context.warning_metrics)
        return req, prefix, context

    def complete(self, request):
        req, prefix, context = self.assemble(request)
        cached = self.caches.response.get(
            req, req["model"], req["adapter"], context.prompt
        )
        prefix_hit = self.caches.prefix.stats()["hits"] > 0
        if cached is not None:
            usage = dict(cached["usage"])
            usage["cached_tokens"] = usage["prompt_tokens"]
            self.ledger.record(
                usage,
                extra_metrics={
                    "cache_hit": True,
                    "prefix_tokens": prefix["tokens"],
                },
            )
            return RuntimeResult(
                cached["text"], usage, cached.get("route", "cache"), True, context
            )

        if not self.breaker.allow():
            raise CircuitOpenError("circuit breaker is open")

        def _invoke():
            return call_with_timeout(
                self.router.generate,
                self.timeout_seconds,
                context.prompt,
                req["max_output_tokens"],
                req["task"],
            )

        try:
            generated = call_with_retry(
                _invoke, self.retries, retry_on=(TransientModelError, TimeoutExceeded)
            )
            self.breaker.record_success()
        except Exception:
            self.breaker.record_failure()
            raise

        cached_tokens = prefix["tokens"] if prefix_hit or prefix else 0
        # Prefix cache: first lookup is a miss that then stores; subsequent
        # assembles of the same system prompt count as prefix hits.
        if self.caches.prefix.stats()["hits"] > 0:
            cached_tokens = prefix["tokens"]
        else:
            cached_tokens = 0
        usage = {
            "prompt_tokens": context.prompt_tokens,
            "completion_tokens": generated["completion_tokens"],
            "cached_tokens": cached_tokens,
            "retrieval_tokens": context.retrieval_tokens,
            "compression_ratio": context.compression_ratio,
        }
        self.ledger.record(
            usage,
            extra_metrics={
                "cache_hit": False,
                "fallback_used": bool(generated.get("fallback_used")),
                "dropped_turns": context.dropped_turns,
                "warning_metrics": len(context.warning_metrics),
            },
        )
        stored = {
            "text": generated["text"],
            "usage": usage,
            "route": generated.get("route"),
        }
        self.caches.response.set(
            req, req["model"], req["adapter"], context.prompt, stored
        )
        return RuntimeResult(
            generated["text"],
            usage,
            generated.get("route"),
            False,
            context,
            fallback_used=bool(generated.get("fallback_used")),
        )

    def stream(self, request):
        """Internal streaming generator for a later api/** SSE binder."""
        result = self.complete(request)
        yield from iter_internal_stream(result.text, result.usage)

    def classify(self, text):
        return self.complete({"prompt": text, "task": "classify"})
