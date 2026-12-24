"""Offline-capable orchestrator runtime with caches, budget, and ledger."""
from __future__ import annotations

import logging

from .paths import PACKAGES  # noqa: F401
from cache.stores import CacheBundle
from context.builder import ContextBuilder
from context.tokens import count_tokens

from .adapters import AdapterRegistry, AdapterSecurityError
from .fake_model import FakeModel, TransientModelError
from .ledger import TokenLedger
from .retrieval import retrieve_snippets
from .routing import ModelRouter
from .safety import (
    CircuitBreaker,
    CircuitOpenError,
    TimeoutExceeded,
    call_with_retry,
    call_with_timeout,
)
from .stream import iter_contract_sse, iter_internal_stream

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
        default_adapter_id="runtime-default",
        system_prompt="You are a concise assistant.",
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
        self.system_prompt = system_prompt
        self.warning_metrics = []
        self.last_tool_events = []
        self.request_count = 0
        self.error_count = 0
        self.cache_hit_count = 0

    def note_request(self, *, error=False, cache_hit=False):
        self.request_count += 1
        if error:
            self.error_count += 1
        if cache_hit:
            self.cache_hit_count += 1

    def metrics(self):
        stats = self.caches.aggregate_stats()
        lookups = stats["hits"] + stats["misses"]
        cache_hit_rate = (stats["hits"] / float(lookups)) if lookups else 0.0
        return self.ledger.evaluation_metrics(
            request_count=self.request_count,
            error_count=self.error_count,
            cache_hit_rate=cache_hit_rate,
        )

    def write_metrics_snapshot(self, path):
        return self.ledger.write_metrics_snapshot(path, self.metrics())

    def apply_promotion_manifest(self, path):
        if self.adapters is None:
            raise AdapterSecurityError("adapter registry is not configured")
        previous = self.default_adapter_id
        record = self.adapters.apply_promotion_manifest(path)
        # Never auto-change the runtime default adapter.
        self.default_adapter_id = previous
        if self.adapters.default_adapter_id != previous:
            self.adapters.default_adapter_id = previous
        return record

    def _history_and_prompt(self, request):
        prompt = request.get("prompt")
        messages = list(request.get("messages") or ())
        if isinstance(prompt, str) and prompt.strip():
            return prompt.strip(), messages
        if not messages:
            raise ValueError("prompt or messages is required")
        last = messages[-1]
        if isinstance(last, dict):
            content = last.get("content")
            role = last.get("role") or "user"
        else:
            content = str(last)
            role = "user"
        if role != "user" or not isinstance(content, str) or not content.strip():
            raise ValueError("last message must be a user turn")
        history = []
        for item in messages[:-1]:
            if isinstance(item, dict):
                history.append(
                    {
                        "role": item.get("role") or "user",
                        "content": item.get("content") or "",
                    }
                )
            else:
                history.append({"role": "user", "content": str(item)})
        return content.strip(), history

    def _retrieval_enabled(self, request):
        flag = request.get("retrieval")
        if flag in (None, False, 0, "", "false", "off"):
            return False
        return True

    def _snippets_for(self, request, query):
        snippets = list(request.get("snippets") or ())
        if snippets:
            return snippets
        if not self._retrieval_enabled(request):
            return []
        flag = request.get("retrieval")
        if isinstance(flag, list):
            return list(flag)
        if isinstance(flag, dict) and flag.get("snippets"):
            return list(flag.get("snippets") or ())
        top_k = 4
        if isinstance(flag, dict) and type(flag.get("top_k")) is int:
            top_k = flag["top_k"]
        return retrieve_snippets(query, caches=self.caches, top_k=top_k)

    def _request_dict(self, request):
        if not isinstance(request, dict):
            raise TypeError("request must be a mapping")
        prompt, messages = self._history_and_prompt(request)
        adapter = request.get("adapter") or self.default_adapter_id
        system_prompt = request.get("system_prompt") or self.system_prompt
        self.caches.note_request_identity(system_prompt, adapter)
        if self.adapters is not None and adapter:
            try:
                self.adapters.get(adapter)
            except AdapterSecurityError as exc:
                raise ValueError("adapter is not loaded") from exc
        return {
            "prompt": prompt,
            "system_prompt": system_prompt,
            "messages": messages,
            "summary": request.get("summary") or "",
            "snippets": self._snippets_for(request, request.get("query") or prompt),
            "query": request.get("query") or prompt,
            "task": request.get("task") or "answer",
            "model": request.get("model") or "primary",
            "adapter": adapter,
            "retrieval": request.get("retrieval"),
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
        """Internal streaming generator used by unit tests."""
        result = self.complete(request)
        yield from iter_internal_stream(result.text, result.usage)

    def stream_sse(self, request, request_id, message_id):
        """Yield contracted SSE frames for POST /v1/chat/stream."""
        self.last_tool_events = []
        retrieval_on = isinstance(request, dict) and self._retrieval_enabled(request)
        model = "primary"
        if isinstance(request, dict) and request.get("model"):
            model = str(request.get("model"))
        from .sse import start_event, tool_status_event

        yield start_event(request_id, message_id, "assistant", model)
        if retrieval_on:
            self.last_tool_events.append({"name": "retrieval", "state": "started"})
            yield tool_status_event("retrieval", "started")
        result = self.complete(request)
        if retrieval_on:
            self.last_tool_events.append({"name": "retrieval", "state": "completed"})
            yield tool_status_event("retrieval", "completed")
        yield from iter_contract_sse(message_id, result.text, result.usage)

    def classify(self, text):
        return self.complete({"prompt": text, "task": "classify"})
