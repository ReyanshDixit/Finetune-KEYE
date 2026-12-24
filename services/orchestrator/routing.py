"""Small-model vs primary routing with explicit logged fallback only."""
from __future__ import annotations

import json
import logging

LOGGER = logging.getLogger("services.orchestrator.routing")
SMALL_TASKS = frozenset({"summarize", "classify"})


class RoutingError(RuntimeError):
    """Raised when no configured route can serve the request."""


class ModelRouter:
    def __init__(self, small_model, primary_model, fallback_model=None, logger=None):
        if small_model is None or primary_model is None:
            raise ValueError("small_model and primary_model are required")
        self.small_model = small_model
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.logger = logger or LOGGER
        self.fallback_events = []

    def select(self, task):
        task = task or "answer"
        if task in SMALL_TASKS:
            return "small", self.small_model
        return "primary", self.primary_model

    def generate(self, prompt, max_output_tokens, task="answer"):
        route_name, model = self.select(task)
        try:
            result = model.generate(prompt, max_output_tokens, task=task)
            result["route"] = route_name
            result["fallback_used"] = False
            return result
        except Exception as exc:
            if self.fallback_model is None or route_name != "primary":
                raise
            event = {
                "event": "explicit_fallback",
                "from_route": route_name,
                "to_route": "fallback",
                "task": task,
                "error_type": type(exc).__name__,
                "reason": "primary_model_failed",
            }
            self.fallback_events.append(event)
            self.logger.warning("routing_fallback %s", json.dumps(event, sort_keys=True))
            result = self.fallback_model.generate(prompt, max_output_tokens, task=task)
            result["route"] = "fallback"
            result["fallback_used"] = True
            return result
