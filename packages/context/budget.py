"""Hard context budget: never advisory."""
from __future__ import annotations


class BudgetError(ValueError):
    """Raised when the hard budget cannot be computed."""


def _require_int(name, value):
    if type(value) is not int:
        raise BudgetError(f"{name} must be an integer")
    return value


def hard_budget(model_context_window, max_output_tokens, safety_margin):
    """Return model_context_window - max_output_tokens - safety_margin.

    Invalid or non-positive budgets are rejected. The result is a hard cap.
    """
    window = _require_int("model_context_window", model_context_window)
    output = _require_int("max_output_tokens", max_output_tokens)
    margin = _require_int("safety_margin", safety_margin)
    if window <= 0:
        raise BudgetError("model_context_window must be positive")
    if output < 0:
        raise BudgetError("max_output_tokens must be non-negative")
    if margin < 0:
        raise BudgetError("safety_margin must be non-negative")
    budget = window - output - margin
    if budget <= 0:
        raise BudgetError("hard_budget must be positive")
    return budget
