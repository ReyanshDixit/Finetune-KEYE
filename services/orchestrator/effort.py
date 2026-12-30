"""Explicit, bounded generation budgets for the pinned local text model."""

from .ollama_backend import OllamaBackend, visual_backend_supported

OUTPUT_BUDGETS = {"low": 256, "medium": 512, "high": 1024}


def validate_effort(value):
    if not isinstance(value, str) or value not in OUTPUT_BUDGETS:
        raise ValueError("effort must be low, medium, or high")
    return value


def available_efforts(runtime):
    model = getattr(runtime, "primary_model", None)
    if (not getattr(runtime, "model_one_mode", False) or not getattr(runtime, "tuned", False)
            or not isinstance(model, OllamaBackend) or not visual_backend_supported(model)
            or model.cpu_profile is not None or runtime.model_context_window != 2048
            or runtime.max_output_tokens < OUTPUT_BUDGETS["low"]):
        return []
    return list(OUTPUT_BUDGETS) if model.long_code_enabled else ["low"]


def request_effort(runtime, request):
    if "effort" not in request:
        return None
    level = validate_effort(request["effort"])
    if any(key in request for key in ("max_output_tokens", "model_context_window", "safety_margin")):
        raise ValueError("effort cannot be combined with an explicit token or context budget")
    if ("visual_observation" in request or "document_attachment" in request
            or request.get("task", "answer") != "answer"):
        raise ValueError("effort is available only for text answer requests without attachments")
    if level not in available_efforts(runtime):
        raise ValueError("requested effort is unavailable for this runtime")
    return level
