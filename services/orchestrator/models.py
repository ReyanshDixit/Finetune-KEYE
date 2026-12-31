"""Load the Model One catalog from config/models.yaml. Stdlib only."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CATALOG = ROOT / "config" / "models.yaml"
LEGACY_CATALOG = ROOT / "config" / "models-legacy.yaml"
PUBLIC_FIELDS = (
    "id",
    "display_name",
    "version",
    "selectable",
    "supports_tools",
    "supports_web_search",
    "context_window",
    "max_output_tokens",
    "status",
)
DEVELOPER_FIELDS = ("backend", "base_model", "adapter")


class ModelCatalogError(ValueError):
    """Raised when the model catalog is missing or malformed."""


class ModelSelectionError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = False


def _parse_scalar(raw):
    value = raw.strip()
    if not value:
        return ""
    if value[0] in {'"', "'"} and value[-1] == value[0] and len(value) >= 2:
        return value[1:-1]
    lowered = value.casefold()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"null", "~"}:
        return None
    if value.isdigit() or (value.startswith("-") and value[1:].isdigit()):
        return int(value)
    return value


def load_simple_yaml(text):
    """Parse the small catalog subset used by config/models.yaml."""
    root = {}
    current_list = None
    current_item = None
    current_map = None
    for raw_line in text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        line = raw_line.strip()
        if indent == 0 and line.endswith(":") and ":" == line[-1] and line.count(":") == 1:
            key = line[:-1].strip()
            if key == "models":
                current_list = []
                root[key] = current_list
                current_map = None
                current_item = None
            else:
                current_map = {}
                root[key] = current_map
                current_list = None
                current_item = None
            continue
        if line.startswith("- "):
            if current_list is None:
                raise ModelCatalogError("catalog list is malformed")
            current_item = {}
            current_list.append(current_item)
            rest = line[2:]
            if rest:
                if ":" not in rest:
                    raise ModelCatalogError("catalog list item is malformed")
                key, value = rest.split(":", 1)
                current_item[key.strip()] = _parse_scalar(value)
            continue
        if ":" not in line:
            raise ModelCatalogError("catalog line is malformed")
        key, value = line.split(":", 1)
        key = key.strip()
        parsed = _parse_scalar(value)
        if current_item is not None and indent >= 4:
            current_item[key] = parsed
        elif current_map is not None and indent >= 2:
            current_map[key] = parsed
        elif indent == 0:
            root[key] = parsed
        else:
            raise ModelCatalogError("catalog indentation is malformed")
    return root


def load_catalog(path=None, *, legacy=False):
    catalog_path = Path(path) if path is not None else LEGACY_CATALOG if legacy else DEFAULT_CATALOG
    if not catalog_path.is_file():
        raise ModelCatalogError("model catalog is missing")
    payload = load_simple_yaml(catalog_path.read_text(encoding="utf-8"))
    models = payload.get("models")
    if not isinstance(models, list) or not models:
        raise ModelCatalogError("model catalog has no models")
    aliases = payload.get("aliases") or {}
    if not isinstance(aliases, dict):
        raise ModelCatalogError("model aliases are malformed")
    by_id = {}
    for item in models:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise ModelCatalogError("model entry is malformed")
        by_id[item["id"]] = item
    if "model-one" not in by_id:
        raise ModelCatalogError("model-one is required")
    return {"models": models, "aliases": aliases, "by_id": by_id, "path": str(catalog_path)}


def resolve_model_id(model, catalog=None):
    catalog = catalog or load_catalog()
    requested = model if isinstance(model, str) and model.strip() else "model-one"
    requested = requested.strip()
    resolved = catalog["aliases"].get(requested, requested)
    record = catalog["by_id"].get(resolved)
    if record is None:
        raise ModelSelectionError("unknown_model", "unknown model id")
    if record.get("selectable") is False or record.get("status") == "reserved":
        raise ModelSelectionError("model_not_selectable", "model is not selectable")
    return record


def public_model_view(record, include_developer=False):
    view = {}
    for field in PUBLIC_FIELDS:
        if field in record:
            view[field] = record[field]
    view.setdefault("selectable", True)
    if include_developer:
        for field in DEVELOPER_FIELDS:
            if field in record:
                view[field] = record[field]
    return view


def list_public_models(catalog=None, include_developer=False):
    catalog = catalog or load_catalog()
    models = []
    for record in catalog["models"]:
        if record.get("id") == "model-one" or record.get("status") == "reserved" or record.get("selectable") is False:
            models.append(public_model_view(record, include_developer=include_developer))
    return {"models": models}


def expose_developer_metadata(query=None):
    """Developer metadata is off unless EXPOSE_BASE_MODEL_METADATA is set."""
    env_on = os.environ.get("EXPOSE_BASE_MODEL_METADATA", "").strip().casefold() in {"1", "true", "yes"}
    if not env_on:
        return False
    if isinstance(query, dict) and "include_developer_metadata" in query:
        flag = query.get("include_developer_metadata")
        return str(flag).casefold() in {"1", "true", "yes"}
    return True
