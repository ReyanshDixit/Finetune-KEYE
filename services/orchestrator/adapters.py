"""Checksum-verified adapter registry. No remote code execution."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse


class AdapterSecurityError(ValueError):
    """Raised when an adapter manifest fails security checks."""


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_untrusted_path(raw, trusted_root):
    if not isinstance(raw, str) or not raw.strip():
        raise AdapterSecurityError("adapter path is required")
    parsed = urlparse(raw)
    if parsed.scheme in {"http", "https", "ftp", "file"} or raw.startswith("//"):
        raise AdapterSecurityError("remote adapter paths are rejected")
    candidate = Path(raw)
    if candidate.is_absolute():
        raise AdapterSecurityError("absolute adapter paths are rejected")
    if ".." in candidate.parts:
        raise AdapterSecurityError("path traversal is rejected")
    resolved = (trusted_root / candidate).resolve()
    root = trusted_root.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise AdapterSecurityError("adapter path escapes trusted root") from exc
    return resolved


class AdapterRegistry:
    def __init__(self, trusted_root, default_adapter_id=None):
        self.trusted_root = Path(trusted_root)
        self.default_adapter_id = default_adapter_id
        self.loaded = {}
        self.hot_swaps = []

    def load_manifest(self, manifest):
        if isinstance(manifest, (str, Path)):
            manifest_path = _reject_untrusted_path(str(manifest), self.trusted_root)
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        elif isinstance(manifest, dict):
            payload = manifest
        else:
            raise AdapterSecurityError("manifest must be a path or object")
        adapter_id = payload.get("adapter_id")
        if not isinstance(adapter_id, str) or not adapter_id:
            raise AdapterSecurityError("adapter_id is required")
        checksums = payload.get("checksums")
        if not isinstance(checksums, dict) or not checksums:
            raise AdapterSecurityError("checksums are required")
        adapter_root = _reject_untrusted_path(payload.get("path", ""), self.trusted_root)
        if not adapter_root.is_dir():
            raise AdapterSecurityError("adapter path is not a directory")
        verified = {}
        for relative, expected in checksums.items():
            if not isinstance(relative, str) or not isinstance(expected, str) or len(expected) != 64:
                raise AdapterSecurityError("untrusted or missing checksum")
            file_path = _reject_untrusted_path(str(Path(payload["path"]) / relative), self.trusted_root)
            if not file_path.is_file():
                raise AdapterSecurityError("adapter file missing")
            actual = sha256_file(file_path)
            if actual != expected.lower():
                raise AdapterSecurityError("checksum mismatch")
            verified[relative] = actual
        record = {
            "adapter_id": adapter_id,
            "path": str(adapter_root),
            "checksums": verified,
            "checksum": self._manifest_checksum(verified),
            "approval_status": payload.get("approval_status") or "verified",
            "code_execution": False,
        }
        self.loaded[adapter_id] = record
        return record

    def hot_swap(self, manifest, approval):
        if not isinstance(approval, dict) or approval.get("approved") is not True:
            raise AdapterSecurityError("hot-swap requires explicit approval")
        previous_default = self.default_adapter_id
        record = self.load_manifest(manifest)
        if approval.get("adapter_id") not in (None, record["adapter_id"]):
            raise AdapterSecurityError("approval adapter_id mismatch")
        record["approval_status"] = "approved"
        self.hot_swaps.append(record["adapter_id"])
        # Never auto-change the runtime default.
        self.default_adapter_id = previous_default
        return record

    def get(self, adapter_id=None):
        key = adapter_id or self.default_adapter_id
        if key not in self.loaded:
            raise AdapterSecurityError("adapter is not loaded")
        return self.loaded[key]

    def _manifest_checksum(self, checksums):
        material = json.dumps(checksums, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def current_status(self):
        """Read-only snapshot for GET /v1/adapters. Does not change the default."""
        adapter_id = self.default_adapter_id
        record = self.loaded.get(adapter_id) if adapter_id else None
        if record is None and self.loaded:
            adapter_id = next(reversed(self.loaded))
            record = self.loaded[adapter_id]
        if record is None:
            return {
                "adapter_id": adapter_id,
                "checksum": None,
                "approval_status": "unloaded",
                "is_default": True,
            }
        return {
            "adapter_id": record["adapter_id"],
            "checksum": record["checksum"],
            "approval_status": record["approval_status"],
            "is_default": record["adapter_id"] == self.default_adapter_id,
        }
