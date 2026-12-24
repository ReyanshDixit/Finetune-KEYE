"""Checksum-verified adapter registry. No remote code execution."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from urllib.parse import urlparse

LOGGER = logging.getLogger("services.orchestrator.adapters")
APPROVED_STATUS = "approved"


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


def _first_text(payload, keys):
    for key in keys:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _normalize_checksum_map(payload):
    checksums = payload.get("checksums")
    if isinstance(checksums, dict) and checksums:
        return dict(checksums)
    files = payload.get("files")
    if isinstance(files, dict) and files:
        normalized = {}
        for relative, expected in files.items():
            if isinstance(expected, dict):
                normalized[relative] = expected.get("sha256")
            else:
                normalized[relative] = expected
        return normalized
    if isinstance(files, list) and files:
        normalized = {}
        for item in files:
            if not isinstance(item, dict):
                raise AdapterSecurityError("adapter manifest entry malformed")
            relative = item.get("path")
            expected = item.get("sha256") or item.get("checksum")
            if not isinstance(relative, str) or not relative:
                raise AdapterSecurityError("adapter manifest entry missing path or sha256")
            normalized[relative] = expected
        return normalized
    return None


def load_promotion_manifest(path, trusted_root=None):
    """Read a release-gate promotion manifest from disk.

    The eval release gate currently writes a decision object with
    ``decision``, ``promotion_mode``, and ``adapter_manifest``. It does not
    emit ``approval_status: "approved"``. This loader accepts that decision
    object, the runtime adapter manifest, and the gate adapter-manifest
    ``files`` map. Missing files and malformed JSON fail closed.
    """
    if path is None or (isinstance(path, str) and not str(path).strip()):
        raise AdapterSecurityError("promotion manifest path is required")
    manifest_path = Path(path)
    if trusted_root is not None and not manifest_path.is_absolute():
        manifest_path = _reject_untrusted_path(str(path), Path(trusted_root))
    if not manifest_path.is_file():
        raise AdapterSecurityError("promotion manifest missing")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise AdapterSecurityError("promotion manifest malformed") from exc
    if not isinstance(payload, dict):
        raise AdapterSecurityError("promotion manifest malformed")
    payload = dict(payload)
    payload["_manifest_path"] = str(manifest_path)
    return payload


class AdapterRegistry:
    def __init__(self, trusted_root, default_adapter_id=None, logger=None):
        self.trusted_root = Path(trusted_root)
        self.default_adapter_id = default_adapter_id
        self.active_adapter_id = default_adapter_id
        self.loaded = {}
        self.hot_swaps = []
        self.logger = logger or LOGGER
        self.last_refusal = None

    def load_manifest(self, manifest):
        payload = self._read_manifest_payload(manifest)
        adapter_id = payload.get("adapter_id")
        if not isinstance(adapter_id, str) or not adapter_id:
            raise AdapterSecurityError("adapter_id is required")
        checksums = payload.get("checksums")
        if not isinstance(checksums, dict) or not checksums:
            raise AdapterSecurityError("checksums are required")
        adapter_root = _reject_untrusted_path(payload.get("path", ""), self.trusted_root)
        if not adapter_root.is_dir():
            raise AdapterSecurityError("adapter path is not a directory")
        verified = self._verify_checksums(payload.get("path", ""), checksums)
        record = {
            "adapter_id": adapter_id,
            "path": str(adapter_root),
            "checksums": verified,
            "checksum": self._manifest_checksum(verified),
            "approval_status": payload.get("approval_status") or "verified",
            "code_execution": False,
        }
        self.loaded[adapter_id] = record
        if self.active_adapter_id is None:
            self.active_adapter_id = adapter_id
        return record

    def hot_swap(self, manifest, approval):
        if not isinstance(approval, dict) or approval.get("approved") is not True:
            raise AdapterSecurityError("hot-swap requires explicit approval")
        previous_default = self.default_adapter_id
        previous_active = self.active_adapter_id
        record = self.load_manifest(manifest)
        if approval.get("adapter_id") not in (None, record["adapter_id"]):
            self.active_adapter_id = previous_active
            raise AdapterSecurityError("approval adapter_id mismatch")
        record["approval_status"] = "approved"
        self.hot_swaps.append(record["adapter_id"])
        self.active_adapter_id = record["adapter_id"]
        # Never auto-change the runtime default.
        self.default_adapter_id = previous_default
        return record

    def load_promotion_manifest(self, path):
        return load_promotion_manifest(path, trusted_root=self.trusted_root)

    def apply_promotion_manifest(self, path):
        """Apply an approved promotion manifest without changing the default."""
        return self.hot_swap_from_manifest(path)

    def hot_swap_from_manifest(self, path):
        previous_default = self.default_adapter_id
        previous_active = self.active_adapter_id
        previous_loaded = dict(self.loaded)
        try:
            payload = self._promotion_payload(path)
            self._assert_promotion_approved(payload)
            normalized = self._normalize_promotion_payload(payload)
            self._assert_artifact_checksum(normalized)
            record = self.load_manifest(normalized)
            record["approval_status"] = APPROVED_STATUS
            self.hot_swaps.append(record["adapter_id"])
            self.active_adapter_id = record["adapter_id"]
            self.default_adapter_id = previous_default
            self.last_refusal = None
            self.logger.info(
                "adapter_promotion_applied %s",
                json.dumps(
                    {
                        "adapter_id": record["adapter_id"],
                        "checksum": record["checksum"],
                        "approval_status": APPROVED_STATUS,
                        "default_adapter_id": self.default_adapter_id,
                    },
                    sort_keys=True,
                ),
            )
            return record
        except AdapterSecurityError as exc:
            self.loaded = previous_loaded
            self.active_adapter_id = previous_active
            self.default_adapter_id = previous_default
            reason = str(exc)
            self.last_refusal = {
                "reason": reason,
                "kept_adapter_id": previous_active or previous_default,
                "default_adapter_id": previous_default,
            }
            self.logger.info(
                "adapter_promotion_refused %s",
                json.dumps(self.last_refusal, sort_keys=True),
            )
            raise

    def get(self, adapter_id=None):
        key = adapter_id or self.default_adapter_id
        if key not in self.loaded:
            raise AdapterSecurityError("adapter is not loaded")
        return self.loaded[key]

    def _read_manifest_payload(self, manifest):
        if isinstance(manifest, (str, Path)):
            manifest_path = _reject_untrusted_path(str(manifest), self.trusted_root)
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        elif isinstance(manifest, dict):
            payload = dict(manifest)
        else:
            raise AdapterSecurityError("manifest must be a path or object")
        if not isinstance(payload, dict):
            raise AdapterSecurityError("manifest must be a path or object")
        return payload

    def _verify_checksums(self, adapter_path, checksums):
        verified = {}
        for relative, expected in checksums.items():
            if not isinstance(relative, str) or not isinstance(expected, str) or len(expected) != 64:
                raise AdapterSecurityError("untrusted or missing checksum")
            file_path = _reject_untrusted_path(str(Path(adapter_path) / relative), self.trusted_root)
            if not file_path.is_file():
                raise AdapterSecurityError("adapter file missing")
            actual = sha256_file(file_path)
            if actual != expected.lower():
                raise AdapterSecurityError("checksum mismatch")
            verified[relative] = actual
        return verified

    def _promotion_payload(self, path):
        if isinstance(path, dict):
            return dict(path)
        try:
            return self.load_promotion_manifest(path)
        except AdapterSecurityError:
            raise
        except (OSError, TypeError, ValueError) as exc:
            raise AdapterSecurityError("promotion manifest malformed") from exc

    def _assert_promotion_approved(self, payload):
        status = _first_text(payload, ("approval_status", "status"))
        if status is None:
            raise AdapterSecurityError("approval status is missing")
        if status != APPROVED_STATUS:
            raise AdapterSecurityError("approval status is not approved")
        decision = payload.get("decision")
        if isinstance(decision, str) and decision.strip() and decision.strip().lower() != "pass":
            raise AdapterSecurityError("release gate decision is not pass")
        if payload.get("release_gate_passed") is False:
            raise AdapterSecurityError("release_gate_passed is false")

    def _normalize_promotion_payload(self, payload):
        nested = payload.get("adapter")
        source = dict(payload)
        if isinstance(nested, dict):
            for key, value in nested.items():
                source.setdefault(key, value)
        adapter_id = _first_text(source, ("adapter_id", "adapter"))
        if adapter_id is None and isinstance(payload.get("adapter_revision"), str):
            adapter_id = payload.get("adapter_revision").strip() or None
        artifact_path = _first_text(source, ("path", "artifact_path"))
        checksums = _normalize_checksum_map(source)
        if adapter_id is None:
            raise AdapterSecurityError("adapter_id is required")
        if artifact_path is None:
            # Gate adapter manifests store files relative to the manifest parent.
            manifest_path = payload.get("_manifest_path")
            if manifest_path and checksums:
                parent = Path(manifest_path).resolve().parent
                try:
                    relative_parent = parent.relative_to(self.trusted_root.resolve())
                except ValueError as exc:
                    raise AdapterSecurityError("adapter path is required") from exc
                artifact_path = str(relative_parent) if str(relative_parent) != "." else ""
            if not artifact_path:
                raise AdapterSecurityError("adapter path is required")
        if not checksums:
            artifact_digest = _first_text(source, ("sha256", "checksum"))
            if artifact_digest is None:
                raise AdapterSecurityError("checksums are required")
            adapter_root = _reject_untrusted_path(artifact_path, self.trusted_root)
            checksums = self._directory_checksums(adapter_root, artifact_path)
        normalized = {
            "adapter_id": adapter_id,
            "path": artifact_path,
            "checksums": checksums,
            "approval_status": APPROVED_STATUS,
        }
        digest = _first_text(source, ("sha256", "checksum"))
        if digest:
            normalized["sha256"] = digest.lower()
        return normalized

    def _directory_checksums(self, adapter_root, artifact_path):
        if adapter_root.is_file():
            return {Path(artifact_path).name: sha256_file(adapter_root)}
        if not adapter_root.is_dir():
            raise AdapterSecurityError("adapter path is not a directory")
        checksums = {}
        for file_path in sorted(adapter_root.rglob("*")):
            if file_path.is_file():
                relative = str(file_path.relative_to(adapter_root))
                checksums[relative] = sha256_file(file_path)
        if not checksums:
            raise AdapterSecurityError("checksums are required")
        return checksums

    def _assert_artifact_checksum(self, payload):
        expected = payload.get("sha256")
        if not expected:
            return
        if not isinstance(expected, str) or len(expected) != 64:
            raise AdapterSecurityError("untrusted or missing checksum")
        adapter_path = payload.get("path", "")
        adapter_root = _reject_untrusted_path(adapter_path, self.trusted_root)
        weights = adapter_root / "adapter_model.safetensors" if adapter_root.is_dir() else adapter_root
        if weights.is_file():
            actual = sha256_file(weights)
        elif adapter_root.is_dir():
            actual = self._manifest_checksum(payload.get("checksums") or {})
        else:
            raise AdapterSecurityError("adapter file missing")
        if actual != expected.lower():
            # Also accept the registry checksum of the verified file map.
            mapped = self._manifest_checksum(payload.get("checksums") or {})
            if mapped != expected.lower():
                raise AdapterSecurityError("checksum mismatch")

    def _manifest_checksum(self, checksums):
        material = json.dumps(checksums, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def current_status(self):
        """Read-only snapshot for GET /v1/adapters. Does not change the default."""
        adapter_id = self.active_adapter_id or self.default_adapter_id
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
