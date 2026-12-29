"""Preserve the exact role used by historical datasets and their checksum gates."""
import hashlib
from pathlib import Path

PROMPT_VERSION = "keye-mentor-v1"
SYSTEM_PROMPT = (Path(__file__).parent / "prompts/legacy_snapshot_v1.md").read_text(encoding="utf-8").strip()
if hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest() != "5fc2cf4ed462723480252e55bdaf73fe8a01dec1a73d99aedee6f76bc040090a":
    raise ValueError("Historical dataset prompt checksum mismatch")
