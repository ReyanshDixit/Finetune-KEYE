"""Runtime orchestrator: routing, adapters, ledger, safety, fake-model mode."""
from __future__ import annotations

import sys
from pathlib import Path

_PACKAGES = Path(__file__).resolve().parents[2] / "packages"
if str(_PACKAGES) not in sys.path:
    sys.path.insert(0, str(_PACKAGES))

from .runtime import Runtime, RuntimeResult
from .stream import InternalStreamEvent

__all__ = ["InternalStreamEvent", "Runtime", "RuntimeResult"]
