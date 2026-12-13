"""Per-session model adapter interface.

Adapters must only inspect frames received so far. No adapter is enabled by
default: an untrained model must never masquerade as a translator.
"""
from __future__ import annotations

import importlib
import os
from typing import Any, Protocol


class TranslationAdapter(Protocol):
    def push(self, frame: dict[str, Any]) -> str | None: ...
    def finish(self) -> str | None: ...


class UnavailableAdapter:
    available = False

    def push(self, frame: dict[str, Any]) -> None:
        return None

    def finish(self) -> None:
        return None


def create_adapter() -> TranslationAdapter:
    """Load a trusted local factory named by CONDUCTOR_ADAPTER=module:factory.

    Each WebSocket gets its own instance, isolating streaming state. Factories
    should load only validated, explicitly selected checkpoints.
    """
    path = os.environ.get("CONDUCTOR_ADAPTER", "").strip()
    if not path:
        return UnavailableAdapter()
    module, separator, factory_name = path.partition(":")
    if not separator or not module or not factory_name:
        raise ValueError("CONDUCTOR_ADAPTER must be module:factory")
    adapter = getattr(importlib.import_module(module), factory_name)()
    if not callable(getattr(adapter, "push", None)) or not callable(getattr(adapter, "finish", None)):
        raise TypeError("Adapter must implement push(frame) and finish()")
    return adapter
