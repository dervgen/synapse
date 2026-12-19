# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Lazy built-in adapter registration helpers for ``synapse.adapters`` (PR-M105-05).

Keeping built-in video-adapter imports inside :func:`ensure_builtin_adapters_registered`
prevents importing 3D-only modules (such as ``SceneLayerNb3Bridge`` and
``NanoBanana3Adapter``) from eagerly loading the legacy video stack
(``wan``, ``vace``, ``cloud``, ``scheduler``, ``spatial_memory``, ``lora``, ``mock``).
"""

from __future__ import annotations

from typing import Any

from synapse.adapters.base import (
    VideoModelAdapter,
)
from synapse.adapters.base import (
    create_adapter as _base_create_adapter,
)
from synapse.adapters.base import (
    list_adapters as _base_list_adapters,
)

_BUILTINS_LOADED = False


def ensure_builtin_adapters_registered() -> None:
    """Import built-in video adapter modules once so their decorators register."""
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    # Explicit static submodule imports keep import_dag_guard cycle-free without dynamic importlib.
    import synapse.adapters.cloud as _cloud  # noqa: F401
    import synapse.adapters.mock as _mock  # noqa: F401
    import synapse.adapters.vace as _vace  # noqa: F401
    import synapse.adapters.wan as _wan  # noqa: F401

    _BUILTINS_LOADED = True


def create_adapter(name: str, **kwargs: Any) -> VideoModelAdapter:
    """Lazily register built-in video adapters, then instantiate *name*."""
    ensure_builtin_adapters_registered()
    return _base_create_adapter(name, **kwargs)


def list_adapters() -> list[str]:
    """Lazily register built-in video adapters, then return sorted adapter IDs."""
    ensure_builtin_adapters_registered()
    return _base_list_adapters()


__all__ = [
    "create_adapter",
    "ensure_builtin_adapters_registered",
    "list_adapters",
]
