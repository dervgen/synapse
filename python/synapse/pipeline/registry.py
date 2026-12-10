# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Leaf stage-handler registry for ``synapse.pipeline`` (breaks bundle_worker <-> stages SCC)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from synapse.pipeline.manifest import BundleManifest

_STAGE_HANDLERS: dict[str, Callable[..., dict[str, Any]]] = {}


def register_stage(
    name: str,
) -> Callable[
    [Callable[..., dict[str, Any]]],
    Callable[..., dict[str, Any]],
]:
    """Decorator that registers a stage handler function in ``_STAGE_HANDLERS``."""

    def _decorator(
        fn: Callable[..., dict[str, Any]],
    ) -> Callable[..., dict[str, Any]]:
        if name in _STAGE_HANDLERS and _STAGE_HANDLERS[name] is not fn:
            existing = _STAGE_HANDLERS[name]
            raise RuntimeError(
                f"Duplicate stage registration: '{name}' is already "
                f"registered to {existing.__module__}.{existing.__qualname__}; "
                f"cannot re-register to {fn.__module__}.{fn.__qualname__}."
            )
        _STAGE_HANDLERS[name] = fn
        return fn

    return _decorator


__all__ = [
    "_STAGE_HANDLERS",
    "BundleManifest",
    "register_stage",
]
