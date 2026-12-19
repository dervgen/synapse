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
            if not getattr(existing, "_is_lazy_stage_proxy", False):
                raise RuntimeError(
                    f"Duplicate stage registration: '{name}' is already "
                    f"registered to {existing.__module__}.{existing.__qualname__}; "
                    f"cannot re-register to {fn.__module__}.{fn.__qualname__}."
                )
        _STAGE_HANDLERS[name] = fn
        return fn

    return _decorator


def register_lazy_stage(
    name: str,
    loader: Callable[[], Callable[..., dict[str, Any]]],
) -> Callable[..., dict[str, Any]]:
    """Register a lazy Topic 08 stage proxy that calls *loader* only on execution."""
    if name in _STAGE_HANDLERS:
        return _STAGE_HANDLERS[name]

    def _lazy_proxy(*args: Any, **kwargs: Any) -> dict[str, Any]:
        target = loader()
        _STAGE_HANDLERS[name] = target
        return target(*args, **kwargs)

    _lazy_proxy.__name__ = f"lazy_{name}"
    _lazy_proxy.__qualname__ = f"synapse.pipeline.stages.lazy_{name}"
    _lazy_proxy._is_lazy_stage_proxy = True  # type: ignore[attr-defined]
    _STAGE_HANDLERS[name] = _lazy_proxy
    return _lazy_proxy


__all__ = [
    "_STAGE_HANDLERS",
    "BundleManifest",
    "register_lazy_stage",
    "register_stage",
]
