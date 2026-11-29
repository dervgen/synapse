"""Tier-0 lazy bridge to optional upstream ``caelum-core`` diagnostics & OCIO.

All imports of ``caelum`` / ``caelum.metrics`` / ``caelum.color`` happen
lazily inside functions to keep ``import synapse`` free of heavy native or
color-management dependencies. Never imports from higher Synapse tiers.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import numpy as np

from synapse.bridge.aether_bridge import get_aether_metrics
from synapse.errors import BackendUnavailableError

__all__ = [
    "apply_ocio_transform",
    "compute_outlier_clipped_relmse",
    "decompose_noise_and_bias",
    "detect_fireflies",
    "has_caelum",
    "has_caelum_metrics",
    "has_caelum_ocio",
    "has_firefly_detector",
]


def has_caelum() -> bool:
    """Return ``True`` iff ``caelum`` and its native ``_caelum_core`` backend are available."""
    try:
        importlib.import_module("caelum")
        native_mod = importlib.import_module("caelum._native")
        get_backend = getattr(native_mod, "get_backend", None)
        if not callable(get_backend):
            return False
        return get_backend() is not None
    except Exception:
        return False


def has_caelum_metrics() -> bool:
    """Return ``True`` iff ``caelum.metrics`` C++ diagnostics (``_caelum_core.metrics``) work."""
    if has_caelum():
        return True
    try:
        cm = importlib.import_module("caelum.metrics")
        diag = getattr(cm, "_caelum_diag", None)
        return diag is not None
    except Exception:
        return False


def has_firefly_detector() -> bool:
    """Return ``True`` iff an active backend provides ``detect_fireflies``.

    Checks Layer-0 ``aether_metrics`` first, then optional ``caelum.metrics``.
    Note that ``caelum.metrics`` exposes ``decompose_noise_and_bias`` and
    ``compute_outlier_clipped_relmse`` even when ``detect_fireflies`` is absent,
    so callers must probe :func:`has_firefly_detector` independently of
    :func:`has_caelum_metrics`.
    """
    am = get_aether_metrics()
    if am is not None and callable(getattr(am, "detect_fireflies", None)):
        return True
    try:
        cm = importlib.import_module("caelum.metrics")
        return callable(getattr(cm, "detect_fireflies", None))
    except Exception:
        return False


def has_caelum_ocio() -> bool:
    """Return ``True`` iff ``caelum.color.OcioProcessor`` reports OCIO availability."""
    try:
        ocio_mod = importlib.import_module("caelum.color.ocio_processor")
        proc_cls = getattr(ocio_mod, "OcioProcessor", None)
        if proc_cls is None or not callable(getattr(proc_cls, "is_available", None)):
            return False
        return bool(proc_cls.is_available())
    except Exception:
        return False


def detect_fireflies(
    image: np.ndarray,
    *,
    threshold_sigma: float = 5.0,
    local_ratio_threshold: float = 10.0,
) -> dict[str, Any] | None:
    """Detect Monte Carlo firefly outliers via ``aether_metrics`` or ``caelum.metrics``."""
    arr = np.ascontiguousarray(image, dtype=np.float32)
    am = get_aether_metrics()
    if am is not None and callable(getattr(am, "detect_fireflies", None)):
        res = am.detect_fireflies(arr, float(threshold_sigma), float(local_ratio_threshold))
        return dict(res)
    try:
        cm = importlib.import_module("caelum.metrics")
        fn = getattr(cm, "detect_fireflies", None)
        if callable(fn):
            res = fn(arr, float(threshold_sigma), float(local_ratio_threshold))
            return dict(res)
    except Exception:
        pass
    return None


def decompose_noise_and_bias(
    reference: np.ndarray | str | Path,
    test: np.ndarray | str | Path,
    *,
    sigma: float = 2.5,
) -> dict[str, Any] | None:
    """Delegate MC noise/bias decomposition to ``caelum.metrics.decompose_noise_and_bias``."""
    try:
        cm = importlib.import_module("caelum.metrics")
        fn = getattr(cm, "decompose_noise_and_bias", None)
        if callable(fn):
            res = fn(reference, test, sigma=float(sigma))
            return dict(res)
    except Exception:
        pass
    return None


def compute_outlier_clipped_relmse(
    reference: np.ndarray | str | Path,
    test: np.ndarray | str | Path,
    *,
    epsilon: float = 0.01,
    clip_quantile: float = 0.999,
    emitter_threshold: float = 5.0,
) -> dict[str, float] | None:
    """Delegate outlier-clipped RelMSE to ``caelum.metrics.compute_outlier_clipped_relmse``."""
    try:
        cm = importlib.import_module("caelum.metrics")
        fn = getattr(cm, "compute_outlier_clipped_relmse", None)
        if callable(fn):
            res = fn(
                reference,
                test,
                epsilon=float(epsilon),
                clip_quantile=float(clip_quantile),
                emitter_threshold=float(emitter_threshold),
            )
            return {str(k): float(v) for k, v in dict(res).items()}
    except Exception:
        pass
    return None


def apply_ocio_transform(
    image: np.ndarray,
    src: str,
    dst: str,
    *,
    config_path: str | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Apply an OpenColorIO color space transform via ``caelum.color.OcioProcessor``."""
    try:
        ocio_mod = importlib.import_module("caelum.color.ocio_processor")
        proc_cls = getattr(ocio_mod, "OcioProcessor", None)
        if proc_cls is None or not bool(proc_cls.is_available()):
            if strict:
                raise BackendUnavailableError(
                    "caelum.color.OcioProcessor is unavailable (PyOpenColorIO not installed).",
                    agent_fix_hint="Install OpenColorIO (`pip install opencolorio`) or run without OCIO.",
                )
            return None
        proc = proc_cls(config_path=config_path)
        arr = np.ascontiguousarray(image, dtype=np.float32)
        out = proc.transform(arr, src, dst)
        return np.asarray(out, dtype=np.float32)
    except BackendUnavailableError:
        raise
    except Exception as exc:
        if strict:
            raise BackendUnavailableError(
                f"OCIO transform '{src}' -> '{dst}' failed: {exc}",
                agent_fix_hint="Verify OpenColorIO config and source/destination space names.",
            ) from exc
        return None
