"""Tier-0 lazy bridge to optional upstream ``caelum-core`` diagnostics & OCIO.

All imports of ``caelum`` / ``caelum.metrics`` / ``caelum.color`` happen
lazily inside functions to keep ``import synapse`` free of heavy native or
color-management dependencies. Never imports from higher Synapse tiers.
"""

from __future__ import annotations

import importlib
import struct
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np

from synapse.bridge.aether_bridge import get_aether_metrics
from synapse.errors import BackendUnavailableError

__all__ = [
    "FGPPBatchSession",
    "apply_ocio_transform",
    "clear_caelum_caches",
    "compute_outlier_clipped_relmse",
    "decompose_noise_and_bias",
    "detect_fireflies",
    "get_ocio_processor",
    "has_caelum",
    "has_caelum_metrics",
    "has_caelum_ocio",
    "has_firefly_detector",
    "native_caelum_cryptomatte_hash_u32",
]

_CAELUM_LOCK = threading.RLock()
_OCIO_PROCESSOR_CACHE: dict[str | None, Any] = {}
_CAELUM_CRYPTO_PROBED = False


def clear_caelum_caches() -> None:
    """Clear cached ``OcioProcessor`` instances and native probes (for test isolation)."""
    global _CAELUM_CRYPTO_PROBED
    with _CAELUM_LOCK:
        _OCIO_PROCESSOR_CACHE.clear()
        _CAELUM_CRYPTO_PROBED = False


def _extract_caelum_crypto_hash(caelum_native: object, name: str) -> int | None:
    """Extract uint32 Cryptomatte hash from ``caelum._native`` integrators if compiled."""
    try:
        get_be = getattr(caelum_native, "get_backend", None)
        native_ext = getattr(caelum_native, "_native", object())
        be = get_be() if (callable(get_be) and native_ext is not None) else None
        integrators = getattr(be, "integrators", None) if be is not None else None
        fn = (
            getattr(integrators, "cryptomatte_name_hash", None) if integrators is not None else None
        )
        if callable(fn):
            f_id = float(fn(name))
            return int(struct.unpack("<I", struct.pack("<f", f_id))[0])
    except Exception:
        pass
    return None


def native_caelum_cryptomatte_hash_u32(name: str) -> int | None:
    """Return uint32 Cryptomatte hash from optional ``caelum._native`` (encapsulated in bridge)."""
    global _CAELUM_CRYPTO_PROBED
    caelum_native = sys.modules.get("caelum._native")
    if caelum_native is not None:
        res = _extract_caelum_crypto_hash(caelum_native, name)
        if res is not None:
            return res
    with _CAELUM_LOCK:
        if not _CAELUM_CRYPTO_PROBED:
            _CAELUM_CRYPTO_PROBED = True
            try:
                caelum_nat = importlib.import_module("caelum._native")
                return _extract_caelum_crypto_hash(caelum_nat, name)
            except Exception:
                pass
    return None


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


def get_ocio_processor(
    *,
    config_path: str | None = None,
    strict: bool = False,
) -> Any | None:
    """Return a cached thread-safe ``caelum.color.OcioProcessor`` instance (or None)."""
    cache_key = str(Path(config_path).resolve()) if config_path else None
    with _CAELUM_LOCK:
        if cache_key in _OCIO_PROCESSOR_CACHE:
            return _OCIO_PROCESSOR_CACHE[cache_key]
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
            _OCIO_PROCESSOR_CACHE[cache_key] = proc
            return proc
        except BackendUnavailableError:
            raise
        except Exception as exc:
            if strict:
                raise BackendUnavailableError(
                    f"OCIO processor initialization failed: {exc}",
                    agent_fix_hint="Verify OpenColorIO config path and installation.",
                ) from exc
            return None


def apply_ocio_transform(
    image: np.ndarray,
    src: str,
    dst: str,
    *,
    config_path: str | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Apply an OpenColorIO color space transform via cached ``caelum.color.OcioProcessor``."""
    proc = get_ocio_processor(config_path=config_path, strict=strict)
    if proc is None:
        return None
    try:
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


class FGPPBatchSession:
    """Reusable batch session encapsulating Caelum OCIO + MC diagnostics lifecycle."""

    def __init__(self, *, ocio_config_path: str | None = None, strict: bool = False) -> None:
        self.ocio_config_path = ocio_config_path
        self.strict = bool(strict)
        self._ocio_proc: Any | None = None
        self._active = False

    def __enter__(self) -> FGPPBatchSession:
        self._active = True
        self._ocio_proc = get_ocio_processor(
            config_path=self.ocio_config_path,
            strict=self.strict,
        )
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self._active = False
        self._ocio_proc = None

    def apply_ocio(self, image: np.ndarray, src: str, dst: str) -> np.ndarray | None:
        """Transform ``image`` using the session's cached ``OcioProcessor``."""
        if self._ocio_proc is not None:
            arr = np.ascontiguousarray(image, dtype=np.float32)
            return np.asarray(self._ocio_proc.transform(arr, src, dst), dtype=np.float32)
        return apply_ocio_transform(
            image,
            src,
            dst,
            config_path=self.ocio_config_path,
            strict=self.strict,
        )

    def detect_fireflies(
        self,
        image: np.ndarray,
        *,
        threshold_sigma: float = 5.0,
        local_ratio_threshold: float = 10.0,
    ) -> dict[str, Any] | None:
        return detect_fireflies(
            image,
            threshold_sigma=threshold_sigma,
            local_ratio_threshold=local_ratio_threshold,
        )

    def decompose_noise_and_bias(
        self,
        reference: np.ndarray | str | Path,
        test: np.ndarray | str | Path,
        *,
        sigma: float = 2.5,
    ) -> dict[str, Any] | None:
        return decompose_noise_and_bias(reference, test, sigma=sigma)

    def compute_outlier_clipped_relmse(
        self,
        reference: np.ndarray | str | Path,
        test: np.ndarray | str | Path,
        *,
        epsilon: float = 0.01,
        clip_quantile: float = 0.999,
        emitter_threshold: float = 5.0,
    ) -> dict[str, float] | None:
        return compute_outlier_clipped_relmse(
            reference,
            test,
            epsilon=epsilon,
            clip_quantile=clip_quantile,
            emitter_threshold=emitter_threshold,
        )
