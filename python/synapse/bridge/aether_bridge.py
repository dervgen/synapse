"""Bridge to @aether//metrics, @aether//color, and @aether//geo native C++20 acceleration.

Provides turnkey auto-detection for upstream Aether computational kernels:
1. Imports via ``aether_py`` umbrella or installed ``aether_*`` modules (optional ``AETHER_ROOT`` override).
2. Wraps SIMD-accelerated image quality metrics (PSNR, masked PSNR, SSIM, CIEDE2000, FLIP).
3. Wraps high-performance color space conversions and tone mapping.
"""

from __future__ import annotations

import importlib
import logging
import math
import os
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np

# Upstream aether extension probe & lazy loader

_aether_asset_ir_mod: Any = None
_ASSET_IR_PROBED = False
_aether_geo_mod: Any = None
_GEO_PROBED = False
_aether_animation_mod: Any = None
_ANIM_PROBED = False
_aether_compress_mod: Any = None
_COMPRESS_PROBED = False
_aether_metrics_mod: Any = None
_aether_color_mod: Any = None
_PROBED = False
_CACHE_GENERATION: int = 0
_BRIDGE_LOCK = threading.RLock()


def get_aether_cache_generation() -> int:
    """Return monotonically increasing generation counter bumped by ``reset_aether_cache()``."""
    with _BRIDGE_LOCK:
        return _CACHE_GENERATION


def reset_aether_cache() -> None:
    """Reset cached native module probes (thread-safe, for test isolation)."""
    global _ASSET_IR_PROBED, _aether_asset_ir_mod
    global _GEO_PROBED, _aether_geo_mod
    global _ANIM_PROBED, _aether_animation_mod
    global _COMPRESS_PROBED, _aether_compress_mod
    global _PROBED, _aether_metrics_mod, _aether_color_mod
    global _CACHE_GENERATION
    with _BRIDGE_LOCK:
        _ASSET_IR_PROBED = False
        _aether_asset_ir_mod = None
        _GEO_PROBED = False
        _aether_geo_mod = None
        _ANIM_PROBED = False
        _aether_animation_mod = None
        _COMPRESS_PROBED = False
        _aether_compress_mod = None
        _PROBED = False
        _aether_metrics_mod = None
        _aether_color_mod = None
        _CACHE_GENERATION += 1


_AETHER_PY_SUBMODULES: dict[str, str] = {
    "aether_asset_ir": "asset_ir",
    "aether_geo": "geo",
    "aether_metrics": "metrics",
    "aether_spectra": "spectra",
    "aether_scene": "scene",
    "aether_animation": "animation",
    "aether_compress": "compress",
}


def _candidate_aether_python_dirs() -> list[Path]:
    """Return candidate directories from explicit ``AETHER_ROOT`` override only."""
    dirs: list[Path] = []
    if "AETHER_ROOT" in os.environ:
        cand_root = Path(os.environ["AETHER_ROOT"]).resolve()
        for sub in ("bazel-bin/python", "python"):
            cand = cand_root / sub
            if cand.is_dir() and cand not in dirs:
                dirs.append(cand)
    return dirs


def _has_extension(directory: Path, stem: str) -> bool:
    """Return True if *directory* contains a built shared library for *stem*."""
    return (
        (directory / f"{stem}.so").is_file()
        or (directory / f"{stem}.pyd").is_file()
        or any(directory.glob(f"{stem}.cpython-*.so"))
        or any(directory.glob(f"{stem}.cp*-*.pyd"))
    )


def _import_aether_extension(stem: str) -> Any:
    """Locate and import a compiled aether Python extension module."""
    if stem in sys.modules:
        return sys.modules[stem]
    sub_attr = _AETHER_PY_SUBMODULES.get(stem)
    if sub_attr is not None:
        try:
            aether_py = importlib.import_module("aether_py")
            mod = getattr(aether_py, sub_attr, None)
            if mod is not None:
                return mod
        except Exception as exc:
            logging.getLogger(__name__).debug("aether_py.%s probe failed: %s", stem, exc)
    try:
        return importlib.import_module(stem)  # dag-guard: external-only
    except ImportError:
        pass
    for cand in _candidate_aether_python_dirs():
        if _has_extension(cand, stem):
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            try:
                return importlib.import_module(stem)  # dag-guard: external-only
            except ImportError:
                pass
    return None


def _find_and_import_aether_metrics() -> Any:
    """Locate and import the aether_metrics extension module (thread-safe)."""
    global _PROBED, _aether_metrics_mod, _aether_color_mod
    with _BRIDGE_LOCK:
        if _PROBED:
            return _aether_metrics_mod

        _PROBED = True
        _aether_metrics_mod = _import_aether_extension("aether_metrics")
        if _aether_metrics_mod is not None:
            _aether_color_mod = getattr(_aether_metrics_mod, "color", None)
        return _aether_metrics_mod


def get_aether_asset_ir() -> Any:
    """Return the loaded aether_asset_ir extension module or None (thread-safe cache)."""
    global _ASSET_IR_PROBED, _aether_asset_ir_mod
    if "aether_asset_ir" in sys.modules:
        return sys.modules["aether_asset_ir"]
    with _BRIDGE_LOCK:
        if _ASSET_IR_PROBED:
            return _aether_asset_ir_mod
        _ASSET_IR_PROBED = True
        _aether_asset_ir_mod = _import_aether_extension("aether_asset_ir")
        return _aether_asset_ir_mod


def has_aether_asset_ir() -> bool:
    """Return True if the aether_asset_ir native module is accessible."""
    return get_aether_asset_ir() is not None


def require_aether_asset_ir() -> Any:
    """Return the loaded aether_asset_ir module or raise BackendUnavailableError."""
    mod = get_aether_asset_ir()
    if mod is None:
        from synapse.errors import BackendUnavailableError

        raise BackendUnavailableError(
            "aether_asset_ir C++20 extension is not available",
            agent_fix_hint=(
                "Install aether-py>=0.9.1 or run: "
                "python scripts/build_native.py --backend=bazel --all-extensions"
            ),
        )
    return mod


def get_aether_geo() -> Any:
    """Return the loaded aether_geo extension module or None (thread-safe cache)."""
    global _GEO_PROBED, _aether_geo_mod
    if "aether_geo" in sys.modules:
        return sys.modules["aether_geo"]
    with _BRIDGE_LOCK:
        if _GEO_PROBED:
            return _aether_geo_mod
        _GEO_PROBED = True
        _aether_geo_mod = _import_aether_extension("aether_geo")
        return _aether_geo_mod


def has_aether_geo() -> bool:
    """Return True if the aether_geo native module is accessible."""
    return get_aether_geo() is not None


def require_aether_geo() -> Any:
    """Return the loaded aether_geo module or raise BackendUnavailableError."""
    mod = get_aether_geo()
    if mod is None:
        from synapse.errors import BackendUnavailableError

        raise BackendUnavailableError(
            "aether_geo C++20 extension is not available",
            agent_fix_hint="Install aether_geo or run: python scripts/build_native.py",
        )
    return mod


def get_aether_animation() -> Any:
    """Return the loaded ``aether_animation`` extension module or None (thread-safe cache)."""
    global _ANIM_PROBED, _aether_animation_mod
    if "aether_animation" in sys.modules:
        return sys.modules["aether_animation"]
    with _BRIDGE_LOCK:
        if _ANIM_PROBED:
            return _aether_animation_mod
        _ANIM_PROBED = True
        _aether_animation_mod = _import_aether_extension("aether_animation")
        return _aether_animation_mod


def has_aether_animation() -> bool:
    """Return True if the ``aether_animation`` native IK module is accessible."""
    return get_aether_animation() is not None


def require_aether_animation() -> Any:
    """Return the loaded ``aether_animation`` module or raise ``BackendUnavailableError``."""
    mod = get_aether_animation()
    if mod is None:
        from synapse.errors import BackendUnavailableError

        raise BackendUnavailableError(
            "aether_animation C++20 extension is not available",
            agent_fix_hint=(
                "Install aether-py>=0.9.1 or run: "
                "python scripts/build_native.py --backend=bazel --all-extensions"
            ),
        )
    return mod


def get_aether_compress() -> Any:
    """Return the loaded ``aether_compress`` (Draco) extension module or None (thread-safe cache)."""
    global _COMPRESS_PROBED, _aether_compress_mod
    if "aether_compress" in sys.modules:
        return sys.modules["aether_compress"]
    with _BRIDGE_LOCK:
        if _COMPRESS_PROBED:
            return _aether_compress_mod
        _COMPRESS_PROBED = True
        _aether_compress_mod = _import_aether_extension("aether_compress")
        return _aether_compress_mod


def has_aether_compress() -> bool:
    """Return True if the ``aether_compress`` Draco module is accessible."""
    return get_aether_compress() is not None


def require_aether_compress() -> Any:
    """Return the loaded ``aether_compress`` module or raise ``BackendUnavailableError``."""
    mod = get_aether_compress()
    if mod is None:
        from synapse.errors import BackendUnavailableError

        raise BackendUnavailableError(
            "aether_compress C++20 extension is not available",
            agent_fix_hint=(
                "Install aether-py>=0.9.1 or run: "
                "python scripts/build_native.py --backend=bazel --all-extensions"
            ),
        )
    return mod


def get_aether_metrics() -> Any:
    """Return the loaded aether_metrics module or None."""
    return _find_and_import_aether_metrics()


def has_aether_metrics() -> bool:
    """Return True if aether_metrics native module is accessible."""
    return get_aether_metrics() is not None


def require_aether_metrics() -> Any:
    """Return the loaded ``aether_metrics`` module or raise ``BackendUnavailableError``."""
    mod = get_aether_metrics()
    if mod is None:
        from synapse.errors import BackendUnavailableError

        raise BackendUnavailableError(
            "aether_metrics C++20 extension is not available",
            agent_fix_hint="Install aether_metrics or run: python scripts/build_native.py",
        )
    return mod


def has_aether_color() -> bool:
    """Return True if aether_metrics.color submodule is accessible."""
    _find_and_import_aether_metrics()
    return _aether_color_mod is not None


# ---------------------------------------------------------------------------
# Native Color Science Adapters
# ---------------------------------------------------------------------------


def native_srgb_to_linear(srgb: np.ndarray) -> np.ndarray | None:
    """Convert sRGB to linear RGB via Aether SIMD, preserving shape/dtype and odd symmetry."""
    _find_and_import_aether_metrics()
    if _aether_color_mod is None:
        return None

    arr = np.asarray(srgb)
    orig_shape = arr.shape
    orig_dtype = arr.dtype

    try:
        has_neg = bool(np.any(arr < 0.0))
        if has_neg:
            sign = np.sign(arr)
            work = np.abs(arr).astype(np.float32)
            # Pass original (H, W, C) or (N, C) shape to native — avoid flattening
            # to (N, 1) which exceeds kMaxDim=65536 for large images
            if work.ndim >= 2:
                buf = _aether_color_mod.srgb_to_linear_image(work)
            else:
                buf = _aether_color_mod.srgb_to_linear_image(work.reshape(-1, 1))
            res = sign * np.asarray(buf).reshape(orig_shape)
        else:
            work = arr.astype(np.float32)
            if work.ndim >= 2:
                buf = _aether_color_mod.srgb_to_linear_image(work)
            else:
                buf = _aether_color_mod.srgb_to_linear_image(work.reshape(-1, 1))
            res = np.asarray(buf).reshape(orig_shape)
        return res.astype(orig_dtype if orig_dtype in (np.float32, np.float64) else np.float32)
    except Exception:
        return None


def native_linear_to_srgb(linear: np.ndarray) -> np.ndarray | None:
    """Convert linear RGB to sRGB via Aether SIMD, preserving shape/dtype and odd symmetry."""
    _find_and_import_aether_metrics()
    if _aether_color_mod is None:
        return None

    arr = np.asarray(linear)
    orig_shape = arr.shape
    orig_dtype = arr.dtype

    try:
        has_neg = bool(np.any(arr < 0.0))
        if has_neg:
            sign = np.sign(arr)
            work = np.abs(arr).astype(np.float32)
            if work.ndim >= 2:
                buf = _aether_color_mod.linear_to_srgb_image(work)
            else:
                buf = _aether_color_mod.linear_to_srgb_image(work.reshape(-1, 1))
            res = sign * np.asarray(buf).reshape(orig_shape)
        else:
            work = arr.astype(np.float32)
            if work.ndim >= 2:
                buf = _aether_color_mod.linear_to_srgb_image(work)
            else:
                buf = _aether_color_mod.linear_to_srgb_image(work.reshape(-1, 1))
            res = np.asarray(buf).reshape(orig_shape)
        return res.astype(orig_dtype if orig_dtype in (np.float32, np.float64) else np.float32)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Native Image Quality Metric Adapters
# ---------------------------------------------------------------------------


def native_compute_psnr(
    pred: np.ndarray,
    gt: np.ndarray,
    peak: float = 1.0,
    auto_hdr: bool = False,
) -> float | None:
    """Compute PSNR using aether_metrics.compute_psnr if available."""
    mod = get_aether_metrics()
    if mod is None:
        return None

    p = np.asarray(pred, dtype=np.float32)
    g = np.asarray(gt, dtype=np.float32)

    if p.shape != g.shape:
        return None

    # aether requires 2D (H,W) or 3D (H,W,C)
    if p.ndim == 2 or (p.ndim == 3 and p.shape[2] in (1, 3, 4)):
        try:
            return float(mod.compute_psnr(p, g, peak=float(peak), auto_hdr=bool(auto_hdr)))
        except Exception:
            return None

    return None


def native_compute_masked_psnr(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
    peak: float = 1.0,
    mask_threshold: float = 0.5,
) -> float | None:
    """Compute Masked PSNR using aether_metrics.compute_masked_psnr if available."""
    mod = get_aether_metrics()
    if mod is None:
        return None

    p = np.asarray(pred, dtype=np.float32)
    g = np.asarray(gt, dtype=np.float32)
    m = np.asarray(mask, dtype=np.float32)

    if p.shape != g.shape or p.shape[:2] != m.shape[:2]:
        return None

    if (p.ndim in (2, 3)) and (m.ndim in (2, 3)):
        try:
            m_2d = m.squeeze()
            if m_2d.ndim != 2:
                return None
            return float(
                mod.compute_masked_psnr(
                    p, g, m_2d, mask_threshold=float(mask_threshold), peak=float(peak)
                )
            )
        except Exception:
            return None

    return None


def native_compute_ssim(
    pred: np.ndarray,
    gt: np.ndarray,
    window_size: int = 11,
    sigma: float = 1.5,
    zero_pad: bool = False,
    dynamic_range: float = 1.0,
    auto_hdr: bool = False,
) -> float | None:
    """Compute SSIM using aether_metrics.compute_ssim if available."""
    mod = get_aether_metrics()
    if mod is None:
        return None

    p = np.asarray(pred, dtype=np.float32)
    g = np.asarray(gt, dtype=np.float32)

    if p.shape != g.shape:
        return None

    if p.ndim == 2 or (p.ndim == 3 and p.shape[2] in (1, 3, 4)):
        try:
            return float(
                mod.compute_ssim(
                    p,
                    g,
                    window_size=int(window_size),
                    sigma=float(sigma),
                    zero_pad=bool(zero_pad),
                    dynamic_range=float(dynamic_range),
                    auto_hdr=bool(auto_hdr),
                )
            )
        except Exception:
            return None

    return None


def native_compute_ciede2000(pred: np.ndarray, gt: np.ndarray) -> float | None:
    """Compute CIEDE2000 using aether_metrics.compute_ciede2000 if available."""
    mod = get_aether_metrics()
    if mod is None:
        return None

    p = np.asarray(pred, dtype=np.float32)
    g = np.asarray(gt, dtype=np.float32)

    if p.shape != g.shape or p.ndim != 3 or p.shape[2] != 3:
        return None

    try:
        return float(mod.compute_ciede2000(p, g))
    except Exception:
        return None


def native_compute_chamfer(
    points_a: np.ndarray,
    points_b: np.ndarray,
    reduction: str = "mean",
) -> float | None:
    """Compute Chamfer distance via ``aether_metrics.compute_chamfer_hausdorff`` if available.

    Returns distance in millimetres (consistent with synapse convention), or None
    when the native extension is not installed.

    ``aether_metrics.compute_chamfer_hausdorff`` additionally provides
    ``hausdorff_distance`` and ``normal_angle_rmse`` but only the scalar Chamfer
    distance is returned here.
    """
    mod = get_aether_metrics()
    if mod is None:
        return None

    a = np.ascontiguousarray(points_a, dtype=np.float64)
    b = np.ascontiguousarray(points_b, dtype=np.float64)

    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != 3 or b.shape[1] != 3:
        return None

    try:
        result = mod.compute_chamfer_hausdorff(a, b)
        if isinstance(result, dict):
            if "valid" in result and not result["valid"]:
                return None
            if result.get("chamfer_mm") is not None:
                val = float(result["chamfer_mm"])
            elif result.get("chamfer_distance") is not None:
                # aether_metrics returns mean squared L2 in metres^2; convert to linear mm.
                val = math.sqrt(max(0.0, float(result["chamfer_distance"]))) * 1000.0
                if reduction == "sum":
                    val *= 2.0
            elif result.get("chamfer") is not None:
                val = float(result["chamfer"])
            else:
                return None
            return val if math.isfinite(val) else None
        val = float(result)
        return val if math.isfinite(val) else None
    except Exception:
        return None


def native_compute_hausdorff(
    points_a: np.ndarray,
    points_b: np.ndarray,
) -> float | None:
    """Compute symmetric Hausdorff distance (mm) via ``aether_metrics`` when available.

    Reads ``hausdorff_mm`` or ``hausdorff_distance`` (metres -> mm) from
    ``aether_metrics.compute_chamfer_hausdorff`` and returns ``None`` if the
    native extension is absent or does not expose it.
    """
    mod = get_aether_metrics()
    if mod is None:
        return None

    a = np.ascontiguousarray(points_a, dtype=np.float64)
    b = np.ascontiguousarray(points_b, dtype=np.float64)
    if (
        a.ndim != 2
        or b.ndim != 2
        or a.shape[1] != 3
        or b.shape[1] != 3
        or len(a) == 0
        or len(b) == 0
    ):
        return None

    try:
        result = mod.compute_chamfer_hausdorff(a, b)
        if isinstance(result, dict):
            if "valid" in result and not result["valid"]:
                return None
            if result.get("hausdorff_mm") is not None:
                val = float(result["hausdorff_mm"])
            elif result.get("hausdorff_distance") is not None:
                val = float(result["hausdorff_distance"]) * 1000.0
            else:
                return None
        else:
            raw_mm = getattr(result, "hausdorff_mm", None)
            if raw_mm is not None:
                val = float(raw_mm)
            else:
                raw_m = getattr(result, "hausdorff_distance", None)
                if raw_m is None:
                    return None
                val = float(raw_m) * 1000.0
        return val if np.isfinite(val) else None
    except Exception:
        return None


def _prep_rgb_f32_pair(
    pred: np.ndarray,
    gt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize 2D/3D/RGBA arrays into contiguous ``(H, W, 3)`` float32 pairs."""

    def _to_rgb32(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 2:
            a = np.repeat(a[..., None], 3, axis=-1)
        elif a.ndim == 3 and a.shape[2] == 1:
            a = np.repeat(a, 3, axis=-1)
        elif a.ndim == 3 and a.shape[2] > 3:
            a = a[:, :, :3]
        elif a.ndim > 3:
            h = int(math.prod(a.shape[:-2]))
            a = a.reshape(h, int(a.shape[-2]), int(a.shape[-1]))[:, :, :3]
        return np.ascontiguousarray(a, dtype=np.float32)

    return _to_rgb32(pred), _to_rgb32(gt)


def native_compute_flip(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    detailed: bool = False,
) -> float | dict[str, Any] | None:
    """Compute NVIDIA FLIP via ``aether_metrics``, returning ``None`` if unavailable."""
    m = get_aether_metrics()
    if m is None:
        return None
    p32, g32 = _prep_rgb_f32_pair(pred, gt)
    if detailed and callable(getattr(m, "compute_flip_detailed", None)):
        res = m.compute_flip_detailed(p32, g32)
        return dict(res)
    if callable(getattr(m, "compute_flip", None)):
        val = m.compute_flip(p32, g32)
        return float(val["mean"]) if isinstance(val, dict) else float(val)
    return None


def native_compute_tiled_psnr(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    tile_size: int = 32,
    defect_threshold: float = 15.0,
    peak: float = 1.0,
) -> dict[str, Any] | None:
    """Compute spatial tiled PSNR via ``aether_metrics``, or ``None`` if unavailable."""
    m = get_aether_metrics()
    if m is None or not callable(getattr(m, "compute_tiled_psnr", None)):
        return None
    p32, g32 = _prep_rgb_f32_pair(pred, gt)
    res = m.compute_tiled_psnr(p32, g32, int(tile_size), float(defect_threshold), float(peak))
    return dict(res)


def native_generate_heatmap(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    mode: str = "p99",
    amplification: float = 0.0,
) -> np.ndarray | None:
    """Generate a perceptual difference heatmap via ``aether_metrics``, or ``None`` if unavailable."""
    m = get_aether_metrics()
    if m is None or not callable(getattr(m, "generate_heatmap", None)):
        return None
    p32, g32 = _prep_rgb_f32_pair(pred, gt)
    buf = m.generate_heatmap(p32, g32, str(mode), float(amplification))
    return np.asarray(buf, dtype=np.float32)


def native_compare_hdr_frames(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    auto_hdr_peak: bool = True,
    custom_peak: float = 1.0,
    tile_size: int = 32,
    min_psnr_db: float = 30.0,
    min_ssim: float = 0.9,
    max_flip_mean: float = 0.15,
) -> dict[str, Any] | None:
    """Run ``aether_metrics.analyze_and_compare`` for progressive HDR frame checks."""
    m = get_aether_metrics()
    if m is None or not callable(getattr(m, "analyze_and_compare", None)):
        return None
    p32, g32 = _prep_rgb_f32_pair(pred, gt)
    res = m.analyze_and_compare(
        p32,
        g32,
        auto_hdr_peak=bool(auto_hdr_peak),
        custom_peak=float(custom_peak),
        tile_size=int(tile_size),
        min_psnr_db=float(min_psnr_db),
        min_ssim=float(min_ssim),
        max_flip_mean=float(max_flip_mean),
    )
    return dict(res)


def native_tonemap_image(
    hdr_rgb: np.ndarray,
    *,
    mode: str = "aces_narkowicz",
    white_point: float = 4.0,
    exposure: float = 2.0,
) -> np.ndarray | None:
    """Apply ``aether_metrics.color.tonemap_image`` across arbitrary RGB tensor shapes."""
    m = get_aether_metrics()
    color_mod = getattr(m, "color", None) if m is not None else None
    if color_mod is None or not callable(getattr(color_mod, "tonemap_image", None)):
        return None
    arr = np.asarray(hdr_rgb, dtype=np.float32)
    orig_shape = arr.shape
    if arr.shape[-1] != 3:
        return None
    if arr.ndim == 2:
        work = np.ascontiguousarray(arr[None, :, :], dtype=np.float32)
    elif arr.ndim == 3:
        work = np.ascontiguousarray(arr, dtype=np.float32)
    else:
        lead = int(math.prod(arr.shape[:-2]))
        work = np.ascontiguousarray(arr.reshape(lead, arr.shape[-2], 3), dtype=np.float32)
    out = np.asarray(
        color_mod.tonemap_image(work, str(mode), float(white_point), float(exposure)),
        dtype=np.float32,
    )
    return out.reshape(orig_shape)


_ACESCG_MATRIX_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _get_acescg_matrices(color_mod: Any) -> tuple[np.ndarray, np.ndarray]:
    """Query exact linear sRGB <-> ACEScg 3x3 basis directly from ``aether_metrics.color``."""
    cid = id(color_mod)
    cached = _ACESCG_MATRIX_CACHE.get(cid)
    if cached is not None:
        return cached
    fwd = np.column_stack(
        [
            color_mod.linear_to_acescg(1.0, 0.0, 0.0),
            color_mod.linear_to_acescg(0.0, 1.0, 0.0),
            color_mod.linear_to_acescg(0.0, 0.0, 1.0),
        ]
    ).astype(np.float64)
    inv = np.column_stack(
        [
            color_mod.acescg_to_linear(1.0, 0.0, 0.0),
            color_mod.acescg_to_linear(0.0, 1.0, 0.0),
            color_mod.acescg_to_linear(0.0, 0.0, 1.0),
        ]
    ).astype(np.float64)
    _ACESCG_MATRIX_CACHE[cid] = (fwd, inv)
    return fwd, inv


def native_linear_to_acescg(linear_rgb: np.ndarray) -> np.ndarray | None:
    """Convert linear sRGB -> ACEScg via ``aether_metrics.color``, or ``None`` if unavailable."""
    m = get_aether_metrics()
    color_mod = getattr(m, "color", None) if m is not None else None
    if color_mod is None or not callable(getattr(color_mod, "linear_to_acescg", None)):
        return None
    arr = np.asarray(linear_rgb, dtype=np.float64)
    if arr.shape[-1] != 3:
        return None
    fwd, _ = _get_acescg_matrices(color_mod)
    return np.asarray(arr @ fwd.T, dtype=np.float64)


def native_acescg_to_linear(acescg_rgb: np.ndarray) -> np.ndarray | None:
    """Convert ACEScg -> linear sRGB via ``aether_metrics.color``, or ``None`` if unavailable."""
    m = get_aether_metrics()
    color_mod = getattr(m, "color", None) if m is not None else None
    if color_mod is None or not callable(getattr(color_mod, "acescg_to_linear", None)):
        return None
    arr = np.asarray(acescg_rgb, dtype=np.float64)
    if arr.shape[-1] != 3:
        return None
    _, inv = _get_acescg_matrices(color_mod)
    return np.asarray(arr @ inv.T, dtype=np.float64)


def native_evaluate_sh_basis(normals: np.ndarray) -> np.ndarray | None:
    """Evaluate L2 9-term SH basis via ``aether_geo.evaluate_sh_basis_batch``, or ``None``."""
    geo = get_aether_geo()
    fn = getattr(geo, "evaluate_sh_basis_batch", None) if geo is not None else None
    if not callable(fn):
        return None
    arr = np.asarray(normals, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != 3:
        return None
    orig_prefix = arr.shape[:-1]
    flat = np.ascontiguousarray(arr.reshape(-1, 3), dtype=np.float64)
    if flat.shape[0] == 0:
        return np.zeros((*orig_prefix, 9), dtype=np.float64)
    if not np.all(np.isfinite(flat)):
        return None
    out = np.asarray(fn(flat), dtype=np.float64)
    return out.reshape(*orig_prefix, 9)


def native_evaluate_sh_irradiance(
    sh_coeffs: np.ndarray,
    normals: np.ndarray,
) -> np.ndarray | None:
    """Evaluate cosine-convolved L2 RGB irradiance via ``aether_geo.evaluate_sh_irradiance_batch``."""
    geo = get_aether_geo()
    fn = getattr(geo, "evaluate_sh_irradiance_batch", None) if geo is not None else None
    if not callable(fn):
        return None
    sh = np.ascontiguousarray(sh_coeffs, dtype=np.float64)
    if sh.shape != (9, 3) or not np.all(np.isfinite(sh)):
        return None
    arr = np.asarray(normals, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != 3 or not np.all(np.isfinite(arr)):
        return None
    orig_prefix = arr.shape[:-1]
    flat = np.ascontiguousarray(arr.reshape(-1, 3), dtype=np.float64)
    if flat.shape[0] == 0:
        return np.zeros((*orig_prefix, 3), dtype=np.float64)
    out = np.asarray(fn(sh, flat), dtype=np.float64)
    return out.reshape(*orig_prefix, 3)


def native_rotate_sh(
    sh_coeffs: np.ndarray,
    rotation: np.ndarray,
) -> np.ndarray | None:
    """Rotate L2 SH coefficients ``(9,)`` or ``(9, 3)`` via ``aether_geo.rotate_sh``."""
    geo = get_aether_geo()
    fn = getattr(geo, "rotate_sh", None) if geo is not None else None
    if not callable(fn):
        return None
    sh = np.ascontiguousarray(sh_coeffs, dtype=np.float64)
    if sh.shape not in {(9,), (9, 3)} or not np.all(np.isfinite(sh)):
        return None
    rot = np.ascontiguousarray(rotation, dtype=np.float64)
    if rot.shape != (3, 3) or not np.all(np.isfinite(rot)):
        return None
    out = np.asarray(fn(sh, rot), dtype=np.float64)
    return out.reshape(sh.shape)


def native_cryptomatte_name_hash_u32(name: str) -> int | None:
    """Compute bit-exact uint32 Cryptomatte MD5 hash via ``aether_geo.cryptomatte_name_hash_u32``."""
    geo = get_aether_geo()
    fn = getattr(geo, "cryptomatte_name_hash_u32", None) if geo is not None else None
    if not callable(fn):
        return None
    return int(fn(str(name))) & 0xFFFFFFFF


def native_simplify_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    target_faces: int | None = None,
    target_ratio: float = 0.5,
    target_error: float = 0.01,
    preserve_boundary: bool = False,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Decimate a triangle mesh via ``aether_geo.simplify_mesh``, or ``None`` if unavailable."""
    geo = get_aether_geo()
    fn = getattr(geo, "simplify_mesh", None) if geo is not None else None
    if not callable(fn):
        return None
    v = np.ascontiguousarray(vertices, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int32)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
        return None
    if len(v) == 0 or len(f) == 0:
        return v, f, 0.0
    if not np.all(np.isfinite(v)):
        return None
    res = fn(
        v,
        f,
        target_faces=int(target_faces) if target_faces is not None else None,
        target_ratio=float(target_ratio),
        target_error=float(target_error),
        preserve_boundary=bool(preserve_boundary),
    )
    out_v = np.ascontiguousarray(res["vertices"], dtype=np.float64)
    out_f = np.ascontiguousarray(res["faces"], dtype=np.int32)
    return out_v, out_f, float(res.get("result_error", 0.0))


def native_compact_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    preserve_boundary: bool = True,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compact/weld unused vertices and degenerate faces via ``aether_geo.simplify_mesh``."""
    v = np.ascontiguousarray(vertices, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int32)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
        return None
    if len(f) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    # Passing target_faces >= len(f) triggers meshoptimizer vertex-fetch compaction without decimation.
    simplified = native_simplify_mesh(
        v,
        f,
        target_faces=len(f),
        target_error=0.0,
        preserve_boundary=preserve_boundary,
    )
    if simplified is None:
        return None
    return simplified[0], simplified[1]


def native_load_mesh(path: str | Path, *, format_hint: str = "") -> dict[str, Any] | None:
    """Load an OBJ/glTF/GLB/FBX mesh via ``aether_geo.load_mesh``, or ``None`` if unavailable."""
    geo = get_aether_geo()
    fn = getattr(geo, "load_mesh", None) if geo is not None else None
    if not callable(fn):
        return None
    res = fn(str(path), str(format_hint))
    return dict(res)


def native_compute_hdr_flip(
    ref_hdr: np.ndarray,
    test_hdr: np.ndarray,
    *,
    ppd: float = 67.0,
    start_exposure_ev: float = -4.0,
    stop_exposure_ev: float = 4.0,
    num_exposures: int = 7,
) -> dict[str, Any] | None:
    """Evaluate HDR-FLIP via ``aether_metrics.compute_hdr_flip`` (aether-py >= 0.36.0)."""
    mod = _find_and_import_aether_metrics()
    fn = getattr(mod, "compute_hdr_flip", None) if mod is not None else None
    if not callable(fn):
        return None
    ref = np.ascontiguousarray(ref_hdr, dtype=np.float32)
    test = np.ascontiguousarray(test_hdr, dtype=np.float32)
    return dict(
        fn(
            ref,
            test,
            float(ppd),
            float(start_exposure_ev),
            float(stop_exposure_ev),
            int(num_exposures),
        )
    )


def native_compute_delta_e_itp(
    ref_hdr: np.ndarray,
    test_hdr: np.ndarray,
    *,
    peak_nits: float = 1000.0,
) -> float | None:
    """Evaluate ITU-R BT.2124 DeltaE_ITP via ``aether_metrics.compute_delta_e_itp``."""
    mod = _find_and_import_aether_metrics()
    fn = getattr(mod, "compute_delta_e_itp", None) if mod is not None else None
    if not callable(fn):
        return None
    ref = np.ascontiguousarray(ref_hdr, dtype=np.float32)
    test = np.ascontiguousarray(test_hdr, dtype=np.float32)
    return float(fn(ref, test, float(peak_nits)))


def native_compute_pu21_psnr(
    ref_hdr: np.ndarray,
    test_hdr: np.ndarray,
    *,
    peak_nits: float = 1000.0,
) -> float | None:
    """Evaluate Mantiuk & Azimi (2021) PU21-PSNR via ``aether_metrics.compute_pu21_psnr``."""
    mod = _find_and_import_aether_metrics()
    fn = getattr(mod, "compute_pu21_psnr", None) if mod is not None else None
    if not callable(fn):
        return None
    ref = np.ascontiguousarray(ref_hdr, dtype=np.float32)
    test = np.ascontiguousarray(test_hdr, dtype=np.float32)
    return float(fn(ref, test, float(peak_nits)))


def native_brown_conrady_distort_norm(
    x: float,
    y: float,
    *,
    k1: float = 0.0,
    k2: float = 0.0,
    k3: float = 0.0,
    p1: float = 0.0,
    p2: float = 0.0,
) -> tuple[float, float] | None:
    """Apply Brown-Conrady distortion via ``aether_metrics.brown_conrady_distort_norm``."""
    mod = _find_and_import_aether_metrics()
    fn = getattr(mod, "brown_conrady_distort_norm", None) if mod is not None else None
    if not callable(fn):
        return None
    dx, dy = fn(float(x), float(y), float(k1), float(k2), float(k3), float(p1), float(p2))
    return float(dx), float(dy)


def native_brown_conrady_undistort_norm(
    x: float,
    y: float,
    *,
    k1: float = 0.0,
    k2: float = 0.0,
    k3: float = 0.0,
    p1: float = 0.0,
    p2: float = 0.0,
) -> tuple[float, float] | None:
    """Invert Brown-Conrady distortion via ``aether_metrics.brown_conrady_undistort_norm``."""
    mod = _find_and_import_aether_metrics()
    fn = getattr(mod, "brown_conrady_undistort_norm", None) if mod is not None else None
    if not callable(fn):
        return None
    ux, uy = fn(float(x), float(y), float(k1), float(k2), float(k3), float(p1), float(p2))
    return float(ux), float(uy)


def native_khronos_pbr_neutral(hdr_rgb: np.ndarray, *, exposure: float = 1.0) -> np.ndarray | None:
    """Tone-map linear HDR RGB with Khronos PBR Neutral via ``aether_metrics.color.tonemap_image``."""
    return native_tonemap_image(
        hdr_rgb, mode="khronos_pbr_neutral", white_point=1.0, exposure=exposure
    )


def native_hejl_burgess_filmic(hdr_rgb: np.ndarray, *, exposure: float = 1.0) -> np.ndarray | None:
    """Tone-map linear HDR RGB with Hejl-Burgess Filmic via ``aether_metrics.color.tonemap_image``."""
    return native_tonemap_image(
        hdr_rgb, mode="hejl_burgess_filmic", white_point=1.0, exposure=exposure
    )
