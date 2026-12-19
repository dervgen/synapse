# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Dual-track inverse material optimizer (RFC 0062 §4).

Provides two optimisation backends:

1. **AnalyticUVInverseOptimizer** — pure NumPy CPU solver that uses
   analytic Jacobians of the Lambertian rendering equation to recover
   per-texel albedo from multi-view images.  Always available; suitable
   for CI and CPU-only environments.

2. **MitsubaInverseOptimizer** — optional GPU-accelerated differentiable
   rendering via Mitsuba 3 (``pip install 'synapse[invrender]'``).
   Lazily imported; ``import synapse.recon.loop`` always succeeds even
   without ``mitsuba`` installed.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
from synapse.recon.loop._inverse_optim_solvers import (
    AnalyticUVInverseOptimizer as AnalyticUVInverseOptimizer,
)
from synapse.recon.loop._inverse_optim_solvers import (
    DrJitLambertianOptimizer as DrJitLambertianOptimizer,
)
from synapse.recon.loop._inverse_optim_solvers import (
    InverseOptimConfig as InverseOptimConfig,
)
from synapse.recon.loop._inverse_optim_solvers import (
    InverseOptimResult as InverseOptimResult,
)
from synapse.recon.loop._inverse_optim_solvers import (
    MitsubaInverseOptimizer as MitsubaInverseOptimizer,
)
from synapse.recon.loop._inverse_optim_solvers import (
    SlangADGradientResult as SlangADGradientResult,
)
from synapse.recon.loop.texture_extractor import compute_tv_gradient

# FulgurSlangADRendererAdapter (backed by fulgur.diff_raster C ABI)
# ---------------------------------------------------------------------------


def _probe_fulgur_diff_raster_module() -> Any:
    """Attempt lazy import of ``fulgur.diff_raster`` backed by ``libfulgur_c``."""
    import importlib

    try:
        mod = importlib.import_module("fulgur.diff_raster")
        if not (hasattr(mod, "optimize_albedo") and hasattr(mod, "DiffRasterConfig")):
            return None
        loader = importlib.import_module("fulgur._loader")
        loader.get_c_library()
        return mod
    except (ImportError, OSError, RuntimeError):
        return None


class FulgurSlangADRendererAdapter:
    """Inverse material optimizer backed by ``fulgur.diff_raster`` C-ABI adapter.

    Bridges ``fulgur``'s ``fulgur_diff_raster_optimize_albedo`` C ABI
    (preserving the ``"fulgur_slang_ad"`` backend contract).  Fails closed with
    :class:`~synapse.errors.BackendUnavailableError` (exit 30) when neither
    ``fulgur.diff_raster`` nor an injected Slang AD backend is available so
    silent CPU optimizer substitution cannot occur in production.
    """

    def __init__(
        self,
        config: InverseOptimConfig | None = None,
        *,
        slang_backend: Any = None,
    ) -> None:
        self.config = config or InverseOptimConfig(renderer_backend="fulgur_slang_ad")
        self._slang = (
            slang_backend if slang_backend is not None else _probe_fulgur_diff_raster_module()
        )

    def is_available(self) -> bool:
        """Return True when live ``fulgur.diff_raster`` or an injected backend is available."""
        return self._slang is not None

    def _require_backend(self) -> None:
        from synapse.errors import BackendUnavailableError

        if self._slang is None:
            raise BackendUnavailableError(
                "fulgur.diff_raster AD renderer backend is not available; "
                "silent fallback to CPU optimizer is forbidden.",
                agent_fix_hint=(
                    "Install fulgur (//bindings/python:fulgur_py with libfulgur_c) or inject "
                    "a validated backend; for CPU Oracle verification set "
                    "renderer_backend='numpy_oracle'."
                ),
            )

    def _build_diff_raster_config(self, cfg: InverseOptimConfig, width: int, height: int) -> Any:
        return self._slang.DiffRasterConfig(
            width=int(width),
            height=int(height),
            texture_resolution=int(cfg.texture_resolution),
            learning_rate=float(cfg.learning_rate),
            tv_weight=float(cfg.tv_weight),
            max_iterations=int(cfg.max_iterations),
            convergence_threshold=float(cfg.convergence_threshold),
        )

    @staticmethod
    def _compute_diff_raster_tv_loss_and_grad(
        albedo_rgb: np.ndarray, tv_weight: float
    ) -> tuple[float, np.ndarray]:
        """Compute exact quadratic TV loss and analytical gradient matching fulgur diff_raster."""
        res = int(albedo_rgb.shape[0])
        grad = np.zeros((res, res, 3), dtype=np.float64)
        if tv_weight <= 0.0 or res < 2:
            return 0.0, grad.astype(np.float32)

        inv_pairs = 1.0 / float(res * res * 3)
        w = float(tv_weight)
        alb_f64 = np.asarray(albedo_rgb, dtype=np.float64)
        tv_loss = 0.0

        dx = alb_f64[:, 1:, :] - alb_f64[:, :-1, :]
        tv_loss += w * inv_pairs * float(np.sum(dx * dx))
        gx = 2.0 * w * inv_pairs * dx
        grad[:, 1:, :] += gx
        grad[:, :-1, :] -= gx

        dy = alb_f64[1:, :, :] - alb_f64[:-1, :, :]
        tv_loss += w * inv_pairs * float(np.sum(dy * dy))
        gy = 2.0 * w * inv_pairs * dy
        grad[1:, :, :] += gy
        grad[:-1, :, :] -= gy
        return float(tv_loss), grad.astype(np.float32)

    @staticmethod
    def _resolve_light_dirs(light_dirs: np.ndarray | None, n_views: int) -> np.ndarray:
        return (
            np.asarray(light_dirs, dtype=np.float32)
            if light_dirs is not None
            else np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n_views, 1))
        )

    def evaluate_loss_and_gradient(
        self,
        albedo: np.ndarray,
        frames: np.ndarray,
        normals: np.ndarray,
        uv_maps: np.ndarray,
        light_dirs: np.ndarray | None = None,
        config: InverseOptimConfig | None = None,
        mask: np.ndarray | None = None,
    ) -> SlangADGradientResult:
        """Evaluate photometric + TV loss and analytical albedo gradient in one pass.

        Consumes ``fulgur.diff_raster.evaluate_albedo_gradient`` (backed by
        ``diff_raster_residual_pass.slang`` ``bwd_diff`` / C++ parity evaluator) or an
        injected backend implementing ``evaluate_loss_and_gradient`` / ``render_and_grad``.
        """
        from synapse.errors import BackendUnavailableError

        self._require_backend()

        cfg = config or self.config
        res = int(cfg.texture_resolution)
        n_views, height, width = frames.shape[:3]
        l_dirs = self._resolve_light_dirs(light_dirs, n_views)
        albedo_c = np.ascontiguousarray(albedo, dtype=np.float32).reshape(res, res, 3)

        if hasattr(self._slang, "evaluate_albedo_gradient") and hasattr(
            self._slang, "DiffRasterConfig"
        ):
            dr_cfg = self._build_diff_raster_config(cfg, width, height)
            mask_c = (
                np.ascontiguousarray(mask, dtype=np.float32).ravel() if mask is not None else None
            )
            dr_res = self._slang.evaluate_albedo_gradient(
                albedo_c,
                np.ascontiguousarray(frames, dtype=np.float32),
                np.ascontiguousarray(normals, dtype=np.float32),
                np.ascontiguousarray(uv_maps, dtype=np.float32),
                np.ascontiguousarray(l_dirs, dtype=np.float32),
                int(n_views),
                dr_cfg,
                mask=mask_c,
            )
            loss = float(dr_res.loss)
            grad = np.asarray(dr_res.albedo_grad, dtype=np.float32).reshape(res, res, 3).copy()
            used_slang: bool | None = bool(dr_res.used_slang_kernel)
            execution_device = "slang_gpu_spirv" if used_slang else "cpu_cpp_f64"
        elif hasattr(self._slang, "evaluate_loss_and_gradient"):
            raw = self._slang.evaluate_loss_and_gradient(
                albedo_c, frames, normals, uv_maps, l_dirs, config=cfg, mask=mask
            )
            if isinstance(raw, SlangADGradientResult):
                loss = float(raw.loss)
                grad = np.asarray(raw.albedo_grad, dtype=np.float32).reshape(res, res, 3).copy()
                has_non_finite = (not math.isfinite(loss)) or (not bool(np.all(np.isfinite(grad))))
                return SlangADGradientResult(
                    loss=loss,
                    albedo_grad=grad,
                    used_slang_kernel=raw.used_slang_kernel,
                    execution_device=raw.execution_device,
                    has_non_finite=has_non_finite,
                )
            raw_loss, raw_grad = raw
            loss = float(raw_loss)
            grad = np.asarray(raw_grad, dtype=np.float32).reshape(res, res, 3).copy()
            used_slang = None
            execution_device = "injected_mock"
        elif hasattr(self._slang, "render_and_grad") or callable(self._slang):
            raw_grad = (
                self._slang.render_and_grad(albedo_c, frames, normals, uv_maps, l_dirs)
                if hasattr(self._slang, "render_and_grad")
                else self._slang(albedo_c, frames, normals, uv_maps, l_dirs)
            )
            grad = np.asarray(raw_grad, dtype=np.float32).reshape(res, res, 3).copy()
            analytic_eval = AnalyticUVInverseOptimizer(cfg)
            pred = analytic_eval._render(albedo_c, normals, uv_maps, l_dirs).astype(np.float64)
            diff_f64 = pred - frames.astype(np.float64)
            if mask is not None:
                diff_f64 = diff_f64 * np.asarray(mask, dtype=np.float64)[..., None]
            loss = float(np.mean(diff_f64 * diff_f64))
            if cfg.tv_weight > 0.0 and res >= 2:
                tv_loss, tv_grad = self._compute_diff_raster_tv_loss_and_grad(
                    albedo_c, cfg.tv_weight
                )
                loss += tv_loss
                grad = (grad + tv_grad).astype(np.float32)
            used_slang = None
            execution_device = "injected_mock"
        else:
            raise BackendUnavailableError(
                "Injected slang_backend does not expose evaluate_albedo_gradient(), "
                "evaluate_loss_and_gradient(), render_and_grad(), or callable.",
                agent_fix_hint=(
                    "Provide fulgur.diff_raster, callable, or object with evaluate_loss_and_gradient()."
                ),
            )

        has_non_finite = (not math.isfinite(loss)) or (not bool(np.all(np.isfinite(grad))))
        return SlangADGradientResult(
            loss=loss,
            albedo_grad=grad,
            used_slang_kernel=used_slang,
            execution_device=execution_device,
            has_non_finite=has_non_finite,
        )

    def optimize_material_from_video(
        self,
        frames: np.ndarray,
        normals: np.ndarray,
        uv_maps: np.ndarray,
        light_dirs: np.ndarray | None = None,
        config: InverseOptimConfig | None = None,
        mask: np.ndarray | None = None,
    ) -> InverseOptimResult:
        """Run differentiable rasterization residual optimization.

        Raises:
            BackendUnavailableError: If ``fulgur.diff_raster`` / Slang AD is unavailable (exit 30).
        """
        from synapse.errors import BackendUnavailableError

        self._require_backend()

        cfg = config or self.config
        res = cfg.texture_resolution
        n_views, height, width = frames.shape[:3]
        l_dirs = self._resolve_light_dirs(light_dirs, n_views)

        albedo = np.full((res, res, 3), 0.5, dtype=np.float32)
        analytic_eval = AnalyticUVInverseOptimizer(cfg)
        initial_render = analytic_eval._render(albedo, normals, uv_maps, l_dirs)

        converged = False
        iters_run = 0
        used_slang_kernel: bool | None = None
        execution_device = "injected_mock"

        if hasattr(self._slang, "optimize_albedo") and hasattr(self._slang, "DiffRasterConfig"):
            dr_cfg = self._build_diff_raster_config(cfg, width, height)
            mask_c = (
                np.ascontiguousarray(mask, dtype=np.float32).ravel() if mask is not None else None
            )
            dr_res = self._slang.optimize_albedo(
                np.ascontiguousarray(frames, dtype=np.float32),
                np.ascontiguousarray(normals, dtype=np.float32),
                np.ascontiguousarray(uv_maps, dtype=np.float32),
                np.ascontiguousarray(l_dirs, dtype=np.float32),
                int(n_views),
                dr_cfg,
                mask=mask_c,
            )
            albedo = np.clip(
                np.asarray(dr_res.albedo_rgb, dtype=np.float32).reshape(res, res, 3),
                0.0,
                1.0,
            )
            iters_run = int(dr_res.iterations_run)
            converged = bool(dr_res.converged)
            used_slang_kernel = bool(dr_res.used_slang_kernel)
            execution_device = "slang_gpu_spirv" if used_slang_kernel else "cpu_cpp_f64"
        else:
            for it in range(cfg.max_iterations):
                iters_run = it + 1
                if hasattr(self._slang, "render_and_grad"):
                    grad = np.asarray(
                        self._slang.render_and_grad(albedo, frames, normals, uv_maps, l_dirs),
                        dtype=np.float32,
                    )
                elif hasattr(self._slang, "evaluate_loss_and_gradient"):
                    grad = self.evaluate_loss_and_gradient(
                        albedo, frames, normals, uv_maps, light_dirs=l_dirs, config=cfg
                    ).albedo_grad
                elif callable(self._slang):
                    grad = np.asarray(
                        self._slang(albedo, frames, normals, uv_maps, l_dirs),
                        dtype=np.float32,
                    )
                else:
                    raise BackendUnavailableError(
                        "Injected slang_backend does not expose optimize_albedo(), "
                        "render_and_grad(), or callable.",
                        agent_fix_hint=(
                            "Provide fulgur.diff_raster, callable, or object with render_and_grad()."
                        ),
                    )

                if cfg.tv_weight > 0.0:
                    grad = grad + cfg.tv_weight * compute_tv_gradient(albedo)
                albedo = np.clip(albedo - cfg.learning_rate * grad, 0.0, 1.0).astype(np.float32)
                grad_norm = float(np.sqrt(np.mean(grad * grad)))
                if grad_norm < cfg.convergence_threshold:
                    converged = True
                    break

        from synapse.metrics.image_quality import ciede2000 as _ciede2000
        from synapse.metrics.image_quality import psnr_db as _psnr_db

        final_render = analytic_eval._render(albedo, normals, uv_maps, l_dirs)
        return InverseOptimResult(
            albedo_map=albedo,
            psnr_before_db=_psnr_db(initial_render, frames),
            psnr_after_db=_psnr_db(final_render, frames),
            ciede2000_after=_ciede2000(final_render, frames),
            iterations_run=iters_run,
            converged=converged,
            backend_used="fulgur_slang_ad",
            used_slang_kernel=used_slang_kernel,
            execution_device=execution_device,
        )


def verify_slang_ad_gradient_finite_diff(
    adapter: FulgurSlangADRendererAdapter,
    albedo: np.ndarray,
    frames: np.ndarray,
    normals: np.ndarray,
    uv_maps: np.ndarray,
    light_dirs: np.ndarray | None = None,
    *,
    eps: float = 1e-4,
    sample_indices: list[tuple[int, int, int]] | None = None,
    config: InverseOptimConfig | None = None,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compare Slang AD analytical gradients against central finite differences.

    Returns summary error statistics (``max_abs_err``, ``max_rel_err``,
    ``checked_components``, ``non_finite_count``) for G027-11 parity verification.
    """
    cfg = config or adapter.config
    res = int(cfg.texture_resolution)
    base_albedo = np.ascontiguousarray(albedo, dtype=np.float32).reshape(res, res, 3)

    baseline = adapter.evaluate_loss_and_gradient(
        base_albedo,
        frames,
        normals,
        uv_maps,
        light_dirs=light_dirs,
        config=cfg,
        mask=mask,
    )
    non_finite_count = int(
        np.size(baseline.albedo_grad) - np.count_nonzero(np.isfinite(baseline.albedo_grad))
    )
    if not math.isfinite(baseline.loss):
        non_finite_count += 1

    if sample_indices is None:
        total = res * res * 3
        step = max(1, total // 24)
        sample_indices = [
            (idx // (res * 3), (idx // 3) % res, idx % 3) for idx in range(0, total, step)
        ][:24]

    max_abs_err = 0.0
    max_rel_err = 0.0
    checked = 0
    for y, x, ch in sample_indices:
        a_plus = base_albedo.copy()
        a_minus = base_albedo.copy()
        a_plus[y, x, ch] = np.float32(float(base_albedo[y, x, ch]) + float(eps))
        a_minus[y, x, ch] = np.float32(float(base_albedo[y, x, ch]) - float(eps))
        h_eff = float(a_plus[y, x, ch]) - float(a_minus[y, x, ch])
        if h_eff <= 0.0:
            continue

        res_plus = adapter.evaluate_loss_and_gradient(
            a_plus, frames, normals, uv_maps, light_dirs=light_dirs, config=cfg, mask=mask
        )
        res_minus = adapter.evaluate_loss_and_gradient(
            a_minus, frames, normals, uv_maps, light_dirs=light_dirs, config=cfg, mask=mask
        )
        if res_plus.has_non_finite or res_minus.has_non_finite:
            non_finite_count += 1
            continue

        fd_grad = (float(res_plus.loss) - float(res_minus.loss)) / h_eff
        ana_grad = float(baseline.albedo_grad[y, x, ch])
        if not (math.isfinite(fd_grad) and math.isfinite(ana_grad)):
            non_finite_count += 1
            continue

        abs_err = abs(ana_grad - fd_grad)
        rel_err = abs_err / max(abs(ana_grad), abs(fd_grad), 1e-6)
        max_abs_err = max(max_abs_err, abs_err)
        max_rel_err = max(max_rel_err, rel_err)
        checked += 1

    return {
        "max_abs_err": float(max_abs_err),
        "max_rel_err": float(max_rel_err),
        "checked_components": float(checked),
        "non_finite_count": float(non_finite_count),
    }


def create_inverse_optimizer(
    config: InverseOptimConfig | None = None,
    *,
    slang_backend: Any = None,
) -> AnalyticUVInverseOptimizer | MitsubaInverseOptimizer | FulgurSlangADRendererAdapter:
    """Instantiate the configured inverse material optimizer with fail-closed guards."""
    from synapse.errors import BackendUnavailableError

    cfg = config or InverseOptimConfig()
    choice = cfg.renderer_backend

    if choice == "numpy_oracle":
        return AnalyticUVInverseOptimizer(cfg)

    if choice == "fulgur_slang_ad":
        slang_opt = FulgurSlangADRendererAdapter(cfg, slang_backend=slang_backend)
        if cfg.strict_backend and not slang_opt.is_available():
            raise BackendUnavailableError(
                "strict_backend=True requested for fulgur_slang_ad, but backend is unavailable.",
                agent_fix_hint="Provide fulgur Slang AD runtime or use renderer_backend='numpy_oracle'.",
            )
        return slang_opt

    if choice == "mitsuba":
        mi_opt = MitsubaInverseOptimizer(cfg)
        if cfg.strict_backend and mi_opt._mi is None:
            raise BackendUnavailableError(
                "strict_backend=True requested for mitsuba, but Mitsuba 3 is unavailable.",
                agent_fix_hint="Install synapse[invrender] or use renderer_backend='numpy_oracle'.",
            )
        return mi_opt

    # "auto": prefer Slang AD -> Mitsuba AD -> CPU analytic Oracle (unless strict)
    slang_opt = FulgurSlangADRendererAdapter(cfg, slang_backend=slang_backend)
    if slang_opt.is_available():
        return slang_opt
    mi_opt = MitsubaInverseOptimizer(cfg)
    if mi_opt._mi is not None:
        return mi_opt
    if cfg.strict_backend:
        raise BackendUnavailableError(
            "strict_backend=True requested in 'auto' mode, but neither fulgur.diff_raster nor mitsuba is available.",
            agent_fix_hint="Install fulgur (fulgur.diff_raster) or mitsuba, or disable strict_backend.",
        )
    return AnalyticUVInverseOptimizer(cfg)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
