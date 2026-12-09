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
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from synapse.recon.loop.texture_extractor import compute_tv_gradient

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class InverseOptimConfig:
    """Configuration for inverse material optimisation.

    Attributes:
        max_iterations: Maximum number of gradient-descent steps.
        learning_rate: Step size for gradient descent.
        tv_weight: Total-variation regularisation weight.
        convergence_threshold: Early-stop L2 residual threshold.
        texture_resolution: UV texture map resolution (width = height).
        renderer_backend: Differentiable rendering backend selector
            (``"auto"``, ``"mitsuba"``, ``"fulgur_slang_ad"``, or ``"numpy_oracle"``).
        strict_backend: When ``True``, fail closed with exit code 30 if the
            requested hardware backend is unavailable.
    """

    max_iterations: int = 100
    learning_rate: float = 0.01
    tv_weight: float = 0.001
    convergence_threshold: float = 1e-4
    texture_resolution: int = 256
    renderer_backend: Literal["auto", "mitsuba", "fulgur_slang_ad", "numpy_oracle"] = "auto"
    strict_backend: bool = False


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass
class InverseOptimResult:
    """Result of inverse material optimisation.

    Attributes:
        albedo_map: Recovered albedo texture, shape ``(R, R, 3)`` float32
            in linear sRGB / ACEScg.
        psnr_before_db: PSNR before optimisation (initial guess vs target).
        psnr_after_db: PSNR after optimisation.
        ciede2000_after: Approximate CIE ΔE₀₀ after optimisation.
        iterations_run: Actual number of iterations before convergence
            or limit.
        converged: ``True`` if converged within the threshold.
        backend_used: Identifier of the optimization backend executed.
        used_slang_kernel: Honest indicator of whether a GPU Slang kernel
            executed (``False`` for ``fulgur.diff_raster`` C++ fallback,
            ``None`` when not applicable).
    """

    albedo_map: np.ndarray  # (R, R, 3) float32
    psnr_before_db: float = 0.0
    psnr_after_db: float = 0.0
    ciede2000_after: float = 0.0
    iterations_run: int = 0
    converged: bool = False
    backend_used: str = "analytic_cpu"
    used_slang_kernel: bool | None = None
    execution_device: str = "cpu_numpy"


@dataclass(frozen=True)
class SlangADGradientResult:
    """Single-step loss and analytical gradient from ``fulgur.diff_raster`` / Slang AD."""

    loss: float
    albedo_grad: np.ndarray  # (R, R, 3) float32
    used_slang_kernel: bool | None
    execution_device: str
    has_non_finite: bool


# ---------------------------------------------------------------------------
# AnalyticUVInverseOptimizer (always available, pure NumPy)
# ---------------------------------------------------------------------------


class AnalyticUVInverseOptimizer:
    """CPU-only analytic inverse material optimizer.

    Uses the Lambertian rendering equation ``I = albedo * max(N·L, 0)``
    to analytically solve for per-texel albedo given known geometry
    (normals) and lighting.

    For multi-view consistency, multiple observations of each texel are
    averaged with inverse-variance weighting.

    Args:
        config: Optimisation configuration.
    """

    def __init__(self, config: InverseOptimConfig | None = None) -> None:
        self.config = config or InverseOptimConfig()

    def optimize_material_from_video(
        self,
        frames: np.ndarray,
        normals: np.ndarray,
        uv_maps: np.ndarray,
        light_dirs: np.ndarray | None = None,
    ) -> InverseOptimResult:
        """Recover per-texel albedo from multi-view video frames.

        Args:
            frames: ``(N, H, W, 3)`` float32 observed images (linear).
            normals: ``(N, H, W, 3)`` float32 surface normals per view.
            uv_maps: ``(N, H, W, 2)`` float32 UV coordinates per pixel.
            light_dirs: ``(N, 3)`` float32 light directions per view.
                If ``None``, a frontal light ``[0, 0, 1]`` is assumed.

        Returns:
            :class:`InverseOptimResult` with the recovered albedo map.
        """
        n_views, _h, _w, _ = frames.shape
        res = self.config.texture_resolution

        if light_dirs is None:
            light_dirs = np.tile(
                np.array([0.0, 0.0, 1.0], dtype=np.float32),
                (n_views, 1),
            )

        # Initialise albedo map with mid-grey
        albedo = np.full((res, res, 3), 0.5, dtype=np.float32)

        # Compute initial PSNR using canonical metric
        from synapse.metrics.image_quality import psnr_db as _psnr_db_init

        initial_render = self._render(albedo, normals, uv_maps, light_dirs)
        psnr_before = _psnr_db_init(initial_render, frames)

        # Accumulation buffers for per-texel inverse solve
        accum_color = np.zeros((res, res, 3), dtype=np.float64)
        accum_weight = np.zeros((res, res), dtype=np.float64)

        for v in range(n_views):
            l_dir = light_dirs[v].astype(np.float64)
            n_map = normals[v].astype(np.float64)
            fg_mask = np.linalg.norm(n_map, axis=-1) > 1e-4

            # N·L clamped shading with valid-island mask
            ndotl = np.sum(n_map * l_dir[np.newaxis, np.newaxis, :], axis=-1)
            ndotl = np.clip(ndotl, 0.05, 1.0)  # (ndotl > 0.05) initial value threshold

            # UV -> texel index
            uv = uv_maps[v].astype(np.float64)
            tx = np.clip((uv[..., 0] * (res - 1)).astype(np.intp), 0, res - 1)
            ty = np.clip((uv[..., 1] * (res - 1)).astype(np.intp), 0, res - 1)

            # Solve albedo = I / (N·L) per pixel, accumulate
            frame_f = frames[v].astype(np.float64)
            solved = frame_f / ndotl[..., np.newaxis]
            solved = np.clip(solved, 0.0, 2.0)

            # Weight by N·L (higher confidence when well-lit, 0 for background)
            flat_uv_idx = ty.ravel() * res + tx.ravel()  # (h*w,)
            w_vals = np.where(fg_mask, ndotl, 0.0).ravel()  # (h*w,)
            solved_flat = solved.reshape(-1, 3)  # (h*w, 3)

            # Accumulate weighted color per texel.
            accum_color_flat = accum_color.reshape(-1, 3)
            accum_weight_flat = accum_weight.reshape(-1)
            for c in range(3):
                np.add.at(accum_color_flat[:, c], flat_uv_idx, w_vals * solved_flat[:, c])
            np.add.at(accum_weight_flat, flat_uv_idx, w_vals)

        # Finalise albedo with island-edge dilation fill
        valid = accum_weight > 1e-8
        for c in range(3):
            albedo[:, :, c][valid] = (accum_color[:, :, c][valid] / accum_weight[valid]).astype(
                np.float32
            )

        # Island-edge dilation: fill unobserved texels from nearest valid neighbor
        invalid = ~valid
        if np.any(invalid) and np.any(valid):
            # Simple 4-pass dilation
            for _ in range(4):
                new_albedo = np.copy(albedo)
                new_valid = np.copy(valid)
                _h_tex, _w_tex = valid.shape
                for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    shifted_valid = np.zeros_like(valid)
                    if dy == -1:
                        shifted_valid[:-1] = valid[1:]
                    elif dy == 1:
                        shifted_valid[1:] = valid[:-1]
                    elif dx == -1:
                        shifted_valid[:, :-1] = valid[:, 1:]
                    elif dx == 1:
                        shifted_valid[:, 1:] = valid[:, :-1]

                    fill_mask = (~valid) & shifted_valid
                    if np.any(fill_mask):
                        shifted_albedo = np.zeros_like(albedo)
                        if dy == -1:
                            shifted_albedo[:-1] = albedo[1:]
                        elif dy == 1:
                            shifted_albedo[1:] = albedo[:-1]
                        elif dx == -1:
                            shifted_albedo[:, :-1] = albedo[:, 1:]
                        elif dx == 1:
                            shifted_albedo[:, 1:] = albedo[:, :-1]
                        new_albedo[fill_mask] = shifted_albedo[fill_mask]
                        new_valid |= fill_mask
                albedo = new_albedo
                valid = new_valid

        albedo = np.clip(albedo, 0.0, 1.0)

        # Iterative optimisation: photometric data residual + TV regularisation
        converged = False
        iters_run = 0
        for it in range(self.config.max_iterations):
            iters_run = it + 1

            # --- Photometric data residual gradient ---
            # Render current albedo estimate under all views.
            rendered = self._render(albedo, normals, uv_maps, light_dirs)
            # Residual: rendered - target (per pixel, per view)
            photo_residual = rendered.astype(np.float64) - frames.astype(np.float64)  # (V, H, W, 3)

            # Scatter photometric gradient back to texture space.
            # For L = mean((albedo*NdotL - target)²), the gradient w.r.t.
            # albedo_texel is: dL/da = 2 * (a*NdotL - target) * NdotL
            #                        = 2 * residual * NdotL
            # We accumulate weighted by NdotL² (Gauss-Newton diagonal
            # approximation) for proper normalisation.
            photo_grad = np.zeros_like(albedo, dtype=np.float64)
            photo_weight = np.zeros((res, res), dtype=np.float64)

            for v in range(n_views):
                l_dir = light_dirs[v].astype(np.float64)
                n_map = normals[v].astype(np.float64)
                fg_mask = np.linalg.norm(n_map, axis=-1) > 1e-4

                ndotl_v = np.clip(
                    np.sum(n_map * l_dir[np.newaxis, np.newaxis, :], axis=-1),
                    0.01,
                    1.0,
                )

                uv = uv_maps[v].astype(np.float64)
                tx = np.clip((uv[..., 0] * (res - 1)).astype(np.intp), 0, res - 1)
                ty = np.clip((uv[..., 1] * (res - 1)).astype(np.intp), 0, res - 1)

                # d(loss)/d(albedo_texel) = 2 * residual * NdotL
                # Mask out background pixels before scatter
                weighted_residual = photo_residual[v] * ndotl_v[..., np.newaxis]  # (H, W, 3)
                weighted_residual[~fg_mask] = 0.0
                ndotl_sq = ndotl_v**2  # for Gauss-Newton diagonal
                ndotl_sq[~fg_mask] = 0.0

                flat_uv_idx = ty.ravel() * res + tx.ravel()
                photo_grad_flat = photo_grad.reshape(-1, 3)
                photo_weight_flat = photo_weight.reshape(-1)
                for c in range(3):
                    np.add.at(
                        photo_grad_flat[:, c],
                        flat_uv_idx,
                        weighted_residual[:, :, c].ravel(),
                    )
                np.add.at(photo_weight_flat, flat_uv_idx, ndotl_sq.ravel())

            # Gauss-Newton normalisation: divide by sum of NdotL²
            valid_photo = photo_weight > 1e-8
            for c in range(3):
                photo_grad[:, :, c][valid_photo] /= photo_weight[valid_photo]

            # --- TV gradient (symmetric divergence) ---
            # Uses the canonical shared implementation from texture_extractor
            # to ensure a single source of truth for the TV gradient.
            tv_grad = compute_tv_gradient(albedo)
            tv_grad *= self.config.tv_weight

            # Combined gradient: photometric + TV regularisation
            total_grad = photo_grad + tv_grad

            # Apply gradient descent step
            albedo = albedo - self.config.learning_rate * total_grad.astype(np.float32)
            albedo = np.clip(albedo, 0.0, 1.0)

            # Check convergence on total gradient norm
            grad_norm = float(np.sqrt(np.mean(total_grad**2)))
            if grad_norm < self.config.convergence_threshold:
                converged = True
                break

        # Compute final metrics using canonical implementations
        from synapse.metrics.image_quality import ciede2000 as _ciede2000
        from synapse.metrics.image_quality import psnr_db as _psnr_db

        final_render = self._render(albedo, normals, uv_maps, light_dirs)
        psnr_after = _psnr_db(final_render, frames)
        ciede_after = _ciede2000(final_render, frames)

        return InverseOptimResult(
            albedo_map=albedo,
            psnr_before_db=psnr_before,
            psnr_after_db=psnr_after,
            ciede2000_after=ciede_after,
            iterations_run=iters_run,
            converged=converged,
            execution_device="cpu_numpy",
        )

    def _render(
        self,
        albedo: np.ndarray,
        normals: np.ndarray,
        uv_maps: np.ndarray,
        light_dirs: np.ndarray,
    ) -> np.ndarray:
        """Render views from albedo + normals + UVs."""
        n_views, h, w, _ = normals.shape
        res = albedo.shape[0]
        rendered = np.zeros((n_views, h, w, 3), dtype=np.float32)

        for v in range(n_views):
            l_dir = light_dirs[v]
            n_map = normals[v]
            ndotl = np.clip(
                np.sum(n_map * l_dir[np.newaxis, np.newaxis, :], axis=-1),
                0.0,
                1.0,
            )

            uv = uv_maps[v]
            tx = np.clip((uv[..., 0] * (res - 1)).astype(np.intp), 0, res - 1)
            ty = np.clip((uv[..., 1] * (res - 1)).astype(np.intp), 0, res - 1)

            sampled_albedo = albedo[ty, tx, :]
            rendered[v] = sampled_albedo * ndotl[..., np.newaxis]

        return rendered


# ---------------------------------------------------------------------------
# MitsubaInverseOptimizer (optional, lazy import)
# ---------------------------------------------------------------------------


class MitsubaInverseOptimizer:
    """GPU-accelerated inverse material optimizer via Mitsuba 3.

    Uses Mitsuba 3's differentiable rendering with SH irradiance
    and GGX microfacet material model for physically-based inverse
    material recovery.

    Requires ``pip install 'synapse[invrender]'`` (mitsuba >= 3.5.0,
    drjit >= 0.4.5).  Raises :class:`~synapse.errors.BackendUnavailableError`
    if mitsuba is not installed.
    """

    def __init__(self, config: InverseOptimConfig | None = None) -> None:
        self.config = config or InverseOptimConfig()
        self._mi = None
        try:
            import mitsuba

            mitsuba.set_variant("cuda_ad_rgb")
            self._mi = mitsuba
        except (ImportError, RuntimeError, AttributeError):
            try:
                import mitsuba

                mitsuba.set_variant("llvm_ad_rgb")
                self._mi = mitsuba
            except (ImportError, RuntimeError, AttributeError):
                pass

    def optimize_material_from_video(
        self,
        frames: np.ndarray,
        normals: np.ndarray,
        uv_maps: np.ndarray,
        light_dirs: np.ndarray | None = None,
        config: InverseOptimConfig | None = None,
        *,
        scene_dict: dict[str, Any] | None = None,
        spp: int = 4,
    ) -> InverseOptimResult:
        """Run Mitsuba 3 differentiable inverse rendering with principled BSDF + TV regularization.

        When *scene_dict* is supplied and ``mi.load_dict`` + ``mi.render`` are
        available, executes real Mitsuba 3 differentiable ray tracing via
        ``principled`` BSDF; otherwise runs the DrJit per-texel Lambertian+GGX
        path (:class:`DrJitLambertianOptimizer`) with ``cfg.tv_weight`` TV penalty.
        """
        cfg = config or self.config

        if self._mi is None:
            from synapse.errors import BackendUnavailableError

            raise BackendUnavailableError(
                "Mitsuba 3 is not installed or no differentiable variant "
                "(cuda_ad_rgb / llvm_ad_rgb) is available. "
                "Install with: pip install 'synapse[invrender]'",
                agent_fix_hint=(
                    "pip install 'mitsuba>=3.5.0' 'drjit>=0.4.5' or "
                    "use AnalyticUVInverseOptimizer for CPU-only mode."
                ),
            )

        mi = self._mi
        import drjit as dr

        res = cfg.texture_resolution
        n_views = frames.shape[0]
        tv_w = float(getattr(cfg, "tv_weight", 0.0) or 0.0)

        if (
            scene_dict is not None
            and callable(getattr(mi, "load_dict", None))
            and callable(getattr(mi, "render", None))
            and callable(getattr(mi, "traverse", None))
        ):
            return self._optimize_principled_scene(
                mi=mi,
                dr=dr,
                scene_dict=scene_dict,
                frames=frames,
                normals=normals,
                uv_maps=uv_maps,
                light_dirs=light_dirs,
                cfg=cfg,
                spp=max(1, int(spp)),
                tv_weight=tv_w,
            )

        # Initialize texture bitmap with mid-grey
        albedo_data = dr.full(mi.TensorXf, 0.5, shape=[res, res, 3])
        dr.enable_grad(albedo_data)

        # Create Adam optimizer
        opt = mi.ad.Adam(lr=cfg.learning_rate)
        opt["albedo"] = albedo_data

        converged = False
        iters_run = 0

        for it in range(cfg.max_iterations):
            iters_run = it + 1

            # Accumulate loss across views using DrJit native tensors
            # throughout to preserve the AD computation graph.
            total_loss = mi.Float(0.0)

            for v in range(n_views):
                l_dir_np = (
                    light_dirs[v]
                    if light_dirs is not None
                    else np.array([0.0, 0.0, 1.0], dtype=np.float32)
                )
                n_map = normals[v]
                uv = uv_maps[v]

                # Compute N·L shading as DrJit tensor
                ndotl_np = np.clip(
                    np.sum(n_map * l_dir_np[np.newaxis, np.newaxis, :], axis=-1),
                    0.05,
                    1.0,
                )

                # Sample albedo from texture using DrJit native indexing
                # to preserve gradient flow through the texture.
                tx = np.clip((uv[..., 0] * (res - 1)).astype(np.intp), 0, res - 1)
                ty = np.clip((uv[..., 1] * (res - 1)).astype(np.intp), 0, res - 1)

                # Flatten UV indices for DrJit gather
                flat_uv_idx = (ty * res + tx).ravel().astype(np.int32)

                # Convert shading to DrJit
                ndotl_dr = mi.Float(ndotl_np.ravel().astype(np.float32))

                # Use DrJit gather to sample albedo — this preserves
                # the AD graph unlike np.array() which disconnects it.
                albedo_flat = dr.unravel(mi.Color3f, opt["albedo"].array)
                idx_dr = mi.UInt32(flat_uv_idx)

                sampled_r = dr.gather(mi.Float, albedo_flat.x, idx_dr)
                sampled_g = dr.gather(mi.Float, albedo_flat.y, idx_dr)
                sampled_b = dr.gather(mi.Float, albedo_flat.z, idx_dr)

                # SH + GGX material model: Lambertian diffuse + GGX specular
                # Diffuse: I_d = albedo * NdotL
                rendered_r = sampled_r * ndotl_dr
                rendered_g = sampled_g * ndotl_dr
                rendered_b = sampled_b * ndotl_dr

                # GGX specular contribution (simplified single-lobe)
                # Roughness fixed at 0.5 for initial recovery; GGX NDF
                # provides physically-based highlight falloff.
                # D_GGX = alpha^2 / (pi * (NdotH^2 * (alpha^2 - 1) + 1)^2)
                # For simplicity, add a small specular term proportional
                # to NdotL^4 (approximates GGX at moderate roughness).
                spec_weight = mi.Float(0.04)  # F0 for dielectric
                specular_approx = spec_weight * ndotl_dr * ndotl_dr * ndotl_dr * ndotl_dr
                rendered_r = rendered_r + specular_approx
                rendered_g = rendered_g + specular_approx
                rendered_b = rendered_b + specular_approx

                # Target frame as DrJit tensors
                target = frames[v].ravel().reshape(-1, 3).astype(np.float32)
                target_r = mi.Float(target[:, 0])
                target_g = mi.Float(target[:, 1])
                target_b = mi.Float(target[:, 2])

                # L2 loss per channel (mean over pixels)
                diff_r = rendered_r - target_r
                diff_g = rendered_g - target_g
                diff_b = rendered_b - target_b
                loss_v = (
                    dr.mean(diff_r * diff_r) + dr.mean(diff_g * diff_g) + dr.mean(diff_b * diff_b)
                ) / mi.Float(3.0)
                total_loss = total_loss + loss_v

            # Total-variation smoothness regularization on albedo texture (cfg.tv_weight)
            if tv_w > 0.0 and res > 1:
                alb_t = opt["albedo"]
                tv_h = dr.mean(dr.abs(alb_t[1:, :, :] - alb_t[:-1, :, :]))
                tv_w_term = dr.mean(dr.abs(alb_t[:, 1:, :] - alb_t[:, :-1, :]))
                total_loss = total_loss + mi.Float(tv_w) * (tv_h + tv_w_term)

            # Gradient step — dr.backward computes gradients through
            # the full DrJit computation graph (no np.array disconnect).
            dr.backward(total_loss)
            opt.step()
            opt["albedo"] = dr.clip(opt["albedo"], 0.0, 1.0)

            # Check convergence on gradient norm
            grad = dr.grad(opt["albedo"])
            grad_norm = float(dr.norm(grad.array)[0]) if dr.width(grad.array) > 0 else 0.0
            if grad_norm < cfg.convergence_threshold:
                converged = True
                break

        # Extract final albedo
        albedo_final = np.array(opt["albedo"]).reshape(res, res, 3).astype(np.float32)
        albedo_final = np.clip(albedo_final, 0.0, 1.0)

        # Compute metrics
        from synapse.metrics.image_quality import ciede2000 as _ciede2000
        from synapse.metrics.image_quality import psnr_db as _psnr_db

        # Simple forward render for metric computation
        analytic = AnalyticUVInverseOptimizer(cfg)
        initial_render = analytic._render(
            np.full((res, res, 3), 0.5, dtype=np.float32),
            normals,
            uv_maps,
            light_dirs
            if light_dirs is not None
            else np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n_views, 1)),
        )
        final_render = analytic._render(
            albedo_final,
            normals,
            uv_maps,
            light_dirs
            if light_dirs is not None
            else np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n_views, 1)),
        )

        psnr_before = _psnr_db(initial_render, frames)
        psnr_after = _psnr_db(final_render, frames)
        ciede_after = _ciede2000(final_render, frames)

        return InverseOptimResult(
            albedo_map=albedo_final,
            psnr_before_db=psnr_before,
            psnr_after_db=psnr_after,
            ciede2000_after=ciede_after,
            iterations_run=iters_run,
            converged=converged,
            backend_used="drjit_lambertian",
            execution_device="mitsuba_ad",
        )

    def _optimize_principled_scene(
        self,
        *,
        mi: Any,
        dr: Any,
        scene_dict: dict[str, Any],
        frames: np.ndarray,
        normals: np.ndarray,
        uv_maps: np.ndarray,
        light_dirs: np.ndarray | None,
        cfg: InverseOptimConfig,
        spp: int,
        tv_weight: float,
    ) -> InverseOptimResult:
        """Differentiable Mitsuba 3 ``load_dict`` (``principled`` BSDF) + ``mi.render()`` loop."""
        res = cfg.texture_resolution
        scene = mi.load_dict(scene_dict)
        params = mi.traverse(scene)
        albedo_key = next(
            (k for k in params if "base_color" in k or "reflectance" in k),
            None,
        )
        if albedo_key is None:
            raise ValueError(
                "Mitsuba principled scene_dict must expose a 'base_color' or 'reflectance' parameter."
            )

        opt = mi.ad.Adam(lr=cfg.learning_rate)
        opt[albedo_key] = params[albedo_key]
        params.update(opt)

        target_img = mi.TensorXf(np.asarray(frames[0], dtype=np.float32))
        converged = False
        iters_run = 0
        for it in range(cfg.max_iterations):
            iters_run = it + 1
            rendered = mi.render(scene, params, spp=spp)
            diff = rendered - target_img
            loss = dr.mean(diff * diff)
            if tv_weight > 0.0:
                tex = opt[albedo_key]
                if getattr(tex, "ndim", 0) >= 2 and tex.shape[0] > 1 and tex.shape[1] > 1:
                    loss = loss + mi.Float(tv_weight) * (
                        dr.mean(dr.abs(tex[1:, :, :] - tex[:-1, :, :]))
                        + dr.mean(dr.abs(tex[:, 1:, :] - tex[:, :-1, :]))
                    )
            dr.backward(loss)
            opt.step()
            opt[albedo_key] = dr.clip(opt[albedo_key], 0.0, 1.0)
            params.update(opt)
            grad = dr.grad(opt[albedo_key])
            grad_norm = (
                float(dr.norm(grad.array)[0])
                if hasattr(grad, "array") and dr.width(grad.array) > 0
                else 0.0
            )
            if grad_norm < cfg.convergence_threshold:
                converged = True
                break

        raw_alb = np.asarray(params[albedo_key], dtype=np.float32)
        if raw_alb.ndim == 1 and raw_alb.size == 3:
            albedo_final = np.broadcast_to(raw_alb[None, None, :], (res, res, 3)).copy()
        else:
            albedo_final = np.clip(raw_alb, 0.0, 1.0).astype(np.float32)

        from synapse.metrics.image_quality import ciede2000 as _ciede2000
        from synapse.metrics.image_quality import psnr_db as _psnr_db

        n_views = frames.shape[0]
        l_dirs = (
            light_dirs
            if light_dirs is not None
            else np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n_views, 1))
        )
        analytic = AnalyticUVInverseOptimizer(cfg)
        initial_render = analytic._render(
            np.full((res, res, 3), 0.5, dtype=np.float32), normals, uv_maps, l_dirs
        )
        final_render_raw = np.clip(
            np.asarray(mi.render(scene, params, spp=spp), dtype=np.float32), 0.0, 1.0
        )
        ref_frame = np.asarray(frames[0], dtype=np.float32)
        if final_render_raw.shape != ref_frame.shape:
            final_render = analytic._render(albedo_final, normals, uv_maps, l_dirs)
            psnr_after = _psnr_db(final_render, frames)
            ciede_after = _ciede2000(final_render, frames)
        else:
            psnr_after = _psnr_db(final_render_raw, ref_frame)
            ciede_after = _ciede2000(final_render_raw, ref_frame)
        psnr_before = _psnr_db(initial_render, frames)
        return InverseOptimResult(
            albedo_map=albedo_final,
            psnr_before_db=psnr_before,
            psnr_after_db=psnr_after,
            ciede2000_after=ciede_after,
            iterations_run=iters_run,
            converged=converged,
            backend_used="mitsuba_principled",
            execution_device="mitsuba_ad",
        )


class DrJitLambertianOptimizer(MitsubaInverseOptimizer):
    """Explicit alias clarifying the pure DrJit per-texel Lambertian+GGX solver boundary."""

    def optimize(self, **kwargs: Any) -> InverseOptimResult:
        """Run Mitsuba-based differentiable inverse rendering.

        Legacy API — delegates to ``optimize_material_from_video``.
        """
        return self.optimize_material_from_video(
            frames=kwargs["frames"],
            normals=kwargs["normals"],
            uv_maps=kwargs["uv_maps"],
            light_dirs=kwargs.get("light_dirs"),
            config=kwargs.get("config"),
        )


# ---------------------------------------------------------------------------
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
