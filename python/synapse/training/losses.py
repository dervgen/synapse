"""Training losses for LoRA fine-tuning.

Provides differentiable PyTorch loss functions that preserve the full
``autograd`` gradient chain for back-propagation:

- ``FlowMatchingLoss``: Rectified flow velocity field MSE
- ``EdgePreservingLoss``: Sobel-gradient edge consistency
- ``NormalReconstructionLoss``: Cosine angular distance on normals
- ``DiffusionDPOLoss``: Flow-matching DPO preference loss (with reference model)

Legacy numpy-only helpers are retained as module-level functions for
backward-compatible CPU evaluation (used by existing tests and offline
metrics).

Heavy dependencies are lazy-imported inside classes/functions.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from synapse.observability import get_probe

# ===================================================================
# Differentiable PyTorch loss classes
# ===================================================================


def _align_mask_for_loss(mask: Any, target: Any, torch_mod: Any) -> Any:
    """Broadcast or pool *mask* into a float32 tensor in [0, 1] matching *target*."""
    m = torch_mod.as_tensor(mask, dtype=torch_mod.float32, device=target.device)
    m = m.clamp(0.0, 1.0)
    if m.shape == target.shape:
        return m

    # 3D sequence / token tensor [B, L, D] with [B, L] or [L] mask
    if target.ndim == 3 and m.ndim == 2 and m.shape == target.shape[:2]:
        return m.unsqueeze(-1)
    if target.ndim == 3 and m.ndim == 1 and m.shape[0] == target.shape[1]:
        return m.view(1, -1, 1)

    # 5D video tensor [B, C, T, H, W] with [B, H', W'] or [H', W'] spatial mask
    if target.ndim == 5 and m.ndim == 3 and m.shape[0] == target.shape[0]:
        if m.shape[1:] == target.shape[3:]:
            return m.unsqueeze(1).unsqueeze(1)
        m = m.unsqueeze(1).unsqueeze(1)
        if m.shape[3:] != target.shape[3:]:
            m = torch_mod.nn.functional.adaptive_avg_pool3d(
                m, (1, target.shape[3], target.shape[4])
            )
        return m.clamp(0.0, 1.0)
    if target.ndim == 5 and m.ndim == 2:
        m = m.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        if m.shape[3:] != target.shape[3:]:
            m = torch_mod.nn.functional.adaptive_avg_pool3d(
                m, (1, target.shape[3], target.shape[4])
            )
        return m.clamp(0.0, 1.0)

    if m.ndim == target.ndim - 1:
        if target.ndim >= 3 and m.shape[0] == target.shape[0] and m.shape[1:] == target.shape[2:]:
            m = m.unsqueeze(1)
        elif m.shape == target.shape[1:]:
            m = m.unsqueeze(0)
        else:
            m = m.unsqueeze(1)

    while m.ndim < target.ndim:
        m = m.unsqueeze(0)

    if m.ndim == 5 and m.shape[2:] != target.shape[2:]:
        m = torch_mod.nn.functional.adaptive_avg_pool3d(m, target.shape[2:])
    elif m.ndim == 4 and m.shape[2:] != target.shape[2:]:
        m = torch_mod.nn.functional.adaptive_avg_pool2d(m, target.shape[2:])
    elif m.ndim == 3 and m.shape[1:] != target.shape[1:]:
        m = torch_mod.nn.functional.adaptive_avg_pool2d(m.unsqueeze(1), target.shape[1:]).squeeze(1)

    return m.clamp(0.0, 1.0)


class FlowMatchingLoss:
    """Rectified flow velocity field MSE (differentiable).

    Computes::

        E[||v_pred - (x_1 - x_0)||_2^2]

    All ops use pure ``torch`` tensor math — no ``np.asarray``
    graph breaks.
    """

    def __call__(
        self,
        v_pred: Any,
        x_1: Any,
        x_0: Any,
        mask: Any | None = None,
        background_weight: float = 0.0,
        velocity_convention: str = "legacy_rectified",
    ) -> Any:
        """Compute flow-matching MSE loss with optional spatial mask weighting.

        Args:
            v_pred: Predicted velocity field (torch.Tensor).
            x_1: Target sample (noise-free data), same shape.
            x_0: Source sample (pure noise), same shape.
            mask: Optional foreground spatial/spatiotemporal mask in ``[0, 1]``.
            background_weight: Weight multiplier assigned to background
                regions where ``mask == 0`` (default ``0.0``).
            velocity_convention: ``"wan_diffusers"`` uses Diffusers Wan
                ``FlowMatchEulerDiscreteScheduler`` target ``v = x_0 - x_1``
                (``eps - x_data``); ``"legacy_rectified"`` uses ``x_1 - x_0``.

        Returns:
            Scalar torch.Tensor loss (retains grad).
        """
        import torch

        v_pred = torch.as_tensor(v_pred).float()
        x_1 = torch.as_tensor(x_1).float()
        x_0 = torch.as_tensor(x_0).float()
        target = x_0 - x_1 if velocity_convention == "wan_diffusers" else x_1 - x_0
        diff_sq = (v_pred - target) ** 2
        if mask is None:
            return torch.mean(diff_sq)

        aligned = _align_mask_for_loss(mask, diff_sq, torch)
        bg_w = max(float(background_weight), 0.0)
        weights = (aligned * (1.0 - bg_w) + bg_w).expand_as(diff_sq)
        denom = weights.sum()
        weighted_mean = (diff_sq * weights).sum() / denom.clamp(min=1e-8)
        zero_guard = (diff_sq * 0.0).sum()
        return torch.where(denom > 1e-8, weighted_mean, zero_guard)


class EdgePreservingLoss:
    """Sobel-gradient edge alignment loss (differentiable).

    Computes 2D Sobel gradient magnitude on both inputs and returns
    the mean absolute difference. Fully differentiable through
    ``torch`` convolutions. Supports 2D [H, W], 3D [C, H, W], 4D [B, C, H, W],
    and 5D [B, C, T, H, W] tensors.
    """

    def __call__(
        self,
        z_pred: Any,
        depth_latent: Any,
    ) -> Any:
        """Compute edge-preserving loss.

        Args:
            z_pred: Predicted denoised latent ``[H, W]``, ``[C, H, W]``,
                ``[B, C, H, W]``, or ``[B, C, T, H, W]`` (torch.Tensor).
            depth_latent: Depth latent, same spatial/temporal shape.

        Returns:
            Scalar torch.Tensor loss (retains grad).
        """
        import torch
        import torch.nn.functional as torch_f

        z = torch.as_tensor(z_pred, dtype=torch.float32)
        d = torch.as_tensor(depth_latent, dtype=torch.float32)

        if z.ndim == 2:
            z_batch = z.unsqueeze(0).unsqueeze(0)
            d_batch = d.unsqueeze(0).unsqueeze(0)
        elif z.ndim == 3:
            z_batch = z.mean(dim=0, keepdim=True).unsqueeze(0)
            d_batch = d.mean(dim=0, keepdim=True).unsqueeze(0)
        elif z.ndim == 4:
            z_batch = z.mean(dim=1, keepdim=True)
            d_batch = d.mean(dim=1, keepdim=True)
        elif z.ndim == 5:
            b, c, t, h, w = z.shape
            z_flat = z.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
            d_flat = d.permute(0, 2, 1, 3, 4).reshape(b * t, -1, h, w)
            z_batch = z_flat.mean(dim=1, keepdim=True)
            d_batch = d_flat.mean(dim=1, keepdim=True)
        else:
            raise ValueError(f"Unsupported tensor ndim {z.ndim} for EdgePreservingLoss")

        grad_z = self._sobel_magnitude_batch(z_batch, torch_f)
        grad_d = self._sobel_magnitude_batch(d_batch, torch_f)
        return torch.mean(torch.abs(grad_z - grad_d))

    @staticmethod
    def _sobel_magnitude_batch(
        x: Any,
        functional_mod: Any,
    ) -> Any:
        """Compute Sobel gradient magnitude on [N, 1, H, W] via conv2d."""
        import torch

        h, w = x.shape[-2], x.shape[-1]
        if h <= 2 or w <= 2:
            return torch.zeros_like(x)

        sobel_x = (
            torch.tensor(
                [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                dtype=torch.float32,
                device=x.device,
            )
            .unsqueeze(0)
            .unsqueeze(0)
        )
        sobel_y = (
            torch.tensor(
                [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                dtype=torch.float32,
                device=x.device,
            )
            .unsqueeze(0)
            .unsqueeze(0)
        )

        x_pad = functional_mod.pad(x, (1, 1, 1, 1), mode="replicate")
        gx = functional_mod.conv2d(x_pad, sobel_x, padding=0)
        gy = functional_mod.conv2d(x_pad, sobel_y, padding=0)
        mag = torch.sqrt(gx * gx + gy * gy + 1e-8)
        return mag

    @classmethod
    def _sobel_magnitude(
        cls,
        img: Any,
        functional_mod: Any,
    ) -> Any:
        """Backward-compatible helper for 2D inputs."""
        import torch

        img_t = torch.as_tensor(img, dtype=torch.float32)
        if img_t.ndim == 2:
            img_t = img_t.unsqueeze(0).unsqueeze(0)
        elif img_t.ndim == 3:
            img_t = img_t.unsqueeze(0)
        mag = cls._sobel_magnitude_batch(img_t, functional_mod)
        return mag.squeeze(0).squeeze(0)


_latent_geometry_probe_cls: type | None = None


def _get_latent_geometry_probe_class() -> type:
    """Return a ``torch.nn.Module`` LatentGeometryProbe class, created once."""
    global _latent_geometry_probe_cls
    if _latent_geometry_probe_cls is not None:
        return _latent_geometry_probe_cls

    import torch

    class _LatentGeometryProbeImpl(torch.nn.Module):  # type: ignore[misc]
        """Lightweight 1x1x1 convolutional probe projecting 16-channel DiT latent
        velocity to geometric fields (1-ch depth or 3-ch normal).

        Subclasses ``nn.Module`` so it can be registered with AdamW and
        participates in ``named_parameters()`` / ``state_dict()``."""

        def __init__(self, in_channels: int = 16, out_channels: int = 3) -> None:
            super().__init__()
            self.in_channels = in_channels
            self.out_channels = out_channels
            self._conv = torch.nn.Conv3d(in_channels, out_channels, kernel_size=1)

        def forward(self, z: Any) -> Any:
            return self._conv(z)

    _latent_geometry_probe_cls = _LatentGeometryProbeImpl
    return _latent_geometry_probe_cls


class LatentGeometryProbe:
    """Factory wrapper for the lazy-imported ``nn.Module`` LatentGeometryProbe.

    Calling ``LatentGeometryProbe(...)`` returns an ``nn.Module`` instance
    so it can be registered with an optimizer, while keeping ``torch``
    lazy-imported."""

    def __new__(cls, in_channels: int = 16, out_channels: int = 3) -> Any:
        klass = _get_latent_geometry_probe_class()
        return klass(in_channels, out_channels)


class NormalReconstructionLoss:
    """Cosine angular distance on normals (differentiable).

    Computes::

        L_normal = mean(1 - <n_pred, n_gt>) over masked region.
    """

    def __call__(
        self,
        n_pred: Any,
        n_gt: Any,
        mask: Any | None = None,
    ) -> Any:
        """Compute normal reconstruction loss.

        Args:
            n_pred: Predicted normal field ``[H, W, 3]`` or ``[3, H, W]``.
            n_gt: Ground-truth normal field, same shape.
            mask: Optional ``[H, W]`` foreground mask.

        Returns:
            Scalar torch.Tensor loss (retains grad).
        """
        import torch

        n_p = torch.as_tensor(n_pred, dtype=torch.float32)
        n_g = torch.as_tensor(n_gt, dtype=torch.float32)

        # Handle various tensor layouts: [3, H, W], [B, 3, H, W], [B, C, T, H, W]
        is_5d = n_p.ndim == 5
        if is_5d:
            # Video: [B, C, T, H, W] → slice [:3] BEFORE permute/reshape so C > 3 never crashes
            if n_p.shape[1] > 3:
                n_p = n_p[:, :3]
            if n_g.ndim == 5 and n_g.shape[1] > 3:
                n_g = n_g[:, :3]
            b, c_p, t, h, w = n_p.shape
            n_p = n_p.permute(0, 2, 3, 4, 1).reshape(b * t, h, w, c_p)
            n_g = n_g.permute(0, 2, 3, 4, 1).reshape(b * t, h, w, n_g.shape[1])
        elif n_p.ndim == 4:
            # Batch: [B, C, H, W] → [B, H, W, C]
            n_p = n_p.permute(0, 2, 3, 1)
            n_g = n_g.permute(0, 2, 3, 1)
        elif n_p.ndim == 3 and n_p.shape[0] == 3:
            # If channel-first [3, H, W], transpose to [H, W, 3]
            n_p = n_p.permute(1, 2, 0)
        if n_g.ndim == 3 and n_g.shape[0] == 3:
            n_g = n_g.permute(1, 2, 0)

        # Ensure only 3-channel normals are used
        if n_p.shape[-1] > 3:
            n_p = n_p[..., :3]
        if n_g.shape[-1] > 3:
            n_g = n_g[..., :3]

        # L2-normalise
        eps = 1e-8
        n_p = n_p / (torch.linalg.norm(n_p, dim=-1, keepdim=True) + eps)
        n_g = n_g / (torch.linalg.norm(n_g, dim=-1, keepdim=True) + eps)

        cos_sim = torch.sum(n_p * n_g, dim=-1)
        cos_sim = torch.clamp(cos_sim, -1.0, 1.0)
        loss_map = 1.0 - cos_sim

        if mask is not None:
            fg = torch.as_tensor(mask, dtype=torch.float32, device=loss_map.device) > 0
            if is_5d:
                if fg.ndim == 5 and fg.shape[1] == 1:
                    fg = fg.squeeze(1)
                if fg.ndim == 4:
                    fg = fg.reshape(-1, fg.shape[-2], fg.shape[-1])
            elif fg.ndim == 4 and fg.shape[1] == 1 and loss_map.ndim == 3:
                fg = fg.squeeze(1)
            if fg.any():
                return torch.mean(loss_map[fg])
            return (n_p * 0.0).sum()

        return torch.mean(loss_map)


class DiffusionDPOLoss:
    """Flow-matching DPO preference loss (differentiable).

    Computes the Diffusion-DPO objective (Wallace et al., CVPR 2024)::

        -log(sigmoid(-beta * ((err_theta_w - err_ref_w)
                              - (err_theta_l - err_ref_l))))

    Fully differentiable through ``torch.nn.functional.softplus``.
    """

    def __init__(
        self,
        beta: float = 500.0,
        background_weight: float = 0.05,
    ) -> None:
        self.beta = float(beta)
        self.background_weight = float(background_weight)

    @staticmethod
    def _weighted_mse(
        pred: Any,
        target: Any,
        weight_map: Any | None,
        dims: tuple[int, ...],
        torch_mod: Any,
    ) -> Any:
        sq_err = (pred - target) ** 2
        if weight_map is None:
            return torch_mod.mean(sq_err, dim=dims)
        w_exp = weight_map.expand_as(pred)
        denom = torch_mod.clamp(torch_mod.sum(w_exp, dim=dims), min=1e-8)
        return torch_mod.sum(w_exp * sq_err, dim=dims) / denom

    def _compute_single_weight_dpo(
        self,
        v_tw: Any,
        v_tl: Any,
        v_rw: Any,
        v_rl: Any,
        tw: Any,
        tl: Any,
        weight_map: Any | None,
        segment_weights: Any | None,
        torch_mod: Any,
    ) -> tuple[Any, Any, Any]:
        """Compute scalar loss plus preferred/rejected error summaries."""
        dims = tuple(range(1, v_tw.ndim)) if v_tw.ndim > 1 else (0,)

        if segment_weights is not None:
            sw = torch_mod.as_tensor(segment_weights, dtype=torch_mod.float32, device=v_tw.device)
            if sw.ndim == 0:
                sw = sw.unsqueeze(0)
            bsz = v_tw.shape[0] if v_tw.ndim > 1 else 1
            if sw.ndim == 1:
                sw = sw.unsqueeze(0).expand(bsz, -1)

            # Determine temporal axis: dim 2 for 5D [B,C,T,H,W] or dim 1 for 3D [B,T,D]
            temp_axis: int | None = None
            if v_tw.ndim >= 5:
                temp_axis = 2
            elif v_tw.ndim == 3 and v_tw.shape[1] >= int(sw.shape[-1]):
                temp_axis = 1

            if temp_axis is not None:
                num_t = int(v_tw.shape[temp_axis])
                k_segs = int(sw.shape[-1])
                e_tw_list, e_tl_list, e_rw_list, e_rl_list = [], [], [], []
                for seg_idx in range(k_segs):
                    start = min((seg_idx * num_t) // k_segs, max(num_t - 1, 0))
                    end = max(start + 1, ((seg_idx + 1) * num_t) // k_segs)
                    end = min(end, num_t)
                    sl = [slice(None)] * v_tw.ndim
                    sl[temp_axis] = slice(start, end)
                    sl_tup = tuple(sl)

                    w_seg = None
                    if weight_map is not None:
                        w_sl = [slice(None)] * weight_map.ndim
                        if weight_map.ndim > temp_axis and weight_map.shape[temp_axis] == num_t:
                            w_sl[temp_axis] = slice(start, end)
                        w_seg = weight_map[tuple(w_sl)]

                    e_tw_list.append(
                        self._weighted_mse(v_tw[sl_tup], tw[sl_tup], w_seg, dims, torch_mod)
                    )
                    e_tl_list.append(
                        self._weighted_mse(v_tl[sl_tup], tl[sl_tup], w_seg, dims, torch_mod)
                    )
                    e_rw_list.append(
                        self._weighted_mse(v_rw[sl_tup], tw[sl_tup], w_seg, dims, torch_mod)
                    )
                    e_rl_list.append(
                        self._weighted_mse(v_rl[sl_tup], tl[sl_tup], w_seg, dims, torch_mod)
                    )

                e_tw_seg = torch_mod.stack(e_tw_list, dim=-1)
                e_tl_seg = torch_mod.stack(e_tl_list, dim=-1)
                e_rw_seg = torch_mod.stack(e_rw_list, dim=-1)
                e_rl_seg = torch_mod.stack(e_rl_list, dim=-1)
            else:
                e_tw_base = self._weighted_mse(v_tw, tw, weight_map, dims, torch_mod)
                e_tl_base = self._weighted_mse(v_tl, tl, weight_map, dims, torch_mod)
                e_rw_base = self._weighted_mse(v_rw, tw, weight_map, dims, torch_mod)
                e_rl_base = self._weighted_mse(v_rl, tl, weight_map, dims, torch_mod)
                e_tw_seg = e_tw_base.unsqueeze(-1).expand_as(sw)
                e_tl_seg = e_tl_base.unsqueeze(-1).expand_as(sw)
                e_rw_seg = e_rw_base.unsqueeze(-1).expand_as(sw)
                e_rl_seg = e_rl_base.unsqueeze(-1).expand_as(sw)

            diff_w = e_tw_seg - e_rw_seg
            diff_l = e_tl_seg - e_rl_seg
            sign = torch_mod.where(sw < 0, -torch_mod.ones_like(sw), torch_mod.ones_like(sw))
            mag = torch_mod.abs(sw)
            logit = -self.beta * sign * (diff_w - diff_l)
            seg_losses = torch_mod.nn.functional.softplus(-logit)
            denom = torch_mod.sum(mag)
            if float(denom.item()) <= 1e-12:
                loss = torch_mod.sum(seg_losses * 0.0)
            else:
                loss = torch_mod.sum(mag * seg_losses) / denom
            return loss, torch_mod.mean(e_tw_seg), torch_mod.mean(e_tl_seg)

        err_theta_w = self._weighted_mse(v_tw, tw, weight_map, dims, torch_mod)
        err_theta_l = self._weighted_mse(v_tl, tl, weight_map, dims, torch_mod)
        err_ref_w = self._weighted_mse(v_rw, tw, weight_map, dims, torch_mod)
        err_ref_l = self._weighted_mse(v_rl, tl, weight_map, dims, torch_mod)

        diff_w = err_theta_w - err_ref_w
        diff_l = err_theta_l - err_ref_l
        logit = -self.beta * (diff_w - diff_l)
        losses = torch_mod.nn.functional.softplus(-logit)
        return torch_mod.mean(losses), torch_mod.mean(err_theta_w), torch_mod.mean(err_theta_l)

    def __call__(
        self,
        v_theta_w: Any,
        v_theta_l: Any,
        v_ref_w: Any,
        v_ref_l: Any,
        target_w: Any,
        target_l: Any,
        step: int | None = None,
        *,
        mask: Any | None = None,
        background_weight: float | None = None,
        region_masks: Sequence[Any] | None = None,
        segment_weights: Any | None = None,
    ) -> Any:
        """Compute DPO / M-DPO / LocalDPO / DenseDPO loss.

        Args:
            v_theta_w: Policy prediction on chosen sample.
            v_theta_l: Policy prediction on rejected sample.
            v_ref_w: Reference prediction on chosen sample.
            v_ref_l: Reference prediction on rejected sample.
            target_w: Ground-truth velocity for chosen.
            target_l: Ground-truth velocity for rejected.
            step: Optional training step for Traceboard logging.
            mask: Optional M-DPO ROI / foreground mask (focused gradient region).
            background_weight: Weight multiplier for background outside mask.
            region_masks: Optional LocalDPO sequence of defect-region masks.
            segment_weights: Optional DenseDPO temporal segment polarity weights.

        Returns:
            Scalar torch.Tensor loss (retains grad).
        """
        import torch

        v_tw = torch.as_tensor(v_theta_w).float()
        v_tl = torch.as_tensor(v_theta_l).float()
        v_rw = torch.as_tensor(v_ref_w).float()
        v_rl = torch.as_tensor(v_ref_l).float()
        tw = torch.as_tensor(target_w).float()
        tl = torch.as_tensor(target_l).float()

        eff_bg = self.background_weight if background_weight is None else float(background_weight)

        base_mask: Any | None = None
        if mask is not None:
            base_mask = _align_mask_for_loss(mask, v_tw, torch)

        if region_masks:
            # PR-FIX-01 + PR-M94-02: Compute per-sample weighted-average delta across
            # regions FIRST (dim=0 over regions, preserving batch axis B), apply
            # per-sample softplus(-logit_b), then average over the batch so B > 1
            # never collapses batch items together before the nonlinear DPO loss.
            dims = tuple(range(1, v_tw.ndim)) if v_tw.ndim > 1 else (0,)
            region_diffs_w = []
            region_diffs_l = []
            region_pref_errs = []
            region_rej_errs = []
            for r_mask in region_masks:
                r_al = _align_mask_for_loss(r_mask, v_tw, torch)
                if base_mask is not None:
                    r_al = torch.clamp(base_mask * r_al, 0.0, 1.0)
                reg_w_map = r_al + (1.0 - r_al) * eff_bg
                e_tw = self._weighted_mse(v_tw, tw, reg_w_map, dims, torch)
                e_tl = self._weighted_mse(v_tl, tl, reg_w_map, dims, torch)
                e_rw = self._weighted_mse(v_rw, tw, reg_w_map, dims, torch)
                e_rl = self._weighted_mse(v_rl, tl, reg_w_map, dims, torch)
                region_diffs_w.append(e_tw - e_rw)
                region_diffs_l.append(e_tl - e_rl)
                region_pref_errs.append(e_tw)
                region_rej_errs.append(e_tl)
            mean_diff_w = torch.stack(region_diffs_w, dim=0).mean(dim=0)
            mean_diff_l = torch.stack(region_diffs_l, dim=0).mean(dim=0)
            logit = -self.beta * (mean_diff_w - mean_diff_l)
            result = torch.mean(torch.nn.functional.softplus(-logit))
            mean_pref = torch.mean(torch.stack(region_pref_errs, dim=0))
            mean_rej = torch.mean(torch.stack(region_rej_errs, dim=0))
        else:
            w_map: Any | None = (
                (base_mask + (1.0 - base_mask) * eff_bg) if base_mask is not None else None
            )
            result, mean_pref, mean_rej = self._compute_single_weight_dpo(
                v_tw, v_tl, v_rw, v_rl, tw, tl, w_map, segment_weights, torch
            )

        # Log DPO loss components to Traceboard
        probe = get_probe()
        if probe is not None and probe.active:
            probe.log_scalar(
                "train/dpo_preferred_err",
                float(mean_pref.item()),
                step=step,
            )
            probe.log_scalar(
                "train/dpo_rejected_err",
                float(mean_rej.item()),
                step=step,
            )

        return result


# ===================================================================
# Legacy numpy-only functions (backward-compatible CPU evaluation)
# ===================================================================


def flow_matching_loss(
    v_pred: np.ndarray,
    x_1: np.ndarray,
    x_0: np.ndarray,
    mask: np.ndarray | None = None,
    background_weight: float = 0.0,
) -> float:
    """Rectified flow velocity field mean squared error (numpy).

    Computes::

        E[w * ||v_pred - (x_1 - x_0)||_2^2]

    where ``w = 1`` inside *mask* and ``w = background_weight`` outside.
    """
    v_pred = np.asarray(v_pred, dtype=np.float64)
    x_1 = np.asarray(x_1, dtype=np.float64)
    x_0 = np.asarray(x_0, dtype=np.float64)

    target = x_1 - x_0
    diff_sq = (v_pred - target) ** 2
    if mask is None:
        return float(np.mean(diff_sq))

    m = np.clip(np.asarray(mask, dtype=np.float64), 0.0, 1.0)
    if m.ndim == diff_sq.ndim - 1:
        if (
            diff_sq.ndim >= 3
            and m.shape[0] == diff_sq.shape[0]
            and m.shape[1:] == diff_sq.shape[2:]
        ):
            m = np.expand_dims(m, axis=1)
        elif m.shape == diff_sq.shape[1:]:
            m = np.expand_dims(m, axis=0)
    while m.ndim < diff_sq.ndim:
        m = np.expand_dims(m, axis=0)
    bg_w = max(float(background_weight), 0.0)
    weights = np.broadcast_to(m * (1.0 - bg_w) + bg_w, diff_sq.shape)
    denom = float(weights.sum())
    if denom <= 1e-8:
        return 0.0
    return float((diff_sq * weights).sum() / denom)


def latent_edge_alignment_loss(
    z_pred: np.ndarray,
    depth_latent: np.ndarray,
) -> float:
    """Sobel-gradient edge alignment between prediction and depth (numpy).

    Computes 2D Sobel gradient magnitude on both inputs and
    returns the mean absolute difference.

    Args:
        z_pred: Predicted denoised latent ``[H, W]`` or
            ``[C, H, W]`` (averaged across channels if 3D).
        depth_latent: Min-pool depth latent, same spatial shape.

    Returns:
        Scalar edge alignment loss value.
    """
    z = np.asarray(z_pred, dtype=np.float64)
    d = np.asarray(depth_latent, dtype=np.float64)

    # If 3D, average across channel dimension
    if z.ndim == 3:
        z = z.mean(axis=0)
    if d.ndim == 3:
        d = d.mean(axis=0)

    grad_z = _sobel_magnitude(z)
    grad_d = _sobel_magnitude(d)

    return float(np.mean(np.abs(grad_z - grad_d)))


def normal_reconstruction_loss(
    n_pred: np.ndarray,
    n_gt: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    """Cosine angular distance between predicted and ground-truth normals (numpy).

    Computes the per-pixel normal reconstruction loss::

        L_normal = mean(1 - <n_pred, n_gt>) over masked region.

    where both inputs are expected to be unit-length normal vectors
    from the FGPP ``WorldNormal.XYZ`` channels.

    If *mask* is provided, only foreground pixels (``mask > 0``) contribute
    to the average.  Handles both ``[H, W, C]`` and ``[C, H, W]`` layouts
    via auto-transpose.

    Locked hyperparameter HP-04 from PLAN-ALGO-TRAINING-DATA-PIPELINE.md.

    Args:
        n_pred: Predicted normal field, shape ``[H, W, 3]`` or
            ``[3, H, W]``.  Will be L2-normalised internally.
        n_gt: Ground-truth normal field from FGPP, same shape.
        mask: Optional foreground mask, shape ``[H, W]``.  When given,
            the loss is computed only over pixels where ``mask > 0``.

    Returns:
        Scalar cosine angular distance loss in ``[0, 2]``.
    """
    n_p = np.asarray(n_pred, dtype=np.float64)
    n_g = np.asarray(n_gt, dtype=np.float64)

    # If channel-first [3, H, W], transpose to [H, W, 3]
    if n_p.ndim == 3 and n_p.shape[0] == 3:
        n_p = np.transpose(n_p, (1, 2, 0))
    if n_g.ndim == 3 and n_g.shape[0] == 3:
        n_g = np.transpose(n_g, (1, 2, 0))

    # L2-normalise to unit vectors (avoid div-by-zero)
    eps = 1e-8
    n_p = n_p / (np.linalg.norm(n_p, axis=-1, keepdims=True) + eps)
    n_g = n_g / (np.linalg.norm(n_g, axis=-1, keepdims=True) + eps)

    # Cosine similarity per pixel, clamp to [-1, 1]
    cos_sim = np.sum(n_p * n_g, axis=-1)
    cos_sim = np.clip(cos_sim, -1.0, 1.0)

    # Per-pixel loss
    loss_map = 1.0 - cos_sim

    # Apply foreground mask if provided
    if mask is not None:
        fg = np.asarray(mask, dtype=np.float64) > 0
        if fg.any():
            return float(np.mean(loss_map[fg]))
        return 0.0

    return float(np.mean(loss_map))


def _align_mask_np(mask: Any, target: np.ndarray) -> np.ndarray:
    """Align a NumPy mask array to *target* for weighted MSE computation."""
    m = np.clip(np.asarray(mask, dtype=np.float64), 0.0, 1.0)
    if m.shape == target.shape:
        return m
    if target.ndim == 3 and m.ndim == 2 and m.shape == target.shape[:2]:
        return np.broadcast_to(m[..., np.newaxis], target.shape)
    if (
        target.ndim == 5
        and m.ndim == 3
        and m.shape[0] == target.shape[0]
        and m.shape[1:] == target.shape[3:]
    ):
        return np.broadcast_to(m[:, np.newaxis, np.newaxis, :, :], target.shape)
    if target.ndim == 5 and m.ndim == 2 and m.shape == target.shape[3:]:
        return np.broadcast_to(m[np.newaxis, np.newaxis, np.newaxis, :, :], target.shape)
    if m.ndim == target.ndim - 1:
        if target.ndim >= 3 and m.shape[0] == target.shape[0] and m.shape[1:] == target.shape[2:]:
            m = m[:, np.newaxis, ...]
        elif m.shape == target.shape[1:]:
            m = m[np.newaxis, ...]
        else:
            m = m[:, np.newaxis, ...]
    while m.ndim < target.ndim:
        m = m[np.newaxis, ...]
    return np.broadcast_to(m, target.shape)


def _softplus_neg_np(logit: np.ndarray | float) -> np.ndarray:
    """Numerically stable ``log(1 + exp(-logit))`` for scalars or arrays."""
    arr = np.asarray(logit, dtype=np.float64)
    # Mask exponent domains cleanly before evaluating np.exp to avoid overflow warnings
    safe_mid = np.clip(arr, -20.0, 20.0)
    safe_pos = np.clip(arr, 20.0, 500.0)
    return np.where(
        arr < -20.0,
        -arr,
        np.where(arr > 20.0, np.exp(-safe_pos), np.log1p(np.exp(-safe_mid))),
    )


def _np_dpo_single(
    v_tw: np.ndarray,
    v_tl: np.ndarray,
    v_rw: np.ndarray,
    v_rl: np.ndarray,
    tw: np.ndarray | None,
    tl: np.ndarray | None,
    beta: float,
    weight_map: np.ndarray | None,
    segment_weights: Any | None,
) -> float:
    """Evaluate weighted/segmented Diffusion-DPO objective in NumPy."""
    dims = tuple(range(1, v_tw.ndim)) if v_tw.ndim > 1 else (0,)

    def _w_mse(a: np.ndarray, b: np.ndarray, w: np.ndarray | None) -> np.ndarray:
        sq = (a - b) ** 2
        if w is None:
            return np.mean(sq, axis=dims)
        w_exp = np.broadcast_to(w, a.shape)
        denom = np.maximum(np.sum(w_exp, axis=dims), 1e-8)
        return np.sum(w_exp * sq, axis=dims) / denom

    if segment_weights is not None:
        sw = np.asarray(segment_weights, dtype=np.float64)
        if sw.ndim == 0:
            sw = sw[np.newaxis]
        bsz = v_tw.shape[0] if v_tw.ndim > 1 else 1
        if sw.ndim == 1:
            sw = np.broadcast_to(sw[np.newaxis, :], (bsz, len(sw)))

        temp_axis: int | None = None
        if v_tw.ndim >= 5:
            temp_axis = 2
        elif v_tw.ndim == 3 and v_tw.shape[1] >= sw.shape[-1]:
            temp_axis = 1

        if temp_axis is not None:
            num_t = v_tw.shape[temp_axis]
            k_segs = int(sw.shape[-1])
            diff_segs = []
            for seg_idx in range(k_segs):
                start = min((seg_idx * num_t) // k_segs, max(num_t - 1, 0))
                end = min(max(start + 1, ((seg_idx + 1) * num_t) // k_segs), num_t)
                sl = [slice(None)] * v_tw.ndim
                sl[temp_axis] = slice(start, end)
                sl_t = tuple(sl)
                w_seg = None
                if weight_map is not None:
                    w_sl = [slice(None)] * weight_map.ndim
                    if weight_map.ndim > temp_axis and weight_map.shape[temp_axis] == num_t:
                        w_sl[temp_axis] = slice(start, end)
                    w_seg = weight_map[tuple(w_sl)]
                if tw is not None and tl is not None:
                    ew = _w_mse(v_tw[sl_t], tw[sl_t], w_seg) - _w_mse(v_rw[sl_t], tw[sl_t], w_seg)
                    el = _w_mse(v_tl[sl_t], tl[sl_t], w_seg) - _w_mse(v_rl[sl_t], tl[sl_t], w_seg)
                    diff_segs.append(ew - el)
                else:
                    ew = _w_mse(v_rw[sl_t], v_tw[sl_t], w_seg)
                    el = _w_mse(v_rl[sl_t], v_tl[sl_t], w_seg)
                    diff_segs.append(ew - el)
            diff_mat = np.stack(diff_segs, axis=-1)
        else:
            if tw is not None and tl is not None:
                base_diff = (_w_mse(v_tw, tw, weight_map) - _w_mse(v_rw, tw, weight_map)) - (
                    _w_mse(v_tl, tl, weight_map) - _w_mse(v_rl, tl, weight_map)
                )
            else:
                base_diff = _w_mse(v_rw, v_tw, weight_map) - _w_mse(v_rl, v_tl, weight_map)
            diff_mat = np.broadcast_to(np.asarray(base_diff)[..., np.newaxis], sw.shape)

        sign = np.where(sw < 0.0, -1.0, 1.0)
        mag = np.abs(sw)
        logit = -beta * sign * diff_mat
        seg_losses = _softplus_neg_np(logit)
        denom = float(np.sum(mag))
        if denom <= 1e-12:
            return 0.0
        return float(np.sum(mag * seg_losses) / denom)

    if tw is not None and tl is not None:
        diff_w = _w_mse(v_tw, tw, weight_map) - _w_mse(v_rw, tw, weight_map)
        diff_l = _w_mse(v_tl, tl, weight_map) - _w_mse(v_rl, tl, weight_map)
        logit = -beta * (diff_w - diff_l)
    else:
        err_w = _w_mse(v_rw, v_tw, weight_map)
        err_l = _w_mse(v_rl, v_tl, weight_map)
        logit = beta * (err_l - err_w)

    return float(np.mean(_softplus_neg_np(logit)))


def diffusion_dpo_loss(
    v_theta_w: np.ndarray,
    v_theta_l: np.ndarray,
    v_ref_w: np.ndarray,
    v_ref_l: np.ndarray,
    beta: float = 500.0,
    target_w: np.ndarray | None = None,
    target_l: np.ndarray | None = None,
    *,
    mask: np.ndarray | None = None,
    background_weight: float = 0.05,
    region_masks: Sequence[np.ndarray] | None = None,
    segment_weights: np.ndarray | None = None,
) -> float:
    """Flow-matching DPO / M-DPO / LocalDPO / DenseDPO loss (numpy, offline eval).

    Args:
        v_theta_w: Policy model prediction on chosen sample.
        v_theta_l: Policy model prediction on rejected sample.
        v_ref_w: Reference model prediction on chosen sample (or target_w if target_w is None).
        v_ref_l: Reference model prediction on rejected sample (or target_l if target_l is None).
        beta: DPO temperature scaling factor.
        target_w: Ground-truth velocity ``x_1_w - x_0`` for chosen sample.
        target_l: Ground-truth velocity ``x_1_l - x_0`` for rejected sample.
        mask: Optional M-DPO ROI / foreground mask.
        background_weight: Weight outside the mask in ``[0, 1]``.
        region_masks: Optional LocalDPO sequence of defect-region masks.
        segment_weights: Optional DenseDPO temporal segment polarity weights.

    Returns:
        Scalar DPO loss value (non-negative).
    """
    v_tw = np.asarray(v_theta_w, dtype=np.float64)
    v_tl = np.asarray(v_theta_l, dtype=np.float64)
    v_rw = np.asarray(v_ref_w, dtype=np.float64)
    v_rl = np.asarray(v_ref_l, dtype=np.float64)
    tw = np.asarray(target_w, dtype=np.float64) if target_w is not None else None
    tl = np.asarray(target_l, dtype=np.float64) if target_l is not None else None

    base_mask = _align_mask_np(mask, v_tw) if mask is not None else None

    if region_masks:
        # PR-FIX-01: Average per-region deltas, then single outer DPO
        # (consistent with torch path and DESIGN spec).
        dims_np = tuple(range(1, v_tw.ndim)) if v_tw.ndim > 1 else (0,)

        def _w_mse_np(a: np.ndarray, b: np.ndarray, w: np.ndarray | None) -> np.ndarray:
            sq = (a - b) ** 2
            if w is None:
                return np.mean(sq, axis=dims_np)
            w_exp = np.broadcast_to(w, a.shape)
            denom = np.maximum(np.sum(w_exp, axis=dims_np), 1e-8)
            return np.sum(w_exp * sq, axis=dims_np) / denom

        region_diffs_w_np = []
        region_diffs_l_np = []
        for rm in region_masks:
            r_al = _align_mask_np(rm, v_tw)
            if base_mask is not None:
                r_al = np.clip(base_mask * r_al, 0.0, 1.0)
            reg_w_map = r_al + (1.0 - r_al) * float(background_weight)
            if tw is not None and tl is not None:
                dw = _w_mse_np(v_tw, tw, reg_w_map) - _w_mse_np(v_rw, tw, reg_w_map)
                dl = _w_mse_np(v_tl, tl, reg_w_map) - _w_mse_np(v_rl, tl, reg_w_map)
            else:
                dw = _w_mse_np(v_rw, v_tw, reg_w_map)
                dl = _w_mse_np(v_rl, v_tl, reg_w_map)
                dw, dl = dw, -dl  # adjust sign convention for no-target path
            region_diffs_w_np.append(dw)
            region_diffs_l_np.append(dl)
        mean_dw = np.mean(np.stack(region_diffs_w_np), axis=0)
        mean_dl = np.mean(np.stack(region_diffs_l_np), axis=0)
        logit_np = -beta * (mean_dw - mean_dl)
        return float(np.mean(_softplus_neg_np(logit_np)))

    w_map: np.ndarray | None = (
        (base_mask + (1.0 - base_mask) * float(background_weight))
        if base_mask is not None
        else None
    )
    return _np_dpo_single(v_tw, v_tl, v_rw, v_rl, tw, tl, beta, w_map, segment_weights)


def _sobel_magnitude(img: np.ndarray) -> np.ndarray:
    """Compute Sobel gradient magnitude on a 2D array."""
    h, w = img.shape
    gx = np.zeros_like(img)
    gy = np.zeros_like(img)

    if w > 2 and h > 2:
        gx[1:-1, 1:-1] = (
            -img[:-2, :-2]
            + img[:-2, 2:]
            - 2 * img[1:-1, :-2]
            + 2 * img[1:-1, 2:]
            - img[2:, :-2]
            + img[2:, 2:]
        )
        gy[1:-1, 1:-1] = (
            -img[:-2, :-2]
            - 2 * img[:-2, 1:-1]
            - img[:-2, 2:]
            + img[2:, :-2]
            + 2 * img[2:, 1:-1]
            + img[2:, 2:]
        )

    return np.sqrt(gx * gx + gy * gy + 1e-8)  # type: ignore[no-any-return]
