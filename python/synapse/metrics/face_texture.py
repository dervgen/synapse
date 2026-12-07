# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Tier-1 facial PBR texture reconstruction metrics & 5-pillar scorer (SYN-RFC-0072 §7).

Implements:
- P1 Photometric & Identity fidelity (ROI PSNR/SSIM/DeltaE00 + ArcFace / CPU descriptor cosine)
- P2 Delighting purity & light-flip invariance (``light_flip_albedo_delta_e00``, specular leak)
- P3 Physical skin plausibility & micro-detail (albedo range, normal unit error, T-zone contrast,
  pore radial PSD score, eye catchlight residual)
- P4 UV seam continuity, coverage, cross-topology normal accuracy & dynamic wrinkle correlation
- P5 Engine readiness & runtime efficiency (``MaterialIR v2`` contract & peak VRAM)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from synapse.metrics.image_quality import psnr_db, ssim
from synapse.style.aces_color import ciede2000_delta_e, rgb_to_cielab


def _mean_delta_e00(img_a: np.ndarray, img_b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Compute mean CIE DeltaE2000 over optional foreground mask (linear RGB inputs)."""
    a = np.clip(np.asarray(img_a, dtype=np.float64), 0.0, 1.0)
    b = np.clip(np.asarray(img_b, dtype=np.float64), 0.0, 1.0)
    lab_a = rgb_to_cielab(a)
    lab_b = rgb_to_cielab(b)
    de = ciede2000_delta_e(lab_a, lab_b)
    if mask is not None:
        m = np.asarray(mask, dtype=np.float64) > 0.5
        if np.any(m):
            return float(np.mean(de[m]))
    return float(np.mean(de))


def compute_face_roi_photometric_metrics(
    pred_rgb: np.ndarray,
    gt_rgb: np.ndarray,
    face_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute facial ROI photometric reconstruction PSNR, SSIM, and CIE DeltaE00."""
    pred = np.clip(np.asarray(pred_rgb, dtype=np.float32), 0.0, 1.0)
    gt = np.clip(np.asarray(gt_rgb, dtype=np.float32), 0.0, 1.0)

    if face_mask is not None:
        m = np.asarray(face_mask, dtype=np.float32) > 0.5
        if np.any(m):
            ys, xs = np.nonzero(m)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            pred_crop = pred[y0:y1, x0:x1] * m[y0:y1, x0:x1, None]
            gt_crop = gt[y0:y1, x0:x1] * m[y0:y1, x0:x1, None]
            mse_roi = float(np.mean((pred[m] - gt[m]) ** 2))
            psnr_val = 60.0 if mse_roi < 1e-12 else float(min(60.0, 10.0 * np.log10(1.0 / mse_roi)))
            ssim_val = (
                float(ssim(pred_crop, gt_crop, data_range=1.0))
                if min(pred_crop.shape[:2]) >= 7
                else 1.0
            )
            de00 = _mean_delta_e00(pred, gt, m)
            return {
                "recon_psnr_db": psnr_val,
                "recon_ssim": float(np.clip(ssim_val, 0.0, 1.0)),
                "face_roi_delta_e00": de00,
            }

    return {
        "recon_psnr_db": float(min(60.0, psnr_db(pred, gt, data_range=1.0))),
        "recon_ssim": float(np.clip(ssim(pred, gt, data_range=1.0), 0.0, 1.0)),
        "face_roi_delta_e00": _mean_delta_e00(pred, gt),
    }


def _extract_cpu_face_descriptor(image: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Deterministic multi-scale spatial chromaticity + gradient descriptor (CPU fallback)."""
    img = np.clip(np.asarray(image, dtype=np.float64), 0.0, 1.0)
    if mask is not None:
        m = (np.asarray(mask, dtype=np.float64) > 0.5)[..., None]
        img = img * m
    h, w = img.shape[:2]
    # Pool onto 8x8 spatial grid (mean RGB + Sobel-like gradient magnitude).
    grid = 8
    y_edges = np.linspace(0, h, grid + 1, dtype=np.int64)
    x_edges = np.linspace(0, w, grid + 1, dtype=np.int64)
    lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    gy = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
    gx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    gmag = np.hypot(gx, gy)

    feats: list[float] = []
    for yi in range(grid):
        for xi in range(grid):
            ys, ye = int(y_edges[yi]), max(int(y_edges[yi + 1]), int(y_edges[yi]) + 1)
            xs, xe = int(x_edges[xi]), max(int(x_edges[xi + 1]), int(x_edges[xi]) + 1)
            patch = img[ys:ye, xs:xe]
            feats.extend(
                [
                    float(np.mean(patch[..., 0])),
                    float(np.mean(patch[..., 1])),
                    float(np.mean(patch[..., 2])),
                    float(np.mean(gmag[ys:ye, xs:xe])),
                ]
            )
    vec = np.asarray(feats, dtype=np.float64)
    vec -= np.mean(vec)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-8)


def compute_identity_similarity(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    mask: np.ndarray | None = None,
) -> tuple[float, str]:
    """Compute facial identity cosine similarity from 1-D embeddings or 2-D RGB images."""
    a = np.asarray(pred, dtype=np.float64)
    b = np.asarray(gt, dtype=np.float64)
    if a.ndim == 1 and b.ndim == 1 and a.shape == b.shape:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-8 or nb < 1e-8:
            return 0.0, "embedding_zero"
        cos_val = float(np.dot(a, b) / (na * nb))
        return float(np.clip(cos_val, -1.0, 1.0)), "embedding_cosine"

    da = _extract_cpu_face_descriptor(a, mask=mask)
    db = _extract_cpu_face_descriptor(b, mask=mask)
    cos_val = float(np.dot(da, db))
    return float(np.clip(cos_val, -1.0, 1.0)), "cpu_spatial_descriptor"


def compute_light_flip_invariance(
    albedo_left_lit: np.ndarray,
    albedo_right_lit: np.ndarray,
    skin_mask: np.ndarray | None = None,
) -> float:
    """Measure delighting purity via CIE DeltaE00 between opposite-lit albedo reconstructions.

    A naive pipeline that bakes directional shadows into albedo yields ``> 10.0``;
    clean facial delighting keeps ``light_flip_albedo_delta_e00 <= 3.5..4.5``.
    """
    return _mean_delta_e00(albedo_left_lit, albedo_right_lit, mask=skin_mask)


def compute_specular_leak_ratio(
    albedo: np.ndarray,
    skin_mask: np.ndarray | None = None,
) -> float:
    """Estimate fraction of skin pixels contaminated by unremoved achromatic specular spikes."""
    alb = np.clip(np.asarray(albedo, dtype=np.float64), 0.0, 1.0)
    lum = 0.2126 * alb[..., 0] + 0.7152 * alb[..., 1] + 0.0722 * alb[..., 2]
    sat = (np.max(alb, axis=-1) - np.min(alb, axis=-1)) / np.maximum(np.max(alb, axis=-1), 1e-6)

    if skin_mask is not None:
        m = np.asarray(skin_mask, dtype=np.float64) > 0.5
        if not np.any(m):
            return 0.0
        lum_s = lum[m]
        sat_s = sat[m]
    else:
        lum_s = lum.ravel()
        sat_s = sat.ravel()

    med = float(np.median(lum_s))
    mad = max(float(np.median(np.abs(lum_s - med))), 0.025)
    # Specular leak: unusually bright relative to local skin median AND desaturated.
    hot = (lum_s > (med + 3.5 * mad)) & (lum_s > 0.72) & (sat_s < 0.18)
    return float(np.mean(hot))


def compute_pore_psd_score(
    micro_normal: np.ndarray,
    skin_mask: np.ndarray | None = None,
) -> float:
    """Evaluate high-frequency pore energy presence in ``[0, 1]`` via 2-D radial FFT PSD."""
    mn = np.asarray(micro_normal, dtype=np.float64)
    if mn.ndim != 3 or mn.shape[2] < 2:
        return 0.0
    h, w = mn.shape[:2]
    if min(h, w) < 16:
        return 0.0
    sig = mn[..., 0] + mn[..., 1]
    if skin_mask is not None:
        sig = sig * (np.asarray(skin_mask, dtype=np.float64) > 0.5)
    sig = sig - np.mean(sig)
    total_energy = float(np.sum(sig * sig))
    if total_energy < 1e-10:
        return 0.0

    spec = np.abs(np.fft.fftshift(np.fft.fft2(sig))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(h))
    fx = np.fft.fftshift(np.fft.fftfreq(w))
    r = np.hypot(fx[None, :], fy[:, None])
    # Mid-to-high spatial frequency pore band (0.08 .. 0.42 cycles/pixel).
    pore_band = (r >= 0.08) & (r <= 0.42)
    band_ratio = float(np.sum(spec[pore_band]) / max(float(np.sum(spec)), 1e-12))
    # Healthy pore detail places ~35%-85% of micro-normal perturbation energy in pore band.
    return float(np.clip(band_ratio / 0.55, 0.0, 1.0))


def compute_eye_glint_residual(iris_detail: np.ndarray | None) -> float:
    """Fraction of iris pixels still containing bright achromatic corneal catchlight spots."""
    if iris_detail is None:
        return 0.0
    arr = np.clip(np.asarray(iris_detail, dtype=np.float64), 0.0, 1.0)
    lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    sat = (np.max(arr, axis=-1) - np.min(arr, axis=-1)) / np.maximum(np.max(arr, axis=-1), 1e-6)
    glint = (lum > 0.85) & (sat < 0.15)
    return float(np.mean(glint))


def compute_skin_physical_plausibility(
    albedo: np.ndarray,
    normal: np.ndarray,
    roughness: np.ndarray,
    skin_mask: np.ndarray | None = None,
    *,
    micro_normal: np.ndarray | None = None,
    tzone_mask: np.ndarray | None = None,
    cheek_mask: np.ndarray | None = None,
    eye_iris: np.ndarray | None = None,
) -> dict[str, float]:
    """Validate physical skin albedo range, unit normals, T-zone roughness contrast, and pores."""
    alb = np.asarray(albedo, dtype=np.float64)
    nrm = np.asarray(normal, dtype=np.float64)
    rgh = np.asarray(roughness, dtype=np.float64)

    finite_ok = bool(
        np.all(np.isfinite(alb)) and np.all(np.isfinite(nrm)) and np.all(np.isfinite(rgh))
    )
    if not finite_ok:
        return {
            "albedo_phys_range_pass": 0.0,
            "normal_unit_err": 1.0,
            "tzone_roughness_contrast": 0.0,
            "pore_psd_score": 0.0,
            "eye_glint_residual": 1.0,
        }

    lum = 0.2126 * alb[..., 0] + 0.7152 * alb[..., 1] + 0.0722 * alb[..., 2]
    m = (
        (np.asarray(skin_mask, dtype=np.float64) > 0.5)
        if skin_mask is not None
        else np.ones(lum.shape, dtype=bool)
    )
    if not np.any(m):
        m = np.ones(lum.shape, dtype=bool)

    in_range = (lum[m] >= 0.04) & (lum[m] <= 0.85)
    albedo_pass = float(np.mean(in_range))

    n_norms = np.linalg.norm(nrm[m], axis=-1)
    normal_err = float(np.max(np.abs(n_norms - 1.0))) if n_norms.size > 0 else 0.0

    if tzone_mask is not None and cheek_mask is not None:
        tz = np.asarray(tzone_mask, dtype=np.float64) > 0.4
        ck = np.asarray(cheek_mask, dtype=np.float64) > 0.4
        if np.any(tz) and np.any(ck):
            contrast = float(np.mean(rgh[ck]) - np.mean(rgh[tz]))
        else:
            contrast = 0.0
    else:
        contrast = float(np.std(rgh[m]))

    pore_score = compute_pore_psd_score(
        micro_normal if micro_normal is not None else nrm, skin_mask
    )
    glint_res = compute_eye_glint_residual(eye_iris)

    return {
        "albedo_phys_range_pass": albedo_pass,
        "normal_unit_err": normal_err,
        "tzone_roughness_contrast": contrast,
        "pore_psd_score": pore_score,
        "eye_glint_residual": glint_res,
    }


def compute_uv_seam_discontinuity(
    texture_map: np.ndarray,
    seam_mask: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> float:
    """Compute ratio of mean gradient magnitude at UV seam/transition pixels vs interior pixels."""
    tex = np.asarray(texture_map, dtype=np.float64)
    if tex.ndim == 2:
        tex = tex[..., None]
    gx = np.linalg.norm(np.diff(tex, axis=1, prepend=tex[:, :1, :]), axis=-1)
    gy = np.linalg.norm(np.diff(tex, axis=0, prepend=tex[:1, :, :]), axis=-1)
    grad = np.hypot(gx, gy)

    if valid_mask is not None:
        valid = np.asarray(valid_mask, dtype=np.float64) > 0.5
    else:
        valid = np.ones(grad.shape, dtype=bool)

    if seam_mask is not None:
        seam = (np.asarray(seam_mask, dtype=np.float64) > 0.5) & valid
    else:
        # Default seam band: 2-px strip near left/right cylindrical wrap borders.
        seam = np.zeros(grad.shape, dtype=bool)
        seam[:, :2] = True
        seam[:, -2:] = True
        seam &= valid

    interior = valid & (~seam)
    if not np.any(seam) or not np.any(interior):
        return 1.0
    interior_mean = max(float(np.mean(grad[interior])), 1e-4)
    seam_mean = float(np.mean(grad[seam]))
    return float(seam_mean / interior_mean)


def compute_wrinkle_correlation(
    pred_wrinkle: np.ndarray,
    gt_wrinkle: np.ndarray,
    roi_mask: np.ndarray | None = None,
) -> float:
    """Pearson correlation of tangent-space wrinkle normal xy perturbation in ROI."""
    p = np.asarray(pred_wrinkle, dtype=np.float64)
    g = np.asarray(gt_wrinkle, dtype=np.float64)
    p_xy = p[..., :2] if p.ndim == 3 else p[..., None]
    g_xy = g[..., :2] if g.ndim == 3 else g[..., None]

    if roi_mask is not None:
        m = np.asarray(roi_mask, dtype=np.float64) > 0.3
        if np.any(m):
            pv = p_xy[m].ravel()
            gv = g_xy[m].ravel()
        else:
            pv = p_xy.ravel()
            gv = g_xy.ravel()
    else:
        pv = p_xy.ravel()
        gv = g_xy.ravel()

    pv = pv - np.mean(pv)
    gv = gv - np.mean(gv)
    denom = float(np.linalg.norm(pv) * np.linalg.norm(gv))
    if denom < 1e-10:
        return 0.0
    return float(np.clip(np.dot(pv, gv) / denom, -1.0, 1.0))


@dataclass
class FaceTexMetricsReport:
    """Aggregated 5-pillar facial PBR texture evaluation report (SYN-RFC-0072 §7.2)."""

    # P1: Photometric & ID
    recon_psnr_db: float = 0.0
    recon_ssim: float = 0.0
    face_roi_delta_e00: float = 0.0
    id_cosine_sim: float = 0.0
    id_backend: str = "cpu_spatial_descriptor"
    # P2: Delighting & Relight Invariance
    light_flip_albedo_delta_e00: float = 0.0
    relight_ssim: float = 0.0
    specular_leak_ratio: float = 0.0
    # P3: Physical Plausibility & Micro-Detail
    albedo_phys_range_pass: float = 1.0
    normal_unit_err: float = 0.0
    tzone_roughness_contrast: float = 0.0
    pore_psd_score: float = 0.0
    eye_glint_residual: float = 0.0
    # P4: UV Coverage, Seam, Cross-Topology Transfer & Dynamic Wrinkles
    uv_valid_coverage: float = 1.0
    uv_seam_discontinuity_ratio: float = 1.0
    transfer_normal_err_deg: float = 0.0
    wrinkle_corr: float = 0.0
    # P5: Engine Readiness & Performance
    material_ir_v2_contract_pass: float = 1.0
    glb_attach_pass: float = 1.0
    total_pipeline_sec: float = 0.0
    peak_vram_gb: float = 0.0
    # Computed scores
    pillar_scores: dict[str, float] = field(default_factory=dict)
    composite_score: float = 0.0

    def to_flat_metrics(self) -> dict[str, float]:
        """Return flat numeric dictionary for baseline comparison and Traceboard export."""
        return {
            "recon_psnr_db": float(self.recon_psnr_db),
            "recon_ssim": float(self.recon_ssim),
            "face_roi_delta_e00": float(self.face_roi_delta_e00),
            "id_cosine_sim": float(self.id_cosine_sim),
            "light_flip_albedo_delta_e00": float(self.light_flip_albedo_delta_e00),
            "relight_ssim": float(self.relight_ssim),
            "specular_leak_ratio": float(self.specular_leak_ratio),
            "albedo_phys_range_pass": float(self.albedo_phys_range_pass),
            "normal_unit_err": float(self.normal_unit_err),
            "tzone_roughness_contrast": float(self.tzone_roughness_contrast),
            "pore_psd_score": float(self.pore_psd_score),
            "eye_glint_residual": float(self.eye_glint_residual),
            "uv_valid_coverage": float(self.uv_valid_coverage),
            "uv_seam_discontinuity_ratio": float(self.uv_seam_discontinuity_ratio),
            "transfer_normal_err_deg": float(self.transfer_normal_err_deg),
            "wrinkle_corr": float(self.wrinkle_corr),
            "material_ir_v2_contract_pass": float(self.material_ir_v2_contract_pass),
            "glb_attach_pass": float(self.glb_attach_pass),
            "composite_score": float(self.composite_score),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to JSON-compatible dictionary."""
        return {
            **self.to_flat_metrics(),
            "id_backend": self.id_backend,
            "total_pipeline_sec": float(self.total_pipeline_sec),
            "peak_vram_gb": float(self.peak_vram_gb),
            "pillar_scores": dict(self.pillar_scores),
        }


def compute_face_tex_pillar_scores(report: FaceTexMetricsReport) -> tuple[dict[str, float], float]:
    """Compute normalized ``0..100`` scores across the 5 FaceTexBench-v1 pillars."""
    # P1: Photometric & ID (25%)
    s_psnr = float(np.clip((report.recon_psnr_db - 15.0) / 25.0, 0.0, 1.0))
    s_ssim = float(np.clip(report.recon_ssim, 0.0, 1.0))
    s_de = float(np.clip(1.0 - report.face_roi_delta_e00 / 15.0, 0.0, 1.0))
    s_id = float(np.clip((report.id_cosine_sim + 0.1) / 1.1, 0.0, 1.0))
    p1 = 100.0 * (0.25 * s_psnr + 0.30 * s_ssim + 0.20 * s_de + 0.25 * s_id)

    # P2: Delighting & Relight Invariance (25%)
    s_flip = float(np.clip(1.0 - report.light_flip_albedo_delta_e00 / 12.0, 0.0, 1.0))
    s_relight = float(np.clip(report.relight_ssim, 0.0, 1.0))
    s_spec = float(np.clip(1.0 - report.specular_leak_ratio * 8.0, 0.0, 1.0))
    p2 = 100.0 * (0.50 * s_flip + 0.35 * s_relight + 0.15 * s_spec)

    # P3: Physical Plausibility & Micro-Detail (20%)
    s_alb = float(np.clip(report.albedo_phys_range_pass, 0.0, 1.0))
    s_nrm = float(np.clip(1.0 - report.normal_unit_err / 0.05, 0.0, 1.0))
    s_tz = float(np.clip(report.tzone_roughness_contrast / 0.10, 0.0, 1.0))
    s_pore = float(np.clip(report.pore_psd_score, 0.0, 1.0))
    s_glint = float(np.clip(1.0 - report.eye_glint_residual * 5.0, 0.0, 1.0))
    p3 = 100.0 * (0.30 * s_alb + 0.25 * s_nrm + 0.15 * s_tz + 0.15 * s_pore + 0.15 * s_glint)

    # P4: UV Coverage, Seam, Cross-Topology Transfer & Dynamic Wrinkles (15%)
    s_cov = float(np.clip(report.uv_valid_coverage, 0.0, 1.0))
    s_seam = float(
        np.clip(1.0 - max(0.0, report.uv_seam_discontinuity_ratio - 1.0) / 1.5, 0.0, 1.0)
    )
    s_xfer = float(np.clip(1.0 - report.transfer_normal_err_deg / 10.0, 0.0, 1.0))
    s_wrk = float(np.clip((report.wrinkle_corr + 1.0) * 0.5, 0.0, 1.0))
    p4 = 100.0 * (0.30 * s_cov + 0.30 * s_seam + 0.20 * s_xfer + 0.20 * s_wrk)

    # P5: Engine Readiness & Performance (15%)
    s_ir = float(np.clip(report.material_ir_v2_contract_pass, 0.0, 1.0))
    s_glb = float(np.clip(report.glb_attach_pass, 0.0, 1.0))
    s_time = float(np.clip(1.0 - max(0.0, report.total_pipeline_sec - 25.0) / 95.0, 0.0, 1.0))
    p5 = 100.0 * (0.50 * s_ir + 0.30 * s_glb + 0.20 * s_time)

    pillars = {
        "photometric_id": round(p1, 2),
        "delighting_relight": round(p2, 2),
        "physical_microdetail": round(p3, 2),
        "uv_seam_wrinkles": round(p4, 2),
        "engine_readiness": round(p5, 2),
    }
    composite = round(0.25 * p1 + 0.25 * p2 + 0.20 * p3 + 0.15 * p4 + 0.15 * p5, 2)
    report.pillar_scores = pillars
    report.composite_score = composite
    return pillars, composite
