# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Full-body vellus peach-fuzz & legal terminal body hair reconstruction (SYN-RFC-0082 PR-OG04)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from synapse.recon.domains.micro_groom_compliance import (
    ModestyBaseLayerGuard,
    enforce_micro_groom_commercial_and_backend_policy,
)
from synapse.recon.domains.micro_groom_types import (
    BodyVellusAndTerminalResult,
    CurveGroomV2Bundle,
    GroomAnatomicalType,
    grow_curled_strands,
    normalize_vecs,
    orthonormal_tangent_frame,
    sample_surface_roots,
)

VELLUS_MAX_MELANIN: float = 0.12
VELLUS_MIN_LENGTH_M: float = 0.0015
VELLUS_MAX_LENGTH_M: float = 0.0040


def build_full_body_vellus_fuzz_mask(
    resolution: int = 128,
    *,
    guard: ModestyBaseLayerGuard | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build canonical full-body UV ``fuzz_mask`` (0 on palms/soles/lips/eyelids/nails/modesty) & flow."""
    res = max(32, int(resolution))
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, res, dtype=np.float64),
        np.linspace(0.0, 1.0, res, dtype=np.float64),
        indexing="ij",
    )
    active_guard = guard or ModestyBaseLayerGuard()

    def _ell(u0: float, v0: float, su: float, sv: float) -> np.ndarray:
        return np.exp(-0.5 * (((xx - u0) / su) ** 2 + ((yy - v0) / sv) ** 2))

    fuzz = np.clip(
        0.72 * (_ell(0.20, 0.62, 0.09, 0.14) + _ell(0.80, 0.62, 0.09, 0.14))
        + 0.65 * (_ell(0.32, 0.20, 0.08, 0.14) + _ell(0.68, 0.20, 0.08, 0.14))
        + 0.55 * _ell(0.50, 0.84, 0.10, 0.07)
        + 0.45 * _ell(0.50, 0.74, 0.16, 0.08),
        0.0,
        1.0,
    )
    palms = ((xx <= 0.11) | (xx >= 0.89)) & (yy >= 0.46) & (yy <= 0.56)
    soles = (yy <= 0.06) & ((np.abs(xx - 0.32) <= 0.09) | (np.abs(xx - 0.68) <= 0.09))
    lips_lids = (np.abs(xx - 0.50) <= 0.05) & (
        ((yy >= 0.80) & (yy <= 0.82)) | ((yy >= 0.87) & (yy <= 0.89))
    )
    nails = ((xx <= 0.05) | (xx >= 0.95)) & (yy >= 0.44) & (yy <= 0.47)
    glabrous = palms | soles | lips_lids | nails | (active_guard.build_protected_uv_mask(res) > 0.5)
    fuzz = np.where(glabrous, 0.0, fuzz).astype(np.float32)

    fx = 0.20 * np.sin(2.0 * np.pi * (xx - 0.5))
    fy = -np.ones_like(xx)
    flen = np.hypot(fx, fy)
    return fuzz, np.stack([fx / flen, fy / flen], axis=-1).astype(np.float32)


def reconstruct_body_vellus_and_terminal_hair(
    body_vertices: np.ndarray,
    body_faces: np.ndarray,
    body_uvs: np.ndarray,
    *,
    terminal_regions: Sequence[str] = ("forearm", "calf"),
    custom_growth_mask: np.ndarray | None = None,
    resolution: int = 128,
    vellus_strand_count: int = 240,
    terminal_strands_per_region: int = 120,
    vellus_melanin: float = 0.08,
    guard: ModestyBaseLayerGuard | None = None,
    commercial_only: bool = True,
    model_ids: Sequence[str] = (),
    license_spdx: str | None = None,
    require_gpu: bool = False,
    serving_client: Any = None,
    is_mock: bool = False,
    seed: int = 8204,
) -> BodyVellusAndTerminalResult:
    """Reconstruct full-body vellus peach fuzz and legal terminal body hair under Stage-0 guard."""
    enforce_micro_groom_commercial_and_backend_policy(
        model_ids=model_ids,
        license_spdx=license_spdx,
        commercial_only=commercial_only,
        require_gpu=require_gpu,
        serving_client=serving_client,
        is_mock=is_mock,
    )
    active_guard = guard or ModestyBaseLayerGuard()
    for region in terminal_regions:
        active_guard.assert_region_allowed(region)

    fuzz_mask, flow_2d = build_full_body_vellus_fuzz_mask(resolution, guard=active_guard)
    guard_report = active_guard.enforce_stage0_mask_guard(
        custom_growth_mask if custom_growth_mask is not None else fuzz_mask,
        region_name=(
            terminal_regions[0]
            if (custom_growth_mask is not None and terminal_regions)
            else "body_vellus"
        ),
    )

    v = np.asarray(body_vertices, dtype=np.float64)
    f = np.asarray(body_faces, dtype=np.int64)
    uv = np.asarray(body_uvs, dtype=np.float64)
    tri_uv = (uv[f[:, 0]] + uv[f[:, 1]] + uv[f[:, 2]]) / 3.0
    p_mask = active_guard.build_protected_uv_mask(resolution)
    ux = np.clip(np.round(tri_uv[:, 0] * (resolution - 1)).astype(np.int64), 0, resolution - 1)
    vy = np.clip(np.round(tri_uv[:, 1] * (resolution - 1)).astype(np.int64), 0, resolution - 1)
    legal_tri = p_mask[vy, ux] < 0.5
    for corner in range(3):
        c_uv = uv[f[:, corner]]
        c_ux = np.clip(np.round(c_uv[:, 0] * (resolution - 1)).astype(np.int64), 0, resolution - 1)
        c_vy = np.clip(np.round(c_uv[:, 1] * (resolution - 1)).astype(np.int64), 0, resolution - 1)
        legal_tri = legal_tri & (p_mask[c_vy, c_ux] < 0.5)

    mel = float(np.clip(vellus_melanin, 0.01, VELLUS_MAX_MELANIN))
    v_roots, v_nrms, v_pin = sample_surface_roots(
        v,
        f,
        uv,
        fuzz_mask[vy, ux].astype(np.float64) * legal_tri.astype(np.float64),
        vellus_strand_count,
        parent_slot_id="body_skin",
        seed=seed,
    )
    active_guard.assert_uv_points_clear(
        v_pin.fallback_uvs, region_name="body_vellus", resolution=resolution
    )
    v_len = np.asarray(
        np.random.default_rng(seed + 11).uniform(
            VELLUS_MIN_LENGTH_M, VELLUS_MAX_LENGTH_M, size=v_roots.shape[0]
        ),
        dtype=np.float64,
    )
    v_flow = normalize_vecs(
        np.stack(
            [
                0.15 * np.sign(v_roots[:, 0]),
                np.full((v_roots.shape[0],), -0.85),
                np.full((v_roots.shape[0],), 0.30),
            ],
            axis=-1,
        )
    )
    v_strands, v_radii = grow_curled_strands(
        v_roots,
        v_nrms,
        v_flow,
        v_len,
        points_per_strand=4,
        root_radius_m=1.4e-5,
        tip_radius_m=5.0e-6,
        lift_angle=0.45,
        seed=seed + 19,
    )
    vellus_bundle = CurveGroomV2Bundle(
        name="body_vellus_peach_fuzz",
        anatomical_type=GroomAnatomicalType.kVellusPeachFuzz,
        strands=v_strands,
        radii_m=v_radii,
        surface_pins=v_pin,
        fur_length_meters=float(np.mean(v_len)) if v_len.size else 0.0025,
        root_radius_meters=1.4e-5,
        tip_radius_meters=5.0e-6,
        melanin=mel,
        melanin_redness=0.05,
        longitudinal_roughness=0.36,
        azimuthal_roughness=0.42,
        cross_section_eccentricity=0.10,
        compliance_scope=active_guard.compliance_scope,
        region_name="body_vellus",
        render_hint="hybrid_shell_and_strand",
    )

    region_uv_boxes: dict[str, tuple[float, float, float, float]] = {
        "forearm": (0.12, 0.28, 0.56, 0.72),
        "calf": (0.24, 0.40, 0.10, 0.32),
        "torso_chest_abdomen": (0.44, 0.56, 0.54, 0.62),
        "axilla": (0.28, 0.36, 0.68, 0.76),
    }
    terminal_bundles: dict[str, CurveGroomV2Bundle] = {}
    for r_i, region in enumerate(terminal_regions):
        r_key = region.strip().lower()
        u0, u1, v0_b, v1_b = region_uv_boxes.get(r_key, (0.14, 0.28, 0.56, 0.72))
        in_box = (
            (tri_uv[:, 0] >= u0)
            & (tri_uv[:, 0] <= u1)
            & (tri_uv[:, 1] >= v0_b)
            & (tri_uv[:, 1] <= v1_b)
            & legal_tri
        )
        t_w = in_box.astype(np.float64) if np.any(in_box) else legal_tri.astype(np.float64)
        t_roots, t_nrms, t_pin = sample_surface_roots(
            v,
            f,
            uv,
            t_w,
            terminal_strands_per_region,
            parent_slot_id="body_skin",
            seed=seed + 100 + r_i * 31,
        )
        active_guard.assert_uv_points_clear(
            t_pin.fallback_uvs, region_name=r_key, resolution=resolution
        )
        t_len = np.asarray(
            np.random.default_rng(seed + 200 + r_i).uniform(0.008, 0.018, size=t_roots.shape[0]),
            dtype=np.float64,
        )
        tx, _ = orthonormal_tangent_frame(t_nrms)
        t_strands, t_radii = grow_curled_strands(
            t_roots,
            t_nrms,
            tx,
            t_len,
            points_per_strand=5,
            root_radius_m=3.6e-5,
            tip_radius_m=1.2e-5,
            lift_angle=0.28,
            curl_frequency=1.8,
            curl_amplitude_m=0.0014,
            seed=seed + 300 + r_i,
        )
        terminal_bundles[r_key] = CurveGroomV2Bundle(
            name=f"body_terminal_{r_key}",
            anatomical_type=GroomAnatomicalType.kBodyTerminalHair,
            strands=t_strands,
            radii_m=t_radii,
            surface_pins=t_pin,
            fur_length_meters=float(np.mean(t_len)) if t_len.size else 0.012,
            root_radius_meters=3.6e-5,
            tip_radius_meters=1.2e-5,
            melanin=0.58,
            melanin_redness=0.16,
            longitudinal_roughness=0.30,
            azimuthal_roughness=0.38,
            curl_frequency=1.8,
            curl_amplitude_m=0.0014,
            cross_section_eccentricity=0.45,
            compliance_scope=active_guard.compliance_scope,
            region_name=r_key,
            render_hint="strand_only",
        )

    return BodyVellusAndTerminalResult(
        fuzz_mask=fuzz_mask,
        flow_direction_map=flow_2d,
        vellus_bundle=vellus_bundle,
        terminal_bundles=terminal_bundles,
        compliance_report=guard_report,
    )
