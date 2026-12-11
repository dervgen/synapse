# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""3D facial & body micro-groom reconstruction (eyebrow, eyelash, beard, vellus, body hair) (PR-OG04).

Mirrors ``aether/asset_ir/curve_groom_ir.h`` & ``RFC 0132 §3.2`` (6 ``GroomAnatomicalType`` classes):
- ``reconstruct_eyebrow_strands``: 3-segment brow flow (head/arch/tail) + ``SurfacePinBinding``.
- ``reconstruct_eyelash_strands``: curved tapered upper/lower lid lashes + strict eyeball SDF clearance.
- ``reconstruct_beard_strands``: Gabor-driven 4-tier monotonic stubble/beard (``NEG-OG05``) + SDF push-out.
- ``reconstruct_body_vellus_and_terminal_hair``: full-body ``fuzz_mask`` (zero on palms/soles/lips/eyelids/nails),
  low-melanin vellus (``<= 0.12``, ``1.5-4.0 mm``), and legal terminal hair guarded by Stage-0
  ``ModestyBaseLayerGuard`` (``NEG-OG06``).
- ``verify_micro_groom_bundle``: enforces ``NEG-OG04``, ``NEG-OG05``, ``NEG-OG06``, and ``NEG-OG08``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from synapse.errors import ContractValidationError, QualityGateError
from synapse.recon.domains.geometry_ops import (
    compute_signed_distances_to_proxy,
    extract_hair_orientation_map,
)
from synapse.recon.domains.micro_groom_body import (
    VELLUS_MAX_LENGTH_M as VELLUS_MAX_LENGTH_M,
)
from synapse.recon.domains.micro_groom_body import (
    VELLUS_MAX_MELANIN as VELLUS_MAX_MELANIN,
)
from synapse.recon.domains.micro_groom_body import (
    VELLUS_MIN_LENGTH_M as VELLUS_MIN_LENGTH_M,
)
from synapse.recon.domains.micro_groom_body import (
    build_full_body_vellus_fuzz_mask as build_full_body_vellus_fuzz_mask,
)
from synapse.recon.domains.micro_groom_body import (
    reconstruct_body_vellus_and_terminal_hair as reconstruct_body_vellus_and_terminal_hair,
)
from synapse.recon.domains.micro_groom_compliance import (
    DEFAULT_COMPLIANCE_SCOPE,
    ModestyBaseLayerGuard,
    enforce_micro_groom_commercial_and_backend_policy,
)
from synapse.recon.domains.micro_groom_types import (
    BEARD_CATEGORY_ORDER as BEARD_CATEGORY_ORDER,
)
from synapse.recon.domains.micro_groom_types import (
    GROOM_ANATOMICAL_TYPE_NAMES as GROOM_ANATOMICAL_TYPE_NAMES,
)
from synapse.recon.domains.micro_groom_types import (
    BodyVellusAndTerminalResult as BodyVellusAndTerminalResult,
)
from synapse.recon.domains.micro_groom_types import (
    CurveGroomV2Bundle as CurveGroomV2Bundle,
)
from synapse.recon.domains.micro_groom_types import (
    GroomAnatomicalType as GroomAnatomicalType,
)
from synapse.recon.domains.micro_groom_types import (
    SurfacePinBinding as SurfacePinBinding,
)
from synapse.recon.domains.micro_groom_types import (
    grow_curled_strands,
    normalize_vecs,
    sample_surface_roots,
)
from synapse.recon.face_tex.facial_hair_eyewear import (
    decouple_eyebrow_skin_mask,
    estimate_beard_density_gabor,
)

NEG_OG04_MAX_ROOT_GAP_MM: float = 0.4
NEG_OG04_MIN_ADHESION_RATIO: float = 0.99


def reconstruct_eyebrow_strands(
    head_vertices: np.ndarray,
    head_faces: np.ndarray,
    head_uvs: np.ndarray,
    *,
    image_rgb_f32: np.ndarray | None = None,
    parsing_mask: np.ndarray | None = None,
    brow_uv_mask: np.ndarray | None = None,
    strand_count: int = 1000,
    points_per_strand: int = 5,
    seed: int = 8201,
) -> CurveGroomV2Bundle:
    """Reconstruct 3D eyebrow strand bundle with 3-segment anatomical flow & ``SurfacePin``."""
    eyebrow_meta: dict[str, Any] = {}
    orient_bias = np.array([1.0, 0.25], dtype=np.float64)
    if image_rgb_f32 is not None and parsing_mask is not None:
        dec = decouple_eyebrow_skin_mask(
            image_rgb_f32, parsing_mask, preserve_eyebrows_mode="extract_style_from_photo"
        )
        eyebrow_meta = dict(dec["eyebrow_style"])
        omap, conf = extract_hair_orientation_map(image_rgb_f32)
        b_m = np.asarray(dec["brow_mask"], dtype=np.bool_)
        if np.any(b_m & (conf > 0.1)):
            orient_bias = np.mean(omap[b_m & (conf > 0.1)], axis=0).astype(np.float64)

    v = np.asarray(head_vertices, dtype=np.float64)
    f = np.asarray(head_faces, dtype=np.int64)
    uv = np.asarray(head_uvs, dtype=np.float64)
    tri_uv = (uv[f[:, 0]] + uv[f[:, 1]] + uv[f[:, 2]]) / 3.0

    if brow_uv_mask is not None:
        bm = np.asarray(brow_uv_mask, dtype=np.float64)
        h_m, w_m = bm.shape
        ux = np.clip(np.round(tri_uv[:, 0] * (w_m - 1)).astype(np.int64), 0, w_m - 1)
        vy = np.clip(np.round(tri_uv[:, 1] * (h_m - 1)).astype(np.int64), 0, h_m - 1)
        tri_w = bm[vy, ux]
    else:
        d_l = ((tri_uv[:, 0] - 0.41) / 0.055) ** 2 + ((tri_uv[:, 1] - 0.655) / 0.018) ** 2
        d_r = ((tri_uv[:, 0] - 0.59) / 0.055) ** 2 + ((tri_uv[:, 1] - 0.655) / 0.018) ** 2
        tri_w = np.where((d_l <= 1.0) | (d_r <= 1.0), 1.0, 0.0)

    roots, r_nrms, pin = sample_surface_roots(
        v, f, uv, tri_w, strand_count, parent_slot_id="head_skin", seed=seed
    )
    # 3-segment anatomical eyebrow flow (head=upward, arch=oblique lateral, tail=angled down)
    side_sign = np.where(roots[:, 0] >= 0.0, 1.0, -1.0)
    abs_x = np.abs(roots[:, 0])
    x_min = float(np.min(abs_x)) if abs_x.size else 0.01
    seg_t = np.clip((abs_x - x_min) / max(float(np.max(abs_x) - x_min), 1e-4), 0.0, 1.0)
    fy = np.where(seg_t < 0.33, 0.75 - 1.65 * seg_t, 0.20 - 0.82 * (seg_t - 0.33))
    fx = side_sign * (0.45 + 0.55 * seg_t)
    fz = np.full_like(fx, -0.15) + 0.05 * float(np.clip(orient_bias[0], -1.0, 1.0))
    flow = normalize_vecs(np.stack([fx, fy, fz], axis=-1))

    lengths = np.random.default_rng(seed + 17).uniform(0.0065, 0.0115, size=roots.shape[0]) * (
        1.0 - 0.20 * seg_t
    )
    strands, radii = grow_curled_strands(
        roots,
        r_nrms,
        flow,
        lengths,
        points_per_strand=points_per_strand,
        root_radius_m=3.8e-5,
        tip_radius_m=1.0e-5,
        lift_angle=0.22,
        arch_drop=0.05,
        seed=seed + 29,
    )
    darkness = float(eyebrow_meta.get("darkness_luma", 0.55))
    return CurveGroomV2Bundle(
        name="facial_eyebrow_groom",
        anatomical_type=GroomAnatomicalType.kEyebrow,
        strands=strands,
        radii_m=radii,
        surface_pins=pin,
        fur_length_meters=float(np.mean(lengths)) if lengths.size else 0.0085,
        root_radius_meters=3.8e-5,
        tip_radius_meters=1.0e-5,
        melanin=float(np.clip(0.25 + 0.65 * darkness, 0.15, 0.92)),
        melanin_redness=0.14,
        longitudinal_roughness=0.26,
        azimuthal_roughness=0.34,
        cross_section_eccentricity=0.20,
        compliance_scope=DEFAULT_COMPLIANCE_SCOPE,
        region_name="eyebrow",
        render_hint="strand_only",
        metadata={"three_segment_flow": True, "eyebrow_style": eyebrow_meta},
    )


def reconstruct_eyelash_strands(
    head_vertices: np.ndarray,
    head_faces: np.ndarray,
    head_uvs: np.ndarray,
    *,
    left_eyeball_center: np.ndarray | tuple[float, float, float] = (-0.031, 0.020, 0.068),
    right_eyeball_center: np.ndarray | tuple[float, float, float] = (0.031, 0.020, 0.068),
    eyeball_radius_m: float = 0.012,
    strands_per_eye: int = 280,
    points_per_strand: int = 6,
    eyeball_clearance_m: float = 0.0012,
    seed: int = 8202,
) -> CurveGroomV2Bundle:
    """Reconstruct curved tapered eyelashes (240-450/eye) with strict 0% eyeball penetration."""
    v = np.asarray(head_vertices, dtype=np.float64)
    f = np.asarray(head_faces, dtype=np.int64)
    uv = np.asarray(head_uvs, dtype=np.float64)
    tri_c = (v[f[:, 0]] + v[f[:, 1]] + v[f[:, 2]]) / 3.0

    c_left = np.asarray(left_eyeball_center, dtype=np.float64).reshape(3)
    c_right = np.asarray(right_eyeball_center, dtype=np.float64).reshape(3)
    r_eye = max(float(eyeball_radius_m), 0.005)
    min_r = r_eye + max(float(eyeball_clearance_m), 0.0005)

    all_s: list[np.ndarray] = []
    all_r: list[np.ndarray] = []
    pin_t: list[np.ndarray] = []
    pin_b: list[np.ndarray] = []
    pin_u: list[np.ndarray] = []

    for eye_idx, center in enumerate((c_left, c_right)):
        rel = tri_c - center[None, :]
        rad_xy = np.hypot(rel[:, 0], rel[:, 1])
        v_dist_min = np.min(np.linalg.norm(v[f] - center[None, None, :], axis=-1), axis=-1)
        outside_eye = v_dist_min >= (r_eye + 1e-4)
        rim_score = np.exp(-0.5 * ((rad_xy - 1.05 * r_eye) / (0.45 * r_eye)) ** 2) * (
            (rel[:, 2] > -0.25 * r_eye) & outside_eye
        )
        if float(np.max(rim_score)) < 1e-4:
            d2 = np.where(outside_eye, np.sum(rel * rel, axis=-1), np.inf)
            cand = np.flatnonzero(np.isfinite(d2))
            if cand.size == 0:
                cand, d2 = np.arange(f.shape[0]), np.sum(rel * rel, axis=-1)
            top_k = cand[np.argsort(d2[cand])[: max(8, min(32, cand.size))]]
            rim_score = np.zeros((f.shape[0],), dtype=np.float64)
            rim_score[top_k] = 1.0

        roots, r_nrms, pin = sample_surface_roots(
            v,
            f,
            uv,
            rim_score,
            strands_per_eye,
            parent_slot_id="head_skin",
            seed=seed + eye_idx * 97,
        )
        is_upper = roots[:, 1] >= center[1]
        out_rad = normalize_vecs(roots - center[None, :])
        flow = normalize_vecs(
            np.stack(
                [
                    0.22 * out_rad[:, 0],
                    np.where(is_upper, 0.55, -0.45) + 0.15 * out_rad[:, 1],
                    np.full((roots.shape[0],), 0.88),
                ],
                axis=-1,
            )
        )
        rng = np.random.default_rng(seed + 500 + eye_idx)
        lengths = np.where(
            is_upper,
            rng.uniform(0.0075, 0.0110, size=roots.shape[0]),
            rng.uniform(0.0045, 0.0068, size=roots.shape[0]),
        )
        out_n = np.where(np.sum(r_nrms * out_rad, axis=-1, keepdims=True) >= 0.0, r_nrms, out_rad)
        s_pts, s_rad = grow_curled_strands(
            roots,
            out_n,
            flow,
            lengths,
            points_per_strand=points_per_strand,
            root_radius_m=3.2e-5,
            tip_radius_m=6.0e-6,
            lift_angle=0.35,
            arch_drop=-0.22,
            seed=seed + 700 + eye_idx,
        )

        # Enforce strict eyeball SDF outward clearance on all non-root points (NEG-OG04: 0% penetration)
        s64 = s_pts.astype(np.float64)
        for eb_center in (c_left, c_right):
            diff = s64[:, 1:, :] - eb_center[None, None, :]
            dist = np.linalg.norm(diff, axis=-1, keepdims=True)
            inside = dist < min_r
            if np.any(inside):
                push = np.where(
                    dist > 1e-8, diff / np.maximum(dist, 1e-8), np.array([0.0, 0.0, 1.0])
                )
                s64[:, 1:, :] = np.where(
                    inside, eb_center[None, None, :] + push * min_r, s64[:, 1:, :]
                )

        all_s.append(s64.astype(np.float32))
        all_r.append(s_rad)
        pin_t.append(pin.triangle_indices)
        pin_b.append(pin.barycentrics)
        pin_u.append(pin.fallback_uvs)

    return CurveGroomV2Bundle(
        name="facial_eyelash_groom",
        anatomical_type=GroomAnatomicalType.kEyelash,
        strands=np.concatenate(all_s, axis=0),
        radii_m=np.concatenate(all_r, axis=0),
        surface_pins=SurfacePinBinding(
            parent_slot_id="head_skin",
            triangle_indices=np.concatenate(pin_t, axis=0),
            barycentrics=np.concatenate(pin_b, axis=0),
            fallback_uvs=np.concatenate(pin_u, axis=0),
            normal_offset_m=0.0,
        ),
        fur_length_meters=0.0082,
        root_radius_meters=3.2e-5,
        tip_radius_meters=6.0e-6,
        melanin=0.82,
        melanin_redness=0.10,
        longitudinal_roughness=0.22,
        azimuthal_roughness=0.30,
        cross_section_eccentricity=0.12,
        compliance_scope=DEFAULT_COMPLIANCE_SCOPE,
        region_name="eyelash",
        render_hint="strand_only",
        metadata={"strands_per_eye": int(strands_per_eye), "eyeball_radius_m": float(r_eye)},
    )


def reconstruct_beard_strands(
    head_vertices: np.ndarray,
    head_faces: np.ndarray,
    head_uvs: np.ndarray,
    *,
    beard_gabor_result: Mapping[str, Any] | None = None,
    image_rgb_f32: np.ndarray | None = None,
    parsing_mask: np.ndarray | None = None,
    category_override: str | None = None,
    max_full_beard_strands: int = 1200,
    points_per_strand: int = 6,
    sdf_clearance_m: float = 0.0010,
    seed: int = 8203,
) -> CurveGroomV2Bundle:
    """Reconstruct 3D facial beard strands strictly monotonic across 4 Gabor categories (NEG-OG05)."""
    if beard_gabor_result is None and image_rgb_f32 is not None and parsing_mask is not None:
        beard_gabor_result = estimate_beard_density_gabor(
            image_rgb_f32, parsing_mask, preserve_beard_mode="match_stubble_density"
        )
    info = (beard_gabor_result or {}).get("beard_density", {})
    category = str(category_override or info.get("category", "light_stubble")).strip().lower()
    if category not in BEARD_CATEGORY_ORDER:
        raise ContractValidationError(
            f"Unsupported beard category {category!r}; expected one of {BEARD_CATEGORY_ORDER}."
        )

    tier_specs: dict[str, tuple[float, float, float, float, float, float, str]] = {
        "clean_shaven": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "shell_only"),
        "light_stubble": (0.20, 0.0010, 0.0017, 0.0, 0.0, 0.35, "shell_only"),
        "medium_beard": (0.55, 0.0045, 0.0095, 1.4, 0.0008, 0.46, "strand_only"),
        "full_beard": (1.00, 0.0140, 0.0260, 2.2, 0.0022, 0.54, "strand_only"),
    }
    ratio, len_lo, len_hi, c_freq, c_amp, ecc, hint = tier_specs[category]
    n_strands = 0 if ratio <= 0.0 else max(8, round(max_full_beard_strands * ratio))
    if n_strands == 0:
        return CurveGroomV2Bundle(
            name="facial_beard_groom",
            anatomical_type=GroomAnatomicalType.kFacialBeard,
            strands=np.zeros((0, points_per_strand, 3), dtype=np.float32),
            radii_m=np.zeros((0, points_per_strand), dtype=np.float32),
            surface_pins=SurfacePinBinding(
                parent_slot_id="head_skin",
                triangle_indices=np.zeros((0,), dtype=np.int32),
                barycentrics=np.zeros((0, 3), dtype=np.float32),
                fallback_uvs=np.zeros((0, 2), dtype=np.float32),
            ),
            fur_length_meters=0.0,
            cross_section_eccentricity=0.0,
            compliance_scope=DEFAULT_COMPLIANCE_SCOPE,
            region_name="facial_beard",
            render_hint=hint,
            metadata={"category": category, "density_score": float(info.get("density_score", 0.0))},
        )

    v = np.asarray(head_vertices, dtype=np.float64)
    f = np.asarray(head_faces, dtype=np.int64)
    uv = np.asarray(head_uvs, dtype=np.float64)
    tri_uv = (uv[f[:, 0]] + uv[f[:, 1]] + uv[f[:, 2]]) / 3.0
    chin_jaw = (
        (tri_uv[:, 1] >= 0.14) & (tri_uv[:, 1] <= 0.42) & (np.abs(tri_uv[:, 0] - 0.50) <= 0.24)
    )
    lip_ex = (np.abs(tri_uv[:, 0] - 0.50) <= 0.07) & (tri_uv[:, 1] >= 0.30) & (tri_uv[:, 1] <= 0.37)

    roots, r_nrms, pin = sample_surface_roots(
        v,
        f,
        uv,
        (chin_jaw & (~lip_ex)).astype(np.float64),
        n_strands,
        parent_slot_id="head_skin",
        seed=seed,
    )
    flow = normalize_vecs(
        np.stack(
            [
                0.18 * np.sign(roots[:, 0]),
                np.full((n_strands,), -0.92),
                np.full((n_strands,), 0.28),
            ],
            axis=-1,
        )
    )
    lengths = np.random.default_rng(seed + 41).uniform(len_lo, len_hi, size=n_strands)
    strands, radii = grow_curled_strands(
        roots,
        r_nrms,
        flow,
        lengths,
        points_per_strand=points_per_strand,
        root_radius_m=5.5e-5,
        tip_radius_m=1.8e-5,
        lift_angle=0.45 if category == "light_stubble" else 0.32,
        arch_drop=0.0 if category == "light_stubble" else 0.10,
        curl_frequency=c_freq,
        curl_amplitude_m=c_amp,
        seed=seed + 53,
    )

    if category in ("medium_beard", "full_beard") and f.shape[0] <= 12000:
        s64 = strands.astype(np.float64)
        body_pts = s64[:, 1:, :].reshape(-1, 3)
        signed, closest, out_n = compute_signed_distances_to_proxy(body_pts, v, f)
        pen = signed < float(sdf_clearance_m)
        if np.any(pen):
            body_pts[pen] = closest[pen] + out_n[pen] * float(sdf_clearance_m)
            s64[:, 1:, :] = body_pts.reshape(n_strands, points_per_strand - 1, 3)
            strands = s64.astype(np.float32)

    return CurveGroomV2Bundle(
        name=f"facial_beard_{category}",
        anatomical_type=GroomAnatomicalType.kFacialBeard,
        strands=strands,
        radii_m=radii,
        surface_pins=pin,
        fur_length_meters=float(np.mean(lengths)),
        root_radius_meters=5.5e-5,
        tip_radius_meters=1.8e-5,
        melanin=0.68,
        melanin_redness=0.22,
        longitudinal_roughness=0.30,
        azimuthal_roughness=0.38,
        curl_frequency=c_freq,
        curl_amplitude_m=c_amp,
        cross_section_eccentricity=ecc,
        compliance_scope=DEFAULT_COMPLIANCE_SCOPE,
        region_name="facial_beard",
        render_hint=hint,
        metadata={
            "category": category,
            "density_score": float(info.get("density_score", 0.0)),
            "short_fiber_shell": category == "light_stubble",
        },
    )


def verify_micro_groom_bundle(
    bundle: CurveGroomV2Bundle,
    *,
    skin_vertices: np.ndarray | None = None,
    skin_faces: np.ndarray | None = None,
    eyeball_centers: Sequence[np.ndarray | tuple[float, float, float]] | None = None,
    eyeball_radius_m: float = 0.012,
    growth_mask: np.ndarray | None = None,
    beard_gradient_bundles: Mapping[str, CurveGroomV2Bundle] | None = None,
    guard: ModestyBaseLayerGuard | None = None,
    commercial_only: bool = True,
    model_ids: Sequence[str] = (),
    license_spdx: str | None = None,
    require_gpu: bool = False,
    serving_client: Any = None,
    is_mock: bool = False,
) -> dict[str, Any]:
    """Verify ``NEG-OG04``, ``NEG-OG05``, ``NEG-OG06``, and ``NEG-OG08`` on a micro-groom bundle."""
    enforce_micro_groom_commercial_and_backend_policy(
        model_ids=model_ids,
        license_spdx=license_spdx,
        commercial_only=commercial_only,
        require_gpu=require_gpu,
        serving_client=serving_client,
        is_mock=is_mock,
    )
    active_guard = guard or ModestyBaseLayerGuard(compliance_scope=bundle.compliance_scope)
    active_guard.assert_region_allowed(bundle.region_name)
    if growth_mask is not None:
        active_guard.enforce_stage0_mask_guard(growth_mask, region_name=bundle.region_name)
    if bundle.surface_pins is not None and bundle.anatomical_type in (
        GroomAnatomicalType.kVellusPeachFuzz,
        GroomAnatomicalType.kBodyTerminalHair,
    ):
        active_guard.assert_uv_points_clear(
            bundle.surface_pins.fallback_uvs, region_name=bundle.region_name
        )

    root_adhesion_ratio, max_root_gap_mm, eyeball_penetration_ratio = 1.0, 0.0, 0.0
    if bundle.num_strands > 0 and skin_vertices is not None and skin_faces is not None:
        signed_r, _, _ = compute_signed_distances_to_proxy(
            bundle.strands[:, 0, :].astype(np.float64),
            np.asarray(skin_vertices, dtype=np.float64),
            np.asarray(skin_faces, dtype=np.int64),
        )
        gaps_mm = np.abs(signed_r) * 1000.0
        root_adhesion_ratio = float(np.mean(gaps_mm <= NEG_OG04_MAX_ROOT_GAP_MM))
        max_root_gap_mm = float(np.max(gaps_mm))
        if root_adhesion_ratio < NEG_OG04_MIN_ADHESION_RATIO:
            raise QualityGateError(
                f"NEG-OG04 failed: only {root_adhesion_ratio * 100.0:.2f}% roots <= "
                f"{NEG_OG04_MAX_ROOT_GAP_MM} mm (max_gap={max_root_gap_mm:.3f} mm, required >= 99%).",
                agent_fix_hint="Re-pin strand roots via SurfacePinBinding onto skin triangles.",
            )

    if (
        bundle.num_strands > 0
        and bundle.anatomical_type == GroomAnatomicalType.kEyelash
        and eyeball_centers is not None
    ):
        pts_all = bundle.strands.reshape(-1, 3).astype(np.float64)
        r_eb = max(float(eyeball_radius_m), 1e-4)
        pen_any = np.zeros((pts_all.shape[0],), dtype=np.bool_)
        for c in eyeball_centers:
            pen_any |= (
                np.linalg.norm(pts_all - np.asarray(c, dtype=np.float64).reshape(1, 3), axis=-1)
                < r_eb
            )
        eyeball_penetration_ratio = float(np.mean(pen_any))
        if eyeball_penetration_ratio > 0.0:
            raise QualityGateError(
                f"NEG-OG04 failed: eyelash eyeball penetration ratio = "
                f"{eyeball_penetration_ratio * 100.0:.3f}% (must be == 0%).",
                agent_fix_hint="Apply outward eyeball SDF push-out to all eyelash control points.",
            )

    if beard_gradient_bundles is not None:
        counts, lengths = [], []
        for cat in BEARD_CATEGORY_ORDER:
            if cat not in beard_gradient_bundles:
                raise QualityGateError(
                    f"NEG-OG05 failed: missing beard gradient category '{cat}'.",
                    agent_fix_hint=f"Provide all 4 categories: {BEARD_CATEGORY_ORDER}.",
                )
            counts.append(beard_gradient_bundles[cat].num_strands)
            lengths.append(beard_gradient_bundles[cat].mean_strand_length_m)
        for i in range(len(BEARD_CATEGORY_ORDER) - 1):
            if not (counts[i] < counts[i + 1] and lengths[i] < lengths[i + 1]):
                raise QualityGateError(
                    f"NEG-OG05 failed: beard monotonicity broken between '{BEARD_CATEGORY_ORDER[i]}' "
                    f"(n={counts[i]}, len={lengths[i]:.4f}m) and '{BEARD_CATEGORY_ORDER[i + 1]}' "
                    f"(n={counts[i + 1]}, len={lengths[i + 1]:.4f}m).",
                    agent_fix_hint="Ensure strand count and mean length strictly increase across categories.",
                )

    return {
        "passed": True,
        "anatomical_type": GROOM_ANATOMICAL_TYPE_NAMES[bundle.anatomical_type],
        "num_strands": bundle.num_strands,
        "root_adhesion_ratio": root_adhesion_ratio,
        "max_root_gap_mm": max_root_gap_mm,
        "eyeball_penetration_ratio": eyeball_penetration_ratio,
        "compliance_scope": bundle.compliance_scope,
    }
