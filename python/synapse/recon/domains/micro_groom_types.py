# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""CurveGroomIR v2 data types & vectorized strand growth primitives (SYN-RFC-0082 PR-OG04)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np

from synapse.recon.domains.geometry_ops import compute_vertex_normals
from synapse.recon.domains.micro_groom_compliance import DEFAULT_COMPLIANCE_SCOPE


class GroomAnatomicalType(IntEnum):
    """6-class anatomical groom taxonomy mirroring ``RFC 0132 §3.2`` / ``CurveGroomIR`` v2."""

    kScalpHair = 0  # noqa: N815
    kEyebrow = 1  # noqa: N815
    kEyelash = 2  # noqa: N815
    kFacialBeard = 3  # noqa: N815
    kVellusPeachFuzz = 4  # noqa: N815
    kBodyTerminalHair = 5  # noqa: N815


GROOM_ANATOMICAL_TYPE_NAMES: dict[GroomAnatomicalType, str] = {
    GroomAnatomicalType.kScalpHair: "scalp_hair",
    GroomAnatomicalType.kEyebrow: "eyebrow",
    GroomAnatomicalType.kEyelash: "eyelash",
    GroomAnatomicalType.kFacialBeard: "facial_beard",
    GroomAnatomicalType.kVellusPeachFuzz: "vellus_peach_fuzz",
    GroomAnatomicalType.kBodyTerminalHair: "body_terminal_hair",
}

BEARD_CATEGORY_ORDER: tuple[str, ...] = (
    "clean_shaven",
    "light_stubble",
    "medium_beard",
    "full_beard",
)


@dataclass
class SurfacePinBinding:
    """Vectorized barycentric ``SurfacePinIR`` follicle-to-mesh attachment table."""

    parent_slot_id: str
    triangle_indices: np.ndarray  # (N,) int32
    barycentrics: np.ndarray  # (N, 3) float32 summing to 1.0
    fallback_uvs: np.ndarray  # (N, 2) float32 in [0, 1]^2
    normal_offset_m: float = 0.0

    @property
    def count(self) -> int:
        return int(self.triangle_indices.shape[0])


@dataclass
class CurveGroomV2Bundle:
    """CurveGroomIR v2 bundle mirroring ``aether/asset_ir/curve_groom_ir.h`` + ``RFC 0132 §3.2``."""

    name: str
    anatomical_type: GroomAnatomicalType
    strands: np.ndarray  # (N, P, 3) float32 metric control points
    radii_m: np.ndarray  # (N, P) float32 per-point radii in meters
    surface_pins: SurfacePinBinding | None = None
    fur_length_meters: float = 0.010
    root_radius_meters: float = 4.0e-5
    tip_radius_meters: float = 1.0e-5
    melanin: float = 0.45
    melanin_redness: float = 0.18
    longitudinal_roughness: float = 0.28
    azimuthal_roughness: float = 0.35
    curl_frequency: float = 0.0
    curl_amplitude_m: float = 0.0
    cross_section_eccentricity: float = 0.0
    growth_mask_uri: str = ""
    flow_direction_map_uri: str = ""
    compliance_scope: str = DEFAULT_COMPLIANCE_SCOPE
    region_name: str = "body"
    render_hint: str = "strand_only"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_strands(self) -> int:
        return int(self.strands.shape[0]) if self.strands.ndim == 3 else 0

    @property
    def points_per_strand(self) -> int:
        return int(self.strands.shape[1]) if self.strands.ndim == 3 else 0

    @property
    def mean_strand_length_m(self) -> float:
        if self.num_strands == 0 or self.points_per_strand < 2:
            return 0.0
        segs = self.strands[:, 1:, :].astype(np.float64) - self.strands[:, :-1, :].astype(
            np.float64
        )
        return float(np.mean(np.sum(np.linalg.norm(segs, axis=-1), axis=1)))

    def to_aether_wire_dict(self) -> dict[str, Any]:
        """Serialize into an ``aether::asset_ir::CurveGroomIR`` v2 wire-compatible JSON dict."""
        return {
            "schema_version": 2,
            "name": self.name,
            "anatomical_type": int(self.anatomical_type),
            "anatomical_type_name": GROOM_ANATOMICAL_TYPE_NAMES[self.anatomical_type],
            "strand_count": self.num_strands,
            "segments_per_strand": max(0, self.points_per_strand - 1),
            "fur_length_meters": float(self.fur_length_meters),
            "mean_strand_length_m": self.mean_strand_length_m,
            "root_radius_meters": float(self.root_radius_meters),
            "tip_radius_meters": float(self.tip_radius_meters),
            "melanin": float(self.melanin),
            "melanin_redness": float(self.melanin_redness),
            "longitudinal_roughness": float(self.longitudinal_roughness),
            "azimuthal_roughness": float(self.azimuthal_roughness),
            "curl_frequency": float(self.curl_frequency),
            "curl_amplitude_m": float(self.curl_amplitude_m),
            "cross_section_eccentricity": float(self.cross_section_eccentricity),
            "growth_mask_uri": self.growth_mask_uri,
            "flow_direction_map_uri": self.flow_direction_map_uri,
            "compliance_scope": self.compliance_scope,
            "region_name": self.region_name,
            "render_hint": self.render_hint,
            "surface_pin_count": self.surface_pins.count if self.surface_pins is not None else 0,
            "inline_control_points_count": int(self.num_strands * self.points_per_strand),
            "metadata": dict(self.metadata),
        }


@dataclass
class BodyVellusAndTerminalResult:
    """Output of full-body vellus peach-fuzz and legal terminal body hair reconstruction."""

    fuzz_mask: np.ndarray  # (R, R) float32 canonical full-body UV fuzz density
    flow_direction_map: np.ndarray  # (R, R, 2) float32 unit 2D tangent flow field
    vellus_bundle: CurveGroomV2Bundle
    terminal_bundles: dict[str, CurveGroomV2Bundle]
    compliance_report: dict[str, Any]


def normalize_vecs(v: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.asarray(np.where(norms > 1e-9, v / np.maximum(norms, 1e-9), 0.0), dtype=np.float64)


def orthonormal_tangent_frame(normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute vectorized orthonormal ``(tangent_x, tangent_y)`` perpendicular to ``normals (N, 3)``."""
    n = normalize_vecs(normals)
    ref = np.where(
        np.abs(n[:, 1:2]) < 0.9,
        np.array([[0.0, 1.0, 0.0]], dtype=np.float64),
        np.array([[1.0, 0.0, 0.0]], dtype=np.float64),
    )
    tx = normalize_vecs(np.cross(ref, n))
    return tx, normalize_vecs(np.cross(n, tx))


def sample_surface_roots(
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    tri_weights: np.ndarray,
    strand_count: int,
    *,
    parent_slot_id: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, SurfacePinBinding]:
    """Vectorized area-weighted barycentric root sampling on mesh triangles."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    uv = np.asarray(uvs, dtype=np.float64)
    n_s = int(max(0, strand_count))
    if n_s == 0 or f.shape[0] == 0:
        empty_p = np.zeros((0, 3), dtype=np.float64)
        pin = SurfacePinBinding(
            parent_slot_id=parent_slot_id,
            triangle_indices=np.zeros((0,), dtype=np.int32),
            barycentrics=np.zeros((0, 3), dtype=np.float32),
            fallback_uvs=np.zeros((0, 2), dtype=np.float32),
        )
        return empty_p, empty_p, pin

    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)
    probs = np.maximum(np.asarray(tri_weights, dtype=np.float64), 0.0) * np.maximum(areas, 1e-12)
    total = float(np.sum(probs))
    if total <= 1e-15:
        probs = np.maximum(areas, 1e-12)
        total = float(np.sum(probs))
    probs /= total

    rng = np.random.default_rng(seed)
    chosen_f = rng.choice(f.shape[0], size=n_s, replace=True, p=probs).astype(np.int64)
    r1 = np.sqrt(rng.uniform(0.0, 1.0, size=n_s))
    r2 = rng.uniform(0.0, 1.0, size=n_s)
    b0, b1, b2 = 1.0 - r1, r1 * (1.0 - r2), r1 * r2
    bary = np.stack([b0, b1, b2], axis=-1)

    i0, i1, i2 = f[chosen_f, 0], f[chosen_f, 1], f[chosen_f, 2]
    roots = b0[:, None] * v[i0] + b1[:, None] * v[i1] + b2[:, None] * v[i2]
    vn = compute_vertex_normals(v, f)
    r_nrms = normalize_vecs(b0[:, None] * vn[i0] + b1[:, None] * vn[i1] + b2[:, None] * vn[i2])
    r_uvs = b0[:, None] * uv[i0] + b1[:, None] * uv[i1] + b2[:, None] * uv[i2]
    pin = SurfacePinBinding(
        parent_slot_id=parent_slot_id,
        triangle_indices=chosen_f.astype(np.int32),
        barycentrics=bary.astype(np.float32),
        fallback_uvs=np.clip(r_uvs, 0.0, 1.0).astype(np.float32),
        normal_offset_m=0.0,
    )
    return roots, r_nrms, pin


def grow_curled_strands(
    roots: np.ndarray,
    normals: np.ndarray,
    flow_dirs: np.ndarray,
    lengths_m: np.ndarray,
    *,
    points_per_strand: int,
    root_radius_m: float,
    tip_radius_m: float,
    lift_angle: float = 0.25,
    arch_drop: float = 0.0,
    curl_frequency: float = 0.0,
    curl_amplitude_m: float = 0.0,
    seed: int = 101,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 3D strand curve growth with optional helical curl and taper."""
    n_s = roots.shape[0]
    p_cnt = max(2, int(points_per_strand))
    if n_s == 0:
        return np.zeros((0, p_cnt, 3), dtype=np.float32), np.zeros((0, p_cnt), dtype=np.float32)

    t = np.linspace(0.0, 1.0, p_cnt, dtype=np.float64)[None, :, None]
    n_u = normalize_vecs(normals)
    f_u = normalize_vecs(flow_dirs - np.sum(flow_dirs * n_u, axis=-1, keepdims=True) * n_u)
    b_u = normalize_vecs(np.cross(n_u, f_u))

    arc_n = float(lift_angle) * t * (1.0 - 0.55 * t) - float(arch_drop) * (t * t)
    pts = (
        roots[:, None, :]
        + (f_u[:, None, :] * t + n_u[:, None, :] * arc_n) * lengths_m[:, None, None]
    )

    if curl_amplitude_m > 0.0 and curl_frequency > 0.0:
        phase0 = np.random.default_rng(seed).uniform(0.0, 2.0 * np.pi, size=(n_s, 1, 1))
        ang = 2.0 * np.pi * float(curl_frequency) * t + phase0
        env = t * (1.0 - 0.15 * t)
        pts = pts + float(curl_amplitude_m) * env * (
            np.cos(ang) * b_u[:, None, :] + 0.5 * np.sin(ang) * n_u[:, None, :]
        )

    taper = np.linspace(float(root_radius_m), float(tip_radius_m), p_cnt, dtype=np.float32)
    return pts.astype(np.float32), np.broadcast_to(taper[None, :], (n_s, p_cnt)).copy()
