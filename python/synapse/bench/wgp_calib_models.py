# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""WGP-Calib-v1: 10 Canonical Standard Calibration Models & Analytic Truth Specs.

Implements ``PLAN-WGP-CALIB-V1 PR-WC02`` (Tier 3 ``synapse.bench``):
Every calibration model (``WC01..WC10``) pairs a clean, parameterized ``WgpGeoBlueprint``
with independent closed-form analytical ground-truth expectations (exact volume, surface
area, Euler characteristic ``chi = V - E + F = 2 - 2g``, open boundary loop counts,
cross-section cavity checks, and parametric sweep cases) so ``WGP -> 3D`` compilation
is verified without tautological self-comparison.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from synapse.recon.wgp_geo import WgpGeoBlueprint, format_wgp_geo_dsl


@dataclass(frozen=True)
class PartAnalyticTruth:
    """Closed-form analytical ground truth for one individual part inside a calibration asset."""

    part_id: str
    expected_volume_m3: float | None = None
    volume_rel_tol: float = 0.03
    expected_surface_area_m2: float | None = None
    area_rel_tol: float = 0.04
    expected_euler_chi: int | None = None
    require_watertight: bool = True
    require_positive_volume: bool = True
    expected_open_loop_count: int | None = None
    expected_mirror_pair_of: str | None = None  # verifies c_x == -c_x_src & positive vol


@dataclass(frozen=True)
class WgpCalibSpec:
    """Complete standard calibration model with closed-form math & parameter sweep checks."""

    calib_id: str
    title: str
    category_group: str
    blueprint: WgpGeoBlueprint
    part_truths: list[PartAnalyticTruth] = field(default_factory=list)
    expected_total_volume_m3: float | None = None
    total_volume_rel_tol: float = 0.035
    require_interior_cavity_slice: bool = False
    expected_cavity_ring_area_m2: float | None = None
    cavity_slice_t: float = 0.52
    require_grounded_y_zero: bool = False
    param_sweep_cases: list[dict[str, float]] = field(default_factory=list)
    diff_oracle_parts: tuple[str, ...] = ()  # part_ids to cross-check against @aether C++20


def _square(cx: float, cy: float, half: float) -> list[list[float]]:
    return [
        [cx - half, cy - half],
        [cx + half, cy - half],
        [cx + half, cy + half],
        [cx - half, cy + half],
    ]


def build_wgp_calib_v1_models() -> list[WgpCalibSpec]:
    """Return all 10 canonical ``WGP-Calib-v1`` standard calibration models (``WC01..WC10``)."""
    # --- WC01: Closed-form Analytic Primitives (Box + Sphere + Torus genus=1) ---
    box_vol = 0.10 * 0.08 * 0.06
    box_area = 2.0 * (0.10 * 0.08 + 0.08 * 0.06 + 0.10 * 0.06)
    sph_r = 0.04
    sph_vol = (4.0 / 3.0) * math.pi * (sph_r**3)
    sph_area = 4.0 * math.pi * (sph_r**2)
    tor_R, tor_r = 0.05, 0.015
    tor_vol = 2.0 * (math.pi**2) * tor_R * (tor_r**2)
    tor_area = 4.0 * (math.pi**2) * tor_R * tor_r

    wc01 = WgpCalibSpec(
        calib_id="WC01_analytic_sphere_box_torus",
        title="Analytic Primitives Triad (Box + Sphere + Genus-1 Torus)",
        category_group="A_analytic_primitives",
        blueprint=WgpGeoBlueprint.model_validate(
            {
                "wgp_version": "2.0.0",
                "schema_version": "wgp_geo_blueprint.v1",
                "blueprint_id": "WC01_analytic_sphere_box_torus",
                "category": "calibration.primitives",
                "metric_bbox_m": [0.42, 0.12, 0.14],
                "parts": [
                    {
                        "part_id": "calib_box",
                        "operator": {"op": "prim", "kind": "box", "size_m": [0.10, 0.08, 0.06]},
                    },
                    {
                        "part_id": "calib_sphere",
                        "local_offset_m": [0.14, 0.0, 0.0],
                        "operator": {
                            "op": "prim",
                            "kind": "sphere",
                            "radius_m": sph_r,
                            "radial_segments": 36,
                            "rings": 20,
                        },
                    },
                    {
                        "part_id": "calib_torus",
                        "local_offset_m": [-0.15, 0.0, 0.0],
                        "operator": {
                            "op": "prim",
                            "kind": "torus",
                            "radius_m": tor_R,
                            "minor_radius_m": tor_r,
                            "radial_segments": 36,
                            "rings": 20,
                        },
                    },
                ],
            }
        ),
        part_truths=[
            PartAnalyticTruth(
                part_id="calib_box",
                expected_volume_m3=box_vol,
                volume_rel_tol=1e-4,
                expected_surface_area_m2=box_area,
                area_rel_tol=1e-4,
                expected_euler_chi=2,
            ),
            PartAnalyticTruth(
                part_id="calib_sphere",
                expected_volume_m3=sph_vol,
                volume_rel_tol=0.025,
                expected_surface_area_m2=sph_area,
                area_rel_tol=0.02,
                expected_euler_chi=2,
            ),
            PartAnalyticTruth(
                part_id="calib_torus",
                expected_volume_m3=tor_vol,
                volume_rel_tol=0.035,
                expected_surface_area_m2=tor_area,
                area_rel_tol=0.03,
                expected_euler_chi=0,
            ),
        ],
        expected_total_volume_m3=box_vol + sph_vol + tor_vol,
        total_volume_rel_tol=0.025,
        diff_oracle_parts=("calib_box", "calib_sphere", "calib_torus"),
    )

    # --- WC02: Hollow Ceramic Mug (Exact Wall Thickness + Interior Cavity + Curved Handle) ---
    mug_ro, mug_ri, mug_h, mug_bot = 0.046, 0.0415, 0.095, 0.008
    mug_vol = math.pi * (mug_ro**2 * mug_h - mug_ri**2 * (mug_h - mug_bot))
    mug_ring_area = math.pi * (mug_ro**2 - mug_ri**2)
    wc02 = WgpCalibSpec(
        calib_id="WC02_hollow_ceramic_mug_calib",
        title="Hollow Ceramic Mug (4.5 mm Wall + Curved QuadLoft Handle)",
        category_group="B_hollow_revolve",
        blueprint=WgpGeoBlueprint.model_validate(
            {
                "wgp_version": "2.0.0",
                "schema_version": "wgp_geo_blueprint.v1",
                "blueprint_id": "WC02_hollow_ceramic_mug_calib",
                "category": "calibration.vessel",
                "metric_bbox_m": [0.13, 0.10, 0.10],
                "params": [
                    {"name": "r_scale", "default_value": 1.0, "min_value": 0.80, "max_value": 1.25},
                    {"name": "h_scale", "default_value": 1.0, "min_value": 0.80, "max_value": 1.25},
                ],
                "constraints": [{"expression": "r_scale >= 0.80 && h_scale >= 0.80"}],
                "parts": [
                    {
                        "part_id": "cup_body",
                        "operator": {
                            "op": "revolve",
                            "axis": "Y",
                            "radial_segments": 48,
                            "min_wall_mm": 3.5,
                            "radial_scale_param": "r_scale",
                            "height_scale_param": "h_scale",
                            "profile_rz": [
                                [0.0, 0.0],
                                [mug_ro, 0.0],
                                [mug_ro, mug_h],
                                [mug_ri, mug_h],
                                [mug_ri, mug_bot],
                                [0.0, mug_bot],
                            ],
                        },
                    },
                    {
                        "part_id": "ear_handle",
                        "operator": {
                            "op": "quad_loft",
                            "ring_vertex_count": 12,
                            "spine_3d": [
                                [0.044, 0.078, 0.0],
                                [0.070, 0.075, 0.0],
                                [0.074, 0.050, 0.0],
                                [0.068, 0.025, 0.0],
                                [0.044, 0.022, 0.0],
                            ],
                            "radii_profile_m": [
                                [0.0055, 0.0045],
                                [0.0055, 0.0045],
                                [0.0055, 0.0045],
                                [0.0055, 0.0045],
                                [0.0055, 0.0045],
                            ],
                        },
                    },
                ],
            }
        ),
        part_truths=[
            PartAnalyticTruth(
                part_id="cup_body",
                expected_volume_m3=mug_vol,
                volume_rel_tol=0.02,
                expected_euler_chi=2,
            ),
            PartAnalyticTruth(part_id="ear_handle", expected_euler_chi=2),
        ],
        require_interior_cavity_slice=True,
        expected_cavity_ring_area_m2=mug_ring_area,
        cavity_slice_t=0.55,
        require_grounded_y_zero=True,
        param_sweep_cases=[
            {"r_scale": 0.85, "h_scale": 0.85},
            {"r_scale": 1.00, "h_scale": 1.00},
            {"r_scale": 1.20, "h_scale": 1.20},
        ],
        diff_oracle_parts=("cup_body",),
    )

    # --- WC03: Six-Hole Industrial Flange Plate (Genus g=6 => Euler chi = -10) ---
    flange_holes = [
        _square(-0.075, -0.055, 0.012),
        _square(0.0, -0.055, 0.012),
        _square(0.075, -0.055, 0.012),
        _square(-0.075, 0.055, 0.012),
        _square(0.0, 0.055, 0.012),
        _square(0.075, 0.055, 0.012),
    ]
    plate_d = 0.020
    plate_vol = (0.24 * 0.20 - 6.0 * (0.024 * 0.024)) * plate_d
    boss_vol = math.pi * (0.028**2) * 0.032
    wc03 = WgpCalibSpec(
        calib_id="WC03_six_hole_flange_plate",
        title="Six-Hole Flange Plate (Genus-6 Euler chi=-10 + Center Boss)",
        category_group="C_multihole_extrude",
        blueprint=WgpGeoBlueprint.model_validate(
            {
                "wgp_version": "2.0.0",
                "schema_version": "wgp_geo_blueprint.v1",
                "blueprint_id": "WC03_six_hole_flange_plate",
                "category": "calibration.flange",
                "metric_bbox_m": [0.24, 0.06, 0.20],
                "params": [
                    {
                        "name": "plate_depth",
                        "default_value": plate_d,
                        "min_value": 0.010,
                        "max_value": 0.045,
                    },
                ],
                "parts": [
                    {
                        "part_id": "flange_plate_6h",
                        "operator": {
                            "op": "extrude",
                            "axis": "Y",
                            "depth_m": plate_d,
                            "depth_param": "plate_depth",
                            "outer_loop_2d": [
                                [-0.12, -0.10],
                                [0.12, -0.10],
                                [0.12, 0.10],
                                [-0.12, 0.10],
                            ],
                            "hole_loops_2d": flange_holes,
                        },
                    },
                    {
                        "part_id": "center_boss",
                        "local_offset_m": [0.0, 0.026, 0.0],
                        "operator": {
                            "op": "prim",
                            "kind": "cylinder",
                            "radius_m": 0.028,
                            "height_m": 0.032,
                            "radial_segments": 32,
                        },
                    },
                ],
            }
        ),
        part_truths=[
            PartAnalyticTruth(
                part_id="flange_plate_6h",
                expected_volume_m3=plate_vol,
                volume_rel_tol=0.005,
                expected_euler_chi=-10,
            ),
            PartAnalyticTruth(
                part_id="center_boss",
                expected_volume_m3=boss_vol,
                volume_rel_tol=0.02,
                expected_euler_chi=2,
            ),
        ],
        expected_total_volume_m3=plate_vol + boss_vol,
        total_volume_rel_tol=0.01,
        require_interior_cavity_slice=True,
        cavity_slice_t=0.20,
        param_sweep_cases=[{"plate_depth": 0.012}, {"plate_depth": 0.020}, {"plate_depth": 0.040}],
        diff_oracle_parts=("flange_plate_6h", "center_boss"),
    )

    # --- WC04: Tapered Frustum Housing (Exact Draft Angle 15 deg Frustum Volume) ---
    fr_a = 0.08
    fr_d = 0.06
    taper_delta = fr_d * math.tan(math.radians(15.0))
    corner_r = math.hypot(fr_a, fr_a)
    top_scale = (corner_r - taper_delta) / corner_r
    a0 = (2.0 * fr_a) ** 2
    a1 = a0 * (top_scale**2)
    frustum_vol = (fr_d / 3.0) * (a0 + a1 + math.sqrt(a0 * a1))
    wc04 = WgpCalibSpec(
        calib_id="WC04_tapered_frustum_housing",
        title="15-deg Draft Tapered Frustum Housing",
        category_group="C_multihole_extrude",
        blueprint=WgpGeoBlueprint.model_validate(
            {
                "wgp_version": "2.0.0",
                "schema_version": "wgp_geo_blueprint.v1",
                "blueprint_id": "WC04_tapered_frustum_housing",
                "category": "calibration.frustum",
                "metric_bbox_m": [0.16, 0.06, 0.16],
                "parts": [
                    {
                        "part_id": "frustum_body",
                        "operator": {
                            "op": "extrude",
                            "axis": "Y",
                            "depth_m": fr_d,
                            "taper_deg": 15.0,
                            "outer_loop_2d": [
                                [-fr_a, -fr_a],
                                [fr_a, -fr_a],
                                [fr_a, fr_a],
                                [-fr_a, fr_a],
                            ],
                        },
                    }
                ],
            }
        ),
        part_truths=[
            PartAnalyticTruth(
                part_id="frustum_body",
                expected_volume_m3=frustum_vol,
                volume_rel_tol=0.01,
                expected_euler_chi=2,
            )
        ],
        expected_total_volume_m3=frustum_vol,
        total_volume_rel_tol=0.01,
        diff_oracle_parts=("frustum_body",),
    )

    # --- WC05: Boolean CSG Drilled Block (Box minus Through-Cylinder) ---
    blk_vol = 0.12 * 0.08 * 0.12 - math.pi * (0.025**2) * 0.08
    wc05 = WgpCalibSpec(
        calib_id="WC05_boolean_drilled_block",
        title="Boolean CSG Difference (Block Minus Through-Cylinder)",
        category_group="D_boolean_csg",
        blueprint=WgpGeoBlueprint.model_validate(
            {
                "wgp_version": "2.0.0",
                "schema_version": "wgp_geo_blueprint.v1",
                "blueprint_id": "WC05_boolean_drilled_block",
                "category": "calibration.boolean",
                "metric_bbox_m": [0.12, 0.08, 0.12],
                "parts": [
                    {
                        "part_id": "drilled_block",
                        "operator": {
                            "op": "boolean",
                            "mode": "difference",
                            "left": {"op": "prim", "kind": "box", "size_m": [0.12, 0.08, 0.12]},
                            "right": {
                                "op": "prim",
                                "kind": "cylinder",
                                "radius_m": 0.025,
                                "height_m": 0.14,
                                "radial_segments": 24,
                            },
                        },
                    }
                ],
            }
        ),
        part_truths=[
            PartAnalyticTruth(
                part_id="drilled_block",
                expected_volume_m3=blk_vol,
                volume_rel_tol=0.10,  # voxel MC boolean discretization tolerance
                require_watertight=True,
                require_positive_volume=True,
            )
        ],
        require_interior_cavity_slice=True,
        cavity_slice_t=0.50,
    )

    # --- WC06..WC10 delegated to keep each module <= 500 LOC ---
    from synapse.bench._wgp_calib_models_extra import build_wgp_calib_models_wc06_to_wc10

    extra = build_wgp_calib_models_wc06_to_wc10(WgpCalibSpec, PartAnalyticTruth)
    return [wc01, wc02, wc03, wc04, wc05, *extra]


def export_standard_wgp_files(output_dir: Path) -> list[Path]:
    """Write all 10 canonical ``WGP-Calib-v1`` ``.wgp`` DSL files to ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for spec in build_wgp_calib_v1_models():
        p = output_dir / f"{spec.calib_id}.wgp"
        p.write_text(format_wgp_geo_dsl(spec.blueprint), encoding="utf-8")
        written.append(p)
    return written
