# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Declarative 24-slot WGP-Geo reference specs (G1-G4) for WGP-RoundTrip-Bench v1."""

from __future__ import annotations

from typing import Any

from synapse.bench._wgp_roundtrip_pilots import PilotRoundTripCase
from synapse.recon.wgp_geo import WgpGeoBlueprint


def _bp(
    slot_id: str,
    category: str,
    bbox: list[float],
    parts: list[dict[str, Any]],
    connections: list[dict[str, Any]] | None = None,
) -> WgpGeoBlueprint:
    return WgpGeoBlueprint.model_validate(
        {
            "wgp_version": "2.0.0",
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": slot_id,
            "category": category,
            "metric_bbox_m": bbox,
            "parts": parts,
            "connections": connections or [],
        }
    )


def _rect(hx: float, hz: float) -> list[list[float]]:
    return [[-hx, -hz], [hx, -hz], [hx, hz], [-hx, hz]]


def _prim(
    pid: str,
    kind: str,
    *,
    domain: str = "generic_rigid",
    offset: list[float] | None = None,
    **kw: Any,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "part_id": pid,
        "domain_category": domain,
        "operator": {"op": "prim", "kind": kind, **kw},
    }
    if offset is not None:
        out["local_offset_m"] = offset
    return out


def _mirror(
    pid: str, src: str, offset: list[float], *, domain: str = "generic_rigid"
) -> dict[str, Any]:
    return {
        "part_id": pid,
        "domain_category": domain,
        "local_offset_m": offset,
        "operator": {"op": "modifier", "kind": "mirror", "axis": "X", "source_part_id": src},
    }


def _extrude(
    pid: str,
    depth: float,
    loop: list[list[float]],
    *,
    holes: list[list[list[float]]] | None = None,
    taper: float = 0.0,
    domain: str = "generic_rigid",
    offset: list[float] | None = None,
) -> dict[str, Any]:
    op: dict[str, Any] = {
        "op": "extrude",
        "depth_m": depth,
        "taper_deg": taper,
        "outer_loop_2d": loop,
    }
    if holes:
        op["hole_loops_2d"] = holes
    out: dict[str, Any] = {"part_id": pid, "domain_category": domain, "operator": op}
    if offset is not None:
        out["local_offset_m"] = offset
    return out


def _revolve(
    pid: str,
    pts: list[list[float]],
    *,
    axis: str = "Y",
    segs: int = 28,
    min_wall: float = 0.0,
    domain: str = "generic_rigid",
    offset: list[float] | None = None,
) -> dict[str, Any]:
    op: dict[str, Any] = {
        "op": "revolve",
        "axis": axis,
        "radial_segments": segs,
        "min_wall_mm": min_wall,
        "profile_rz": pts,
    }
    out: dict[str, Any] = {"part_id": pid, "domain_category": domain, "operator": op}
    if offset is not None:
        out["local_offset_m"] = offset
    return out


def _case(
    slot_id: str,
    tier: str,
    cat: str,
    bbox: list[float],
    parts: list[dict[str, Any]],
    connections: list[dict[str, Any]] | None = None,
) -> PilotRoundTripCase:
    return PilotRoundTripCase(
        slot_id=slot_id,
        tier=tier,
        gt_blueprint=_bp(slot_id, cat, bbox, parts, connections),
        perturbed_init_overrides={},
    )


def build_catalog_non_pilot_cases(
    packs: dict[str, str],
) -> list[PilotRoundTripCase]:
    """Construct the 20 non-pilot slots covering G1, G2, G3, and G4."""
    g1, g2, g3, g4 = (
        "G1_analytic_hardsurface",
        "G2_articulated_assembly",
        "G3_open_shell_hybrid",
        "G4_cinema_organic_hero",
    )
    return [
        # --- G1 (RT02..RT06) ---
        _case(
            "RT02_turned_wood_side_table",
            g1,
            "furniture.table",
            [0.52, 0.60, 0.52],
            [
                _prim(
                    "table_top",
                    "cylinder",
                    offset=[0.0, 0.584, 0.0],
                    radius_m=0.26,
                    height_m=0.032,
                    radial_segments=32,
                ),
                _revolve(
                    "turned_pedestal",
                    [
                        [0.0, 0.0],
                        [0.15, 0.0],
                        [0.14, 0.03],
                        [0.042, 0.08],
                        [0.056, 0.28],
                        [0.038, 0.48],
                        [0.075, 0.568],
                        [0.0, 0.568],
                    ],
                ),
            ],
        ),
        _case(
            "RT03_brass_candlestick_vase",
            g1,
            "prop.vessel",
            [0.14, 0.28, 0.14],
            [
                _revolve(
                    "brass_vase_body",
                    [
                        [0.0, 0.0],
                        [0.062, 0.0],
                        [0.068, 0.09],
                        [0.036, 0.20],
                        [0.048, 0.28],
                        [0.042, 0.28],
                        [0.030, 0.20],
                        [0.058, 0.09],
                        [0.052, 0.012],
                        [0.0, 0.012],
                    ],
                    segs=32,
                    min_wall=3.0,
                )
            ],
        ),
        _case(
            "RT04_industrial_flange_bracket",
            g1,
            "industrial.hardware",
            [0.24, 0.06, 0.14],
            [
                _extrude(
                    "flange_plate",
                    0.022,
                    _rect(0.11, 0.065),
                    holes=[
                        [[-0.08, -0.02], [-0.05, -0.02], [-0.05, 0.02], [-0.08, 0.02]],
                        [[0.05, -0.02], [0.08, -0.02], [0.08, 0.02], [0.05, 0.02]],
                    ],
                ),
                _prim(
                    "center_boss",
                    "cylinder",
                    offset=[0.0, 0.026, 0.0],
                    radius_m=0.028,
                    height_m=0.034,
                ),
            ],
        ),
        _case(
            "RT05_pcb_pin_header_housing",
            g1,
            "electronics.connector",
            [0.045, 0.018, 0.014],
            [
                _extrude("shroud_body", 0.0085, _rect(0.021, 0.0055), domain="rigid_prop"),
                {
                    "part_id": "pin_array_8x",
                    "domain_category": "rigid_prop",
                    "local_offset_m": [-0.0175, 0.0, 0.0],
                    "operator": {
                        "op": "modifier",
                        "kind": "linear_array",
                        "count": 8,
                        "step_m": [0.005, 0.0, 0.0],
                        "child": {"op": "prim", "kind": "box", "size_m": [0.0012, 0.016, 0.0012]},
                    },
                },
            ],
        ),
        _case(
            "RT06_pixar_kitchen_kettle",
            g1,
            "prop.kitchenware",
            [0.24, 0.22, 0.20],
            [
                _revolve(
                    "kettle_body",
                    [
                        [0.0, 0.0],
                        [0.095, 0.0],
                        [0.092, 0.09],
                        [0.052, 0.145],
                        [0.046, 0.145],
                        [0.084, 0.09],
                        [0.086, 0.01],
                        [0.0, 0.01],
                    ],
                ),
                {
                    "part_id": "spout_tube",
                    "operator": {
                        "op": "quad_loft",
                        "ring_vertex_count": 12,
                        "spine_3d": [[0.082, 0.05, 0.0], [0.125, 0.09, 0.0], [0.14, 0.14, 0.0]],
                        "radii_profile_m": [[0.018, 0.018], [0.013, 0.013], [0.010, 0.010]],
                    },
                },
                {
                    "part_id": "top_handle_arch",
                    "operator": {
                        "op": "quad_loft",
                        "ring_vertex_count": 10,
                        "spine_3d": [
                            [-0.075, 0.11, 0.0],
                            [-0.045, 0.195, 0.0],
                            [0.045, 0.195, 0.0],
                            [0.075, 0.11, 0.0],
                        ],
                        "radii_profile_m": [
                            [0.009, 0.009],
                            [0.011, 0.009],
                            [0.011, 0.009],
                            [0.009, 0.009],
                        ],
                    },
                },
            ],
        ),
        # --- G2 (RT07..RT11) ---
        _case(
            "RT07_articulated_drawer_cabinet",
            g2,
            "furniture.cabinet",
            [0.64, 0.82, 0.44],
            [
                _prim("cabinet_carcass", "box", domain="rigid_prop", size_m=[0.60, 0.78, 0.40]),
                {
                    "part_id": "drawer_fronts_3x",
                    "domain_category": "rigid_prop",
                    "local_offset_m": [0.0, -0.24, 0.21],
                    "operator": {
                        "op": "modifier",
                        "kind": "linear_array",
                        "count": 3,
                        "step_m": [0.0, 0.24, 0.0],
                        "child": {"op": "prim", "kind": "box", "size_m": [0.54, 0.20, 0.024]},
                    },
                },
            ],
        ),
        _case(
            "RT08_articulated_desk_lamp",
            g2,
            "prop.lighting",
            [0.34, 0.56, 0.22],
            [
                _prim("lamp_base", "cylinder", domain="rigid_prop", radius_m=0.095, height_m=0.025),
                {
                    "part_id": "articulated_arm",
                    "domain_category": "rigid_prop",
                    "operator": {
                        "op": "quad_loft",
                        "ring_vertex_count": 12,
                        "spine_3d": [[0.0, 0.02, 0.0], [-0.07, 0.24, 0.0], [0.11, 0.44, 0.0]],
                        "radii_profile_m": [[0.011, 0.011], [0.010, 0.010], [0.009, 0.009]],
                    },
                },
                _revolve(
                    "lamp_shade",
                    [
                        [0.0, 0.09],
                        [0.032, 0.09],
                        [0.078, 0.0],
                        [0.072, 0.0],
                        [0.026, 0.084],
                        [0.0, 0.084],
                    ],
                    segs=24,
                    domain="rigid_prop",
                    offset=[0.13, 0.40, 0.0],
                ),
            ],
        ),
        _case(
            "RT09_parallel_robotic_gripper",
            g2,
            "robotics.end_effector",
            [0.16, 0.19, 0.08],
            [
                _extrude("palm_actuator", 0.055, _rect(0.055, 0.032), domain="rigid_prop"),
                _extrude(
                    "jaw_left",
                    0.11,
                    _rect(0.012, 0.016),
                    domain="rigid_prop",
                    offset=[0.042, 0.08, 0.0],
                ),
                _mirror("jaw_right", "jaw_left", [-0.042, 0.08, 0.0], domain="rigid_prop"),
            ],
        ),
        _case(
            "RT10_modular_tufted_armchair",
            g2,
            "furniture.seating",
            [0.84, 0.88, 0.80],
            [
                _prim("seat_cushion", "box", offset=[0.0, 0.36, 0.0], size_m=[0.64, 0.16, 0.64]),
                _prim("backrest", "box", offset=[0.0, 0.64, -0.26], size_m=[0.66, 0.48, 0.14]),
                _prim("armrest_l", "box", offset=[0.37, 0.48, 0.0], size_m=[0.11, 0.32, 0.68]),
                _mirror("armrest_r", "armrest_l", [-0.37, 0.48, 0.0]),
            ],
        ),
        _case(
            "RT11_blender_wasp_bot_torso",
            g2,
            "robotics.mecha",
            [0.58, 0.66, 0.42],
            [
                _extrude(
                    "thorax_chassis",
                    0.36,
                    [
                        [-0.18, -0.14],
                        [0.18, -0.14],
                        [0.22, 0.04],
                        [0.14, 0.16],
                        [-0.14, 0.16],
                        [-0.22, 0.04],
                    ],
                    taper=6.0,
                    domain="rigid_prop",
                ),
                _prim(
                    "shoulder_pod_l",
                    "capsule",
                    domain="rigid_prop",
                    offset=[0.24, 0.08, 0.0],
                    radius_m=0.075,
                    height_m=0.14,
                ),
                _mirror(
                    "shoulder_pod_r", "shoulder_pod_l", [-0.24, 0.08, 0.0], domain="rigid_prop"
                ),
            ],
        ),
        # --- G3 (RT14..RT18) ---
        _case(
            "RT14_garmentcode_pleated_skirt",
            g3,
            "apparel.skirt",
            [0.52, 0.54, 0.52],
            [
                {
                    "part_id": "pleated_skirt_shell",
                    "domain_category": "apparel",
                    "topology_policy": "open_surface_allowed",
                    "operator": {
                        "op": "quad_loft",
                        "ring_vertex_count": 24,
                        "open_start_ring": True,
                        "open_end_ring": True,
                        "spine_3d": [[0.0, 0.50, 0.0], [0.0, 0.25, 0.0], [0.0, 0.0, 0.0]],
                        "radii_profile_m": [[0.14, 0.11], [0.20, 0.17], [0.25, 0.23]],
                    },
                }
            ],
        ),
        _case(
            "RT15_polyhaven_leather_boot_pair",
            g3,
            "footwear.boot",
            [0.28, 0.30, 0.30],
            [
                {
                    "part_id": "boot_left",
                    "domain_category": "footwear",
                    "local_offset_m": [0.08, 0.0, 0.0],
                    "operator": {
                        "op": "field_leaf",
                        "engine": "slice_sdf_512",
                        "pack_relpath": packs["boot"],
                    },
                },
                _mirror("boot_right", "boot_left", [-0.08, 0.0, 0.0], domain="footwear"),
            ],
        ),
        _case(
            "RT16_smithsonian_fluted_column",
            g3,
            "architecture.column",
            [0.44, 1.80, 0.44],
            [
                _extrude("plinth_base", 0.12, _rect(0.21, 0.21)),
                _revolve(
                    "column_shaft",
                    [
                        [0.0, 0.0],
                        [0.18, 0.0],
                        [0.16, 0.08],
                        [0.14, 1.50],
                        [0.19, 1.62],
                        [0.0, 1.62],
                    ],
                    segs=32,
                    offset=[0.0, 0.06, 0.0],
                ),
                _extrude("abacus_cap", 0.10, _rect(0.22, 0.22), offset=[0.0, 1.72, 0.0]),
            ],
        ),
        _case(
            "RT17_dpel_alab_oscilloscope_rig",
            g3,
            "prop.instrument",
            [0.36, 0.24, 0.34],
            [
                _extrude("instrument_enclosure", 0.22, _rect(0.17, 0.16), domain="rigid_prop"),
                {
                    "part_id": "dial_knobs_4x",
                    "domain_category": "rigid_prop",
                    "local_offset_m": [-0.09, -0.05, 0.175],
                    "operator": {
                        "op": "modifier",
                        "kind": "linear_array",
                        "count": 4,
                        "step_m": [0.06, 0.0, 0.0],
                        "child": {
                            "op": "prim",
                            "kind": "cylinder",
                            "radius_m": 0.015,
                            "height_m": 0.022,
                        },
                    },
                },
            ],
        ),
        _case(
            "RT18_dpel_moore_lane_vintage_radio",
            g3,
            "prop.electronics",
            [0.34, 0.22, 0.18],
            [
                _extrude("radio_cabinet", 0.20, _rect(0.16, 0.085), domain="rigid_prop"),
                _revolve(
                    "tuning_dial",
                    [[0.0, 0.0], [0.022, 0.0], [0.020, 0.018], [0.0, 0.018]],
                    axis="Z",
                    segs=24,
                    domain="rigid_prop",
                    offset=[0.09, -0.04, 0.095],
                ),
            ],
        ),
        # --- G4 (RT19, RT20, RT22, RT23, RT24) ---
        _case(
            "RT19_blender_cc0_spread_hand_5finger",
            g4,
            "character.hand",
            [0.19, 0.21, 0.045],
            [
                {
                    "part_id": "spread_hand_5f",
                    "domain_category": "hand_detail",
                    "operator": {
                        "op": "field_leaf",
                        "engine": "slice_sdf_512",
                        "pack_relpath": packs["hand"],
                    },
                }
            ],
        ),
        _case(
            "RT20_blender_cc0_head_facial_sculpt",
            g4,
            "character.head",
            [0.20, 0.25, 0.22],
            [
                {
                    "part_id": "head_sculpt_gnm",
                    "domain_category": "head_detail",
                    "topology_policy": "open_surface_allowed",
                    "operator": {
                        "op": "template_prior",
                        "family": "gnm_v3_head",
                        "shape_coeffs": [0.05, 0.10, -0.04],
                    },
                }
            ],
        ),
        _case(
            "RT22_cem_yuksel_wavy_hair_groom",
            g4,
            "character.hair",
            [0.24, 0.34, 0.26],
            [
                {
                    "part_id": "scalp_head_base",
                    "domain_category": "head_detail",
                    "topology_policy": "open_surface_allowed",
                    "operator": {"op": "template_prior", "family": "gnm_v3_head"},
                },
                {
                    "part_id": "wavy_hair_groom",
                    "domain_category": "hair_groom",
                    "topology_policy": "curve_bundle",
                    "operator": {
                        "op": "field_leaf",
                        "engine": "hair_groom_pack",
                        "pack_relpath": packs["wavy_hair"],
                    },
                },
            ],
            connections=[
                {
                    "parent_part_id": "scalp_head_base",
                    "child_part_id": "wavy_hair_groom",
                    "connector_mode": "scalp_surface_attach",
                }
            ],
        ),
        _case(
            "RT23_dpel_aws_noa_hero_character",
            g4,
            "character.hero",
            [1.35, 1.68, 0.42],
            [
                {
                    "part_id": "noa_torso",
                    "domain_category": "body_skin",
                    "operator": {"op": "template_prior", "family": "mpfb2_torso"},
                },
                {
                    "part_id": "noa_head",
                    "domain_category": "head_detail",
                    "topology_policy": "open_surface_allowed",
                    "local_offset_m": [0.0, 0.36, 0.0],
                    "operator": {"op": "template_prior", "family": "gnm_v3_head"},
                },
                {
                    "part_id": "noa_hair",
                    "domain_category": "hair_groom",
                    "topology_policy": "curve_bundle",
                    "local_offset_m": [0.0, 0.38, 0.0],
                    "operator": {
                        "op": "field_leaf",
                        "engine": "hair_groom_pack",
                        "pack_relpath": packs["noa_hair"],
                    },
                },
            ],
            connections=[
                {
                    "parent_part_id": "noa_head",
                    "child_part_id": "noa_hair",
                    "connector_mode": "scalp_surface_attach",
                }
            ],
        ),
        _case(
            "RT24_ten24_8k_scan_realistic_head",
            g4,
            "character.head_scan",
            [0.21, 0.26, 0.23],
            [
                {
                    "part_id": "ten24_head_prior",
                    "domain_category": "head_detail",
                    "topology_policy": "open_surface_allowed",
                    "operator": {
                        "op": "template_prior",
                        "family": "gnm_v3_head",
                        "shape_coeffs": [-0.06, 0.09, 0.03],
                        "scale": 1.04,
                    },
                }
            ],
        ),
    ]
