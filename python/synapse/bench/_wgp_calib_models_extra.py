# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""WGP-Calib-v1 calibration specs WC06..WC10 (Symmetry, Socket Assembly, Open Shell, Torture)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from synapse.recon.wgp_geo import WgpGeoBlueprint

if TYPE_CHECKING:
    from synapse.bench.wgp_calib_models import PartAnalyticTruth, WgpCalibSpec


def _sq(cx: float, cy: float, half: float) -> list[list[float]]:
    return [
        [cx - half, cy - half],
        [cx + half, cy - half],
        [cx + half, cy + half],
        [cx - half, cy + half],
    ]


def build_wgp_calib_models_wc06_to_wc10(
    spec_cls: type[WgpCalibSpec],
    truth_cls: type[PartAnalyticTruth],
) -> list[WgpCalibSpec]:
    """Construct calibration specs ``WC06..WC10``."""
    # --- WC06: Five-Spoke Circular Array Wheel ---
    rim_vol = math.pi * (0.20**2 - 0.17**2) * 0.08
    spoke_vol = 5.0 * (0.10 * 0.025 * 0.025)
    hub_vol = math.pi * (0.05**2) * 0.08
    wc06 = spec_cls(
        calib_id="WC06_circular_array_5spoke_wheel",
        title="5-Spoke Alloy Wheel (Revolve Rim + Circular Array + Hub)",
        category_group="E_symmetry_array",
        blueprint=WgpGeoBlueprint.model_validate(
            {
                "wgp_version": "2.0.0",
                "schema_version": "wgp_geo_blueprint.v1",
                "blueprint_id": "WC06_circular_array_5spoke_wheel",
                "category": "calibration.wheel",
                "metric_bbox_m": [0.40, 0.08, 0.40],
                "params": [
                    {
                        "name": "rim_scale",
                        "default_value": 1.0,
                        "min_value": 0.85,
                        "max_value": 1.20,
                    }
                ],
                "parts": [
                    {
                        "part_id": "outer_rim",
                        "operator": {
                            "op": "revolve",
                            "radial_segments": 48,
                            "radial_scale_param": "rim_scale",
                            "profile_rz": [
                                [0.17, -0.04],
                                [0.20, -0.04],
                                [0.20, 0.04],
                                [0.17, 0.04],
                            ],
                        },
                    },
                    {
                        "part_id": "spokes_5x",
                        "operator": {
                            "op": "modifier",
                            "kind": "circular_array",
                            "axis": "Y",
                            "count": 5,
                            "radius_m": 0.11,
                            "child": {"op": "prim", "kind": "box", "size_m": [0.10, 0.025, 0.025]},
                        },
                    },
                    {
                        "part_id": "center_hub",
                        "operator": {
                            "op": "prim",
                            "kind": "cylinder",
                            "radius_m": 0.05,
                            "height_m": 0.08,
                            "radial_segments": 32,
                        },
                    },
                ],
            }
        ),
        part_truths=[
            truth_cls(
                part_id="outer_rim",
                expected_volume_m3=rim_vol,
                volume_rel_tol=0.02,
                expected_euler_chi=0,
            ),
            truth_cls(
                part_id="spokes_5x",
                expected_volume_m3=spoke_vol,
                volume_rel_tol=0.005,
                expected_euler_chi=10,
            ),
            truth_cls(
                part_id="center_hub",
                expected_volume_m3=hub_vol,
                volume_rel_tol=0.02,
                expected_euler_chi=2,
            ),
        ],
        expected_total_volume_m3=rim_vol + spoke_vol + hub_vol,
        total_volume_rel_tol=0.02,
        param_sweep_cases=[{"rim_scale": 0.88}, {"rim_scale": 1.00}, {"rim_scale": 1.15}],
        diff_oracle_parts=("outer_rim", "center_hub"),
    )

    # --- WC07: Mirrored Parallel Gripper ---
    palm_v = 0.11 * 0.064 * 0.050
    jaw_v = 0.024 * 0.032 * 0.100
    wc07 = spec_cls(
        calib_id="WC07_mirrored_parallel_gripper",
        title="Mirrored Parallel Gripper (Positive Winding & X-Mirror Symmetry)",
        category_group="E_symmetry_array",
        blueprint=WgpGeoBlueprint.model_validate(
            {
                "wgp_version": "2.0.0",
                "schema_version": "wgp_geo_blueprint.v1",
                "blueprint_id": "WC07_mirrored_parallel_gripper",
                "category": "calibration.gripper",
                "metric_bbox_m": [0.14, 0.18, 0.08],
                "parts": [
                    {
                        "part_id": "palm_base",
                        "operator": {
                            "op": "extrude",
                            "depth_m": 0.050,
                            "outer_loop_2d": [
                                [-0.055, -0.032],
                                [0.055, -0.032],
                                [0.055, 0.032],
                                [-0.055, 0.032],
                            ],
                        },
                    },
                    {
                        "part_id": "jaw_left",
                        "local_offset_m": [0.042, 0.075, 0.0],
                        "operator": {
                            "op": "extrude",
                            "depth_m": 0.100,
                            "outer_loop_2d": [
                                [-0.012, -0.016],
                                [0.012, -0.016],
                                [0.012, 0.016],
                                [-0.012, 0.016],
                            ],
                        },
                    },
                    {
                        "part_id": "jaw_right",
                        "local_offset_m": [-0.042, 0.075, 0.0],
                        "operator": {
                            "op": "modifier",
                            "kind": "mirror",
                            "axis": "X",
                            "source_part_id": "jaw_left",
                        },
                    },
                ],
            }
        ),
        part_truths=[
            truth_cls(
                part_id="palm_base",
                expected_volume_m3=palm_v,
                volume_rel_tol=0.005,
                expected_euler_chi=2,
            ),
            truth_cls(
                part_id="jaw_left",
                expected_volume_m3=jaw_v,
                volume_rel_tol=0.005,
                expected_euler_chi=2,
            ),
            truth_cls(
                part_id="jaw_right",
                expected_volume_m3=jaw_v,
                volume_rel_tol=0.005,
                expected_euler_chi=2,
                expected_mirror_pair_of="jaw_left",
            ),
        ],
        expected_total_volume_m3=palm_v + 2.0 * jaw_v,
        total_volume_rel_tol=0.005,
        diff_oracle_parts=("palm_base", "jaw_left"),
    )

    # --- WC08: Articulated 3-Stage Socket Desk Lamp ---
    wc08 = spec_cls(
        calib_id="WC08_articulated_socket_lamp",
        title="3-Stage Socket Desk Lamp (Grounded Hierarchy + Parametric Sweep)",
        category_group="F_socket_assembly",
        blueprint=WgpGeoBlueprint.model_validate(
            {
                "wgp_version": "2.0.0",
                "schema_version": "wgp_geo_blueprint.v1",
                "blueprint_id": "WC08_articulated_socket_lamp",
                "category": "calibration.lamp",
                "metric_bbox_m": [0.34, 0.50, 0.22],
                "params": [
                    {
                        "name": "shade_scale",
                        "default_value": 1.0,
                        "min_value": 0.75,
                        "max_value": 1.30,
                    }
                ],
                "parts": [
                    {
                        "part_id": "lamp_base",
                        "local_offset_m": [0.0, 0.012, 0.0],
                        "sockets": [
                            {
                                "socket_name": "socket_stem_mount",
                                "kind": "rigid_mount",
                                "local_position_m": [0.0, 0.024, 0.0],
                                "local_normal": [0.0, 1.0, 0.0],
                                "radius_m": 0.015,
                            }
                        ],
                        "operator": {
                            "op": "prim",
                            "kind": "cylinder",
                            "radius_m": 0.090,
                            "height_m": 0.024,
                            "radial_segments": 32,
                        },
                    },
                    {
                        "part_id": "arm_tube",
                        "attach_to": "lamp_base",
                        "attach_at": "socket_stem_mount",
                        "sockets": [
                            {
                                "socket_name": "socket_shade_mount",
                                "kind": "rigid_mount",
                                "local_position_m": [0.10, 0.38, 0.0],
                                "local_normal": [0.0, -1.0, 0.0],
                                "radius_m": 0.012,
                            }
                        ],
                        "operator": {
                            "op": "quad_loft",
                            "ring_vertex_count": 12,
                            "spine_3d": [[0.0, 0.0, 0.0], [-0.05, 0.20, 0.0], [0.10, 0.36, 0.0]],
                            "radii_profile_m": [[0.011, 0.011], [0.010, 0.010], [0.009, 0.009]],
                        },
                    },
                    {
                        "part_id": "lamp_shade",
                        "attach_to": "arm_tube",
                        "attach_at": "socket_shade_mount",
                        "operator": {
                            "op": "revolve",
                            "radial_segments": 32,
                            "radial_scale_param": "shade_scale",
                            "profile_rz": [
                                [0.0, 0.08],
                                [0.032, 0.08],
                                [0.075, 0.0],
                                [0.070, 0.0],
                                [0.027, 0.074],
                                [0.0, 0.074],
                            ],
                        },
                    },
                ],
            }
        ),
        part_truths=[
            truth_cls(part_id="lamp_base", expected_euler_chi=2),
            truth_cls(part_id="arm_tube", expected_euler_chi=2),
            truth_cls(part_id="lamp_shade", expected_euler_chi=2),
        ],
        require_grounded_y_zero=True,
        param_sweep_cases=[{"shade_scale": 0.80}, {"shade_scale": 1.00}, {"shade_scale": 1.25}],
    )

    # --- WC09: Open-Shell Garment Bodice + Mirrored Open Sleeves ---
    wc09 = spec_cls(
        calib_id="WC09_open_shell_garment_sleeve",
        title="Open-Shell Garment & Sleeves (NEG-BP05 6 Open Boundary Loops)",
        category_group="G_open_shell",
        blueprint=WgpGeoBlueprint.model_validate(
            {
                "wgp_version": "2.0.0",
                "schema_version": "wgp_geo_blueprint.v1",
                "blueprint_id": "WC09_open_shell_garment_sleeve",
                "category": "calibration.apparel",
                "metric_bbox_m": [0.92, 0.60, 0.30],
                "parts": [
                    {
                        "part_id": "bodice_open",
                        "domain_category": "apparel",
                        "topology_policy": "open_surface_allowed",
                        "operator": {
                            "op": "extrude",
                            "depth_m": 0.52,
                            "open_start_cap": True,
                            "open_end_cap": True,
                            "outer_loop_2d": [
                                [-0.20, -0.12],
                                [0.20, -0.12],
                                [0.22, 0.0],
                                [0.20, 0.12],
                                [-0.20, 0.12],
                                [-0.22, 0.0],
                            ],
                        },
                    },
                    {
                        "part_id": "sleeve_left",
                        "domain_category": "apparel",
                        "topology_policy": "open_surface_allowed",
                        "local_offset_m": [0.22, 0.14, 0.0],
                        "operator": {
                            "op": "quad_loft",
                            "ring_vertex_count": 16,
                            "open_start_ring": True,
                            "open_end_ring": True,
                            "spine_3d": [[0.0, 0.0, 0.0], [0.14, -0.12, 0.0], [0.28, -0.24, 0.0]],
                            "radii_profile_m": [[0.070, 0.065], [0.060, 0.056], [0.050, 0.048]],
                        },
                    },
                    {
                        "part_id": "sleeve_right",
                        "domain_category": "apparel",
                        "topology_policy": "open_surface_allowed",
                        "local_offset_m": [-0.22, 0.14, 0.0],
                        "operator": {
                            "op": "modifier",
                            "kind": "mirror",
                            "axis": "X",
                            "source_part_id": "sleeve_left",
                        },
                    },
                ],
            }
        ),
        part_truths=[
            truth_cls(
                part_id="bodice_open",
                require_watertight=False,
                require_positive_volume=False,
                expected_open_loop_count=2,
            ),
            truth_cls(
                part_id="sleeve_left",
                require_watertight=False,
                require_positive_volume=False,
                expected_open_loop_count=2,
            ),
            truth_cls(
                part_id="sleeve_right",
                require_watertight=False,
                require_positive_volume=False,
                expected_open_loop_count=2,
            ),
        ],
        diff_oracle_parts=("bodice_open",),
    )

    # --- WC10: Torture Test (Concave L-Polygon w/ 2 Holes + 3.2 mm Thin-Wall Vessel) ---
    l_area = (0.16 * 0.16) - (0.08 * 0.08) - 2.0 * (0.020 * 0.020)
    l_vol = l_area * 0.015
    tw_ro, tw_ri, tw_h, tw_bot = 0.040, 0.0368, 0.080, 0.005
    tw_vol = math.pi * (tw_ro**2 * tw_h - tw_ri**2 * (tw_h - tw_bot))
    wc10 = spec_cls(
        calib_id="WC10_torture_concave_thinwall",
        title="Torture Test (Concave L-Plate w/ 2 Holes + 3.2 mm Thin-Wall Vessel)",
        category_group="H_torture_boundary",
        blueprint=WgpGeoBlueprint.model_validate(
            {
                "wgp_version": "2.0.0",
                "schema_version": "wgp_geo_blueprint.v1",
                "blueprint_id": "WC10_torture_concave_thinwall",
                "category": "calibration.torture",
                "metric_bbox_m": [0.30, 0.09, 0.18],
                "params": [
                    {
                        "name": "wall_scale",
                        "default_value": 1.0,
                        "min_value": 0.95,
                        "max_value": 1.30,
                    }
                ],
                "constraints": [{"expression": "wall_scale >= 0.95 && wall_scale <= 1.30"}],
                "parts": [
                    {
                        "part_id": "concave_l_plate",
                        "operator": {
                            "op": "extrude",
                            "depth_m": 0.015,
                            "outer_loop_2d": [
                                [-0.08, -0.08],
                                [0.08, -0.08],
                                [0.08, 0.00],
                                [0.00, 0.00],
                                [0.00, 0.08],
                                [-0.08, 0.08],
                            ],
                            "hole_loops_2d": [_sq(-0.04, -0.04, 0.010), _sq(-0.04, 0.04, 0.010)],
                        },
                    },
                    {
                        "part_id": "thin_wall_vessel",
                        "local_offset_m": [0.14, 0.0, 0.0],
                        "operator": {
                            "op": "revolve",
                            "radial_segments": 48,
                            "min_wall_mm": 3.0,
                            "radial_scale_param": "wall_scale",
                            "profile_rz": [
                                [0.0, 0.0],
                                [tw_ro, 0.0],
                                [tw_ro, tw_h],
                                [tw_ri, tw_h],
                                [tw_ri, tw_bot],
                                [0.0, tw_bot],
                            ],
                        },
                    },
                ],
            }
        ),
        part_truths=[
            truth_cls(
                part_id="concave_l_plate",
                expected_volume_m3=l_vol,
                volume_rel_tol=0.005,
                expected_euler_chi=-2,
            ),
            truth_cls(
                part_id="thin_wall_vessel",
                expected_volume_m3=tw_vol,
                volume_rel_tol=0.02,
                expected_euler_chi=2,
            ),
        ],
        expected_total_volume_m3=l_vol + tw_vol,
        total_volume_rel_tol=0.015,
        param_sweep_cases=[{"wall_scale": 0.96}, {"wall_scale": 1.00}, {"wall_scale": 1.25}],
        diff_oracle_parts=("concave_l_plate", "thin_wall_vessel"),
    )

    return [wc06, wc07, wc08, wc09, wc10]
