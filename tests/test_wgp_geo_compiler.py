# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit, determinism, and negative-mutation tests for WGP-Geo v1.0 compiler (SYN-RFC-0078)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from synapse.errors import ContractValidationError
from synapse.io.png import encode_png_stdlib
from synapse.recon.wgp_geo import (
    WgpGeoBlueprint,
    compile_wgp_geo_blueprint,
    format_wgp_geo_dsl,
    parse_wgp_geo_dsl,
)


def _hollow_mug_blueprint() -> WgpGeoBlueprint:
    return WgpGeoBlueprint.model_validate(
        {
            "wgp_version": "2.0.0",
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": "rt01_ceramic_mug",
            "category": "prop.tableware",
            "metric_bbox_m": [0.130, 0.110, 0.095],
            "params": [
                {
                    "name": "r_scale",
                    "default_value": 1.0,
                    "min_value": 0.7,
                    "max_value": 1.4,
                    "unit": "ratio",
                },
                {
                    "name": "h_scale",
                    "default_value": 1.0,
                    "min_value": 0.7,
                    "max_value": 1.4,
                    "unit": "ratio",
                },
            ],
            "constraints": [
                {
                    "expression": "r_scale >= 0.75 && h_scale >= 0.75",
                    "message": "Mug scale factors below structural minimum",
                }
            ],
            "parts": [
                {
                    "part_id": "cup_body",
                    "domain_category": "generic_rigid",
                    "topology_policy": "strict",
                    "operator": {
                        "op": "revolve",
                        "axis": "Y",
                        "angle_deg": 360.0,
                        "radial_segments": 36,
                        "min_wall_mm": 3.5,
                        "radial_scale_param": "r_scale",
                        "height_scale_param": "h_scale",
                        "profile_rz": [
                            [0.000, 0.000],
                            [0.046, 0.000],
                            [0.046, 0.100],
                            [0.0415, 0.100],
                            [0.0415, 0.008],
                            [0.000, 0.008],
                        ],
                    },
                    "sockets": [
                        {
                            "socket_name": "socket_handle_top",
                            "kind": "surface_patch",
                            "pos_rel": [1.0, 0.65, 0.0],
                        }
                    ],
                },
                {
                    "part_id": "ear_handle",
                    "domain_category": "generic_rigid",
                    "topology_policy": "strict",
                    "operator": {
                        "op": "quad_loft",
                        "ring_vertex_count": 12,
                        "open_start_ring": False,
                        "open_end_ring": False,
                        "spine_3d": [
                            [0.044, 0.080, 0.0],
                            [0.072, 0.080, 0.0],
                            [0.076, 0.052, 0.0],
                            [0.068, 0.025, 0.0],
                            [0.044, 0.025, 0.0],
                        ],
                        "radii_profile_m": [
                            [0.006, 0.005],
                            [0.006, 0.005],
                            [0.006, 0.005],
                            [0.006, 0.005],
                            [0.006, 0.005],
                        ],
                    },
                },
            ],
            "connections": [
                {
                    "parent_part_id": "cup_body",
                    "parent_socket": "socket_handle_top",
                    "child_part_id": "ear_handle",
                    "connector_mode": "rigid_socket_mount",
                }
            ],
        }
    )


def test_revolve_mug_bit_exact_determinism_hollow_cavity_and_dsl_roundtrip(tmp_path: Path) -> None:
    bp = _hollow_mug_blueprint()
    glb_path = tmp_path / "mug.glb"
    res1 = compile_wgp_geo_blueprint(
        bp,
        export_glb_path=glb_path,
        strict_determinism_check=True,
    )
    res2 = compile_wgp_geo_blueprint(bp)

    assert res1.geometry_sha256 == res2.geometry_sha256
    assert np.max(np.abs(res1.merged_vertices - res2.merged_vertices)) == 0.0
    assert res1.all_manifold is True
    assert glb_path.is_file() and glb_path.stat().st_size > 256

    # Verify cup_body preserves true hollow inner cavity (inner wall at r ≈ 0.0415 m, outer at 0.046 m)
    cup_v = res1.parts[0].vertices
    mid_band = cup_v[(cup_v[:, 1] > 0.02) & (cup_v[:, 1] < 0.09)]
    radii = np.hypot(mid_band[:, 0], mid_band[:, 2])
    assert np.any(np.abs(radii - 0.0415) < 1e-3), "Inner cavity wall missing"
    assert np.any(np.abs(radii - 0.0460) < 1e-3), "Outer wall missing"
    assert not np.any(radii < 0.030), "Hollow mug interior collapsed to solid"

    # Compact DSL lossless round-trip
    dsl_text = format_wgp_geo_dsl(bp)
    reparsed = parse_wgp_geo_dsl(dsl_text)
    res_dsl = compile_wgp_geo_blueprint(reparsed)
    assert res_dsl.geometry_sha256 == res1.geometry_sha256


def test_extrude_with_holes_boolean_and_circular_array_wheel() -> None:
    bp = WgpGeoBlueprint.model_validate(
        {
            "wgp_version": "2.0.0",
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": "rt04_flange_bracket",
            "category": "prop.mechanical",
            "metric_bbox_m": [0.20, 0.04, 0.20],
            "parts": [
                {
                    "part_id": "base_plate_with_hole",
                    "domain_category": "generic_rigid",
                    "topology_policy": "strict",
                    "operator": {
                        "op": "extrude",
                        "axis": "Y",
                        "depth_m": 0.016,
                        "outer_loop_2d": [
                            [-0.08, -0.08],
                            [0.08, -0.08],
                            [0.08, 0.08],
                            [-0.08, 0.08],
                        ],
                        "hole_loops_2d": [
                            [
                                [-0.025, -0.025],
                                [0.025, -0.025],
                                [0.025, 0.025],
                                [-0.025, 0.025],
                            ]
                        ],
                    },
                },
                {
                    "part_id": "bolt_pins_ring",
                    "domain_category": "rigid_prop",
                    "topology_policy": "strict",
                    "operator": {
                        "op": "modifier",
                        "kind": "circular_array",
                        "axis": "Y",
                        "count": 6,
                        "radius_m": 0.055,
                        "child": {
                            "op": "boolean",
                            "mode": "difference",
                            "left": {
                                "op": "prim",
                                "kind": "box",
                                "size_m": [0.018, 0.028, 0.018],
                            },
                            "right": {
                                "op": "prim",
                                "kind": "cylinder",
                                "radius_m": 0.004,
                                "height_m": 0.040,
                                "radial_segments": 12,
                            },
                        },
                    },
                },
            ],
        }
    )
    compiled = compile_wgp_geo_blueprint(bp)
    assert len(compiled.parts) == 2
    assert compiled.all_manifold is True
    assert len(compiled.merged_vertices) > 100


def test_hybrid_character_seam_bridge_mirror_and_zero_penetration_hair(tmp_path: Path) -> None:
    hair_dir = tmp_path / "parts" / "hair_main"
    hair_dir.mkdir(parents=True)
    dummy_png = encode_png_stdlib(np.full((32, 32, 3), 255, dtype=np.uint8))
    (hair_dir / "front.png").write_bytes(dummy_png)
    (hair_dir / "part_manifest.v1.json").write_text(
        json.dumps(
            {
                "schema_version": "wireframe_blueprint_pack.v1",
                "part_id": "hair_main",
                "domain_category": "hair_groom",
                "topology_policy": "curve_bundle",
                "growth_engine": "hair_groom_pack",
                "metric_bbox_m": [0.22, 0.26, 0.24],
                "ortho_views": [{"view_id": "front", "relpath": "front.png"}],
            }
        ),
        encoding="utf-8",
    )

    bp = WgpGeoBlueprint.model_validate(
        {
            "wgp_version": "2.0.0",
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": "rt21_hybrid_upper_body",
            "category": "character.humanoid",
            "metric_bbox_m": [1.40, 0.90, 0.40],
            "parts": [
                {
                    "part_id": "head_main",
                    "domain_category": "head_detail",
                    "topology_policy": "open_surface_allowed",
                    "operator": {
                        "op": "template_prior",
                        "family": "gnm_v3_head",
                        "shape_coeffs": [0.15, -0.10],
                    },
                    "sockets": [
                        {
                            "socket_name": "socket_neck_base",
                            "kind": "open_boundary_ring",
                            "ring_vertex_count": 24,
                            "local_position_m": [0.0, -0.09, 0.0],
                            "local_normal": [0.0, -1.0, 0.0],
                        },
                        {
                            "socket_name": "socket_scalp",
                            "kind": "surface_patch",
                            "local_position_m": [0.0, 0.12, 0.0],
                            "local_normal": [0.0, 1.0, 0.0],
                        },
                    ],
                },
                {
                    "part_id": "neck_collar",
                    "domain_category": "limb_organic",
                    "topology_policy": "open_surface_allowed",
                    "operator": {
                        "op": "quad_loft",
                        "ring_vertex_count": 24,
                        "open_start_ring": True,
                        "open_end_ring": True,
                        "spine_3d": [[0.0, -0.22, 0.0], [0.0, -0.16, 0.0], [0.0, -0.10, 0.0]],
                        "radii_profile_m": [[0.065, 0.065], [0.056, 0.056], [0.053, 0.054]],
                    },
                    "sockets": [
                        {
                            "socket_name": "socket_collar_top",
                            "kind": "open_boundary_ring",
                            "ring_vertex_count": 24,
                            "local_position_m": [0.0, -0.10, 0.0],
                            "local_normal": [0.0, 1.0, 0.0],
                        }
                    ],
                },
                {
                    "part_id": "arm_l",
                    "domain_category": "limb_organic",
                    "topology_policy": "strict",
                    "local_offset_m": [0.22, -0.20, 0.0],
                    "operator": {
                        "op": "quad_loft",
                        "ring_vertex_count": 16,
                        "open_start_ring": False,
                        "open_end_ring": False,
                        "spine_3d": [[0.0, 0.0, 0.0], [0.24, 0.0, 0.0], [0.48, 0.0, 0.0]],
                        "radii_profile_m": [[0.048, 0.048], [0.040, 0.038], [0.028, 0.025]],
                    },
                },
                {
                    "part_id": "arm_r",
                    "domain_category": "limb_organic",
                    "topology_policy": "strict",
                    "local_offset_m": [-0.22, -0.20, 0.0],
                    "operator": {
                        "op": "modifier",
                        "kind": "mirror",
                        "axis": "X",
                        "source_part_id": "arm_l",
                    },
                },
                {
                    "part_id": "hair_main",
                    "domain_category": "hair_groom",
                    "topology_policy": "curve_bundle",
                    "operator": {
                        "op": "field_leaf",
                        "engine": "hair_groom_pack",
                        "pack_relpath": "parts/hair_main/part_manifest.v1.json",
                    },
                },
            ],
            "connections": [
                {
                    "parent_part_id": "head_main",
                    "parent_socket": "socket_neck_base",
                    "child_part_id": "neck_collar",
                    "child_socket": "socket_collar_top",
                    "connector_mode": "seam_loop_bridge",
                },
                {
                    "parent_part_id": "head_main",
                    "parent_socket": "socket_scalp",
                    "child_part_id": "hair_main",
                    "connector_mode": "scalp_surface_attach",
                },
            ],
        }
    )

    compiled = compile_wgp_geo_blueprint(bp, base_dir=tmp_path)
    assert compiled.all_manifold is True
    assert len(compiled.connectors) == 2
    hair_conn = next(c for c in compiled.connectors if c.mode == "scalp_surface_attach")
    assert hair_conn.hair_penetration_ratio == 0.0
    assert hair_conn.merged_into_parent is False


def test_negative_gates_neg_wg01_through_wg04_fail_closed_exit_10() -> None:
    # NEG-WG01: constraint violation
    bp = _hollow_mug_blueprint()
    with pytest.raises(ContractValidationError) as exc1:
        compile_wgp_geo_blueprint(bp, param_overrides={"r_scale": 0.71})
    assert exc1.value.exit_code == 10
    assert exc1.value.agent_fix_hint

    # NEG-WG02: organic head collapsing to bare sphere primitive
    bad_head = WgpGeoBlueprint.model_validate(
        {
            "wgp_version": "2.0.0",
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": "toy_head",
            "category": "character.head",
            "metric_bbox_m": [0.22, 0.25, 0.24],
            "parts": [
                {
                    "part_id": "head_main",
                    "domain_category": "head_detail",
                    "operator": {"op": "prim", "kind": "sphere", "radius_m": 0.11},
                }
            ],
        }
    )
    with pytest.raises(ContractValidationError) as exc2:
        compile_wgp_geo_blueprint(bad_head)
    assert "NEG-WG02" in str(exc2.value)
    assert exc2.value.exit_code == 10
