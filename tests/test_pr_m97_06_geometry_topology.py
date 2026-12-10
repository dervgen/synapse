# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Negative and regression tests for PLAN-M97-M101 PR-M97-06 (NEG-M97-06).

Covers SYN-RFC-0077 & SYN-RFC-0078 geometry/topology/parsing fixes:
  - Diamond / self-merge connection in WgpGeoCompiler does not delete merged mesh
  - NaN/Inf param overrides & scaled min_wall_mm violations rejected in verify_wgp_geo_blueprint
  - QuadLoft write_quad_obj preserves cap_tris parity with GLB
  - blueprint_curator approve_slot rejects cross-slot bundle_dir mismatch
  - wgp_roundtrip_catalog _load_staged_gt_obj handles negative OBJ indices via load_staged_mesh_file
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from synapse.bench.blueprint_curator import approve_slot
from synapse.bench.wgp_roundtrip_catalog import _load_staged_gt_obj
from synapse.errors import ContractValidationError
from synapse.recon.blueprint.quad_loft import write_quad_obj
from synapse.recon.wgp_geo import (
    WgpGeoBlueprint,
    compile_wgp_geo_blueprint,
    verify_wgp_geo_blueprint,
)


def test_neg_m97_06_wgp_compiler_diamond_merge_does_not_delete_mesh() -> None:
    """Redundant union connecting two already-merged owners must not drop the merged mesh."""
    bp = WgpGeoBlueprint.model_validate(
        {
            "wgp_version": "2.0.0",
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": "diamond_merge_safe",
            "category": "test.assembly",
            "metric_bbox_m": [0.3, 0.3, 0.3],
            "parts": [
                {
                    "part_id": "a",
                    "operator": {"op": "prim", "kind": "box", "size_m": [0.1, 0.1, 0.1]},
                },
                {
                    "part_id": "b",
                    "local_offset_m": [0.05, 0.0, 0.0],
                    "operator": {"op": "prim", "kind": "box", "size_m": [0.1, 0.1, 0.1]},
                },
                {
                    "part_id": "c",
                    "local_offset_m": [0.02, 0.05, 0.0],
                    "operator": {"op": "prim", "kind": "box", "size_m": [0.1, 0.1, 0.1]},
                },
            ],
            "connections": [
                {"parent_part_id": "a", "child_part_id": "b", "connector_mode": "sdf_smooth_union"},
                {"parent_part_id": "a", "child_part_id": "c", "connector_mode": "sdf_smooth_union"},
                # Now b and c both have owner 'a' -> p_owner_id == c_owner_id!
                {"parent_part_id": "b", "child_part_id": "c", "connector_mode": "sdf_smooth_union"},
            ],
        }
    )
    compiled = compile_wgp_geo_blueprint(bp)
    assert len(compiled.parts) == 1
    assert len(compiled.merged_vertices) > 0
    assert len(compiled.merged_faces) > 0


def test_neg_m97_06_nan_param_and_scaled_min_wall_mm_rejected() -> None:
    """NaN/Inf param overrides and r_scale shrinking wall below min_wall_mm must be rejected."""
    bp = WgpGeoBlueprint.model_validate(
        {
            "wgp_version": "2.0.0",
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": "scaled_wall_check",
            "category": "test.revolve",
            "metric_bbox_m": [0.2, 0.2, 0.2],
            "params": [
                {"name": "r_scale", "default_value": 1.0, "min_value": 0.4, "max_value": 1.5}
            ],
            "parts": [
                {
                    "part_id": "cup",
                    "operator": {
                        "op": "revolve",
                        "min_wall_mm": 4.0,
                        "radial_scale_param": "r_scale",
                        "profile_rz": [
                            [0.0, 0.0],
                            [0.050, 0.0],
                            [0.050, 0.10],
                            [0.045, 0.10],
                            [0.045, 0.01],
                            [0.0, 0.01],
                        ],
                    },
                }
            ],
        }
    )
    # Default r_scale=1.0 -> 5.0 mm >= 4.0 mm passes
    verify_wgp_geo_blueprint(bp)

    # NaN override rejected
    with pytest.raises(ContractValidationError, match="finite"):
        verify_wgp_geo_blueprint(bp, param_overrides={"r_scale": float("nan")})

    # r_scale=0.5 -> 2.5 mm < 4.0 mm rejected!
    with pytest.raises(ContractValidationError, match="min_wall_mm"):
        verify_wgp_geo_blueprint(bp, param_overrides={"r_scale": 0.5})


def test_neg_m97_06_quad_obj_exports_cap_tris_and_negative_obj_indices_load(tmp_path: Path) -> None:
    """write_quad_obj must emit cap triangles and _load_staged_gt_obj must parse negative OBJ indices."""
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.0]],
        dtype=np.float32,
    )
    quads = np.array([[0, 1, 2, 3]], dtype=np.int32)
    caps = np.array([[0, 1, 4]], dtype=np.int32)
    obj_p = write_quad_obj(tmp_path / "capped.obj", verts, quads, cap_tris=caps)
    txt = obj_p.read_text(encoding="utf-8")
    assert "f 1 2 3 4" in txt
    assert "f 1 2 5" in txt

    # Negative-index OBJ file
    neg_dir = tmp_path / "neg_obj"
    neg_dir.mkdir()
    (neg_dir / "mesh.obj").write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\n",
        encoding="utf-8",
    )
    loaded = _load_staged_gt_obj(neg_dir)
    assert loaded is not None
    lv, lf = loaded
    assert lv.shape == (3, 3)
    assert lf.shape == (1, 3)
    assert int(np.min(lf)) == 0


def test_neg_m97_06_curator_approve_rejects_mismatched_bundle_slot_id(tmp_path: Path) -> None:
    """approve_slot must reject a review_bundle.json belonging to a different slot_id."""
    manifest_p = tmp_path / "manifest_v1.json"
    manifest_p.write_text(
        json.dumps(
            {
                "schema_version": "blueprint_bench_manifest.v1",
                "slots": [{"slot_id": "BP01_mug", "review_status": "pending"}],
            }
        ),
        encoding="utf-8",
    )
    bdir = tmp_path / "bundle"
    bdir.mkdir()
    (bdir / "review_bundle.json").write_text(
        json.dumps(
            {
                "slot_id": "BP99_other_slot",
                "input_pack_sha256": "a" * 64,
                "reference_mesh_sha256": "b" * 64,
                "simhash64_2d": "c" * 16,
            }
        ),
        encoding="utf-8",
    )
    rubric = {
        "R1_blueprint_fidelity": "pass",
        "R2_silhouette_and_proportion": "pass",
        "R3_cavity_and_micro_separation": "pass",
        "R4_surface_smoothness": "pass",
        "R5_topology_and_seam_quality": "pass",
        "R6_hair_and_slot_isolation": "not_applicable",
    }
    with pytest.raises(ContractValidationError, match="does not match"):
        approve_slot(manifest_p, "BP01_mug", reviewer="ryan", rubric=rubric, bundle_dir=bdir)
