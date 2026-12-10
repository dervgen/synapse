# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for SYN-RFC-0079 PR-SW03: dual-pose detail manifest & L1 3-loop topology guard."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError
from synapse.recon.blueprint.schema import (
    BlueprintPartManifestV1,
    DualPoseDetailReferenceSpec,
    TopologyGuideBundleV1,
    TopologyGuideCurve3D,
)
from synapse.recon.skin_detail.topology_guard import (
    JointLoopSpec,
    audit_hand_joint_topology,
)


def _make_phalanx_quad_tube(
    ring_y_positions_m: list[float],
    *,
    radius_m: float = 0.009,
    n_sides: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a clean manifold quad tube with explicit rings at ``ring_y_positions_m``."""
    verts: list[list[float]] = []
    for y in ring_y_positions_m:
        for k in range(n_sides):
            theta = (2.0 * math.pi * k) / n_sides
            verts.append([radius_m * math.cos(theta), y, radius_m * math.sin(theta)])
    faces: list[list[int]] = []
    for r in range(len(ring_y_positions_m) - 1):
        base0 = r * n_sides
        base1 = (r + 1) * n_sides
        for k in range(n_sides):
            kn = (k + 1) % n_sides
            faces.append([base0 + k, base0 + kn, base1 + kn, base1 + k])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def test_part_manifest_dual_pose_detail_reference_valid_and_neg_sw06() -> None:
    manifest = BlueprintPartManifestV1(
        part_id="hand_l",
        domain_category="hand_detail",
        growth_engine="slice_triplanar_512",
        metric_bbox_m=(0.10, 0.20, 0.04),
        detail_reference=DualPoseDetailReferenceSpec(
            source_kind="nano_banana_3_detail_sheet",
            training_allowed=False,
            neutral_plates={
                "dorsal": "plates/hand_dorsal_neutral_4k.png",
                "palmar": "plates/hand_palmar_neutral_4k.png",
            },
            flexed_plates={
                "dorsal_fist": "plates/hand_dorsal_fist_4k.png",
                "palmar_cupped": "plates/hand_palmar_cupped_4k.png",
            },
            skin_fitzpatrick_type="III",
            anatomical_landmarks_json="plates/hand_21pt_landmarks.json",
        ),
    )
    assert manifest.detail_reference is not None
    assert manifest.detail_reference.training_allowed is False
    assert manifest.detail_reference.skin_fitzpatrick_type == "III"

    # NEG-SW06 / NEG-BP03: Nano Banana 3 detail sheet with training_allowed=True is forbidden.
    with pytest.raises(ValidationError, match="NEG-SW06"):
        DualPoseDetailReferenceSpec(
            source_kind="nano_banana_3_detail_sheet",
            training_allowed=True,
            neutral_plates={"dorsal": "a.png"},
            flexed_plates={"dorsal_fist": "b.png"},
        )


def test_topology_guard_passes_with_three_concentric_loops_per_finger_joint() -> None:
    # MCP @ y=0.040, PIP @ y=0.075, DIP @ y=0.100 — each has 3 rings within +-3 mm.
    rings = [
        0.010,
        0.0375,
        0.0400,
        0.0425,
        0.058,
        0.0725,
        0.0750,
        0.0775,
        0.088,
        0.0975,
        0.1000,
        0.1025,
        0.115,
    ]
    verts, faces = _make_phalanx_quad_tube(rings)
    joints = [
        JointLoopSpec("index_mcp", "hand_dorsal_mcp", (0.0, 0.040, 0.0)),
        JointLoopSpec("index_pip", "hand_dorsal_pip", (0.0, 0.075, 0.0)),
        JointLoopSpec("index_dip", "hand_dorsal_dip", (0.0, 0.100, 0.0)),
    ]
    report = audit_hand_joint_topology(vertices=verts, faces=faces, joints=joints)
    assert report.passed is True
    assert report.exit_code == 0
    assert report.non_manifold_edge_count == 0
    assert report.joint_loop_counts == {"index_mcp": 3, "index_pip": 3, "index_dip": 3}


def test_topology_guard_rejects_missing_joint_loops_neg_sw02() -> None:
    # PIP only has 1 ring at y=0.075 (violates NEG-SW02 >= 3 rings).
    rings = [0.010, 0.0375, 0.0400, 0.0425, 0.0750, 0.115]
    verts, faces = _make_phalanx_quad_tube(rings)
    joints = [
        JointLoopSpec("index_mcp", "hand_dorsal_mcp", (0.0, 0.040, 0.0)),
        JointLoopSpec("index_pip", "hand_dorsal_pip", (0.0, 0.075, 0.0)),
    ]
    report = audit_hand_joint_topology(vertices=verts, faces=faces, joints=joints)
    assert report.passed is False
    assert report.exit_code == 10
    assert report.joint_loop_counts["index_pip"] == 1
    assert any("NEG-SW02" in v and "index_pip" in v for v in report.violations)


def test_topology_guard_rejects_excessive_quads_and_slices_neg_sw01() -> None:
    verts, faces = _make_phalanx_quad_tube([0.0375, 0.0400, 0.0425])
    # Replicate faces to exceed MAX_HAND_BASE_QUADS via explicit budget limit.
    report = audit_hand_joint_topology(
        vertices=verts,
        faces=faces,
        joints=[JointLoopSpec("index_mcp", "hand_dorsal_mcp", (0.0, 0.040, 0.0))],
        slice_layers=1024,
        max_quads_allowed=10,
    )
    assert report.passed is False
    assert report.exit_code == 10
    assert sum(1 for v in report.violations if "NEG-SW01" in v) == 2


def test_topology_guard_accepts_projected_blue_guide_loops() -> None:
    # Coarse mesh with 1 ring, supplemented by 3 closed blue edge_loop guide curves at PIP.
    verts, faces = _make_phalanx_quad_tube([0.050, 0.075, 0.100])
    curves = []
    for idx, dy in enumerate((-0.0025, 0.0, 0.0025)):
        pts = [
            (
                0.009 * math.cos(2.0 * math.pi * k / 16),
                0.075 + dy,
                0.009 * math.sin(2.0 * math.pi * k / 16),
            )
            for k in range(16)
        ]
        curves.append(
            TopologyGuideCurve3D(
                curve_id=f"pip_loop_{idx}",
                channel="edge_loop",
                source_view_id="dorsal",
                closed=True,
                points_xyz=pts,
            )
        )
    bundle = TopologyGuideBundleV1(part_id="hand_l", curves=curves)
    report = audit_hand_joint_topology(
        vertices=verts,
        faces=faces,
        joints=[JointLoopSpec("index_pip", "hand_dorsal_pip", (0.0, 0.075, 0.0))],
        guide_bundle=bundle,
    )
    assert report.passed is True
    assert report.joint_loop_counts["index_pip"] == 3
