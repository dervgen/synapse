"""Tests for PLAN-0141 PR-141-05: C++20 rigging & edge_flow metric wrappers (G141-04/09, NEG-141-04/05/09)."""

from __future__ import annotations

import importlib.util
import math
import struct

import numpy as np
import pytest
from synapse.metrics import (
    bake_static_posed_mesh,
    canonicalize_humanoid_bone_name,
    compute_edge_flow_cosine,
    compute_surface_reconstruction_metrics,
    evaluate_quad_flow_metrics,
    evaluate_skeleton_metrics,
    evaluate_skin_weight_metrics,
    evaluate_stress_pose_metrics,
)

HAS_AETHER_GEO = importlib.util.find_spec("aether_geo") is not None
HAS_AETHER_METRICS = importlib.util.find_spec("aether_metrics") is not None


def _make_grid_fmesh_v2(nx: int = 4, ny: int = 4, rotate_deg: float = 0.0) -> bytes:
    rad = math.radians(rotate_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    verts: list[float] = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            x = -0.5 + i / float(nx)
            y = -0.5 + j / float(ny)
            verts.extend([ca * x - sa * y, sa * x + ca * y, 0.0])
    poly_idx: list[int] = []
    fc: list[int] = []
    stride = nx + 1
    for j in range(ny):
        for i in range(nx):
            v00 = j * stride + i
            v10 = j * stride + (i + 1)
            v11 = (j + 1) * stride + (i + 1)
            v01 = (j + 1) * stride + i
            poly_idx.extend([v00, v10, v11, v01])
            fc.append(4)
    v_count = len(verts) // 3
    streams = [
        (1, 3, 0, struct.pack(f"<{len(verts)}f", *verts)),
        (8, 1, 2, struct.pack(f"<{len(poly_idx)}I", *poly_idx)),
        (13, 1, 2, struct.pack(f"<{len(fc)}I", *fc)),
    ]
    hdr_sz, desc_sz = 64, 16 * len(streams)
    off = (hdr_sz + desc_sz + 15) & ~15
    descs, payload = bytearray(), bytearray()
    for sem, cc, ct, blob in streams:
        descs.extend(struct.pack("<HHIII", sem, cc, ct, off, len(blob)))
        pad = (off + len(blob) + 15) & ~15
        payload.extend(blob)
        payload.extend(b"\x00" * (pad - off - len(blob)))
        off = pad
    hdr = struct.pack(
        "<IHHIIII3f3f16s",
        0x48534D46,
        2,
        0,
        v_count,
        len(poly_idx),
        1,
        len(streams),
        -1.0,
        -1.0,
        -0.1,
        1.0,
        1.0,
        0.1,
        b"\x00" * 16,
    )
    gap = ((hdr_sz + desc_sz + 15) & ~15) - (hdr_sz + desc_sz)
    return bytes(hdr) + bytes(descs) + (b"\x00" * gap) + bytes(payload)


def _make_15bone_skeleton() -> list[dict[str, object]]:
    return [
        {"name": "Hips", "parent_index": -1, "position": [0.0, 0.92, 0.0]},
        {"name": "Spine", "parent_index": 0, "position": [0.0, 0.20, 0.0]},
        {"name": "Head", "parent_index": 1, "position": [0.0, 0.42, 0.0]},
        {"name": "LeftUpperArm", "parent_index": 1, "position": [-0.18, 0.22, 0.0]},
        {"name": "LeftLowerArm", "parent_index": 3, "position": [-0.26, 0.0, 0.0]},
        {"name": "LeftHand", "parent_index": 4, "position": [-0.24, 0.0, 0.0]},
        {"name": "RightUpperArm", "parent_index": 1, "position": [0.18, 0.22, 0.0]},
        {"name": "RightLowerArm", "parent_index": 6, "position": [0.26, 0.0, 0.0]},
        {"name": "RightHand", "parent_index": 7, "position": [0.24, 0.0, 0.0]},
        {"name": "LeftUpperLeg", "parent_index": 0, "position": [-0.10, -0.04, 0.0]},
        {"name": "LeftLowerLeg", "parent_index": 9, "position": [0.0, -0.44, 0.0]},
        {"name": "LeftFoot", "parent_index": 10, "position": [0.0, -0.42, 0.0]},
        {"name": "RightUpperLeg", "parent_index": 0, "position": [0.10, -0.04, 0.0]},
        {"name": "RightLowerLeg", "parent_index": 12, "position": [0.0, -0.44, 0.0]},
        {"name": "RightFoot", "parent_index": 13, "position": [0.0, -0.42, 0.0]},
    ]


def _make_skinned_column() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rings_y = [0.50, 0.92, 1.32]
    ring_bones = [9, 0, 1]
    verts, joints, weights = [], [], []
    r, n_seg = 0.14, 6
    for y, b in zip(rings_y, ring_bones, strict=True):
        for k in range(n_seg):
            ang = 2.0 * math.pi * k / n_seg
            verts.append([r * math.cos(ang), y, r * math.sin(ang)])
            joints.append([float(b), 0.0, 0.0, 0.0])
            weights.append([1.0, 0.0, 0.0, 0.0])
    faces = []
    for ring in range(len(rings_y) - 1):
        for k in range(n_seg):
            nxt = (k + 1) % n_seg
            a, b = ring * n_seg + k, ring * n_seg + nxt
            c, d = (ring + 1) * n_seg + k, (ring + 1) * n_seg + nxt
            faces.append([a, b, d])
            faces.append([a, d, c])
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(faces, dtype=np.int32),
        np.asarray(joints, dtype=np.float32),
        np.asarray(weights, dtype=np.float32),
    )


@pytest.mark.skipif(not HAS_AETHER_GEO, reason="aether_geo extension not installed")
def test_edge_flow_cosine_and_g141_04_quad_gate() -> None:
    grid0 = _make_grid_fmesh_v2(4, 4, rotate_deg=0.0)
    grid45 = _make_grid_fmesh_v2(4, 4, rotate_deg=45.0)

    assert compute_edge_flow_cosine(grid0, grid0) > 0.98
    assert compute_edge_flow_cosine(grid0, grid45) < 0.25

    rep_no_gt = evaluate_quad_flow_metrics(grid0, None)
    assert rep_no_gt["passed"] is True
    assert rep_no_gt["edge_flow_cosine"] is None  # R-GOV-03 unmeasured is null
    assert rep_no_gt["quad_ratio"] >= 0.99

    rep_bad_flow = evaluate_quad_flow_metrics(grid0, grid45)
    assert rep_bad_flow["passed"] is False
    assert "FAIL_EDGE_FLOW_COSINE_BELOW_GATE" in rep_bad_flow["failure_codes"]


@pytest.mark.skipif(not HAS_AETHER_GEO, reason="aether_geo extension not installed")
def test_rigging_metrics_neg141_05_and_neg141_09() -> None:
    assert canonicalize_humanoid_bone_name("mixamorig:LeftArm") == "LeftUpperArm"
    skel = _make_15bone_skeleton()
    verts, faces, joints, weights = _make_skinned_column()

    sk_rep = evaluate_skeleton_metrics(skel, skel, bbox_diagonal=1.8)
    assert sk_rep["passed"] is True
    assert sk_rep["humanoid_mapping_rate"] == pytest.approx(1.0)
    assert sk_rep["cd_j2j"] < 1e-5

    # Valid skin weights; unmeasured weight_l1 is None
    sw_ok = evaluate_skin_weight_metrics(verts, faces, joints, weights)
    assert sw_ok["passed"] is True
    assert sw_ok["weight_l1"] is None

    # NEG-141-05: invalid unnormalized weights rejected
    bad_w = np.full_like(weights, 0.1)
    sw_bad = evaluate_skin_weight_metrics(verts, faces, joints, bad_w)
    assert sw_bad["passed"] is False
    assert sw_bad["invalid_weight_vertex_count"] > 0

    # G141-09: real articulated stress pose passes
    sp_ok = evaluate_stress_pose_metrics(
        verts,
        faces,
        joints,
        weights,
        skel,
        mode="general_articulated",
        custom_poses=[
            {
                "name": "hips_twist_30",
                "rotations": [{"joint_name": "Hips", "axis": [0.0, 1.0, 0.0], "angle_deg": 30.0}],
            }
        ],
    )
    assert sp_ok["passed"] is True
    assert sp_ok["jacobian_flip_count"] == 0

    # NEG-141-09: zero-motion cheat rejected
    sp_zero = evaluate_stress_pose_metrics(
        verts,
        faces,
        joints,
        weights,
        skel,
        mode="general_articulated",
        custom_poses=[
            {
                "name": "zero_cheat",
                "rotations": [{"joint_name": "Hips", "axis": [0.0, 1.0, 0.0], "angle_deg": 0.0}],
            }
        ],
    )
    assert sp_zero["passed"] is False
    assert "FAIL_STRESS_POSE_TRIVIAL_ZERO_MOTION" in sp_zero["failure_codes"]

    # Static pose baker for Stage 5
    posed = bake_static_posed_mesh(
        verts,
        faces,
        joints,
        weights,
        skel,
        {
            "name": "turn_45",
            "rotations": [{"joint_name": "Hips", "axis": [0.0, 1.0, 0.0], "angle_deg": 45.0}],
        },
    )
    assert np.asarray(posed["vertices"]).shape == verts.shape
    assert np.asarray(posed["normals"]).shape == verts.shape


@pytest.mark.skipif(not HAS_AETHER_METRICS, reason="aether_metrics extension not installed")
def test_surface_reconstruction_metrics_cpp20() -> None:
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int32)
    res = compute_surface_reconstruction_metrics(verts, faces, verts, faces, num_samples=512)
    assert res["metrics_backend"] == "aether_metrics_cpp20"
    assert res["cd_l2_norm"] < 1e-4
    assert res["f_score_at_tau"] > 0.99
