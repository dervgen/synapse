# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""L1 joint-loop topology & face-budget guardrails for SYN-RFC-0079 (NEG-SW01 / NEG-SW02).

Pure-NumPy verifier ensuring organic skin base meshes obey the three-layer architecture:
- ``NEG-SW01``: Base hand mesh stays at ``<= 15,000`` quad-equivalent faces and
  slice resolution ``<= 512`` (never voxel-sculpting 50-200 um pores into base geometry).
- ``NEG-SW02``: Declared hand joints (``hand_dorsal_mcp``, ``hand_dorsal_pip``,
  ``hand_dorsal_dip``) have at least 3 closed concentric ``deformation_loop`` rings
  within ``+-4.0 mm`` of the joint hinge center, with zero non-manifold edges.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from synapse.recon.blueprint.schema import TopologyGuideBundleV1

MAX_HAND_BASE_QUADS: int = 15_000
MAX_SLICE_LAYERS_FOR_SKIN_DETAIL: int = 512
MIN_JOINT_CONCENTRIC_LOOPS: int = 3
DEFAULT_JOINT_BAND_HALF_WIDTH_MM: float = 4.0

HAND_JOINT_REGIONS_REQUIRING_3_LOOPS: frozenset[str] = frozenset(
    {
        "hand_dorsal_mcp",
        "hand_dorsal_pip",
        "hand_dorsal_dip",
    }
)

EXTREMITY_JOINT_REGIONS_REQUIRING_3_LOOPS: frozenset[str] = HAND_JOINT_REGIONS_REQUIRING_3_LOOPS | (
    frozenset(
        {
            "hand_thumb_cmc",
            "hand_thumb_mcp",
            "hand_thumb_ip",
            "hand_index_mcp",
            "hand_index_pip",
            "hand_index_dip",
            "hand_middle_mcp",
            "hand_middle_pip",
            "hand_middle_dip",
            "hand_ring_mcp",
            "hand_ring_pip",
            "hand_ring_dip",
            "hand_pinky_mcp",
            "hand_pinky_pip",
            "hand_pinky_dip",
            "ankle_anterior_crease",
            "ankle_achilles_fold",
            "foot_toe_mtp",
            "foot_toe_ip",
        }
    )
)


@dataclass(frozen=True)
class JointLoopSpec:
    """Target anatomical joint hinge used to verify concentric deformation rings."""

    joint_name: str
    region: str
    center_m: tuple[float, float, float]
    bone_axis: tuple[float, float, float] = (0.0, 1.0, 0.0)
    radius_m: float = 0.015
    band_half_width_mm: float = DEFAULT_JOINT_BAND_HALF_WIDTH_MM


@dataclass(frozen=True)
class SkinTopologyAuditReport:
    """Deterministic audit report for L1 skin/joint topology compliance."""

    passed: bool
    exit_code: int
    quad_equivalent_faces: int
    max_quads_allowed: int
    slice_layers: int
    non_manifold_edge_count: int
    joint_loop_counts: dict[str, int] = field(default_factory=dict)
    violations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "exit_code": self.exit_code,
            "quad_equivalent_faces": self.quad_equivalent_faces,
            "max_quads_allowed": self.max_quads_allowed,
            "slice_layers": self.slice_layers,
            "non_manifold_edge_count": self.non_manifold_edge_count,
            "joint_loop_counts": dict(self.joint_loop_counts),
            "violations": list(self.violations),
        }


def _unit_axis(axis: tuple[float, float, float]) -> np.ndarray:
    vec = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-9:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return vec / norm


def count_non_manifold_edges(faces: np.ndarray) -> int:
    """Count mesh edges shared by > 2 faces (handles triangles or quads)."""
    arr = np.asarray(faces, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 3:
        return 0
    k = arr.shape[1]
    edge_counts: Counter[tuple[int, int]] = Counter()
    for face in arr:
        for i in range(k):
            a = int(face[i])
            b = int(face[(i + 1) % k])
            if a == b:
                continue
            edge = (a, b) if a < b else (b, a)
            edge_counts[edge] += 1
    return sum(1 for count in edge_counts.values() if count > 2)


def count_closed_loops_in_guide_bundle(
    guide_bundle: TopologyGuideBundleV1,
    joint: JointLoopSpec,
) -> int:
    """Count closed blue ``edge_loop`` guide curves passing within the joint's +-band."""
    center = np.asarray(joint.center_m, dtype=np.float64)
    axis = _unit_axis(joint.bone_axis)
    band_m = float(joint.band_half_width_mm) * 1e-3
    max_radial_m = max(float(joint.radius_m) * 1.6, 0.004)

    distinct_axial_bins: list[float] = []
    for curve in guide_bundle.curves:
        if curve.channel != "edge_loop":
            continue
        pts = np.asarray(curve.points_xyz, dtype=np.float64)
        if pts.shape[0] < 4:
            continue
        # Verify loop closure (either explicitly closed or endpoints within 2 mm).
        is_closed = bool(curve.closed) or float(np.linalg.norm(pts[0] - pts[-1])) <= 2e-3
        if not is_closed:
            continue
        rel = pts - center[None, :]
        axial = rel @ axis
        mean_axial = float(np.mean(axial))
        if abs(mean_axial) > band_m:
            continue
        radial_vecs = rel - np.outer(axial, axis)
        mean_radial = float(np.mean(np.linalg.norm(radial_vecs, axis=1)))
        if mean_radial > max_radial_m:
            continue
        # Deduplicate nearly identical axial ring positions (< 0.4 mm apart).
        if all(abs(mean_axial - prev) >= 4e-4 for prev in distinct_axial_bins):
            distinct_axial_bins.append(mean_axial)
    return len(distinct_axial_bins)


def count_mesh_joint_rings(
    vertices: np.ndarray,
    faces: np.ndarray,
    joint: JointLoopSpec,
) -> int:
    """Count distinct closed circumferential vertex rings around a joint hinge in a mesh."""
    verts = np.asarray(vertices, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or f_arr.ndim != 2 or f_arr.shape[0] == 0:
        return 0

    center = np.asarray(joint.center_m, dtype=np.float64)
    axis = _unit_axis(joint.bone_axis)
    band_m = float(joint.band_half_width_mm) * 1e-3
    max_radial_m = max(float(joint.radius_m) * 1.6, 0.004)

    rel = verts - center[None, :]
    axial = rel @ axis
    radial = np.linalg.norm(rel - np.outer(axial, axis), axis=1)
    in_band_mask = (np.abs(axial) <= band_m) & (radial <= max_radial_m)
    band_indices = np.flatnonzero(in_band_mask)
    if band_indices.size < 6:
        return 0

    # Cluster band vertices into axial slices separated by >= 0.45 mm.
    order = band_indices[np.argsort(axial[band_indices])]
    clusters: list[set[int]] = []
    current_cluster: set[int] = {int(order[0])}
    prev_z = float(axial[order[0]])
    for vid in order[1:]:
        z_val = float(axial[vid])
        if z_val - prev_z >= 4.5e-4:
            clusters.append(current_cluster)
            current_cluster = {int(vid)}
        else:
            current_cluster.add(int(vid))
        prev_z = z_val
    clusters.append(current_cluster)

    # Build vertex adjacency from mesh faces to confirm each cluster forms a closed cycle.
    adj: dict[int, set[int]] = {}
    k = f_arr.shape[1]
    band_set = {int(i) for i in band_indices}
    for face in f_arr:
        for i in range(k):
            a = int(face[i])
            b = int(face[(i + 1) % k])
            if a in band_set and b in band_set and a != b:
                adj.setdefault(a, set()).add(b)
                adj.setdefault(b, set()).add(a)

    closed_rings = 0
    for cluster in clusters:
        if len(cluster) < 4:
            continue
        # Every vertex in a closed circumferential loop has >= 2 neighbors inside the same ring.
        ring_degrees = [len(adj.get(v, set()) & cluster) for v in cluster]
        if all(deg >= 2 for deg in ring_degrees):
            closed_rings += 1
    return closed_rings


def audit_hand_joint_topology(
    *,
    vertices: np.ndarray,
    faces: np.ndarray,
    joints: list[JointLoopSpec],
    guide_bundle: TopologyGuideBundleV1 | None = None,
    slice_layers: int = 512,
    max_quads_allowed: int = MAX_HAND_BASE_QUADS,
    min_loops_per_joint: int = MIN_JOINT_CONCENTRIC_LOOPS,
) -> SkinTopologyAuditReport:
    """Run fail-closed L1 topology audit enforcing ``NEG-SW01`` and ``NEG-SW02``.

    Returns exit code ``0`` when compliant, or ``10`` (contract violation) on any failure.
    """
    f_arr = np.asarray(faces, dtype=np.int64)
    face_count = int(f_arr.shape[0]) if f_arr.ndim == 2 else 0
    # Triangle meshes are converted to quad-equivalent count (2 tris == 1 quad).
    quad_equiv = face_count if (f_arr.ndim == 2 and f_arr.shape[1] >= 4) else (face_count + 1) // 2
    non_manifold = count_non_manifold_edges(f_arr)

    violations: list[str] = []
    if quad_equiv > max_quads_allowed:
        violations.append(
            f"NEG-SW01: base mesh quad-equivalent face count ({quad_equiv}) exceeds "
            f"limit ({max_quads_allowed}); micro-wrinkles must use L2/L3 maps, not voxel sculpting."
        )
    if slice_layers > MAX_SLICE_LAYERS_FOR_SKIN_DETAIL:
        violations.append(
            f"NEG-SW01: slice_layers ({slice_layers}) exceeds maximum allowed "
            f"({MAX_SLICE_LAYERS_FOR_SKIN_DETAIL})."
        )
    if non_manifold > 0:
        violations.append(
            f"NEG-SW02: detected {non_manifold} non-manifold edge(s) in joint deformation mesh."
        )

    joint_loop_counts: dict[str, int] = {}
    for joint in joints:
        mesh_rings = count_mesh_joint_rings(vertices, f_arr, joint)
        guide_loops = (
            count_closed_loops_in_guide_bundle(guide_bundle, joint)
            if guide_bundle is not None
            else 0
        )
        effective_loops = max(mesh_rings, guide_loops)
        joint_loop_counts[joint.joint_name] = effective_loops
        if (
            joint.region in HAND_JOINT_REGIONS_REQUIRING_3_LOOPS
            and effective_loops < min_loops_per_joint
        ):
            violations.append(
                f"NEG-SW02: joint '{joint.joint_name}' ({joint.region}) has only "
                f"{effective_loops} closed deformation_loop ring(s) within "
                f"+-{joint.band_half_width_mm:.1f} mm (required >= {min_loops_per_joint})."
            )

    passed = len(violations) == 0
    return SkinTopologyAuditReport(
        passed=passed,
        exit_code=0 if passed else 10,
        quad_equivalent_faces=quad_equiv,
        max_quads_allowed=max_quads_allowed,
        slice_layers=int(slice_layers),
        non_manifold_edge_count=non_manifold,
        joint_loop_counts=joint_loop_counts,
        violations=tuple(violations),
    )


def default_full_hand_joint_specs(side: Literal["l", "r"] = "l") -> list[JointLoopSpec]:
    """Return canonical 15-joint specs for all 5 fingers (thumb CMC/MCP/IP + 4× MCP/PIP/DIP)."""
    sign = 1.0 if side == "l" else -1.0
    specs: list[JointLoopSpec] = [
        JointLoopSpec(
            joint_name=f"thumb_01_{side}",
            region="hand_thumb_cmc",
            center_m=(sign * -0.036, 0.025, 0.015),
            bone_axis=(0.0, 1.0, 0.0),
            radius_m=0.012,
        ),
        JointLoopSpec(
            joint_name=f"thumb_02_{side}",
            region="hand_thumb_mcp",
            center_m=(sign * -0.044, 0.055, 0.022),
            bone_axis=(0.0, 1.0, 0.0),
            radius_m=0.010,
        ),
        JointLoopSpec(
            joint_name=f"thumb_03_{side}",
            region="hand_thumb_ip",
            center_m=(sign * -0.048, 0.082, 0.026),
            bone_axis=(0.0, 1.0, 0.0),
            radius_m=0.009,
        ),
    ]
    finger_layout: tuple[tuple[str, float, float, float, float, float], ...] = (
        ("index", -0.030, 0.080, 0.115, 0.140, 0.0080),
        ("middle", -0.008, 0.085, 0.125, 0.153, 0.0080),
        ("ring", 0.014, 0.080, 0.116, 0.140, 0.0076),
        ("pinky", 0.036, 0.072, 0.100, 0.120, 0.0070),
    )
    for finger, x_m, y_mcp, y_pip, y_dip, rad_m in finger_layout:
        specs.extend(
            [
                JointLoopSpec(
                    joint_name=f"{finger}_01_{side}",
                    region=f"hand_{finger}_mcp",
                    center_m=(sign * x_m, y_mcp, 0.0),
                    bone_axis=(0.0, 1.0, 0.0),
                    radius_m=rad_m,
                ),
                JointLoopSpec(
                    joint_name=f"{finger}_02_{side}",
                    region=f"hand_{finger}_pip",
                    center_m=(sign * x_m, y_pip, 0.0),
                    bone_axis=(0.0, 1.0, 0.0),
                    radius_m=rad_m * 0.92,
                ),
                JointLoopSpec(
                    joint_name=f"{finger}_03_{side}",
                    region=f"hand_{finger}_dip",
                    center_m=(sign * x_m, y_dip, 0.0),
                    bone_axis=(0.0, 1.0, 0.0),
                    radius_m=rad_m * 0.85,
                ),
            ]
        )
    return specs


def default_foot_toe_joint_specs(side: Literal["l", "r"] = "l") -> list[JointLoopSpec]:
    """Return canonical ankle + 5-toe MTP & IP joint specs aligned with 103-bone rig names."""
    sign = 1.0 if side == "l" else -1.0
    specs: list[JointLoopSpec] = [
        JointLoopSpec(
            joint_name=f"ankle_{side}",
            region="ankle_anterior_crease",
            center_m=(0.0, 0.080, 0.0),
            bone_axis=(0.0, 1.0, 0.0),
            radius_m=0.038,
        ),
    ]
    toe_layout: tuple[tuple[str, float, float, float, float], ...] = (
        ("hallux", -0.036, 0.145, 0.172, 0.0095),
        ("index", -0.012, 0.148, 0.174, 0.0068),
        ("middle", 0.008, 0.144, 0.168, 0.0065),
        ("ring", 0.027, 0.138, 0.160, 0.0062),
        ("pinky", 0.045, 0.130, 0.148, 0.0058),
    )
    for toe, x_m, z_mtp, z_ip, rad_m in toe_layout:
        specs.extend(
            [
                JointLoopSpec(
                    joint_name=f"toe_{toe}_01_{side}",
                    region="foot_toe_mtp",
                    center_m=(sign * x_m, 0.018, z_mtp),
                    bone_axis=(0.0, 0.0, 1.0),
                    radius_m=rad_m,
                ),
                JointLoopSpec(
                    joint_name=f"toe_{toe}_02_{side}",
                    region="foot_toe_ip",
                    center_m=(sign * x_m, 0.016, z_ip),
                    bone_axis=(0.0, 0.0, 1.0),
                    radius_m=rad_m * 0.85,
                ),
            ]
        )
    return specs


def audit_extremity_joint_topology(
    *,
    vertices: np.ndarray,
    faces: np.ndarray,
    joints: list[JointLoopSpec],
    guide_bundle: TopologyGuideBundleV1 | None = None,
    slice_layers: int = 512,
    max_quads_allowed: int = MAX_HAND_BASE_QUADS,
    min_loops_per_joint: int = MIN_JOINT_CONCENTRIC_LOOPS,
) -> SkinTopologyAuditReport:
    """Run fail-closed L1 3-loop & manifoldness audit for 5-finger/ankle/5-toe meshes (``NEG-EX01``).

    Returns exit code ``0`` when every declared extremity joint has ``>= 3`` closed concentric
    ``deformation_loop`` rings within ``+-4 mm`` and zero non-manifold edges, else ``10``.
    """
    f_arr = np.asarray(faces, dtype=np.int64)
    face_count = int(f_arr.shape[0]) if f_arr.ndim == 2 else 0
    quad_equiv = face_count if (f_arr.ndim == 2 and f_arr.shape[1] >= 4) else (face_count + 1) // 2
    non_manifold = count_non_manifold_edges(f_arr)

    violations: list[str] = []
    if quad_equiv > max_quads_allowed:
        violations.append(
            f"NEG-EX01: base extremity mesh quad-equivalent face count ({quad_equiv}) exceeds "
            f"budget ({max_quads_allowed}); micro-wrinkles must use L2/L3 maps."
        )
    if slice_layers > MAX_SLICE_LAYERS_FOR_SKIN_DETAIL:
        violations.append(
            f"NEG-EX01: slice_layers ({slice_layers}) exceeds maximum allowed "
            f"({MAX_SLICE_LAYERS_FOR_SKIN_DETAIL})."
        )
    if non_manifold > 0:
        violations.append(
            f"NEG-EX01: detected {non_manifold} non-manifold edge(s) in extremity joint mesh."
        )

    joint_loop_counts: dict[str, int] = {}
    for joint in joints:
        mesh_rings = count_mesh_joint_rings(vertices, f_arr, joint)
        guide_loops = (
            count_closed_loops_in_guide_bundle(guide_bundle, joint)
            if guide_bundle is not None
            else 0
        )
        effective_loops = max(mesh_rings, guide_loops)
        joint_loop_counts[joint.joint_name] = effective_loops
        if (
            joint.region in EXTREMITY_JOINT_REGIONS_REQUIRING_3_LOOPS
            and effective_loops < min_loops_per_joint
        ):
            violations.append(
                f"NEG-EX01: extremity joint '{joint.joint_name}' ({joint.region}) has only "
                f"{effective_loops} closed deformation_loop ring(s) within "
                f"+-{joint.band_half_width_mm:.1f} mm (required >= {min_loops_per_joint})."
            )

    passed = len(violations) == 0
    return SkinTopologyAuditReport(
        passed=passed,
        exit_code=0 if passed else 10,
        quad_equivalent_faces=quad_equiv,
        max_quads_allowed=max_quads_allowed,
        slice_layers=int(slice_layers),
        non_manifold_edge_count=non_manifold,
        joint_loop_counts=joint_loop_counts,
        violations=tuple(violations),
    )
