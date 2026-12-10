# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Skin micro-wrinkle & hand/body joint crease subsystem (SYN-RFC-0079)."""

from __future__ import annotations

from synapse.recon.skin_detail.topology_guard import (
    DEFAULT_JOINT_BAND_HALF_WIDTH_MM,
    MAX_HAND_BASE_QUADS,
    MAX_SLICE_LAYERS_FOR_SKIN_DETAIL,
    MIN_JOINT_CONCENTRIC_LOOPS,
    JointLoopSpec,
    SkinTopologyAuditReport,
    audit_hand_joint_topology,
    count_closed_loops_in_guide_bundle,
    count_mesh_joint_rings,
    count_non_manifold_edges,
)

__all__ = [
    "DEFAULT_JOINT_BAND_HALF_WIDTH_MM",
    "MAX_HAND_BASE_QUADS",
    "MAX_SLICE_LAYERS_FOR_SKIN_DETAIL",
    "MIN_JOINT_CONCENTRIC_LOOPS",
    "JointLoopSpec",
    "SkinTopologyAuditReport",
    "audit_hand_joint_topology",
    "count_closed_loops_in_guide_bundle",
    "count_mesh_joint_rings",
    "count_non_manifold_edges",
]
