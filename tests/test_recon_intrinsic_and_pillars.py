"""Unit tests for Axis-2 intrinsic 3D quality, NEG-RB05 precedence, and 5-pillar scoring (PR-RB03)."""

from __future__ import annotations

import numpy as np
from synapse.metrics.recon_fidelity import (
    compute_intrinsic_mesh_quality,
    evaluate_recon_fidelity,
)
from synapse.render_core.procedural import ProceduralMeshType, generate_procedural_mesh


def test_clean_gt_self_evaluation_scores_near_100() -> None:
    cube = generate_procedural_mesh(ProceduralMeshType.TORUS)
    v = cube.vertices.astype(np.float64)
    f = cube.faces.astype(np.int64)

    rep = evaluate_recon_fidelity(
        v,
        f,
        v,
        f,
        topology_policy="strict",
        shading_mode="clay_matte",
        metric_scale_abs_err=0.0,
        novel_view_metrics={
            "novel_silhouette_iou": 0.99,
            "novel_ssim": 0.99,
            "novel_depth_l1_norm": 0.002,
            "novel_normal_err_deg": 0.5,
        },
        n_samples=2048,
    )
    assert rep.is_manifold == 1.0
    assert rep.is_watertight == 1.0
    assert rep.tier0_topology_passed is True
    assert rep.composite_score >= 92.0
    assert len(rep.pillar_scores) == 5


def test_neg_rb05_jev_cannot_override_tier0_non_manifold_failure() -> None:
    cube = generate_procedural_mesh(ProceduralMeshType.CUBE)
    v = cube.vertices.astype(np.float64)
    f = cube.faces.astype(np.int64)

    # Inject a 3rd triangle sharing edge (f[0, 0], f[0, 1]) to create a non-manifold edge
    extra_v = np.array([[0.0, 2.0, 0.0]], dtype=np.float64)
    v_bad = np.vstack([v, extra_v])
    f_bad = np.vstack([f, np.array([[f[0, 0], f[0, 1], len(v)]], dtype=np.int64)])

    rep = evaluate_recon_fidelity(
        v_bad,
        f_bad,
        v,
        f,
        jev_probe_severities={"mesh_crumple": 0.0, "floating_debris": 0.0},
        n_samples=1024,
    )
    assert rep.is_manifold == 0.0
    assert rep.non_manifold_edges >= 1.0
    assert rep.jev_cleanliness_score == 1.0
    # NEG-RB05: Tier-0 failure must remain False despite perfect JEV score
    assert rep.tier0_topology_passed is False


def test_oq_rb02_clay_matte_ignores_texture_only_jev_probes() -> None:
    cube = generate_procedural_mesh(ProceduralMeshType.CUBE)
    v = cube.vertices.astype(np.float64)
    f = cube.faces.astype(np.int64)

    probes = {
        "mesh_crumple": 0.05,
        "floating_debris": 0.05,
        "texture_stretch": 0.99,
        "plastic_shading": 0.99,
    }
    clay = compute_intrinsic_mesh_quality(
        v, f, shading_mode="clay_matte", jev_probe_severities=probes
    )
    textured = compute_intrinsic_mesh_quality(
        v, f, shading_mode="textured_pbr", jev_probe_severities=probes
    )
    assert clay["jev_cleanliness_score"] > 0.90
    assert textured["jev_cleanliness_score"] < 0.50


def test_open_surface_plane_honors_open_surface_allowed() -> None:
    plane = generate_procedural_mesh(ProceduralMeshType.PLANE)
    v = plane.vertices.astype(np.float64)
    f = plane.faces.astype(np.int64)

    rep = evaluate_recon_fidelity(
        v, f, v, f, topology_policy="open_surface_allowed", n_samples=1024
    )
    assert rep.is_manifold == 1.0
    assert rep.is_watertight == 0.0
    assert rep.open_boundary_preserved == 1.0
    assert rep.tier0_topology_passed is True
