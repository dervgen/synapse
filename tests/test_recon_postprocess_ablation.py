"""Unit tests for pluggable MeshOpt/Hybrid post-processing stages & ablation recipes (PR-RB09)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from synapse.bench.whitebox_rig import generate_recon_bench_procedural_mesh
from synapse.inspect.mesh_align_3d import align_mesh_to_gt
from synapse.metrics.recon_fidelity import evaluate_recon_fidelity
from synapse.recon.postprocess_pipeline import (
    execute_recon_recipe,
    load_recipes_file,
    run_postprocess_chain,
)
from synapse.recon.preprocess import ReconStageContext

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_recipes_v1_yaml_loads_all_6_canonical_recipes() -> None:
    recipes = load_recipes_file(REPO_ROOT / "benchmarks" / "recon_bench" / "recipes_v1.yaml")
    assert set(recipes.keys()) == {
        "raw_baseline",
        "pre_classical",
        "post_meshopt_game",
        "post_meshopt_quad",
        "full_classical",
        "full_hybrid_jev",
    }
    assert recipes["raw_baseline"].pre_stages == ()
    assert recipes["raw_baseline"].post_stages == ()
    assert recipes["full_hybrid_jev"].requires_gpu_stages is True


def test_g_rb05_postprocess_remediates_nonmanifold_debris_and_improves_score() -> None:
    gt_v, gt_f = generate_recon_bench_procedural_mesh("torus_genus1", metric_height_m=1.0)
    rng = np.random.default_rng(12)
    noisy_v = gt_v.astype(np.float64) + rng.normal(0.0, 0.015, size=gt_v.shape)

    # Inject a non-manifold extra face on an existing edge + a detached floating island triangle
    extra_verts = np.array(
        [
            [0.0, 1.4, 0.0],
            [2.0, 2.0, 2.0],
            [2.1, 2.0, 2.0],
            [2.0, 2.1, 2.0],
        ],
        dtype=np.float64,
    )
    n0 = len(noisy_v)
    bad_v = np.vstack([noisy_v, extra_verts]).astype(np.float32)
    bad_f = np.vstack(
        [
            gt_f.astype(np.int32),
            np.array([[gt_f[0, 0], gt_f[0, 1], n0]], dtype=np.int32),  # non-manifold fin
            np.array([[n0 + 1, n0 + 2, n0 + 3]], dtype=np.int32),  # floating island
        ]
    )

    before_aln = align_mesh_to_gt(bad_v, bad_f, gt_v, gt_f, n_samples=1024, coarse_samples=256)
    before_rep = evaluate_recon_fidelity(
        before_aln.aligned_verts_sim3, bad_f, gt_v, gt_f, n_samples=1024
    )
    assert before_rep.non_manifold_edges >= 1.0
    assert before_rep.floating_island_ratio > 0.0

    ctx = ReconStageContext(
        asset_id="R02",
        views_rgba=[],
        camera_rig={"views": []},
        mesh_vertices=bad_v,
        mesh_faces=bad_f,
    )
    cleaned = run_postprocess_chain(ctx, ["meshopt_preset:sculpt_quad", "hybrid_h3_macro_surgery"])
    assert cleaned.mesh_vertices is not None and cleaned.mesh_faces is not None

    after_aln = align_mesh_to_gt(
        cleaned.mesh_vertices, cleaned.mesh_faces, gt_v, gt_f, n_samples=1024, coarse_samples=256
    )
    after_rep = evaluate_recon_fidelity(
        after_aln.aligned_verts_sim3,
        cleaned.mesh_faces,
        gt_v,
        gt_f,
        quad_score_composite=cleaned.stage_metadata.get("quad_retopo", {}).get(
            "quad_score_composite"
        ),
        n_samples=1024,
    )
    assert after_rep.non_manifold_edges == 0.0
    assert after_rep.floating_island_ratio == 0.0
    assert after_rep.is_manifold == 1.0
    assert after_rep.composite_score > before_rep.composite_score


def test_neg_rb06_postprocess_preserves_open_surface_boundary(tmp_path: Path) -> None:
    gt_v, gt_f = generate_recon_bench_procedural_mesh("open_leaf_patch", metric_height_m=1.0)
    replay_path = tmp_path / "R09_replay.npz"
    np.savez_compressed(replay_path, vertices=gt_v, faces=gt_f)

    recipes = load_recipes_file(REPO_ROOT / "benchmarks" / "recon_bench" / "recipes_v1.yaml")
    ctx = ReconStageContext(
        asset_id="R09",
        views_rgba=[],
        camera_rig={"views": []},
        topology_policy="open_surface_allowed",
    )
    out = execute_recon_recipe(
        ctx,
        "replay",
        recipes["post_meshopt_game"],
        recon_params={"replay_mesh_path": str(replay_path)},
    )
    assert out.mesh_vertices is not None and out.mesh_faces is not None
    rep = evaluate_recon_fidelity(
        out.mesh_vertices,
        out.mesh_faces,
        gt_v,
        gt_f,
        topology_policy="open_surface_allowed",
        n_samples=1024,
    )
    assert rep.is_manifold == 1.0
    assert rep.is_watertight == 0.0
    assert rep.open_boundary_preserved == 1.0
    assert rep.tier0_topology_passed is True
