# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PR-M99-03 (NEG-M99-03) regression tests: legacy shim sunset, zero DeprecationWarning & normals SSOT."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from synapse.morph.glb_io import compute_vertex_normals as morph_normals
from synapse.pipeline._bench_raster_helpers import _compute_vertex_normals as raster_normals
from synapse.pipeline.recon_e2e_eval import _compute_vertex_normals as eval_normals
from synapse.recon.domains.geometry_ops import compute_vertex_normals as domain_normals
from synapse.render_core.mesh import compute_vertex_normals as ssot_normals

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_neg_m99_03_all_18_legacy_shims_removed() -> None:
    """All 15 recon->mocap shims plus _png_stdlib, _license_guard, render_core/backend are sunset."""
    removed = [
        "python/synapse/bench/_png_stdlib.py",
        "python/synapse/training/_license_guard.py",
        "python/synapse/render_core/backend.py",
        *(
            f"python/synapse/recon/{m}.py"
            for m in (
                "aquatic_mocap_distill",
                "bvh_loader",
                "combat_tracking",
                "flow_ingest",
                "glb_anim_injector",
                "human_motion_fusion",
                "hymotion_client",
                "hymotion_codec",
                "kinematics",
                "mocap_library",
                "motion_extract",
                "multi_person",
                "open_motion_datasets",
                "retargeting",
                "tactile_solver",
            )
        ),
    ]
    still_present = [p for p in removed if (REPO_ROOT / p).exists()]
    assert still_present == [], f"Legacy shims still exist: {still_present}"


def test_neg_m99_03_zero_internal_deprecation_warnings_in_python_tree() -> None:
    """No production module under python/ may emit DeprecationWarning shims anymore."""
    hits = [
        str(p.relative_to(REPO_ROOT))
        for p in sorted((REPO_ROOT / "python").rglob("*.py"))
        if "DeprecationWarning" in p.read_text(encoding="utf-8")
    ]
    assert hits == [], f"Unexpected DeprecationWarning emitters remain: {hits}"


def test_neg_m99_03_unified_vertex_normals_parity() -> None:
    """All delegated compute_vertex_normals callers agree with Tier-0 render_core.mesh SSOT."""
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.uint32)
    ref = ssot_normals(verts, faces)
    np.testing.assert_allclose(eval_normals(verts, faces), ref, atol=1e-6)
    np.testing.assert_allclose(raster_normals(verts, faces), ref, atol=1e-6)
    np.testing.assert_allclose(morph_normals(verts, faces), ref, atol=1e-6)
    np.testing.assert_allclose(domain_normals(verts, faces).astype(np.float32), ref, atol=1e-6)
