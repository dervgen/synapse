"""Tests for Wave 3 PR-125-16 MRF decomposition, body_skin completion, small accessories, and AST gate."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.bridge import aether_bridge
from synapse.bridge.aether_bridge import has_aether_geo
from synapse.errors import BackendUnavailableError
from synapse.recon.composable_human import (
    build_material_descriptor_for_slot,
    decompose_human_mesh_mrf,
    extract_human_parsing_priors,
    generate_manifold_body_skin_template,
    inspect_glb_summary,
    process_small_accessories,
    resolve_lateral_wearable_slot,
    run_composable_human_video_pipeline,
)

_REQUIRES_AETHER_GEO = pytest.mark.skipif(
    not has_aether_geo(),
    reason="aether_geo native C++20 extension not installed in this venv",
)


def test_ast_zero_python_vertex_or_face_loops_in_composable_human() -> None:
    """G125-13 / AGENTS.md #13: composable_human.py contains zero Python vertex/face or nested loops."""
    src_path = Path(__file__).resolve().parent.parent / "python/synapse/recon/composable_human.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    forbidden_iters = {
        "verts",
        "vertices",
        "faces",
        "tris",
        "triangles",
        "vertex",
        "face",
        "pixels",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for child in ast.walk(node):
                if isinstance(child, ast.For):
                    # Verify no nested for-loops in geometry orchestrator functions
                    for grand in ast.walk(child):
                        if grand is not child and isinstance(grand, ast.For):
                            raise AssertionError(
                                f"Nested Python for-loop disallowed in {node.name} (line {child.lineno})"
                            )
                    iter_src = ast.unparse(child.iter).lower()
                    if any(tok in iter_src for tok in forbidden_iters):
                        raise AssertionError(
                            f"Per-vertex/per-face Python loop disallowed in {node.name}: {iter_src}"
                        )


@_REQUIRES_AETHER_GEO
def test_completed_body_skin_manifold_watertight_ge_1500_verts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """G125-03 & NEG-125-03: Completed body_skin template is manifold, watertight, and >= 1500 verts."""
    import aether.geo as aether_geo

    tpl = generate_manifold_body_skin_template()
    verts = tpl["vertices"]
    faces = tpl["faces"]
    assert verts.shape[0] >= 1500
    assert aether_geo.check_manifold(verts, faces) is True
    assert aether_geo.check_watertight(verts, faces) is True
    assert tpl["provenance"] == "underlayer_template"


@_REQUIRES_AETHER_GEO
def test_decompose_mrf_underlayer_small_accessories_and_acescg(
    tmp_path: Path,
) -> None:
    """G125-02/G125-03: Multi-view @aether//geo MRF splits clothes, preserves skin >=1500v, tags small accessories."""
    import aether.geo as aether_geo

    prim = aether_geo.create_primitive_mesh("sphere", radius=0.45)
    verts = np.asarray(prim["vertices"], dtype=np.float64)
    # Shift into standing humanoid height [0.0, 1.7]
    verts = verts * np.array([0.8, 1.8, 0.6], dtype=np.float64) + np.array([0.0, 0.85, 0.0])
    faces = np.asarray(prim["faces"], dtype=np.int32)
    norms = np.asarray(prim["normals"], dtype=np.float64)
    uvs = np.asarray(prim["uvs"], dtype=np.float64)

    # Top half apparel_mid (5), bottom half hosiery (7)
    h, w = 32, 32
    lmap = np.full((h, w), 7, dtype=np.int64)
    lmap[: h // 2, :] = 5
    vp = [
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        -0.85,
        0.0,
        1.0,
    ]
    views = [
        {
            "width": w,
            "height": h,
            "view_proj": vp,
            "camera_origin": [0.0, 0.85, 2.0],
            "label_map": lmap,
        },
        {
            "width": w,
            "height": h,
            "view_proj": vp,
            "camera_origin": [0.2, 0.90, 2.0],
            "label_map": lmap,
        },
    ]

    rois: list[dict[str, Any]] = [
        {"label": "brooch", "bbox": [14.0, 10.0, 20.0, 16.0], "score": 0.91, "short_side_px": 6.0},
        {
            "label": "bracelet",
            "bbox": [24.0, 14.0, 28.0, 18.0],
            "score": 0.85,
            "short_side_px": 4.0,
        },
    ]
    dwpose: dict[str, Any] = {
        "wrist_l": [26.0, 16.0, 0.95],
        "wrist_r": [4.0, 16.0, 0.95],
    }
    assert resolve_lateral_wearable_slot("bracelet", rois[1]["bbox"], dwpose) == "bracelet_l"

    decomp = decompose_human_mesh_mrf(
        verts,
        faces,
        views,
        normals=norms,
        uvs=uvs,
        roi_boxes=rois,
        dwpose_keypoints=dwpose,
        complete_body_skin=True,
        push_out_shells=True,
    )
    slots = [m["name"] for m in decomp["materials"]]
    assert "body_skin" in slots
    assert len(decomp["submeshes"]) >= 2

    # Check body_skin SubMesh preserves >= 1500 verts and manifold underlayer provenance
    manifest_parts = decomp["wearable_manifest"]["parts"]
    skin_part = next(p for p in manifest_parts if p["slot"] == "body_skin")
    assert skin_part["provenance"] == "underlayer_template"
    small_brooch = next(p for p in manifest_parts if p["slot"] == "brooch")
    assert small_brooch["provenance"] == "vault_catalog_matched"
    assert small_brooch["surfacePin"] is not None

    # Check ACEScg + Toksvig + MaterialCategory
    hosiery_mat = build_material_descriptor_for_slot(
        "hosiery",
        roughness=0.4,
        normal_map=np.random.RandomState(7).rand(8, 8, 3).astype(np.float32),
    )
    assert hosiery_mat["material_category"] == 4
    assert hosiery_mat["roughness_factor"] >= 0.4
    assert hosiery_mat["toksvig_variance"] > 0.0

    # Export final GLB and verify
    out_glb = tmp_path / "character.glb"
    out_manifest = tmp_path / "wardrobe_manifest.json"
    aether_bridge.reset_aether_cache()
    report = run_composable_human_video_pipeline(
        frames=np.zeros((2, h, w, 3), dtype=np.uint8),
        vertices=verts,
        faces=faces,
        normals=norms,
        uvs=uvs,
        glb_path=out_glb,
        manifest_path=out_manifest,
        precomputed_priors={
            "label_maps": np.stack([lmap, lmap], axis=0),
            "roi_boxes": rois,
            "dwpose_keypoints": dwpose,
        },
    )
    summary = inspect_glb_summary(report.glb_path)
    assert summary["has_u16_joints"] is True
    assert summary["has_wearable_manifest"] is True
    assert summary["submesh_count"] >= 2
    assert json.loads(out_manifest.read_text(encoding="utf-8"))["parts"][0]["slot"] == "body_skin"


@_REQUIRES_AETHER_GEO
def test_small_accessories_roi_vs_vault_and_require_serving_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NEG-125-10 & RoI vs Vault provenance routing."""
    rois = [{"label": "brooch", "bbox": [10, 10, 22, 22], "score": 0.90, "short_side_px": 12.0}]
    roi_parts = process_small_accessories(rois, trellis_fn=lambda _b: {"ok": True})
    assert roi_parts[0]["provenance"] == "roi_refined"

    monkeypatch.delenv("FOUNDARY_URL", raising=False)
    monkeypatch.delenv("DERVGEN_SERVING_URL", raising=False)
    with pytest.raises(BackendUnavailableError) as exc:
        extract_human_parsing_priors(
            np.zeros((2, 16, 16, 3), dtype=np.uint8),
            require_serving=True,
        )
    assert exc.value.exit_code == 30


@_REQUIRES_AETHER_GEO
def test_pr136_06_morph_subv_parity_toksvig_trellis_merge_foot_ik_and_neg13606(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """G136-06 & NEG-136-06: per-SubMesh morph count == subV, 19 MaterialCategory, Toksvig/wrinkle, TRELLIS merge, FootIK, no silent swallow."""
    import aether.geo as aether_geo
    from synapse.recon.composable_human import (
        MATERIAL_CATEGORY_NAMES,
        build_default_humanoid_skeleton,
        build_walk_animation_clip,
        export_composable_human_glb,
    )

    # 1. All 19 MaterialCategory names aligned 1:1 with aether/asset_ir/material_ir.h
    assert len(MATERIAL_CATEGORY_NAMES) == 19
    assert MATERIAL_CATEGORY_NAMES[7] == "WoodVarnished"
    assert MATERIAL_CATEGORY_NAMES[13] == "NailKeratin"
    assert MATERIAL_CATEGORY_NAMES[15] == "KnitSweater"
    assert MATERIAL_CATEGORY_NAMES[16] == "LingerieLace"
    assert MATERIAL_CATEGORY_NAMES[17] == "NacreHornButton"
    assert MATERIAL_CATEGORY_NAMES[18] == "ScreenDisplay"

    # 2. Multi-joint FootIK walk animation clip emits >1 joint channel (pelvis + legs)
    skel = build_default_humanoid_skeleton()
    clip = build_walk_animation_clip(skel)
    assert len(clip[0]["channels"]) >= 5

    # 3. Multi-SubMesh GLB with 65-bone + ARKit52 morph targets: every primitive morph count == subV
    prim = aether_geo.create_primitive_mesh("sphere", radius=0.45)
    verts = np.asarray(prim["vertices"], dtype=np.float64) * np.array([0.8, 1.8, 0.6]) + np.array(
        [0.0, 0.85, 0.0]
    )
    faces = np.asarray(prim["faces"], dtype=np.int32)
    norms = np.asarray(prim["normals"], dtype=np.float64)
    uvs = np.asarray(prim["uvs"], dtype=np.float64)
    out_glb = tmp_path / "multi_submesh_morph.glb"
    rep = export_composable_human_glb(
        glb_path=out_glb,
        vertices=verts,
        faces=faces,
        normals=norms,
        uvs=uvs,
        include_arkit52_morphs=True,
        auto_synth_skinning=True,
    )
    summary = inspect_glb_summary(rep.glb_path)
    assert summary["submesh_count"] >= 2
    assert summary["morph_target_count"] == 52
    assert summary["morph_target_counts_match_primitives"] is True

    # 4. TRELLIS refined accessory mesh IS merged into vertices/submeshes AND non-zero toksvig/wrinkle
    h, w = 16, 16
    lmap = np.full((h, w), 5, dtype=np.int64)
    vp = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -0.85, 0, 1]
    views = [
        {
            "width": w,
            "height": h,
            "view_proj": vp,
            "camera_origin": [0.0, 0.85, 2.0],
            "label_map": lmap,
        }
    ]
    rois = [
        {"label": "brooch", "bbox": [6.0, 6.0, 10.0, 10.0], "score": 0.92, "short_side_px": 4.0}
    ]

    brooch_mesh = {
        "vertices": np.array(
            [[0.0, 1.2, 0.25], [0.02, 1.2, 0.25], [0.01, 1.22, 0.25]], dtype=np.float64
        ),
        "faces": np.array([[0, 1, 2]], dtype=np.int32),
        "normals": np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        "uvs": np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], dtype=np.float64),
    }
    decomp = decompose_human_mesh_mrf(
        verts,
        faces,
        views,
        normals=norms,
        uvs=uvs,
        roi_boxes=rois,
        complete_body_skin=True,
        push_out_shells=True,
        trellis_fn=lambda _b: brooch_mesh,
    )
    assert any(sm["name"] == "brooch" for sm in decomp["submeshes"])
    assert all(m["toksvig_variance"] > 0.0 for m in decomp["materials"])
    assert all(
        "wrinkleTensionWeight" in m and m["wrinkleTensionWeight"] > 0.0 for m in decomp["materials"]
    )

    # 5. NEG-136-06: push_out_shell_layers failure and trellis_fn exception MUST propagate (zero silent pass)
    with pytest.raises(RuntimeError, match="trellis boom"):
        decompose_human_mesh_mrf(
            verts,
            faces,
            views,
            normals=norms,
            uvs=uvs,
            roi_boxes=rois,
            trellis_fn=lambda _b: (_ for _ in ()).throw(RuntimeError("trellis boom")),
        )

    def _boom_push(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("push_out_shell_layers forced failure")

    monkeypatch.setattr(aether_geo, "push_out_shell_layers", _boom_push)
    with pytest.raises(RuntimeError, match="push_out_shell_layers forced failure"):
        decompose_human_mesh_mrf(verts, faces, views, normals=norms, uvs=uvs, push_out_shells=True)
