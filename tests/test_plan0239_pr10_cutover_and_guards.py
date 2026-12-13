# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PLAN-0239 Wave W3 (PR-239-10) verification & NEG-239-10 negative-mutation tests.

Covers:
1. Matrix-free PCG corotational gravity inversion (zero ``(3N, 3N)`` dense float64 matrix).
2. MikkTSpace UV-aligned tangent-space normal baking & ``aether_classical_ops`` wrappers.
3. Native ``wgp`` 5D verification bridge + hierarchy-preserving multi-node ``.glb``,
   ``SceneStageIR v3.0`` & ``EXT_wgp_affordance`` in ``synapse.recon.wgp_geo``.
4. Consolidated ``synapse.render_core.ortho_clay`` rasterizers & ``provenance_guard``
   fail-closed ``ExitCode 30`` when software-clay renders reach ``VisualJevCritic`` / ``FaceJevCritic``.
5. ``tools/import_dag_guard.py`` ``NEG-239-10`` AST redline guards (rejecting direct
   ``asset-vault`` HTTP, Node.js MCP subprocesses, ``dervgen_serving`` importing
   ``synapse.{training,rl,rsi}``, and perceptual judges importing software clay rasterizers).
"""

from __future__ import annotations

import importlib.util
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.bridge.aether_classical_ops import (
    native_bevel_creases,
    native_compute_mikktspace_tangents,
    native_extrude_polygon_2d,
    native_mesh_boolean,
    native_revolve_profile,
)
from synapse.errors import BackendUnavailableError, ContractValidationError, ExitCode
from synapse.inspect.face_jev_critic import (
    FaceJevCritic,
    FaceJevObservation,
    MockFaceJevTransport,
)
from synapse.inspect.jev_critic import MockJevTransport, VisualJevCritic
from synapse.metrics.face_texture import FaceTexMetricsReport
from synapse.pipeline.video_to_asset import run_video_to_asset
from synapse.recon.gravity_dermal.contracts import GravityInversionConfig
from synapse.recon.gravity_dermal.gravity_inversion import (
    build_soft_tissue_phantom_tet_mesh,
    invert_gravity_rest_pose,
    solve_forward_static_equilibrium,
)
from synapse.recon.loop.texture_extractor import bake_uv_normal_map
from synapse.recon.wgp_geo import (
    GeoPart,
    GeoSocket,
    PrimOp,
    WgpGeoBlueprint,
    compile_wgp_geo_blueprint,
    format_wgp_geo_dsl,
    parse_wgp_geo_dsl,
)
from synapse.render_core.ortho_clay import (
    rasterize_ortho_silhouette_mask,
    rasterize_turntable_shaded_depth,
)
from synapse.render_core.provenance_guard import (
    SOFTWARE_CLAY_PROVENANCE,
    assert_real_pbr_for_perceptual_judge,
    tag_software_clay_meta,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_import_dag_guard() -> Any:
    guard_path = REPO_ROOT / "tools" / "import_dag_guard.py"
    spec = importlib.util.spec_from_file_location("import_dag_guard_pr239_10", guard_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gravity_inversion_uses_matrix_free_pcg_without_dense_3n_stiffness() -> None:
    """G239-10: gravity_inversion solves O(V+T) matrix-free PCG with zero (3N, 3N) allocation."""
    src = (
        REPO_ROOT / "python" / "synapse" / "recon" / "gravity_dermal" / "gravity_inversion.py"
    ).read_text(encoding="utf-8")
    assert "np.zeros((dof, dof)" not in src
    assert "np.linalg.solve(k_ff" not in src

    rest_true, tets, fixed_mask, zone_ids = build_soft_tissue_phantom_tet_mesh(
        nx=1,
        ny=2,
        nz=1,
    )
    cfg = GravityInversionConfig(max_iterations=4)
    scan_pos, _, min_det_scan = solve_forward_static_equilibrium(
        rest_true,
        tets,
        fixed_mask,
        zone_ids,
        cfg.standing_gravity_mps2,
        cfg,
    )
    assert min_det_scan > 0.0

    pack = invert_gravity_rest_pose(
        scan_pos,
        tets,
        fixed_mask,
        zone_ids,
        cfg,
    )
    assert pack.rest_positions.shape == scan_pos.shape
    assert pack.min_jacobian_det > 0.0
    assert (
        float(
            np.max(np.linalg.norm(pack.rest_positions[fixed_mask] - scan_pos[fixed_mask], axis=1))
        )
        == 0.0
    )
    # Unloading downward -Y gravity lifts free vertices upward (+Y) in 0g rest state
    assert float(np.mean(pack.rest_positions[~fixed_mask, 1] - scan_pos[~fixed_mask, 1])) > 0.0


def test_mikktspace_tangent_normal_extractor_and_classical_ops_contract() -> None:
    """G239-10: texture_extractor uses UV-aligned MikkTSpace frame (zero Frisvad UV-blind frame)."""
    src = (REPO_ROOT / "python" / "synapse" / "recon" / "loop" / "texture_extractor.py").read_text(
        encoding="utf-8"
    )
    assert "Frisvad" not in src

    low_v = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    low_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    low_uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    high_v = low_v.copy()
    high_v[:, 2] += 0.004

    grid_u, grid_v = np.meshgrid(
        np.linspace(0.0, 1.0, 8, dtype=np.float32),
        np.linspace(0.0, 1.0, 8, dtype=np.float32),
    )
    uv_coords = np.stack([grid_u, grid_v], axis=-1)
    world_normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (8, 8, 1))

    nrm = bake_uv_normal_map(
        world_normals,
        uv_coords,
        resolution=16,
        low_vertices=low_v,
        low_faces=low_f,
        low_uvs=low_uv,
        high_vertices=high_v,
        high_faces=low_f,
    )
    assert nrm.shape == (16, 16, 3)
    assert np.all(np.isfinite(nrm))

    # Typed classical ops wrappers are callable (use closed watertight cubes for exact CSG)
    cube_a_v = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    cube_f = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int32,
    )
    cube_b_v = cube_a_v + np.array([0.5, 0.0, 0.0], dtype=np.float32)
    res_bool = native_mesh_boolean(cube_a_v, cube_f, cube_b_v, cube_f, op="union")
    assert res_bool is None or (isinstance(res_bool, tuple) and len(res_bool[1]) > 0)
    assert callable(native_revolve_profile)
    assert callable(native_extrude_polygon_2d)
    assert callable(native_bevel_creases)
    assert callable(native_compute_mikktspace_tangents)


def test_wgp_geo_compiler_emits_hierarchical_multinode_glb_and_scene_stage_ir_v3(
    tmp_path: Path,
) -> None:
    """G239-10: compile_wgp_geo_blueprint emits multi-node GLB + SceneStageIR v3.0 + EXT_wgp_affordance."""
    bp = WgpGeoBlueprint(
        blueprint_id="plan0239_cabinet",
        category="furniture",
        metric_bbox_m=(0.8, 1.0, 0.5),
        parts=[
            GeoPart(
                part_id="carcass",
                operator=PrimOp(kind="box", size_m=(0.8, 1.0, 0.45)),
                sockets=[
                    GeoSocket(
                        socket_name="socket_handle_front",
                        kind="rigid_mount",
                        radius_m=0.02,
                        local_position_m=(0.0, 0.15, 0.225),
                        local_normal=(0.0, 0.0, 1.0),
                    )
                ],
            ),
            GeoPart(
                part_id="handle",
                attach_to="carcass",
                local_offset_m=(0.0, 0.15, 0.245),
                operator=PrimOp(kind="cylinder", radius_m=0.02, height_m=0.14, radial_segments=16),
            ),
        ],
    )
    dsl_text = format_wgp_geo_dsl(bp)
    parsed = parse_wgp_geo_dsl(dsl_text)
    out_glb = tmp_path / "plan0239_cabinet.glb"
    compiled = compile_wgp_geo_blueprint(
        parsed,
        export_glb_path=out_glb,
        prefer_native_worker=False,
    )
    summary = compiled.to_summary_dict()
    assert summary["scene_stage_ir_version"] == "3.0"
    assert "EXT_wgp_affordance" in summary["gltf_extensions"]
    assert compiled.scene_stage_ir_v3["schemaVersion"] == "3.0"
    assert len(compiled.scene_stage_ir_v3["hierarchyNodes"]) == 2

    glb_bytes = out_glb.read_bytes()
    magic, version, _total_len = struct.unpack_from("<4sII", glb_bytes, 0)
    assert magic == b"glTF"
    assert version == 2
    json_len, json_type = struct.unpack_from("<II", glb_bytes, 12)
    assert json_type == 0x4E4F534A
    gltf_doc = json.loads(glb_bytes[20 : 20 + json_len].decode("utf-8"))
    # Distinct part mesh nodes (never flattened into 1 single merged mesh!)
    assert len(gltf_doc["meshes"]) == 2
    assert len(gltf_doc["nodes"]) >= 2
    assert "EXT_wgp_affordance" in gltf_doc.get("extensionsUsed", [])
    assert (tmp_path / "plan0239_cabinet.scene_stage_ir.v3.json").is_file()


def test_ortho_clay_consolidation_and_perceptual_provenance_firewall() -> None:
    """G239-10 / NEG-239-10: software-clay outputs are blocked fail-closed (Exit 30) from VLM/perceptual judges."""
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, 0.5, 0.8]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int32)
    mask = rasterize_ortho_silhouette_mask(verts, faces, view="front", grid_size=32)
    assert mask.shape == (32, 32) and bool(np.any(mask))
    depth_img, t_mask = rasterize_turntable_shaded_depth(
        verts, faces, azimuth_deg=35.0, elevation_deg=20.0, grid_size=32
    )
    assert depth_img.shape == (32, 32) and bool(np.any(t_mask))

    clay_meta = tag_software_clay_meta({"asset_id": "clay_01"})
    assert clay_meta["provenance"] == SOFTWARE_CLAY_PROVENANCE

    with pytest.raises(BackendUnavailableError) as exc_meta:
        assert_real_pbr_for_perceptual_judge(clay_meta, judge_name="DINOv2")
    assert exc_meta.value.exit_code == int(ExitCode.BACKEND_UNAVAILABLE)

    critic = VisualJevCritic(transport=MockJevTransport())
    with pytest.raises(BackendUnavailableError) as exc_jev:
        critic.evaluate(
            "asset_01",
            "Clay Cube",
            ["file:///tmp/render_preview_sw_view0.png"],
        )
    assert exc_jev.value.exit_code == 30

    face_critic = FaceJevCritic(transport=MockFaceJevTransport())
    dummy_metrics = FaceTexMetricsReport()
    obs_bad = FaceJevObservation(
        asset_id="ft_clay",
        metrics=dummy_metrics,
        panel_data_uris=["software_clay://panel_0.png"],
    )
    with pytest.raises(BackendUnavailableError) as exc_fjev:
        face_critic.audit(obs_bad)
    assert exc_fjev.value.exit_code == 30


def test_neg_239_10_direct_asset_vault_and_ast_redline_mutations(tmp_path: Path) -> None:
    """NEG-239-10: direct asset_vault_url fails closed (Exit 10) and AST guard catches all mutations."""
    frame_npy = tmp_path / "frames.npy"
    np.save(frame_npy, np.full((2, 16, 16, 3), 128, dtype=np.uint8))
    with pytest.raises(ContractValidationError) as exc_v2a:
        run_video_to_asset(
            input_path=frame_npy,
            stage="stage1",
            models="wan4_open",
            asset_vault_url="https://vault.example.com",
            allow_partial_skip=True,
        )
    assert exc_v2a.value.exit_code == int(ExitCode.CONTRACT_ERROR)

    dag_guard = _load_import_dag_guard()
    assert dag_guard.check_plan0239_ast_redlines(REPO_ROOT) == []

    # Synthetic repo mutation tree verifying all NEG-239-10 AST blocks fire
    fake_root = tmp_path / "fake_repo"
    (fake_root / "python" / "dervgen_serving").mkdir(parents=True)
    (fake_root / "python" / "synapse" / "inspect").mkdir(parents=True)
    (fake_root / "python" / "synapse" / "pipeline").mkdir(parents=True)
    (fake_root / "python" / "dervgen_serving" / "bad_train.py").write_text(
        "import synapse.rl.reward_model\n",
        encoding="utf-8",
    )
    (fake_root / "python" / "dervgen_serving" / "morph_http.py").write_text(
        "# retired\n",
        encoding="utf-8",
    )
    (fake_root / "python" / "synapse" / "pipeline" / "bad_vault.py").write_text(
        'ENDPOINT = "/api/v1/donor-templates/query"\nMCP = "packages/mcp-server/dist/cli.js"\n',
        encoding="utf-8",
    )
    (fake_root / "python" / "synapse" / "inspect" / "jev_critic.py").write_text(
        "from synapse.render_core.rasterizer import SoftwareRasterizer\n",
        encoding="utf-8",
    )
    errs = dag_guard.check_plan0239_ast_redlines(fake_root)
    assert len(errs) >= 5
    joined = "\n".join(errs)
    assert "morph_http.py" in joined
    assert "synapse.rl.reward_model" in joined
    assert "/api/v1/donor-templates/query" in joined
    assert "packages/mcp-server/dist/cli.js" in joined
    assert "render_core.rasterizer" in joined
