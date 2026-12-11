# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit & NEG-BP04 tests for PR-BP04 (2D->3D semantic guide projection & retopo bridge)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from synapse.bridge.aether_geo_worker_client import AetherGeoWorkerClient
from synapse.cli import main_synapse as cli_main
from synapse.errors import NotImplementedStageError
from synapse.io.png import encode_png_stdlib
from synapse.recon.blueprint import (
    GuideProjectionConfig,
    export_triangle_mesh_glb,
    project_blueprint_guides_onto_mesh,
    raycast_ortho_points_onto_mesh,
    retopologize_with_guides,
    skeletonize_binary_2d,
    trace_skeleton_polylines,
)
from synapse.recon.geometry.topology import compute_normals


def _make_unit_box_mesh(
    sx: float = 0.20, sy: float = 0.20, sz: float = 0.20
) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned box centered at X=0, Z=0, Y in [0, sy]."""
    hx, hz = sx * 0.5, sz * 0.5
    verts = np.array(
        [
            [-hx, 0.0, -hz],
            [hx, 0.0, -hz],
            [hx, sy, -hz],
            [-hx, sy, -hz],
            [-hx, 0.0, hz],
            [hx, 0.0, hz],
            [hx, sy, hz],
            [-hx, sy, hz],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [4, 5, 6],
            [4, 6, 7],  # +Z front
            [1, 0, 3],
            [1, 3, 2],  # -Z back
            [0, 4, 7],
            [0, 7, 3],  # -X left
            [5, 1, 2],
            [5, 2, 6],  # +X right
            [3, 7, 6],
            [3, 6, 2],  # +Y top
            [0, 1, 5],
            [0, 5, 4],  # -Y bottom
        ],
        dtype=np.int32,
    )
    return verts, faces


def test_skeletonize_and_trace_closed_loop_and_open_chain() -> None:
    mask = np.zeros((64, 64), dtype=bool)
    # Thick horizontal red-like open bar (5px tall -> thins to 1px chain)
    mask[10:15, 10:54] = True
    # Thick closed square ring (outer 30..54, inner hollow 36..48 -> thins to closed loop)
    mask[30:54, 18:46] = True
    mask[35:49, 23:41] = False

    skel = skeletonize_binary_2d(mask)
    assert int(np.sum(skel)) < int(np.sum(mask)) // 2
    polylines = trace_skeleton_polylines(skel, min_points=5, simplify_eps_px=1.0)
    assert len(polylines) >= 2
    assert any(is_closed for _, is_closed in polylines)
    assert any(not is_closed for _, is_closed in polylines)


def test_raycast_ortho_hits_front_face_and_rejects_grazing_side() -> None:
    verts, faces = _make_unit_box_mesh(0.20, 0.20, 0.20)
    pts_uv = np.array([[0.0, 0.0], [-0.25, 0.25], [0.25, -0.25]], dtype=np.float64)
    hits, mask = raycast_ortho_points_onto_mesh(
        pts_uv,
        view_id="front",
        vertices=verts,
        faces=faces,
        min_cos_incidence=0.25,
    )
    assert bool(np.all(mask))
    # Front rays travel -Z so they must hit the +Z front plane at z = +0.10
    assert np.allclose(hits[:, 2], 0.10, atol=1e-5)
    assert np.allclose(hits[0], [0.0, 0.10, 0.10], atol=1e-5)


def test_project_guides_cli_and_retopo_bridge_dual_track(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    part_dir = tmp_path / "box_guides"
    part_dir.mkdir()

    # Build 4-color semantic guide PNG on a 128x128 canvas
    img = np.full((128, 128, 3), 255, dtype=np.uint8)
    # Black silhouette border
    img[16:18, 16:112] = (0, 0, 0)
    img[110:112, 16:112] = (0, 0, 0)
    img[16:112, 16:18] = (0, 0, 0)
    img[16:112, 110:112] = (0, 0, 0)
    # Red sharp crease horizontal bar across front face
    img[36:40, 26:102] = (255, 0, 0)
    # Blue closed edge loop ring in center
    img[56:88, 44:84] = (0, 102, 255)
    img[61:83, 49:79] = (255, 255, 255)
    # Green vertical symmetry seam
    img[22:106, 63:66] = (0, 184, 76)
    (part_dir / "guides_front.png").write_bytes(encode_png_stdlib(img))

    manifest = {
        "schema_version": "wireframe_blueprint_pack.v1",
        "part_id": "box_part",
        "calibration_frame": {"present": False},
        "guides": [{"view_id": "front", "relpath": "guides_front.png"}],
        "provenance": {"source": "nano_banana_3_web", "training_allowed": False},
    }
    (part_dir / "part_manifest.v1.json").write_text(json.dumps(manifest), encoding="utf-8")

    verts, faces = _make_unit_box_mesh(0.20, 0.20, 0.20)
    normals = compute_normals(verts, faces).astype(np.float32)
    glb_path = export_triangle_mesh_glb(tmp_path / "box.glb", verts, faces, normals, name="box")

    out_dir = tmp_path / "guides_out"
    rc = cli_main(
        [
            "recon",
            "blueprint",
            "project-guides",
            str(part_dir),
            "--mesh",
            str(glb_path),
            "-o",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["total_curves"] >= 3
    assert payload["curve_count_by_channel"]["sharp_crease"] >= 1
    assert payload["curve_count_by_channel"]["edge_loop"] >= 1
    assert payload["curve_count_by_channel"]["uv_seam"] >= 1
    assert payload["mean_surface_distance_mm"] <= 1.5
    assert Path(payload["guides_json_path"]).is_file()
    assert Path(payload["guides_obj_path"]).is_file()

    # Verify NEG-BP04 fail-closed on missing native worker when strict_native=True
    proj_res = project_blueprint_guides_onto_mesh(part_dir, (verts, faces))
    missing_client = AetherGeoWorkerClient(worker_bin="/nonexistent/aether_geo_worker")
    with pytest.raises(NotImplementedStageError) as exc_info:
        retopologize_with_guides(
            verts,
            faces,
            proj_res.bundle,
            strict_native=True,
            worker_client=missing_client,
        )
    assert exc_info.value.exit_code == 50

    # Verify Python oracle track returns aligned quad mesh & finite diagnostics
    oracle = retopologize_with_guides(verts, faces, proj_res.bundle, strict_native=False)
    assert oracle.backend == "python_oracle"
    assert len(oracle.faces) > 0
    assert oracle.edge_flow_alignment_deg <= 45.0


def test_read_fmesh_bin_decodes_quad_and_mixed_face_counts(tmp_path: Path) -> None:
    """Verify .fmesh.bin v2 kFaceCounts (semantic_id=13) decodes pure quads and mixed polygons."""
    import struct

    from synapse.bridge.aether_geo_worker_client import (
        FMESH_MAGIC,
        FMESH_VERSION,
        read_fmesh_bin,
    )

    def _build_poly_fmesh(path: Path, verts: np.ndarray, idx: np.ndarray, fc: np.ndarray) -> None:
        v_bytes = np.ascontiguousarray(verts, dtype=np.float32).tobytes()
        i_bytes = np.ascontiguousarray(idx, dtype=np.uint32).tobytes()
        c_bytes = np.ascontiguousarray(fc, dtype=np.uint32).tobytes()
        streams = [(1, 3, 0, v_bytes), (8, 1, 2, i_bytes), (13, 1, 2, c_bytes)]
        header = struct.pack(
            "<IHHIIII3f3f16s",
            FMESH_MAGIC,
            FMESH_VERSION,
            0,
            len(verts),
            len(idx),
            1,
            len(streams),
            0.0,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
            b"\x00" * 16,
        )
        data_off = ((64 + len(streams) * 16) + 15) & ~15
        pre_pad = data_off - (64 + len(streams) * 16)
        descs = bytearray()
        payload = bytearray()
        cur = data_off
        for sem, comp_c, comp_t, raw in streams:
            descs.extend(struct.pack("<HHIII", sem, comp_c, comp_t, cur, len(raw)))
            payload.extend(raw)
            nxt = (cur + len(raw) + 15) & ~15
            payload.extend(b"\x00" * (nxt - (cur + len(raw))))
            cur = nxt
        path.write_bytes(header + bytes(descs) + (b"\x00" * pre_pad) + bytes(payload))

    verts = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0]],
        dtype=np.float32,
    )
    quad_path = tmp_path / "quad.fmesh.bin"
    _build_poly_fmesh(quad_path, verts[:4], np.array([0, 1, 2, 3], dtype=np.uint32), np.array([4]))
    quad_mesh = read_fmesh_bin(quad_path)
    assert quad_mesh.faces.shape == (1, 4)
    assert quad_mesh.face_counts is not None and list(quad_mesh.face_counts) == [4]

    mixed_path = tmp_path / "mixed.fmesh.bin"
    _build_poly_fmesh(
        mixed_path,
        verts,
        np.array([0, 1, 2, 3, 1, 4, 2], dtype=np.uint32),
        np.array([4, 3]),
    )
    mixed_mesh = read_fmesh_bin(mixed_path)
    assert mixed_mesh.faces.shape == (3, 3)  # quad -> 2 tris + 1 tri
    assert mixed_mesh.face_counts is not None and list(mixed_mesh.face_counts) == [4, 3]


def test_quadriflow_stages_guides_inside_worker_sandbox(tmp_path: Path) -> None:
    """Ensure AetherGeoWorkerClient stages guideCurvesPath beside input.fmesh.bin."""
    import stat
    import sys

    from synapse.bridge.aether_geo_worker_client import AetherGeoWorkerClient

    guides_dir = tmp_path / "external_guides"
    guides_dir.mkdir()
    guides_file = guides_dir / "part_guides.v1.json"
    guides_file.write_text('{"schema_version":"blueprint_guides.v1","curves":[]}', encoding="utf-8")

    fake_worker = tmp_path / "fake_aether_geo_worker.py"
    fake_worker.write_text(
        f"#!{sys.executable}\n"
        "import json, shutil, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "in_p = Path(args[args.index('--input') + 1])\n"
        "out_p = Path(args[args.index('--output') + 1])\n"
        "params = json.loads(args[args.index('--params') + 1])\n"
        "gp = Path(params['guideCurvesPath'])\n"
        "if gp.parent.resolve() != in_p.parent.resolve() or not gp.is_file():\n"
        "    sys.stderr.write(f'guide_curves_path escapes sandbox: {gp}\\n')\n"
        "    sys.exit(4)\n"
        "shutil.copyfile(in_p, out_p)\n",
        encoding="utf-8",
    )
    fake_worker.chmod(fake_worker.stat().st_mode | stat.S_IEXEC)

    client = AetherGeoWorkerClient(worker_bin=fake_worker)
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    out = client.quadriflow(verts, faces, target_faces=4, guide_curves_path=guides_file)
    assert out.faces.shape == (1, 3)


def test_project_guides_rgba_transparent_bg_composited_over_white(tmp_path: Path) -> None:
    """P1-3 fix: RGBA guide PNG with (0,0,0,0) transparent bg is composited over #FFFFFF, not black wire."""
    part_dir = tmp_path / "rgba_guides"
    part_dir.mkdir()

    # Transparent background has RGB=(0,0,0), Alpha=0 (would become solid black without compositing!)
    rgba = np.zeros((128, 128, 4), dtype=np.uint8)
    # Opaque red sharp crease + blue edge loop only
    rgba[36:40, 26:102] = (255, 0, 0, 255)
    rgba[56:88, 44:84] = (0, 102, 255, 255)
    rgba[61:83, 49:79] = (0, 0, 0, 0)  # transparent hole inside blue loop
    (part_dir / "guides_front.png").write_bytes(encode_png_stdlib(rgba))

    manifest = {
        "schema_version": "wireframe_blueprint_pack.v1",
        "part_id": "rgba_box",
        "calibration_frame": {"present": False},
        "guides": [{"view_id": "front", "relpath": "guides_front.png"}],
        "provenance": {"source": "nano_banana_3_web", "training_allowed": False},
    }
    (part_dir / "part_manifest.v1.json").write_text(json.dumps(manifest), encoding="utf-8")

    verts, faces = _make_unit_box_mesh(0.20, 0.20, 0.20)
    proj = project_blueprint_guides_onto_mesh(
        part_dir,
        (verts, faces),
        config=GuideProjectionConfig(include_base_wire=True),
    )
    assert proj.curve_count_by_channel["sharp_crease"] >= 1
    assert proj.curve_count_by_channel["edge_loop"] >= 1
    # Transparent (0,0,0,0) background MUST NOT generate any phantom base_wire curves
    assert proj.curve_count_by_channel["base_wire"] == 0
