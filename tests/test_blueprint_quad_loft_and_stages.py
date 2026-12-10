# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit & integration tests for PR-BP03 (QuadLoft pure-quad lofting & blueprint pipeline stages)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from synapse.cli import main_synapse as cli_main
from synapse.io.glb import parse_glb_chunks, read_glb_accessor
from synapse.io.png import encode_png_stdlib
from synapse.recon.blueprint import (
    QuadLoftConfig,
    extract_outer_contour_2d,
    loft_part_from_blueprint,
)
from synapse.recon.postprocess_pipeline import POSTPROCESS_REGISTRY, run_postprocess_chain
from synapse.recon.preprocess import PREPROCESS_REGISTRY, ReconStageContext, run_preprocess_chain


def _render_sheet(
    masks: np.ndarray, *, grid: int = 4, cell_size: int = 64, inset: int = 6
) -> bytes:
    total = grid * cell_size
    img = np.full((total, total, 3), 255, dtype=np.uint8)
    for k in range(1, grid):
        pos = k * cell_size
        img[pos - 2 : pos + 2, :] = (204, 204, 204)
        img[:, pos - 2 : pos + 2] = (204, 204, 204)
    inner = cell_size - 2 * inset
    for idx in range(grid * grid):
        r, c = idx // grid, idx % grid
        m = masks[idx]
        ys = np.clip(
            np.floor((np.arange(inner) + 0.5) * m.shape[0] / inner).astype(np.int64),
            0,
            m.shape[0] - 1,
        )
        xs = np.clip(
            np.floor((np.arange(inner) + 0.5) * m.shape[1] / inner).astype(np.int64),
            0,
            m.shape[1] - 1,
        )
        y0, x0 = r * cell_size + inset, c * cell_size + inset
        img[y0 : y0 + inner, x0 : x0 + inner][m[np.ix_(ys, xs)]] = (64, 64, 64)
    return encode_png_stdlib(img)


def test_extract_outer_contour_2d_uniform_arc_length_and_ccw() -> None:
    res = 64
    yy, xx = np.mgrid[0:res, 0:res]
    cy, cx = (res - 1) / 2.0, (res - 1) / 2.0
    # Elliptical cross-section
    mask = ((xx - cx) / 22.0) ** 2 + ((yy - cy) / 14.0) ** 2 <= 1.0
    ring = extract_outer_contour_2d(mask, num_samples=24)
    assert ring.shape == (24, 2)
    # Verify CCW winding (positive shoelace area)
    shifted = np.roll(ring, -1, axis=0)
    area2 = float(np.sum(ring[:, 0] * shifted[:, 1] - shifted[:, 0] * ring[:, 1]))
    assert area2 > 0.0
    # Verify nearly uniform segment spacing along perimeter
    seg_lens = np.linalg.norm(shifted - ring, axis=1)
    assert float(np.std(seg_lens) / np.mean(seg_lens)) < 0.15


def test_quad_loft_tapered_arm_pure_quad_and_exact_open_socket_rings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Simulate BP04_human_arm_quadloft: shoulder->elbow->wrist taper with 24-vertex open rings."""
    part_dir = tmp_path / "arm_quad"
    part_dir.mkdir()
    res = 52
    yy, xx = np.mgrid[0:res, 0:res]
    cy, cx = (res - 1) / 2.0, (res - 1) / 2.0
    r_grid = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    masks = np.zeros((16, res, res), dtype=bool)
    for idx in range(16):
        t = idx / 15.0
        # Smooth anatomical taper from shoulder radius 18px down to wrist radius 10px
        rad = 18.0 * (1.0 - t) + 10.0 * t
        masks[idx] = r_grid <= rad

    (part_dir / "slices_limb.png").write_bytes(_render_sheet(masks))
    manifest = {
        "schema_version": "wireframe_blueprint_pack.v1",
        "part_id": "bp04_arm_l",
        "domain_category": "limb_organic",
        "topology_policy": "open_surface_allowed",
        "growth_engine": "quad_loft",
        "local_axis": "X",
        "metric_bbox_m": [0.65, 0.12, 0.12],
        "slice_sheets": [
            {
                "relpath": "slices_limb.png",
                "axis": "X",
                "grid_rows": 4,
                "grid_cols": 4,
                "divider_px": 4,
                "cell_margin_px": 6,
            }
        ],
        "sockets": [
            {
                "socket_name": "socket_shoulder_l",
                "kind": "open_boundary_ring",
                "axis": "X",
                "ring_vertex_count": 24,
                "local_position": [-0.32, 0.0, 0.0],
                "local_normal": [-1.0, 0.0, 0.0],
            },
            {
                "socket_name": "socket_wrist_l",
                "kind": "open_boundary_ring",
                "axis": "X",
                "ring_vertex_count": 24,
                "local_position": [0.32, 0.0, 0.0],
                "local_normal": [1.0, 0.0, 0.0],
            },
        ],
        "provenance": {"source": "nano_banana_3_web", "training_allowed": False},
    }
    (part_dir / "part_manifest.v1.json").write_text(json.dumps(manifest), encoding="utf-8")

    # 1. Direct SDK call
    loft_res = loft_part_from_blueprint(
        part_dir,
        config=QuadLoftConfig(ring_vertex_count=24, num_rings=28, cap_start=False, cap_end=False),
    )
    assert loft_res.quad_ratio == 1.0
    assert loft_res.is_manifold is True
    assert loft_res.is_watertight is False
    assert len(loft_res.start_ring_indices) == 24
    assert len(loft_res.end_ring_indices) == 24
    assert len(loft_res.open_boundary_loops) == 2
    assert loft_res.quad_faces.shape == (27 * 24, 4)

    # 2. CLI auto-dispatch to quad_loft because manifest.growth_engine == "quad_loft"
    out_dir = tmp_path / "arm_out"
    rc = cli_main(
        [
            "recon",
            "blueprint",
            "grow-part",
            str(part_dir),
            "--ring-vertices",
            "24",
            "--num-rings",
            "20",
            "-o",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode_used"] == "quad_loft"
    assert payload["quad_ratio"] == 1.0
    assert payload["open_boundary_loop_count"] == 2

    obj_text = Path(payload["mesh_obj_path"]).read_text(encoding="utf-8")
    quad_face_lines = [ln for ln in obj_text.splitlines() if ln.startswith("f ")]
    assert len(quad_face_lines) == 19 * 24
    assert len(quad_face_lines[0].split()) == 5  # 'f v1/vt1 v2/vt2 v3/vt3 v4/vt4'

    doc, bin_buf = parse_glb_chunks(Path(payload["mesh_glb_path"]))
    pos = read_glb_accessor(bin_buf, doc["bufferViews"], doc["accessors"][0])
    assert pos.shape == (20 * 24, 3)


def test_blueprint_pre_and_post_stages_carve_false_cavity_and_clamp_silhouette(
    tmp_path: Path,
) -> None:
    assert "blueprint_ortho_calibrate" in PREPROCESS_REGISTRY
    assert "blueprint_slice_sdf_carve" in POSTPROCESS_REGISTRY
    assert "blueprint_silhouette_refine" in POSTPROCESS_REGISTRY

    # Build a hollow ring blueprint pack
    part_dir = tmp_path / "hollow_ring"
    part_dir.mkdir()
    res = 48
    yy, xx = np.mgrid[0:res, 0:res]
    r_grid = np.sqrt((yy - (res - 1) / 2.0) ** 2 + (xx - (res - 1) / 2.0) ** 2)
    ring_mask = (r_grid <= 16.0) & (r_grid >= 9.0)
    masks = np.broadcast_to(ring_mask[None, :, :], (16, res, res)).copy()
    (part_dir / "slices_y.png").write_bytes(_render_sheet(masks))
    manifest = {
        "schema_version": "wireframe_blueprint_pack.v1",
        "part_id": "ring_pipe",
        "metric_bbox_m": [0.10, 0.10, 0.10],
        "slice_sheets": [
            {
                "relpath": "slices_y.png",
                "axis": "Y",
                "grid_rows": 4,
                "grid_cols": 4,
                "divider_px": 4,
                "cell_margin_px": 6,
            }
        ],
        "provenance": {"source": "nano_banana_3_web", "training_allowed": False},
    }
    (part_dir / "part_manifest.v1.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Mesh with:
    # - Face 0: valid wall triangle inside ring radius [0.019m, 0.033m] (r ~ 0.026m)
    # - Face 1: false solid triangle sitting deep inside the hollow air center (r ~ 0)
    # Plus an out-of-bbox stray vertex on Face 2 to verify silhouette clamping
    verts = np.array(
        [
            [0.024, 0.05, -0.002],
            [0.028, 0.05, 0.002],
            [0.025, 0.058, 0.000],  # valid wall triangle (all inside solid ring)
            [-0.002, 0.05, -0.002],  # deep inside hollow air cavity
            [0.002, 0.05, -0.002],
            [0.000, 0.05, 0.002],
            [0.026, 0.04, 0.000],
            [0.026, 0.06, 0.000],
            [0.090, 0.05, 0.000],  # protrudes beyond +0.05m half-bbox
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=np.int32)

    ctx = ReconStageContext(
        asset_id="ring_pipe",
        views_rgba=[],
        camera_rig={},
        mesh_vertices=verts,
        mesh_faces=faces,
        blueprint_pack_path=part_dir,
    )
    after_pre = run_preprocess_chain(ctx, ["blueprint_ortho_calibrate"])
    assert after_pre.blueprint_sdf_volume is not None
    assert after_pre.stage_metadata["blueprint_ortho_calibrate"]["skipped"] is False

    after_post = run_postprocess_chain(
        after_pre,
        [
            {"id": "blueprint_silhouette_refine", "params": {"blend_alpha": 0.75}},
            {"id": "blueprint_slice_sdf_carve", "params": {"carve_margin_m": 0.008}},
        ],
    )
    assert after_post.stage_metadata["blueprint_silhouette_refine"]["clamped_vertex_count"] == 1
    # Hollow center face is carved while valid solid-ring face survives
    assert after_post.stage_metadata["blueprint_slice_sdf_carve"]["carved_face_count"] >= 1
    assert after_post.mesh_faces is not None
    assert len(after_post.mesh_faces) >= 1
    assert after_post.mesh_vertices is not None
    assert float(np.max(after_post.mesh_vertices[:, 0])) < 0.07
