# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit, geometry-fidelity & NEG-BP05 tests for PR-BP02 (512-layer SDF slice growth)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from synapse.cli import main_synapse as cli_main
from synapse.errors import ContractValidationError
from synapse.io.glb import parse_glb_chunks, read_glb_accessor
from synapse.io.png import encode_png_stdlib
from synapse.recon.blueprint import (
    SliceGrowthConfig,
    count_connected_components_2d,
    euclidean_distance_transform_2d,
    grow_part_from_blueprint,
    interpolate_sdf_stack_pchip,
)


def _render_contact_sheet_from_masks(
    masks_nhw: np.ndarray,
    *,
    grid: int = 4,
    cell_size: int = 64,
    inset: int = 6,
) -> bytes:
    """Render ``grid*grid`` boolean masks into a canonical Contact Sheet PNG (#404040 / #FFFFFF)."""
    total = grid * cell_size
    img = np.full((total, total, 3), 255, dtype=np.uint8)
    for k in range(1, grid):
        pos = k * cell_size
        img[pos - 2 : pos + 2, :] = (204, 204, 204)
        img[:, pos - 2 : pos + 2] = (204, 204, 204)

    inner = cell_size - 2 * inset
    for idx in range(grid * grid):
        r = idx // grid
        c = idx % grid
        m = masks_nhw[idx]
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
        resized = m[np.ix_(ys, xs)]
        y0 = r * cell_size + inset
        x0 = c * cell_size + inset
        patch = img[y0 : y0 + inner, x0 : x0 + inner]
        patch[resized] = (64, 64, 64)
    return encode_png_stdlib(img)


def test_exact_2d_edt_and_pchip_monotonicity() -> None:
    mask = np.ones((21, 21), dtype=bool)
    mask[10, 10] = False  # Single zero point at center
    edt = euclidean_distance_transform_2d(mask)
    assert abs(float(edt[10, 10]) - 0.0) < 1e-6
    assert abs(float(edt[10, 14]) - 4.0) < 1e-5
    assert abs(float(edt[13, 14]) - 5.0) < 1e-5  # 3-4-5 right triangle

    # Step function along t: PCHIP must NEVER overshoot [0, 1]
    t_src = np.linspace(0.0, 1.0, 8, dtype=np.float32)
    sdf_src = np.zeros((8, 4, 4), dtype=np.float32)
    sdf_src[4:, :, :] = 1.0
    t_dst = np.linspace(0.0, 1.0, 512, dtype=np.float32)
    interp = interpolate_sdf_stack_pchip(t_src, sdf_src, t_dst)
    assert interp.shape == (512, 4, 4)
    assert float(np.min(interp)) >= -1e-6
    assert float(np.max(interp)) <= 1.0 + 1e-6
    # Strictly non-decreasing along t
    diffs = np.diff(interp[:, 0, 0])
    assert bool(np.all(diffs >= -1e-6))


def test_single_axis_512_hollow_mug_growth_preserves_cavity(tmp_path: Path) -> None:
    part_dir = tmp_path / "hollow_mug"
    part_dir.mkdir()
    res = 52
    yy, xx = np.mgrid[0:res, 0:res]
    cy = (res - 1) / 2.0
    cx = (res - 1) / 2.0
    r_grid = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    masks = np.zeros((16, res, res), dtype=bool)
    for idx in range(16):
        if idx < 3:
            # Solid ceramic mug bottom
            masks[idx] = r_grid <= 17.0
        else:
            # Hollow upper wall (outer radius 17, inner hollow cavity radius 10)
            masks[idx] = (r_grid <= 17.0) & (r_grid >= 10.0)

    (part_dir / "slices_y_4x4.png").write_bytes(_render_contact_sheet_from_masks(masks))
    manifest = {
        "schema_version": "wireframe_blueprint_pack.v1",
        "part_id": "bp01_hollow_mug",
        "domain_category": "generic_rigid",
        "topology_policy": "strict",
        "growth_engine": "slice_sdf_512",
        "local_axis": "Y",
        "metric_bbox_m": [0.10, 0.10, 0.10],
        "slice_sheets": [
            {
                "relpath": "slices_y_4x4.png",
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

    result = grow_part_from_blueprint(
        part_dir,
        config=SliceGrowthConfig(target_layers=512, lateral_resolution=48, mode="single"),
    )
    assert result.mode_used == "single"
    assert result.target_layers == 512
    assert result.is_manifold is True
    assert result.is_watertight is True
    assert len(result.vertices) > 500
    assert result.mean_slice_section_iou >= 0.88

    # Verify center of upper mug is hollow air (SDF > 0) while base center is solid (SDF < 0)
    nx, ny, nz = result.sdf_volume.shape
    assert float(result.sdf_volume[nx // 2, int(ny * 0.65), nz // 2]) > 0.0
    assert float(result.sdf_volume[nx // 2, int(ny * 0.10), nz // 2]) < 0.0


def test_triplanar_512_five_finger_hand_zero_finger_merging(tmp_path: Path) -> None:
    """Synthesize palm + 5 separated fingers across X/Y/Z sheets and verify 5 distinct components."""
    part_dir = tmp_path / "hand_5f"
    part_dir.mkdir()

    # Ground-truth synthetic 3D occupancy volume (X=width, Y=length wrist->tip, Z=thickness)
    g = 64
    xs = np.linspace(0.0, 1.0, g)
    ys = np.linspace(0.0, 1.0, g)
    zs = np.linspace(0.0, 1.0, g)
    xg, yg, zg = np.meshgrid(xs, ys, zs, indexing="ij")

    palm = (xg >= 0.12) & (xg <= 0.88) & (yg >= 0.08) & (yg <= 0.44) & (zg >= 0.36) & (zg <= 0.64)
    fingers = np.zeros_like(palm)
    for fx in (0.16, 0.33, 0.50, 0.67, 0.84):
        finger = ((xg - fx) ** 2 + (zg - 0.50) ** 2 <= 0.048**2) & (yg >= 0.40) & (yg <= 0.90)
        fingers |= finger
    gt_occ = palm | fingers  # (X, Y, Z)

    t_vals = np.linspace(0.03, 0.97, 16)
    masks_y = np.zeros((16, g, g), dtype=bool)
    masks_x = np.zeros((16, g, g), dtype=bool)
    masks_z = np.zeros((16, g, g), dtype=bool)
    for idx, t in enumerate(t_vals):
        k = int(np.clip(round(float(t) * (g - 1)), 0, g - 1))
        # Match canonical orientation from _stack_to_canonical_xyz_volume
        masks_y[idx] = gt_occ[:, k, :].T[::-1, :]  # (Z flipped, X)
        masks_x[idx] = gt_occ[k, :, :][::-1, :]  # (Y flipped, Z)
        masks_z[idx] = gt_occ[:, :, k].T[::-1, :]  # (Y flipped, X)

    (part_dir / "slices_x.png").write_bytes(_render_contact_sheet_from_masks(masks_x, cell_size=76))
    (part_dir / "slices_y.png").write_bytes(_render_contact_sheet_from_masks(masks_y, cell_size=76))
    (part_dir / "slices_z.png").write_bytes(_render_contact_sheet_from_masks(masks_z, cell_size=76))

    manifest = {
        "schema_version": "wireframe_blueprint_pack.v1",
        "part_id": "bp05_hand_l",
        "domain_category": "hand_detail",
        "topology_policy": "strict",
        "growth_engine": "slice_triplanar_512",
        "local_axis": "Y",
        "metric_bbox_m": [0.10, 0.20, 0.04],
        "slice_sheets": [
            {
                "relpath": "slices_x.png",
                "axis": "X",
                "grid_rows": 4,
                "grid_cols": 4,
                "divider_px": 4,
                "cell_margin_px": 6,
            },
            {
                "relpath": "slices_y.png",
                "axis": "Y",
                "grid_rows": 4,
                "grid_cols": 4,
                "divider_px": 4,
                "cell_margin_px": 6,
            },
            {
                "relpath": "slices_z.png",
                "axis": "Z",
                "grid_rows": 4,
                "grid_cols": 4,
                "divider_px": 4,
                "cell_margin_px": 6,
            },
        ],
        "provenance": {"source": "nano_banana_3_web", "training_allowed": False},
    }
    (part_dir / "part_manifest.v1.json").write_text(json.dumps(manifest), encoding="utf-8")

    result = grow_part_from_blueprint(
        part_dir,
        config=SliceGrowthConfig(
            target_layers=512, lateral_resolution=64, mode="triplanar", smooth_passes=0
        ),
    )
    assert result.mode_used == "triplanar"
    assert result.is_manifold is True
    assert result.is_watertight is True
    assert result.mean_slice_section_iou >= 0.80

    # Cross-section at mid-finger height (t ~ 0.68) must have EXACTLY 5 separated finger islands!
    y_finger = round(0.68 * (result.sdf_volume.shape[1] - 1))
    finger_slice = result.sdf_volume[:, y_finger, :] < 0.0
    num_fingers = count_connected_components_2d(finger_slice, min_pixels=3)
    assert num_fingers == 5, f"Expected 5 separated fingers, got {num_fingers}"


def test_neg_bp05_open_boundary_ring_preserved_on_isolated_arm(tmp_path: Path) -> None:
    part_dir = tmp_path / "arm_open"
    part_dir.mkdir()
    res = 48
    yy, xx = np.mgrid[0:res, 0:res]
    r_grid = np.sqrt((yy - (res - 1) / 2.0) ** 2 + (xx - (res - 1) / 2.0) ** 2)
    masks = np.broadcast_to((r_grid <= 14.0)[None, :, :], (16, res, res)).copy()
    (part_dir / "slices_y.png").write_bytes(_render_contact_sheet_from_masks(masks))

    manifest = {
        "schema_version": "wireframe_blueprint_pack.v1",
        "part_id": "bp04_arm_l",
        "domain_category": "limb_organic",
        "topology_policy": "open_surface_allowed",
        "growth_engine": "slice_sdf_512",
        "local_axis": "Y",
        "metric_bbox_m": [0.12, 0.65, 0.12],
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
        "sockets": [
            {
                "socket_name": "socket_shoulder_l",
                "kind": "open_boundary_ring",
                "axis": "Y",
                "ring_vertex_count": 24,
                "local_position": [0.0, -0.32, 0.0],
                "local_normal": [0.0, -1.0, 0.0],
            },
            {
                "socket_name": "socket_wrist_l",
                "kind": "open_boundary_ring",
                "axis": "Y",
                "ring_vertex_count": 16,
                "local_position": [0.0, 0.32, 0.0],
                "local_normal": [0.0, 1.0, 0.0],
            },
        ],
        "provenance": {"source": "nano_banana_3_web", "training_allowed": False},
    }
    (part_dir / "part_manifest.v1.json").write_text(json.dumps(manifest), encoding="utf-8")

    result = grow_part_from_blueprint(
        part_dir,
        config=SliceGrowthConfig(target_layers=512, lateral_resolution=40, mode="single"),
    )
    assert result.is_manifold is True
    assert result.is_watertight is False
    assert len(result.open_boundary_loops) == 2


def test_cli_grow_part_exports_valid_glb_obj_volume_and_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    part_dir = tmp_path / "cli_mug"
    part_dir.mkdir()
    res = 40
    yy, xx = np.mgrid[0:res, 0:res]
    r_grid = np.sqrt((yy - (res - 1) / 2.0) ** 2 + (xx - (res - 1) / 2.0) ** 2)
    masks = np.broadcast_to((r_grid <= 12.0)[None, :, :], (16, res, res)).copy()
    (part_dir / "slices_y.png").write_bytes(_render_contact_sheet_from_masks(masks))
    manifest = {
        "schema_version": "wireframe_blueprint_pack.v1",
        "part_id": "cli_cyl",
        "domain_category": "generic_rigid",
        "topology_policy": "strict",
        "growth_engine": "slice_sdf_512",
        "local_axis": "Y",
        "metric_bbox_m": [0.10, 0.15, 0.10],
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

    out_dir = tmp_path / "out_growth"
    rc = cli_main(
        [
            "recon",
            "blueprint",
            "grow-part",
            str(part_dir),
            "--layers",
            "512",
            "--grid-res",
            "36",
            "--save-volume",
            "-o",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["target_layers"] == 512
    assert payload["is_manifold"] is True
    assert payload["is_watertight"] is True
    assert payload["vertex_count"] > 100

    # Read back GLB & verify valid glTF 2.0 buffers (anti-silent-failure verification)
    glb_path = Path(payload["mesh_glb_path"])
    assert glb_path.is_file()
    doc, bin_buf = parse_glb_chunks(glb_path)
    pos = read_glb_accessor(bin_buf, doc["bufferViews"], doc["accessors"][0])
    assert pos.shape == (payload["vertex_count"], 3)
    assert bool(np.all(np.isfinite(pos)))
    assert Path(payload["mesh_obj_path"]).is_file()
    assert Path(payload["report_json_path"]).is_file()
    vol_path = Path(payload["volume_npz_path"])
    assert vol_path.is_file()
    with np.load(vol_path, allow_pickle=False) as zf:
        assert int(zf["target_layers"]) == 512
        assert zf["sdf_volume"].ndim == 3


def test_triplanar_mode_rejects_single_axis_pack(tmp_path: Path) -> None:
    part_dir = tmp_path / "single_only"
    part_dir.mkdir()
    masks = np.ones((16, 24, 24), dtype=bool)
    (part_dir / "slices_y.png").write_bytes(_render_contact_sheet_from_masks(masks))
    manifest = {
        "schema_version": "wireframe_blueprint_pack.v1",
        "part_id": "one_axis",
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
    with pytest.raises(ContractValidationError, match="triplanar"):
        grow_part_from_blueprint(part_dir, config=SliceGrowthConfig(mode="triplanar"))
