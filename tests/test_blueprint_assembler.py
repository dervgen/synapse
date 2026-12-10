# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit & end-to-end tests for PR-BP06 (4 assembly connectors, hair push-out, CLI & JobBundle)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from synapse.cli import main_synapse as cli_main
from synapse.io.glb import parse_glb_chunks, read_glb_accessor
from synapse.io.png import encode_png_stdlib
from synapse.pipeline.bundle_worker import BundleManifest, JobBundleWorker, get_registered_stages
from synapse.recon.blueprint import (
    AssembledPartMesh,
    SocketPose,
    assemble_scalp_hair,
    assemble_sdf_smooth_union,
    assemble_seam_loop_bridge,
    clone_mirror_part,
    extract_open_boundary_loops,
)
from synapse.recon.geometry.topology import compute_normals, validate_recon_mesh_manifold


def _make_open_cylinder(
    *,
    radius: float = 0.05,
    height: float = 0.20,
    n_seg: int = 16,
    cap_bottom: bool = True,
    cap_top: bool = False,
) -> AssembledPartMesh:
    """Build a clean 2-manifold vertical cylinder (optionally open at top/bottom)."""
    angles = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    v_bot = np.stack([radius * np.cos(angles), np.zeros(n_seg), radius * np.sin(angles)], axis=1)
    v_top = np.stack(
        [radius * np.cos(angles), np.full(n_seg, height), radius * np.sin(angles)], axis=1
    )
    verts_list = [v_bot, v_top]
    tris: list[tuple[int, int, int]] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        # Outward CCW winding when viewed from outside (+radial)
        tris.append((i, i + n_seg, j + n_seg))
        tris.append((i, j + n_seg, j))

    if cap_bottom:
        c_idx = 2 * n_seg
        verts_list.append(np.array([[0.0, 0.0, 0.0]]))
        for i in range(n_seg):
            j = (i + 1) % n_seg
            tris.append((c_idx, i, j))
    if cap_top:
        c_idx = sum(len(a) for a in verts_list)
        verts_list.append(np.array([[0.0, height, 0.0]]))
        for i in range(n_seg):
            j = (i + 1) % n_seg
            tris.append((c_idx, j + n_seg, i + n_seg))

    verts = np.vstack(verts_list).astype(np.float32)
    faces = np.asarray(tris, dtype=np.int32)
    normals = compute_normals(verts, faces).astype(np.float32)
    loops = extract_open_boundary_loops(verts, faces)
    is_man = bool(validate_recon_mesh_manifold(verts, faces))
    return AssembledPartMesh(
        part_id="cyl",
        wearable_slot="BodySkin",
        domain_category="limb_organic",
        vertices=verts,
        faces=faces,
        normals=normals,
        is_manifold=is_man,
        is_watertight=is_man and len(loops) == 0,
        open_boundary_loops=loops,
        sockets={
            "socket_top": SocketPose(
                socket_name="socket_top",
                position=np.array([0.0, height, 0.0]),
                normal=np.array([0.0, 1.0, 0.0]),
                radius_m=radius,
            ),
            "socket_bottom": SocketPose(
                socket_name="socket_bottom",
                position=np.array([0.0, 0.0, 0.0]),
                normal=np.array([0.0, -1.0, 0.0]),
                radius_m=radius,
            ),
        },
    )


def _make_icosphere(
    *, center: tuple[float, float, float] = (0.0, 0.0, 0.0), radius: float = 0.08
) -> AssembledPartMesh:
    """Build a closed 2-manifold subdivided octahedron sphere."""
    v = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 4],
            [4, 2, 1],
            [1, 2, 5],
            [5, 2, 0],
            [4, 3, 0],
            [1, 3, 4],
            [5, 3, 1],
            [0, 3, 5],
        ],
        dtype=np.int64,
    )
    for _ in range(2):
        edge_mid: dict[tuple[int, int], int] = {}
        v_list = v.tolist()
        new_f: list[list[int]] = []

        def _mid(
            a: int,
            b: int,
            em: dict[tuple[int, int], int] = edge_mid,
            vl: list[list[float]] = v_list,
        ) -> int:
            key = (a, b) if a < b else (b, a)
            if key not in em:
                m = 0.5 * (np.asarray(vl[a]) + np.asarray(vl[b]))
                m = m / np.linalg.norm(m)
                em[key] = len(vl)
                vl.append(m.tolist())
            return em[key]

        for tri in f:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            ab, bc, ca = _mid(a, b), _mid(b, c), _mid(c, a)
            new_f.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        v = np.asarray(v_list, dtype=np.float64)
        f = np.asarray(new_f, dtype=np.int64)

    verts = (v * radius + np.asarray(center, dtype=np.float64)[None, :]).astype(np.float32)
    faces = f.astype(np.int32)
    normals = compute_normals(verts, faces).astype(np.float32)
    return AssembledPartMesh(
        part_id="sphere",
        wearable_slot="BodySkin",
        domain_category="head_detail",
        vertices=verts,
        faces=faces,
        normals=normals,
        is_manifold=True,
        is_watertight=True,
        sockets={
            "socket_scalp_crown": SocketPose(
                socket_name="socket_scalp_crown",
                position=np.array([center[0], center[1] + radius, center[2]]),
                normal=np.array([0.0, 1.0, 0.0]),
                radius_m=radius,
            ),
            "socket_side": SocketPose(
                socket_name="socket_side",
                position=np.array([center[0] + radius, center[1], center[2]]),
                normal=np.array([1.0, 0.0, 0.0]),
                radius_m=radius * 0.5,
            ),
        },
    )


def _render_sheet(
    masks: np.ndarray, *, grid: int = 4, cell_size: int = 48, inset: int = 4
) -> bytes:
    total = grid * cell_size
    img = np.full((total, total, 3), 255, dtype=np.uint8)
    for k in range(1, grid):
        pos = k * cell_size
        img[pos - 1 : pos + 1, :] = (204, 204, 204)
        img[:, pos - 1 : pos + 1] = (204, 204, 204)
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


def test_mirror_socket_clone_flips_winding_and_renames_sockets() -> None:
    arm_l = _make_open_cylinder(radius=0.04, height=0.30, n_seg=16, cap_bottom=True, cap_top=True)
    arm_l.part_id = "arm_l"
    arm_l.vertices[:, 0] -= 0.20  # Left side (-X)
    arm_l.sockets = {
        "socket_wrist_l": SocketPose(
            socket_name="socket_wrist_l",
            position=np.array([-0.20, 0.30, 0.0]),
            normal=np.array([-1.0, 0.0, 0.0]),
            radius_m=0.03,
        )
    }

    arm_r = clone_mirror_part(arm_l, new_part_id="arm_r", mirror_axis="X")
    assert arm_r.part_id == "arm_r"
    assert arm_r.is_manifold is True
    assert arm_r.is_watertight is True
    assert float(np.mean(arm_r.vertices[:, 0])) > 0.15  # Mirrored to +X
    assert "socket_wrist_r" in arm_r.sockets
    assert float(arm_r.sockets["socket_wrist_r"].position[0]) > 0.15


def test_seam_loop_bridge_produces_watertight_2_manifold_weld_same_and_diff_ring_counts() -> None:
    # Different ring counts (16 vs 20) to verify advancing-front stitching!
    parent = _make_open_cylinder(radius=0.05, height=0.20, n_seg=16, cap_bottom=True, cap_top=False)
    child = _make_open_cylinder(radius=0.045, height=0.18, n_seg=20, cap_bottom=False, cap_top=True)
    parent.part_id = "arm_upper"
    child.part_id = "arm_fore"

    merged, gap_mm = assemble_seam_loop_bridge(
        parent,
        child,
        parent_socket=parent.sockets["socket_top"],
        child_socket=child.sockets["socket_bottom"],
        blend_radius_mm=6.0,
    )
    assert merged.is_manifold is True
    assert merged.is_watertight is True
    assert len(merged.open_boundary_loops) == 0
    assert gap_mm < 15.0


def test_sdf_smooth_union_fuses_parts_into_watertight_manifold() -> None:
    parent = _make_icosphere(center=(0.0, 0.10, 0.0), radius=0.08)
    child = _make_icosphere(center=(0.0, 0.0, 0.0), radius=0.05)
    parent.part_id = "arm"
    child.part_id = "hand"

    fused, _ = assemble_sdf_smooth_union(
        parent,
        child,
        parent_socket=parent.sockets["socket_side"],
        child_socket=SocketPose(
            socket_name="socket_hand_root",
            position=np.array([-0.05, 0.0, 0.0]),
            normal=np.array([-1.0, 0.0, 0.0]),
            radius_m=0.04,
        ),
        blend_radius_mm=12.0,
        grid_res=28,
    )
    assert fused.is_manifold is True
    assert fused.is_watertight is True
    assert len(fused.vertices) > 200


def test_scalp_surface_attach_pushes_penetrating_hair_outside_skull_zero_penetration() -> None:
    head = _make_icosphere(center=(0.0, 0.10, 0.0), radius=0.09)
    head.part_id = "head_main"
    # Intentionally place hair clump partly INSIDE skull (radius 0.06 at y=0.14)
    hair = _make_icosphere(center=(0.0, 0.14, 0.0), radius=0.06)
    hair.part_id = "hair_main"
    hair.domain_category = "hair_clumps"
    hair.wearable_slot = "HairScalp"

    attached, pen_ratio = assemble_scalp_hair(head, hair, min_clearance_m=0.002)
    assert attached.part_id == "hair_main"
    assert attached.wearable_slot == "HairScalp"
    assert pen_ratio == 0.0  # Zero skull penetration after push-out (G-HR-02 / NEG-BP06)
    assert attached.is_manifold is True


def test_end_to_end_modular_assembly_cli_and_job_bundle_worker(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert "blueprint_grow_part" in set(get_registered_stages())
    assert "blueprint_assemble" in set(get_registered_stages())

    asm_dir = tmp_path / "mini_human"
    res = 32
    yy, xx = np.mgrid[0:res, 0:res]
    r_grid = np.sqrt((yy - (res - 1) / 2.0) ** 2 + (xx - (res - 1) / 2.0) ** 2)
    cyl_masks = np.broadcast_to((r_grid <= 10.0)[None, :, :], (16, res, res)).copy()
    sheet_bytes = _render_sheet(cyl_masks)

    # 1. torso_base (closed volumetric SDF)
    torso_dir = asm_dir / "parts" / "torso_base"
    torso_dir.mkdir(parents=True)
    (torso_dir / "slices_y.png").write_bytes(sheet_bytes)
    (torso_dir / "part_manifest.v1.json").write_text(
        json.dumps(
            {
                "schema_version": "wireframe_blueprint_pack.v1",
                "part_id": "torso_base",
                "domain_category": "body_skin",
                "topology_policy": "strict",
                "growth_engine": "slice_sdf_512",
                "local_axis": "Y",
                "metric_bbox_m": [0.22, 0.30, 0.16],
                "slice_sheets": [
                    {
                        "relpath": "slices_y.png",
                        "axis": "Y",
                        "grid_rows": 4,
                        "grid_cols": 4,
                        "divider_px": 2,
                        "cell_margin_px": 4,
                    }
                ],
                "sockets": [
                    {
                        "socket_name": "socket_shoulder_l",
                        "kind": "rigid_mount",
                        "axis": "X",
                        "local_position": [-0.08, 0.24, 0.0],
                        "local_normal": [-1.0, 0.0, 0.0],
                        "radius_m": 0.04,
                    },
                    {
                        "socket_name": "socket_shoulder_r",
                        "kind": "rigid_mount",
                        "axis": "X",
                        "local_position": [0.08, 0.24, 0.0],
                        "local_normal": [1.0, 0.0, 0.0],
                        "radius_m": 0.04,
                    },
                    {
                        "socket_name": "socket_scalp_crown",
                        "kind": "surface_patch",
                        "axis": "Y",
                        "local_position": [0.0, 0.30, 0.0],
                        "local_normal": [0.0, 1.0, 0.0],
                        "radius_m": 0.07,
                    },
                ],
                "provenance": {"source": "nano_banana_3_web", "training_allowed": False},
            }
        ),
        encoding="utf-8",
    )

    # 2. arm_l (QuadLoft open tube, mirrored to arm_r)
    arm_dir = asm_dir / "parts" / "arm_l"
    arm_dir.mkdir(parents=True)
    (arm_dir / "slices_x.png").write_bytes(sheet_bytes)
    (arm_dir / "part_manifest.v1.json").write_text(
        json.dumps(
            {
                "schema_version": "wireframe_blueprint_pack.v1",
                "part_id": "arm_l",
                "domain_category": "limb_organic",
                "topology_policy": "open_surface_allowed",
                "growth_engine": "quad_loft",
                "local_axis": "X",
                "metric_bbox_m": [0.24, 0.08, 0.08],
                "slice_sheets": [
                    {
                        "relpath": "slices_x.png",
                        "axis": "X",
                        "grid_rows": 4,
                        "grid_cols": 4,
                        "divider_px": 2,
                        "cell_margin_px": 4,
                    }
                ],
                "sockets": [
                    {
                        "socket_name": "socket_arm_l_root",
                        "kind": "open_boundary_ring",
                        "axis": "X",
                        "ring_vertex_count": 16,
                        "local_position": [0.12, 0.04, 0.0],
                        "local_normal": [1.0, 0.0, 0.0],
                        "radius_m": 0.03,
                    }
                ],
                "provenance": {"source": "nano_banana_3_web", "training_allowed": False},
            }
        ),
        encoding="utf-8",
    )

    # 3. standalone hair_main (mounted via scalp_surface_attach, NEVER merged into skin)
    hair_dir = asm_dir / "parts" / "hair_main"
    hair_dir.mkdir(parents=True)
    (hair_dir / "slices_y.png").write_bytes(sheet_bytes)
    (hair_dir / "part_manifest.v1.json").write_text(
        json.dumps(
            {
                "schema_version": "wireframe_blueprint_pack.v1",
                "part_id": "hair_main",
                "domain_category": "hair_clumps",
                "topology_policy": "open_surface_allowed",
                "growth_engine": "slice_sdf_512",
                "local_axis": "Y",
                "metric_bbox_m": [0.18, 0.12, 0.18],
                "slice_sheets": [
                    {
                        "relpath": "slices_y.png",
                        "axis": "Y",
                        "grid_rows": 4,
                        "grid_cols": 4,
                        "divider_px": 2,
                        "cell_margin_px": 4,
                    }
                ],
                "sockets": [
                    {
                        "socket_name": "socket_hair_root",
                        "kind": "surface_patch",
                        "axis": "Y",
                        "local_position": [0.0, 0.02, 0.0],
                        "local_normal": [0.0, -1.0, 0.0],
                        "radius_m": 0.07,
                    }
                ],
                "provenance": {"source": "nano_banana_3_web", "training_allowed": False},
            }
        ),
        encoding="utf-8",
    )

    asm_manifest = {
        "schema_version": "assembly_blueprint.v1",
        "assembly_id": "mini_hero_v1",
        "provenance": {"source": "nano_banana_3_web", "training_allowed": False},
        "parts": [
            {
                "part_id": "torso_base",
                "manifest_relpath": "parts/torso_base/part_manifest.v1.json",
                "domain_category": "body_skin",
                "growth_engine": "slice_sdf_512",
                "wearable_slot": "BodySkin",
            },
            {
                "part_id": "arm_l",
                "manifest_relpath": "parts/arm_l/part_manifest.v1.json",
                "domain_category": "limb_organic",
                "growth_engine": "quad_loft",
                "wearable_slot": "BodySkin",
            },
            {
                "part_id": "arm_r",
                "domain_category": "limb_organic",
                "growth_engine": "mirror_clone",
                "mirror_source_part_id": "arm_l",
                "mirror_axis": "X",
                "wearable_slot": "BodySkin",
            },
            {
                "part_id": "hair_main",
                "manifest_relpath": "parts/hair_main/part_manifest.v1.json",
                "domain_category": "hair_clumps",
                "growth_engine": "slice_sdf_512",
                "wearable_slot": "HairScalp",
            },
        ],
        "connections": [
            {
                "connector_id": "mount_arm_l",
                "parent_part_id": "torso_base",
                "parent_socket": "socket_shoulder_l",
                "child_part_id": "arm_l",
                "child_socket": "socket_arm_l_root",
                "mode": "rigid_socket_mount",
            },
            {
                "connector_id": "mount_arm_r",
                "parent_part_id": "torso_base",
                "parent_socket": "socket_shoulder_r",
                "child_part_id": "arm_r",
                "child_socket": "socket_arm_r_root",
                "mode": "rigid_socket_mount",
            },
            {
                "connector_id": "attach_hair",
                "parent_part_id": "torso_base",
                "parent_socket": "socket_scalp_crown",
                "child_part_id": "hair_main",
                "child_socket": "socket_hair_root",
                "mode": "scalp_surface_attach",
            },
        ],
    }
    (asm_dir / "assembly_blueprint.v1.json").write_text(json.dumps(asm_manifest), encoding="utf-8")

    out_dir = tmp_path / "asm_out"
    rc = cli_main(
        [
            "recon",
            "blueprint",
            "assemble",
            str(asm_dir),
            "--layers",
            "64",
            "--grid-res",
            "24",
            "-o",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["node_count"] == 4
    assert payload["all_manifold"] is True
    assert payload["max_hair_penetration_ratio"] == 0.0

    # Verify multi-node GLB with wearable_slot extras
    glb_path = Path(payload["glb_path"])
    assert glb_path.is_file()
    doc, bin_buf = parse_glb_chunks(glb_path)
    assert len(doc["meshes"]) == 4
    slots = {n["extras"].get("wearable_slot") for n in doc["nodes"] if "mesh" in n}
    assert slots == {"BodySkin", "HairScalp"}
    pos0 = read_glb_accessor(bin_buf, doc["bufferViews"], doc["accessors"][0])
    assert len(pos0) > 50

    # Verify stateless JobBundleWorker execution of blueprint_assemble stage
    worker = JobBundleWorker(worker_id="test-bp06", workspace_root=str(tmp_path))
    worker_out = tmp_path / "worker_asm_out"
    worker_res = worker.execute(
        BundleManifest(
            job_id="job-bp06",
            stage="blueprint_assemble",
            inputs={"assembly_path": str(asm_dir)},
            outputs={"output_dir": str(worker_out)},
            params={"layers": 64, "grid_res": 24},
        )
    )
    assert worker_res.exit_code == 0, worker_res.message
    assert (worker_out / "mini_hero_v1.glb").is_file()
