#!/usr/bin/env python3
"""Build MotionBench-v1 classic-skeleton GT dataset (default renderer: fulgur, also supports caelum-core).

Generates exact 3D Ground-Truth skeletons (``gt/*.npz``), camera trajectories
(``gt/*.json``), CPU replay slices (``replay/*.npz``), animated dual-renderer
assets (``.glb`` + ``.usda``), and rendered MP4 videos (``clips/*.mp4``) with
SHA256 digests recorded into a verified ``manifest_v1.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from synapse.bench.motion_bench import (
    MotionBenchClip,
    MotionBenchManifest,
    MotionBenchRenderer,
    build_studio_camera_trajectory,
    stage_eval_subset_as_manifest,
)
from synapse.mocap.bvh_loader import (
    extract_glb_animation_gt,
    load_bvh_as_kinematics,
    synthesize_classic_motion_gt,
)
from synapse.mocap.glb_anim_injector import inject_motion_into_glb
from synapse.mocap.mocap_library import DEFAULT_GDRIVE_MOCAP_LIBRARY_URI, MocapLibraryClient
from synapse.mocap.retargeting import (
    RetargetConfig,
    extract_glb_skeleton_spec,
    retarget_motion_to_rig,
)
from synapse.recon.types import CameraExtrinsics, CameraTrajectory, MocapKinematics
from synapse.recon.usd_packager import export_hero_glb_motion_to_usda

# Mapping from MotionBench-v1 GT clip IDs to source animation recipe.
GT_CLIP_RECIPES: dict[str, dict[str, Any]] = {
    "A01": {
        "kind": "glb_anim",
        "glb": "Soldier.glb",
        "anim": "Walk",
        "forward_speed_mps": 0.0,
        "yaw_deg": 28.0,
        "orbit_deg": 0.0,
    },
    "A02": {
        "kind": "glb_anim",
        "glb": "Soldier.glb",
        "anim": "Walk",
        "forward_speed_mps": 1.05,
        "yaw_deg": 35.0,
        "orbit_deg": 0.0,
    },
    "A03": {
        "kind": "glb_anim",
        "glb": "Michelle.glb",
        "anim": "SambaDance",
        "forward_speed_mps": 0.0,
        "yaw_deg": 15.0,
        "orbit_deg": 65.0,
    },
    "A04": {
        "kind": "glb_anim",
        "glb": "Soldier.glb",
        "anim": "Run",
        "forward_speed_mps": 0.0,
        "yaw_deg": 88.0,
        "orbit_deg": 0.0,
    },
    "A05": {
        "kind": "glb_anim",
        "glb": "Michelle.glb",
        "anim": "SambaDance",
        "forward_speed_mps": 0.0,
        "yaw_deg": 8.0,
        "orbit_deg": 0.0,
    },
    "A06": {
        "kind": "classic_mocap",
        "preset": "jump_landing",
        "bvh_file": "SFU05_parkour_roll.bvh",
        "bvh_start_frame": 60,
        "gdrive_clip_id": "sfu_0017_ParkourRoll001",
        "glb": "Michelle.glb",
        "yaw_deg": 25.0,
        "orbit_deg": 0.0,
    },
    "C01": {
        "kind": "classic_mocap",
        "preset": "jog_turn",
        "bvh_file": "LF03_obstacles_parkour.bvh",
        "bvh_start_frame": 150,
        "gdrive_clip_id": "lafan1_obstacles1_subject1",
        "glb": "Soldier.glb",
        "yaw_deg": 25.0,
        "orbit_deg": 0.0,
    },
    "C02": {
        "kind": "classic_mocap",
        "preset": "squat_reach",
        "bvh_file": "SFU06_yoga_balance.bvh",
        "bvh_start_frame": 90,
        "gdrive_clip_id": "sfu_0008_Yoga001",
        "glb": "Michelle.glb",
        "yaw_deg": 32.0,
        "orbit_deg": 0.0,
    },
    "C03": {
        "kind": "classic_mocap",
        "preset": "punch_kick",
        "bvh_file": "BN02_kick_combo.bvh",
        "bvh_start_frame": 15,
        "gdrive_clip_id": "bandai_1_kick_normal_001",
        "glb": "Soldier.glb",
        "yaw_deg": 22.0,
        "orbit_deg": 0.0,
    },
    "C04": {
        "kind": "glb_anim",
        "glb": "Michelle.glb",
        "anim": "SambaDance",
        "forward_speed_mps": 0.0,
        "yaw_deg": -20.0,
        "orbit_deg": 25.0,
    },
    "E01": {
        "kind": "classic_mocap",
        "preset": "boxing_combo",
        "bvh_file": "BN01_punch_combo.bvh",
        "bvh_start_frame": 15,
        "gdrive_clip_id": "bandai_1_punch_normal_001",
        "glb": "Soldier.glb",
        "yaw_deg": 28.0,
        "orbit_deg": 0.0,
    },
    "E02": {
        "kind": "classic_mocap",
        "preset": "wushu_spinning_kick",
        "bvh_file": "SFU01_wushu_kicks.bvh",
        "bvh_start_frame": 120,
        "gdrive_clip_id": "sfu_0017_WushuKicks001",
        "glb": "Michelle.glb",
        "yaw_deg": 20.0,
        "orbit_deg": 0.0,
    },
    "E03": {
        "kind": "classic_mocap",
        "preset": "taichi_cloud_hands",
        "bvh_file": "SFU03_chinese_dance.bvh",
        "bvh_start_frame": 90,
        "gdrive_clip_id": "sfu_0018_TraditionalChineseDance001",
        "glb": "Michelle.glb",
        "yaw_deg": 18.0,
        "orbit_deg": 0.0,
    },
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_studio_camera_trajectory(
    gt_kin: MocapKinematics,
    *,
    width: int,
    height: int,
    fov_deg: float,
    yaw_deg: float,
    orbit_deg: float,
) -> CameraTrajectory:
    """Build deterministic Y-up studio camera trajectory facing the character's front-3/4."""
    jp = gt_kin.joint_positions.astype(np.float64)
    n_frames = gt_kin.frame_count
    fwd = np.cross(jp[0, 1] - jp[0, 2], np.array([0.0, 1.0, 0.0]))
    fwd[1] = 0.0
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-6)
    right = np.cross(np.array([0.0, 1.0, 0.0]), fwd)
    right = right / max(float(np.linalg.norm(right)), 1e-6)

    pelvis_center = np.mean(jp[:, 0, :], axis=0)
    target = np.array([float(pelvis_center[0]), 0.92, float(pelvis_center[2])], dtype=np.float64)
    fy = 0.5 * float(height) / math.tan(math.radians(fov_deg) * 0.5)

    extrinsics: list[CameraExtrinsics] = []
    for f in range(n_frames):
        u = float(f) / max(n_frames - 1, 1)
        ang = math.radians(yaw_deg + orbit_deg * (u - 0.5))
        c_dir = math.cos(ang) * fwd + math.sin(ang) * right
        eye = target + 3.65 * c_dir + np.array([0.0, 0.28, 0.0], dtype=np.float64)
        z_axis = eye - target
        z_axis /= max(float(np.linalg.norm(z_axis)), 1e-8)
        x_axis = np.cross(np.array([0.0, 1.0, 0.0]), z_axis)
        x_axis /= max(float(np.linalg.norm(x_axis)), 1e-8)
        y_axis = np.cross(z_axis, x_axis)
        r_wc = np.stack([x_axis, y_axis, z_axis], axis=0)
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = r_wc.astype(np.float32)
        w2c[:3, 3] = (-r_wc @ eye).astype(np.float32)
        extrinsics.append(
            CameraExtrinsics(
                frame=f,
                transform=w2c,
                position=eye.astype(np.float32),
                rotation_matrix=r_wc.T.astype(np.float32),
                yaw_rad=float(ang),
            )
        )

    return CameraTrajectory(
        frame_count=n_frames,
        intrinsics={
            "fx": float(fy),
            "fy": float(fy),
            "cx": float(width) * 0.5,
            "cy": float(height) * 0.5,
            "width": float(width),
            "height": float(height),
        },
        extrinsics=extrinsics,
        metric_scale=1.0,
        ground_plane_normal=np.array([0.0, 1.0, 0.0], dtype=np.float32),
        ground_height_m=0.0,
        reprojection_error_px=0.0,
    )


def _find_fulgur_binary(explicit: str | None) -> Path | None:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_bin = os.environ.get("FULGUR_ASSET_VIEWER", "").strip()
    if env_bin:
        candidates.append(Path(env_bin))
    candidates.extend(
        [
            Path(r"H:\dervgen\fulgur\bazel-bin\tools\asset-viewer.exe"),
            Path("/root/work/dervgen/fulgur/bazel-bin/tools/asset-viewer"),
            Path("../fulgur/bazel-bin/tools/asset-viewer"),
            Path("../fulgur/bazel-bin/tools/asset-viewer.exe"),
        ]
    )
    for c in candidates:
        if c.is_file():
            return c
    return None


def _bake_posed_glb_for_fulgur(
    base_gltf: dict[str, Any],
    base_bin: bytearray,
    skin_mats: np.ndarray,
    out_glb: Path,
) -> None:
    """Bake per-frame LBS skinning into a static Y-up GLB preserving all PBR textures/materials."""
    import copy

    from synapse.mocap.glb_anim_injector import _read_accessor, _write_glb_chunks

    gltf = copy.deepcopy(base_gltf)
    buf = bytearray(base_bin)
    j_count = int(skin_mats.shape[0])

    def _replace_accessor(acc_idx: int, arr: np.ndarray, *, set_bounds: bool) -> None:
        acc = gltf["accessors"][acc_idx]
        bv = gltf["bufferViews"][int(acc["bufferView"])]
        raw_bytes = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        while len(buf) % 4 != 0:
            buf.append(0)
        new_off = len(buf)
        buf.extend(raw_bytes)
        bv["byteOffset"] = new_off
        bv["byteLength"] = len(raw_bytes)
        bv.pop("byteStride", None)
        acc["byteOffset"] = 0
        acc["count"] = int(arr.shape[0])
        if set_bounds and arr.size > 0:
            acc["min"] = [float(v) for v in np.min(arr, axis=0).tolist()]
            acc["max"] = [float(v) for v in np.max(arr, axis=0).tolist()]

    mesh_nodes: list[dict[str, Any]] = []
    for m_idx, mesh_obj in enumerate(gltf.get("meshes") or []):
        for prim in mesh_obj.get("primitives") or []:
            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs or "JOINTS_0" not in attrs or "WEIGHTS_0" not in attrs:
                continue
            pos_acc = int(attrs["POSITION"])
            raw_pos = _read_accessor(base_gltf, base_bin, pos_acc).astype(np.float64)
            ji = np.clip(
                _read_accessor(base_gltf, base_bin, int(attrs["JOINTS_0"])).astype(np.int32),
                0,
                j_count - 1,
            )
            jw = _read_accessor(base_gltf, base_bin, int(attrs["WEIGHTS_0"])).astype(np.float64)
            jw = jw / np.maximum(np.sum(jw, axis=1, keepdims=True), 1e-8)

            v_h = np.concatenate([raw_pos, np.ones((len(raw_pos), 1), dtype=np.float64)], axis=1)
            posed_pos = np.zeros((len(raw_pos), 3), dtype=np.float64)
            for k in range(4):
                posed_pos += jw[:, k : k + 1] * np.einsum(
                    "vij,vj->vi", skin_mats[ji[:, k], :3, :], v_h
                )
            _replace_accessor(pos_acc, posed_pos.astype(np.float32), set_bounds=True)

            if "NORMAL" in attrs:
                nrm_acc = int(attrs["NORMAL"])
                raw_nrm = _read_accessor(base_gltf, base_bin, nrm_acc).astype(np.float64)
                posed_nrm = np.zeros_like(raw_nrm)
                for k in range(4):
                    posed_nrm += jw[:, k : k + 1] * np.einsum(
                        "vij,vj->vi", skin_mats[ji[:, k], :3, :3], raw_nrm
                    )
                n_len = np.maximum(np.linalg.norm(posed_nrm, axis=-1, keepdims=True), 1e-8)
                _replace_accessor(nrm_acc, (posed_nrm / n_len).astype(np.float32), set_bounds=False)
        mesh_nodes.append({"name": f"PosedMesh_{m_idx}", "mesh": m_idx})

    gltf["nodes"] = mesh_nodes
    gltf["scenes"] = [{"name": "Scene", "nodes": list(range(len(mesh_nodes)))}]
    gltf["scene"] = 0
    gltf.pop("skins", None)
    gltf.pop("animations", None)
    gltf["buffers"][0]["byteLength"] = len(buf)
    _write_glb_chunks(out_glb, gltf, buf)


def _render_clip_with_fulgur(
    fulgur_bin: Path,
    hero_glb: Path,
    retargeted_kin: MocapKinematics,
    cam_traj: CameraTrajectory,
    out_mp4: Path,
    *,
    width: int,
    height: int,
    fps: float,
    rhi: str = "vulkan",
) -> bool:
    """Render an animated character sequence using real-time fulgur headless asset-viewer."""
    import tempfile

    try:
        import imageio.v3 as iio
    except Exception:
        return False

    from synapse.mocap.glb_anim_injector import _parse_glb_chunks, extract_glb_skinned_mesh

    if retargeted_kin.joint_rotations_xyzw is None or retargeted_kin.root_translations is None:
        return False

    skinned = extract_glb_skinned_mesh(hero_glb)
    base_gltf, base_bin = _parse_glb_chunks(hero_glb)
    parents = list(skinned.rig_spec.parent_indices)
    rest_pos = np.asarray(skinned.rig_spec.rest_local_positions, dtype=np.float64)
    rest_rots = np.asarray(skinned.rig_spec.rest_local_rotations_xyzw, dtype=np.float64)
    j_count = len(parents)

    def _q2m(q: np.ndarray) -> np.ndarray:
        x, y, z, w = q / max(float(np.linalg.norm(q)), 1e-12)
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )

    def _fk(rots_xyzw: np.ndarray, root_t: np.ndarray) -> np.ndarray:
        wm = np.zeros((j_count, 4, 4), dtype=np.float64)
        done = [False] * j_count

        def _r(j: int, d: int = 0) -> np.ndarray:
            if done[j] or d > j_count:
                return np.asarray(wm[j], dtype=np.float64)
            lm = np.eye(4, dtype=np.float64)
            lm[:3, :3] = _q2m(rots_xyzw[j])
            p = parents[j]
            lm[:3, 3] = root_t if p < 0 else rest_pos[j]
            wm[j] = lm if p < 0 else (_r(p, d + 1) @ lm)
            done[j] = True
            return np.asarray(wm[j], dtype=np.float64)

        for j in range(j_count):
            _r(j)
        return wm

    nodes = base_gltf.get("nodes") or []
    node_parent: dict[int, int] = {}
    for ni, nd in enumerate(nodes):
        for ch in nd.get("children") or []:
            node_parent[int(ch)] = ni

    def _node_w(ni: int) -> np.ndarray:
        chain: list[int] = []
        cur = ni
        while cur >= 0 and len(chain) < 64:
            chain.append(cur)
            cur = node_parent.get(cur, -1)
        acc = np.eye(4, dtype=np.float64)
        for cid in reversed(chain):
            nd = nodes[cid]
            if "matrix" in nd:
                m = np.asarray(nd["matrix"], dtype=np.float64).reshape(4, 4).T
            else:
                m = np.eye(4, dtype=np.float64)
                s = np.asarray(nd.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)[:3]
                q = np.asarray(nd.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)[:4]
                m[:3, :3] = _q2m(q) * s[None, :]
                m[:3, 3] = np.asarray(nd.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)[:3]
            acc = acc @ m
        return acc

    glb_bind_j = np.stack([_node_w(int(nid)) for nid in skinned.rig_spec.node_indices], axis=0)
    bind_x_ibm = np.einsum(
        "jik,jkl->jil", glb_bind_j, skinned.inverse_bind_matrices.astype(np.float64)
    )
    inv_bind_y = np.linalg.inv(_fk(rest_rots, rest_pos[0]))

    n_frames = min(retargeted_kin.frame_count, cam_traj.frame_count)
    rt_rots = np.asarray(retargeted_kin.joint_rotations_xyzw, dtype=np.float64)
    rt_roots = np.asarray(retargeted_kin.root_translations, dtype=np.float64)
    pelvis_center = np.mean(rt_roots[:n_frames], axis=0)
    frames: list[np.ndarray] = []

    with tempfile.TemporaryDirectory(prefix="mbench_fulgur_") as td:
        tdir = Path(td)
        for f in range(n_frames):
            wf = _fk(rt_rots[f], rt_roots[f])
            skin_m = np.einsum("jab,jbc,jcd->jad", wf, inv_bind_y, bind_x_ibm)
            posed_glb = tdir / f"posed_{f:03d}.glb"
            out_rgba = tdir / f"frame_{f:03d}.rgba"
            _bake_posed_glb_for_fulgur(base_gltf, base_bin, skin_m, posed_glb)

            ext = cam_traj.extrinsics[min(f, len(cam_traj.extrinsics) - 1)]
            eye = ext.position.tolist()
            cmd = [
                str(fulgur_bin),
                "--headless",
                f"--rhi={rhi}",
                "--width",
                str(width),
                "--height",
                str(height),
                "--asset",
                str(posed_glb),
                "--camera-pos",
                f"{eye[0]:.4f},{eye[1]:.4f},{eye[2]:.4f}",
                "--camera-target",
                f"{pelvis_center[0]:.4f},0.9200,{pelvis_center[2]:.4f}",
                "--frames",
                "2",
                "--save-frame",
                str(out_rgba),
            ]
            fulgur_cwd = (
                str(fulgur_bin.parents[2])
                if len(fulgur_bin.parents) >= 3 and (fulgur_bin.parents[2] / "engine").is_dir()
                else None
            )
            proc = subprocess.run(
                cmd,
                cwd=fulgur_cwd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=60,
                check=False,
            )
            if proc.returncode != 0 or not out_rgba.is_file():
                return False
            raw = out_rgba.read_bytes()
            expected_bytes = width * height * 4
            if len(raw) < 24 + expected_bytes:
                return False
            rgb = (
                np.frombuffer(raw[24 : 24 + expected_bytes], dtype=np.uint8)
                .reshape(height, width, 4)[:, :, :3]
                .copy()
            )
            frames.append(rgb)
            posed_glb.unlink(missing_ok=True)
            out_rgba.unlink(missing_ok=True)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(str(out_mp4), np.stack(frames, axis=0), fps=fps, codec="libx264")
    return out_mp4.is_file()


def _render_clip_with_caelum(
    hero_glb: Path,
    retargeted_kin: MocapKinematics,
    cam_traj: CameraTrajectory,
    out_mp4: Path,
    *,
    width: int,
    height: int,
    fps: float,
    spp: int = 16,
) -> bool:
    """Render skinned character sequence using offline caelum-core path tracer when available."""
    try:
        import imageio.v3 as iio
        from aether.scene import (
            CameraIR,
            CameraProjection,
            LightIR,
            LightType,
            MeshIR,
            OpenPBRBSDF,
        )
        from aether.scene import Scene as AetherScene
        from caelum._native import require_backend
        from caelum.config import RenderConfig
        from caelum.engine import Engine
        from caelum.scene import Scene
    except Exception:
        return False

    from synapse.mocap.glb_anim_injector import extract_glb_skinned_mesh

    _ = require_backend()
    skinned = extract_glb_skinned_mesh(hero_glb)
    if retargeted_kin.joint_rotations_xyzw is None or retargeted_kin.root_translations is None:
        return False

    parents = list(skinned.rig_spec.parent_indices)
    rest_pos = np.asarray(skinned.rig_spec.rest_local_positions, dtype=np.float64)
    rest_rots = np.asarray(skinned.rig_spec.rest_local_rotations_xyzw, dtype=np.float64)
    j_count = len(parents)

    def _q2m(q: np.ndarray) -> np.ndarray:
        x, y, z, w = q / max(float(np.linalg.norm(q)), 1e-12)
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )

    def _fk(rots_xyzw: np.ndarray, root_t: np.ndarray) -> np.ndarray:
        wm = np.zeros((j_count, 4, 4), dtype=np.float64)
        done = [False] * j_count

        def _r(j: int, d: int = 0) -> np.ndarray:
            if done[j] or d > j_count:
                return np.asarray(wm[j], dtype=np.float64)
            lm = np.eye(4, dtype=np.float64)
            lm[:3, :3] = _q2m(rots_xyzw[j])
            p = parents[j]
            lm[:3, 3] = root_t if p < 0 else rest_pos[j]
            wm[j] = lm if p < 0 else (_r(p, d + 1) @ lm)
            done[j] = True
            return np.asarray(wm[j], dtype=np.float64)

        for j in range(j_count):
            _r(j)
        return wm

    inv_bind = np.linalg.inv(_fk(rest_rots, rest_pos[0]))
    v_h = np.concatenate(
        [
            skinned.mesh.vertices.astype(np.float64),
            np.ones((skinned.mesh.vertices.shape[0], 1), dtype=np.float64),
        ],
        axis=1,
    )
    ji = skinned.joint_indices
    jw = skinned.joint_weights.astype(np.float64)
    faces = skinned.mesh.faces.astype(np.int32)
    uvs = skinned.mesh.uvs.astype(np.float32) if skinned.mesh.uvs is not None else None

    engine = Engine(
        RenderConfig(
            width=width,
            height=height,
            spp=spp,
            max_depth=4,
            exposure_mode="linear_raw",
        )
    )
    out_frames: list[np.ndarray] = []
    rt_rots = np.asarray(retargeted_kin.joint_rotations_xyzw, dtype=np.float64)
    rt_roots = np.asarray(retargeted_kin.root_translations, dtype=np.float64)

    for f in range(retargeted_kin.frame_count):
        wf = _fk(rt_rots[f], rt_roots[f])
        skin_m = np.einsum("jab,jbc->jac", wf, inv_bind)
        posed = np.zeros((len(v_h), 3), dtype=np.float64)
        for k in range(4):
            idx_k = np.clip(ji[:, k], 0, j_count - 1)
            posed += jw[:, k : k + 1] * np.einsum("vij,vj->vi", skin_m[idx_k, :3, :], v_h)
        pf32 = posed.astype(np.float32)
        fn = np.cross(pf32[faces[:, 1]] - pf32[faces[:, 0]], pf32[faces[:, 2]] - pf32[faces[:, 0]])
        vn = np.zeros_like(pf32)
        np.add.at(vn, faces[:, 0], fn)
        np.add.at(vn, faces[:, 1], fn)
        np.add.at(vn, faces[:, 2], fn)
        nf32 = (vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)).astype(np.float32)

        ext = cam_traj.extrinsics[min(f, len(cam_traj.extrinsics) - 1)]
        doc = AetherScene(f"MotionBenchFrame_{f}")
        cam = CameraIR()
        cam.name = "BenchCam"
        cam.projection = CameraProjection.PERSPECTIVE
        cam.yfov = float(np.deg2rad(42.0))
        cam.znear = 0.05
        cam.zfar = 200.0
        doc.set_camera(
            cam,
            position=tuple(float(v) for v in ext.position.tolist()),
            target=(0.0, 0.92, 0.0),
            up=(0.0, 1.0, 0.0),
        )
        mid = doc.add_material(
            OpenPBRBSDF(
                name="HeroMat",
                base_color=tuple(float(v) for v in skinned.base_color_rgb),
                specular_roughness=0.42,
            )
        )
        floor_mid = doc.add_material(
            OpenPBRBSDF(
                name="FloorMat",
                base_color=(0.26, 0.27, 0.30),
                specular_roughness=0.72,
            )
        )
        mesh = MeshIR()
        mesh.name = "Hero"
        mesh.vertices = pf32.reshape(-1).tolist()
        mesh.normals = nf32.reshape(-1).tolist()
        if uvs is not None:
            mesh.uvs = uvs.reshape(-1).tolist()
        mesh.indices = faces.reshape(-1).tolist()
        doc.add_mesh(mesh, material=mid)
        doc.add_quad(
            center=(0.0, 0.0, 0.0),
            width=16.0,
            height=16.0,
            material=floor_mid,
            normal=(0.0, 1.0, 0.0),
            name="Floor",
        )
        sun = LightIR()
        sun.name = "KeySun"
        sun.type = LightType.DIRECTIONAL
        sun.color = (3.0, 2.9, 2.8)
        sun.intensity = 1.0
        doc.add_light(sun)
        pt = LightIR()
        pt.name = "FillPoint"
        pt.type = LightType.POINT
        pt.color = (8.0, 9.0, 10.5)
        pt.intensity = 1.0
        doc.add_light(pt)
        if doc.scene_ir.nodes:
            doc.scene_ir.nodes[-1].translation = [2.2, 2.0, 2.2]
        scene = Scene.from_scene_ir(doc.to_binary())
        scene.build_bvh()
        film = engine.render(scene)
        rgb = np.asarray(film.to_srgb_uint8(), dtype=np.uint8)
        out_frames.append(rgb)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(str(out_mp4), np.stack(out_frames, axis=0), fps=fps, codec="libx264")
    return out_mp4.is_file()


def _write_cpu_preview_video(
    gt_kin: MocapKinematics,
    cam_traj: CameraTrajectory,
    out_path: Path,
    *,
    width: int,
    height: int,
) -> Path:
    """Write deterministic CPU skeleton preview clip (.npy or .mp4) for offline CI smoke tests."""
    from synapse.metrics.motion_fidelity import project_joints_to_2d

    w2c = np.stack([e.transform for e in cam_traj.extrinsics], axis=0)
    p2d = project_joints_to_2d(gt_kin.joint_positions, cam_traj.intrinsics, w2c)
    frames = np.full((gt_kin.frame_count, height, width, 3), 24, dtype=np.uint8)
    for t in range(gt_kin.frame_count):
        for j, par in enumerate(gt_kin.parent_indices):
            if par < 0:
                continue
            x0, y0 = float(p2d[t, par, 0]), float(p2d[t, par, 1])
            x1, y1 = float(p2d[t, j, 0]), float(p2d[t, j, 1])
            steps = max(2, int(max(abs(x1 - x0), abs(y1 - y0)) * 1.5))
            xs = np.clip(np.round(np.linspace(x0, x1, steps)).astype(np.int32), 0, width - 1)
            ys = np.clip(np.round(np.linspace(y0, y1, steps)).astype(np.int32), 0, height - 1)
            frames[t, ys, xs] = (70, 225, 130)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v3 as iio

        iio.imwrite(str(out_path), frames, fps=gt_kin.fps, codec="libx264")
    except Exception:
        npy_path = out_path.with_suffix(".npy")
        np.save(str(npy_path), frames)
        return npy_path
    return out_path


def build_gt_clip(
    clip: MotionBenchClip,
    *,
    output_dir: Path,
    hero_rigs_dir: Path,
    bvh_dir: Path | None,
    renderer: MotionBenchRenderer,
    fulgur_bin: Path | None,
    width: int,
    height: int,
    allow_cpu_preview: bool,
    gdrive_library: MocapLibraryClient | None = None,
) -> tuple[MotionBenchClip, dict[str, Any]]:
    """Build GT skeleton, camera, dual-renderer assets, and rendered video for one clip."""
    recipe = GT_CLIP_RECIPES.get(clip.clip_id)
    if clip.modality == "skeleton_only":
        return clip, {
            "clip_id": clip.clip_id,
            "modality": clip.modality,
            "status": "skeleton_only_no_video",
        }
    if recipe is None:
        # Non-GT video clips (e.g. B01-B04, D02, F01-F03): populate video_sha256 if staged.
        if clip.video_relpath:
            staged_vid = output_dir / clip.video_relpath
            if staged_vid.is_file() and staged_vid.stat().st_size > 0:
                staged_sha = _sha256_file(staged_vid)
                updated_non_gt = MotionBenchClip(
                    clip_id=clip.clip_id,
                    name=clip.name,
                    tier=clip.tier,
                    source_type=clip.source_type,
                    character_rig=clip.character_rig,
                    camera_mode=clip.camera_mode,
                    frame_count=clip.frame_count,
                    fps=clip.fps,
                    video_relpath=clip.video_relpath,
                    video_sha256=staged_sha,
                    gt_skeleton_relpath=clip.gt_skeleton_relpath,
                    gt_camera_relpath=clip.gt_camera_relpath,
                    replay_npz_relpath=clip.replay_npz_relpath,
                    gt_format=clip.gt_format,
                    camera_convention=clip.camera_convention,
                    modality=clip.modality,
                    person_count=clip.person_count,
                    has_3d_gt=clip.has_3d_gt,
                    has_world_translation=clip.has_world_translation,
                    is_walking_gait=clip.is_walking_gait,
                    suites=clip.suites,
                    tags=clip.tags,
                    license=clip.license,
                    commercial_allowed=clip.commercial_allowed,
                )
                return updated_non_gt, {
                    "clip_id": clip.clip_id,
                    "modality": clip.modality,
                    "status": "hashed_existing_video",
                    "video_sha256": staged_sha[:12],
                }
        return clip, {
            "clip_id": clip.clip_id,
            "modality": clip.modality,
            "status": "skipped_non_gt",
        }

    # 1. Obtain exact 3D SMPL-22 GT kinematics (prefer local BVH -> GDrive library -> GLB anim -> preset)
    bvh_candidate: Path | None = None
    if bvh_dir is not None:
        cands = [bvh_dir / f"{clip.clip_id}.bvh"]
        bvh_file = recipe.get("bvh_file")
        if bvh_file:
            cands.extend([bvh_dir / "raw" / str(bvh_file), bvh_dir / str(bvh_file)])
        bvh_candidate = next((p for p in cands if p.is_file()), None)
    hero_glb = hero_rigs_dir / str(recipe["glb"])
    gdrive_clip_id = recipe.get("gdrive_clip_id")
    if bvh_candidate is not None and bvh_candidate.is_file():
        gt_kin = load_bvh_as_kinematics(
            bvh_candidate,
            target_fps=clip.fps,
            start_frame=int(recipe.get("bvh_start_frame", 0)),
            max_frames=clip.frame_count,
        )
        gt_source = f"bvh:{bvh_candidate.name}"
    elif gdrive_library is not None and gdrive_clip_id:
        gt_kin = gdrive_library.load_clip(
            str(gdrive_clip_id), max_frames=clip.frame_count, peak_window=True
        )
        gt_source = f"gdrive_library:{gdrive_clip_id}"
    elif recipe["kind"] == "glb_anim" and hero_glb.is_file():
        gt_kin = extract_glb_animation_gt(
            hero_glb,
            clip_name=str(recipe["anim"]),
            num_frames=clip.frame_count,
            fps=clip.fps,
            forward_speed_mps=float(recipe.get("forward_speed_mps", 0.0)),
        )
        gt_source = f"glb_anim:{hero_glb.name}:{recipe['anim']}"
    else:
        gt_kin = synthesize_classic_motion_gt(
            str(recipe.get("preset", "jog_turn")),
            num_frames=clip.frame_count,
            fps=clip.fps,
        )
        gt_source = f"classic_preset:{recipe.get('preset', 'jog_turn')}"

    # 2. Save exact GT skeleton, camera trajectory & lightweight CPU replay slice
    gt_skel_path = output_dir / clip.gt_skeleton_relpath
    gt_cam_path = output_dir / clip.gt_camera_relpath
    replay_path = output_dir / clip.replay_npz_relpath
    gt_skel_path.parent.mkdir(parents=True, exist_ok=True)
    replay_path.parent.mkdir(parents=True, exist_ok=True)

    cam_traj = _build_studio_camera_trajectory(
        gt_kin,
        width=width,
        height=height,
        fov_deg=42.0,
        yaw_deg=float(recipe.get("yaw_deg", 25.0)),
        orbit_deg=float(recipe.get("orbit_deg", 0.0)),
    )
    gt_kin.to_npz(gt_skel_path)
    gt_cam_path.write_text(json.dumps(cam_traj.to_dict(), indent=2), encoding="utf-8")
    gt_kin.to_npz(replay_path)

    # 3. Export synchronized animated GLB (fulgur) & OpenUSD UsdSkel (caelum-core) when hero GLB exists
    anim_glb_path: Path | None = None
    anim_usda_path: Path | None = None
    rt_kin: MocapKinematics | None = None
    if hero_glb.is_file():
        rig_spec = extract_glb_skeleton_spec(hero_glb)
        rt = retarget_motion_to_rig(
            gt_kin,
            rig_spec,
            config=RetargetConfig(smooth_sigma_frames=0.5, apply_zero_slip_ik=False),
        )
        rt_kin = rt.kinematics
        assets_dir = output_dir / "assets" / clip.clip_id
        assets_dir.mkdir(parents=True, exist_ok=True)
        anim_glb_path = assets_dir / f"{clip.clip_id}_animated.glb"
        inject_motion_into_glb(hero_glb, rt.kinematics, anim_glb_path)
        anim_usda_path = export_hero_glb_motion_to_usda(
            hero_glb,
            rt.kinematics,
            assets_dir,
            camera_trajectory=cam_traj,
            filename=f"{clip.clip_id}_animated.usda",
            include_studio_stage=True,
        )

    # 4. Render video via fulgur (default), caelum-core, or both (CPU preview only when opted in)
    vid_path = output_dir / clip.video_relpath
    rendered_backends: list[str] = []
    if (
        renderer in ("fulgur", "both")
        and fulgur_bin is not None
        and hero_glb.is_file()
        and rt_kin is not None
        and _render_clip_with_fulgur(
            fulgur_bin,
            hero_glb,
            rt_kin,
            cam_traj,
            vid_path,
            width=width,
            height=height,
            fps=clip.fps,
        )
    ):
        rendered_backends.append("fulgur")
    if renderer in ("caelum", "both") and hero_glb.is_file() and rt_kin is not None:
        caelum_out = (
            vid_path.with_name(f"{vid_path.stem}_caelum.mp4") if renderer == "both" else vid_path
        )
        if _render_clip_with_caelum(
            hero_glb, rt_kin, cam_traj, caelum_out, width=width, height=height, fps=clip.fps
        ):
            rendered_backends.append("caelum")
    rendered_by = "+".join(rendered_backends) if rendered_backends else "none"
    if rendered_by == "none" and allow_cpu_preview:
        vid_path = _write_cpu_preview_video(gt_kin, cam_traj, vid_path, width=width, height=height)
        rendered_by = "cpu_preview"

    sha = _sha256_file(vid_path) if vid_path.is_file() else ""
    rel_vid = (
        vid_path.relative_to(output_dir).as_posix() if vid_path.is_file() else clip.video_relpath
    )
    updated_clip = MotionBenchClip(
        clip_id=clip.clip_id,
        name=clip.name,
        tier=clip.tier,
        source_type=clip.source_type,
        character_rig=clip.character_rig,
        camera_mode=clip.camera_mode,
        frame_count=gt_kin.frame_count,
        fps=float(gt_kin.fps),
        video_relpath=rel_vid,
        video_sha256=sha,
        gt_skeleton_relpath=clip.gt_skeleton_relpath,
        gt_camera_relpath=clip.gt_camera_relpath,
        replay_npz_relpath=clip.replay_npz_relpath,
        gt_format=clip.gt_format,
        camera_convention=clip.camera_convention,
        modality=clip.modality,
        person_count=clip.person_count,
        has_3d_gt=clip.has_3d_gt,
        has_world_translation=clip.has_world_translation,
        is_walking_gait=clip.is_walking_gait,
        suites=clip.suites,
        tags=clip.tags,
        license=clip.license,
        commercial_allowed=clip.commercial_allowed,
    )
    return updated_clip, {
        "clip_id": clip.clip_id,
        "modality": clip.modality,
        "gt_source": gt_source,
        "rendered_by": rendered_by,
        "video_sha256": sha[:12],
        "animated_glb": str(anim_glb_path) if anim_glb_path else None,
        "animated_usda": str(anim_usda_path) if anim_usda_path else None,
    }


def verify_motion_bench_dataset(
    manifest: MotionBenchManifest,
    data_dir: Path,
    *,
    selected_ids: set[str] | None = None,
    require_video_sha256: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    """Verify MotionBench-v1 video clips + skeleton_only replay assets against *manifest*.

    - Every ``modality == "video"`` clip must have a non-empty file at ``video_relpath`` and,
      when ``video_sha256`` is populated, an exact SHA-256 digest match.
    - Every ``modality == "skeleton_only"`` clip (e.g. ``D01``) requires no video and must
      have a readable skeleton replay file at ``replay_npz_relpath``.
    - ``optional_external_veo_slots`` are reported transparently without blocking core checks.
    """
    errors: list[str] = []
    verified_video_ids: list[str] = []
    verified_skeleton_only_ids: list[str] = []

    for clip in manifest.clips:
        if selected_ids and clip.clip_id not in selected_ids:
            continue
        if clip.modality == "skeleton_only":
            if not clip.replay_npz_relpath:
                errors.append(f"{clip.clip_id}: skeleton_only clip missing replay_npz_relpath")
                continue
            rp = data_dir / clip.replay_npz_relpath
            if not rp.is_file() or rp.stat().st_size == 0:
                errors.append(f"{clip.clip_id}: missing or empty skeleton replay '{rp}'")
                continue
            if rp.suffix.lower() == ".npz":
                try:
                    with np.load(rp, allow_pickle=False) as zf:
                        if not zf.files:
                            errors.append(f"{clip.clip_id}: empty npz archive '{rp}'")
                            continue
                except Exception as exc:
                    errors.append(f"{clip.clip_id}: unreadable skeleton replay '{rp}': {exc}")
                    continue
            verified_skeleton_only_ids.append(clip.clip_id)
            continue

        if not clip.video_relpath:
            errors.append(f"{clip.clip_id}: video clip missing video_relpath")
            continue
        vp = data_dir / clip.video_relpath
        if not vp.is_file() or vp.stat().st_size == 0:
            errors.append(f"{clip.clip_id}: missing or empty video '{vp}'")
            continue
        if clip.video_sha256:
            actual = _sha256_file(vp)
            if actual.lower() != clip.video_sha256.lower():
                errors.append(
                    f"{clip.clip_id}: video sha256 mismatch for '{vp}' "
                    f"(expected={clip.video_sha256[:12]} actual={actual[:12]})"
                )
                continue
        elif require_video_sha256:
            errors.append(f"{clip.clip_id}: video_sha256 is empty for '{vp}'")
            continue
        verified_video_ids.append(clip.clip_id)

    summary: dict[str, Any] = {
        "verified_video_count": len(verified_video_ids),
        "verified_video_ids": verified_video_ids,
        "verified_skeleton_only_count": len(verified_skeleton_only_ids),
        "verified_skeleton_only_ids": verified_skeleton_only_ids,
        "optional_external_veo_slots": [s.to_dict() for s in manifest.optional_external_veo_slots],
        "error_count": len(errors),
        "errors": errors,
    }
    return errors, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build or verify MotionBench-v1 dataset artifacts."
    )
    parser.add_argument(
        "--manifest",
        default="benchmarks/motion_bench/manifest_v1.json",
        help="Input manifest JSON path.",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="Output/data directory for MotionBench dataset assets.",
    )
    parser.add_argument(
        "--data-dir",
        default="",
        help="Alias for --output-dir when running --verify.",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Build dataset artifacts and populate video_sha256 (default when --verify is unset).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help=(
            "Verify all 21 video clips (file + video_sha256) and skeleton_only D01 replay "
            "(.npz), exiting 20 on missing/mismatch."
        ),
    )
    parser.add_argument(
        "--require-sha256",
        action="store_true",
        help="In --verify mode, also fail if any video clip has an empty video_sha256.",
    )
    parser.add_argument(
        "--hero-rigs-dir",
        default=r"h:\dervgen\fulgur\samples\assets\models",
        help="Directory containing rigged Soldier.glb and Michelle.glb.",
    )
    parser.add_argument(
        "--bvh-dir", default="", help="Optional directory containing classic .bvh clips."
    )
    parser.add_argument(
        "--gdrive-library",
        default="",
        help="Optional Google Drive mocap library URI (e.g. gdrive:dervgen/data/datasets/mocap_library_v1) for on-demand GT pulls.",
    )
    parser.add_argument(
        "--renderer",
        choices=("fulgur", "caelum", "both"),
        default="fulgur",
        help="Renderer backend (default: fulgur).",
    )
    parser.add_argument(
        "--fulgur-bin", default="", help="Explicit path to fulgur asset-viewer binary."
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument(
        "--clips", default="", help="Comma-separated clip IDs to build/verify (default: all)."
    )
    parser.add_argument(
        "--allow-cpu-preview",
        action="store_true",
        help="Emit deterministic CPU skeleton preview videos when GPU renderers are unavailable.",
    )
    parser.add_argument(
        "--eval-subset",
        default="",
        help=(
            "Optional curated eval subset manifest (e.g. benchmarks/motion_bench/eval_subset_v1.json) "
            "to pull on-demand from --gdrive-library and stage as MotionBench assets."
        ),
    )
    parser.add_argument(
        "--eval-tier",
        default="nightly-8",
        help="Subset tier to stage when --eval-subset is given (default: nightly-8; 'all' for full subset).",
    )
    parser.add_argument(
        "--commercial-only",
        action="store_true",
        default=False,
        help="Restrict --eval-subset staging to strictly commercial-allowed SPDX clips.",
    )
    parser.add_argument("--json", action="store_true", help="Emit pure JSON summary to stdout.")
    args = parser.parse_args(argv)

    target_dir_str = str(args.output_dir or args.data_dir).strip()
    if not target_dir_str:
        parser.error("Either --output-dir or --data-dir is required.")
    out_dir = Path(target_dir_str)
    selected_ids = {s.strip() for s in args.clips.split(",") if s.strip()}

    if args.eval_subset:
        if args.verify and not args.build:
            staged_manifest_path = (
                out_dir / "manifest_v1.json"
                if (out_dir / "manifest_v1.json").is_file()
                else out_dir / "manifest_subset.json"
            )
            if not staged_manifest_path.is_file():
                subset_verify_err: dict[str, Any] = {
                    "status": "error",
                    "mode": "verify",
                    "exit_code": 20,
                    "eval_subset": str(args.eval_subset),
                    "data_dir": str(out_dir),
                    "agent_fix_hint": f"Build staged subset first into '{out_dir}'.",
                }
                if args.json:
                    print(json.dumps(subset_verify_err, indent=2))
                return 20
            staged_manifest = MotionBenchManifest.from_json(staged_manifest_path)
            errors, verify_summary = verify_motion_bench_dataset(
                staged_manifest,
                out_dir,
                selected_ids=selected_ids or None,
                require_video_sha256=bool(args.require_sha256),
            )
            exit_code = 0 if not errors else 20
            subset_verify_out: dict[str, Any] = {
                "status": "ok" if exit_code == 0 else "error",
                "mode": "verify",
                "exit_code": exit_code,
                "eval_subset": str(args.eval_subset),
                "eval_tier": args.eval_tier,
                "data_dir": str(out_dir),
                **verify_summary,
            }
            if args.json:
                print(json.dumps(subset_verify_out, indent=2))
            return exit_code

        out_dir.mkdir(parents=True, exist_ok=True)
        rigs_dir = Path(args.hero_rigs_dir)
        fulgur_bin = _find_fulgur_binary(args.fulgur_bin or None)
        subset_gdrive_lib = MocapLibraryClient(
            remote_uri=args.gdrive_library or DEFAULT_GDRIVE_MOCAP_LIBRARY_URI
        )
        staged_manifest, stage_summaries = stage_eval_subset_as_manifest(
            args.eval_subset,
            output_dir=out_dir,
            gdrive_library=subset_gdrive_lib,
            eval_tier=None if args.eval_tier == "all" else args.eval_tier,
            commercial_only=bool(args.commercial_only),
            width=args.width,
            height=args.height,
            default_renderer=args.renderer,
            selected_ids=selected_ids or None,
        )
        updated_clips: list[MotionBenchClip] = []
        for idx, clip in enumerate(staged_manifest.clips):
            if clip.person_count >= 2 or not clip.gt_skeleton_relpath:
                updated_clips.append(clip)
                continue
            gt_path = out_dir / clip.gt_skeleton_relpath
            cam_path = out_dir / clip.gt_camera_relpath
            if not (gt_path.is_file() and cam_path.is_file()):
                updated_clips.append(clip)
                continue
            gt_kin = MocapKinematics.from_npz(gt_path)
            cam_traj = build_studio_camera_trajectory(gt_kin, width=args.width, height=args.height)
            hero_glb = rigs_dir / clip.character_rig
            rt_kin: MocapKinematics | None = None
            if hero_glb.is_file():
                rig_spec = extract_glb_skeleton_spec(hero_glb)
                rt = retarget_motion_to_rig(
                    gt_kin,
                    rig_spec,
                    config=RetargetConfig(smooth_sigma_frames=0.5, apply_zero_slip_ik=False),
                )
                rt_kin = rt.kinematics
                assets_dir = out_dir / "assets" / clip.clip_id
                assets_dir.mkdir(parents=True, exist_ok=True)
                inject_motion_into_glb(
                    hero_glb, rt_kin, assets_dir / f"{clip.clip_id}_animated.glb"
                )
                export_hero_glb_motion_to_usda(
                    hero_glb,
                    rt_kin,
                    assets_dir,
                    camera_trajectory=cam_traj,
                    filename=f"{clip.clip_id}_animated.usda",
                    include_studio_stage=True,
                )
            vid_path = out_dir / f"clips/{clip.clip_id}.mp4"
            rendered_backends: list[str] = []
            if (
                args.renderer in ("fulgur", "both")
                and fulgur_bin is not None
                and hero_glb.is_file()
                and rt_kin is not None
                and _render_clip_with_fulgur(
                    fulgur_bin,
                    hero_glb,
                    rt_kin,
                    cam_traj,
                    vid_path,
                    width=args.width,
                    height=args.height,
                    fps=clip.fps,
                )
            ):
                rendered_backends.append("fulgur")
            if args.renderer in ("caelum", "both") and hero_glb.is_file() and rt_kin is not None:
                caelum_out = (
                    vid_path.with_name(f"{vid_path.stem}_caelum.mp4")
                    if args.renderer == "both"
                    else vid_path
                )
                if _render_clip_with_caelum(
                    hero_glb,
                    rt_kin,
                    cam_traj,
                    caelum_out,
                    width=args.width,
                    height=args.height,
                    fps=clip.fps,
                ):
                    rendered_backends.append("caelum")
            rendered_by = "+".join(rendered_backends) if rendered_backends else "none"
            if rendered_by == "none" and args.allow_cpu_preview:
                vid_path = _write_cpu_preview_video(
                    gt_kin, cam_traj, vid_path, width=args.width, height=args.height
                )
                rendered_by = "cpu_preview"
            if vid_path.is_file():
                sha = _sha256_file(vid_path)
                updated_clips.append(
                    MotionBenchClip(
                        clip_id=clip.clip_id,
                        name=clip.name,
                        tier=clip.tier,
                        source_type=clip.source_type,
                        character_rig=clip.character_rig,
                        camera_mode=clip.camera_mode,
                        frame_count=clip.frame_count,
                        fps=clip.fps,
                        video_relpath=vid_path.relative_to(out_dir).as_posix(),
                        video_sha256=sha,
                        gt_skeleton_relpath=clip.gt_skeleton_relpath,
                        gt_camera_relpath=clip.gt_camera_relpath,
                        replay_npz_relpath=clip.replay_npz_relpath,
                        gt_format=clip.gt_format,
                        camera_convention=clip.camera_convention,
                        modality="video",
                        person_count=clip.person_count,
                        has_3d_gt=clip.has_3d_gt,
                        has_world_translation=clip.has_world_translation,
                        is_walking_gait=clip.is_walking_gait,
                        suites=clip.suites,
                        tags=clip.tags,
                        license=clip.license,
                        commercial_allowed=clip.commercial_allowed,
                    )
                )
                stage_summaries[idx]["rendered_by"] = rendered_by
                stage_summaries[idx]["video_sha256"] = sha[:12]
            else:
                updated_clips.append(clip)
        out_subset_manifest = MotionBenchManifest(
            version=staged_manifest.version,
            drive_root=staged_manifest.drive_root,
            default_renderer=args.renderer,
            clips=tuple(updated_clips),
        )
        out_manifest_path = out_subset_manifest.to_json(out_dir / "manifest_v1.json")
        subset_build_out: dict[str, Any] = {
            "status": "ok",
            "mode": "eval_subset_build",
            "eval_subset": str(args.eval_subset),
            "eval_tier": args.eval_tier,
            "commercial_only": bool(args.commercial_only),
            "renderer": args.renderer,
            "manifest": str(out_manifest_path),
            "built_count": len(stage_summaries),
            "clips": stage_summaries,
        }
        if args.json:
            print(json.dumps(subset_build_out, indent=2))
        else:
            print(
                f"Staged eval subset ({args.eval_tier}, {len(stage_summaries)} clips) -> {out_manifest_path}"
            )
        return 0

    manifest = MotionBenchManifest.from_json(args.manifest)

    if args.verify and not args.build:
        errors, verify_summary = verify_motion_bench_dataset(
            manifest,
            out_dir,
            selected_ids=selected_ids or None,
            require_video_sha256=bool(args.require_sha256),
        )
        exit_code = 0 if not errors else 20
        payload: dict[str, Any] = {
            "status": "ok" if exit_code == 0 else "error",
            "mode": "verify",
            "exit_code": exit_code,
            "manifest": str(args.manifest),
            "data_dir": str(out_dir),
            **verify_summary,
        }
        if exit_code != 0:
            payload["agent_fix_hint"] = (
                "Stage all 21 MotionBench video clips and D01 skeleton replay .npz into "
                f"'{out_dir}' or rebuild via scripts/build_motion_bench_dataset.py --build."
            )
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            if exit_code == 0:
                print(
                    f"MotionBench-v1 verified OK "
                    f"(video={verify_summary['verified_video_count']}, "
                    f"skeleton_only={verify_summary['verified_skeleton_only_count']})."
                )
            else:
                print(f"MotionBench-v1 verification failed ({len(errors)} errors):")
                for err in errors:
                    print(f"  - {err}")
        return exit_code

    out_dir.mkdir(parents=True, exist_ok=True)
    rigs_dir = Path(args.hero_rigs_dir)
    bvh_dir = Path(args.bvh_dir) if args.bvh_dir else None
    gdrive_lib = MocapLibraryClient(remote_uri=args.gdrive_library) if args.gdrive_library else None
    fulgur_bin = _find_fulgur_binary(args.fulgur_bin or None)

    new_clips: list[MotionBenchClip] = []
    summaries: list[dict[str, Any]] = []
    for clip in manifest.clips:
        if selected_ids and clip.clip_id not in selected_ids:
            new_clips.append(clip)
            continue
        updated, info = build_gt_clip(
            clip,
            output_dir=out_dir,
            hero_rigs_dir=rigs_dir,
            bvh_dir=bvh_dir,
            renderer=args.renderer,
            fulgur_bin=fulgur_bin,
            width=args.width,
            height=args.height,
            allow_cpu_preview=args.allow_cpu_preview,
            gdrive_library=gdrive_lib,
        )
        new_clips.append(updated)
        summaries.append(info)

    out_manifest = MotionBenchManifest(
        version=manifest.version,
        drive_root=manifest.drive_root,
        default_renderer=args.renderer,
        clips=tuple(new_clips),
        optional_external_veo_slots=manifest.optional_external_veo_slots,
    )
    out_manifest_path = out_manifest.to_json(out_dir / "manifest_v1.json")

    if args.verify:
        errors, verify_summary = verify_motion_bench_dataset(
            out_manifest,
            out_dir,
            selected_ids=selected_ids or None,
            require_video_sha256=bool(args.require_sha256),
        )
        if errors:
            err_payload: dict[str, Any] = {
                "status": "error",
                "mode": "build+verify",
                "exit_code": 20,
                "manifest": str(out_manifest_path),
                "built_count": len(summaries),
                "clips": summaries,
                **verify_summary,
                "agent_fix_hint": "Some MotionBench assets are still missing or mismatched after build.",
            }
            if args.json:
                print(json.dumps(err_payload, indent=2))
            return 20

    payload = {
        "status": "ok",
        "renderer": args.renderer,
        "manifest": str(out_manifest_path),
        "built_count": len(summaries),
        "clips": summaries,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"MotionBench-v1 dataset built ({len(summaries)} entries) -> {out_manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
