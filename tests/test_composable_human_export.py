# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Tests for RFC 0093 PR-125-06: bounded MP4 IO, composable_human mode, and recon export-glb."""

from __future__ import annotations

import ast
import io
import json
import math
import sys
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from synapse.bridge import aether_bridge
from synapse.cli import main_synapse
from synapse.errors import BackendUnavailableError, ContractValidationError, ExitCode
from synapse.recon.composable_human import (
    ensure_pbr_png_textures,
    export_composable_human_glb,
    inspect_glb_summary,
)
from synapse.recon.io import (
    DEFAULT_MAX_VIDEO_FRAMES,
    DEFAULT_MAX_VIDEO_HEIGHT,
    load_video_frames,
    temporary_frame_extraction_dir,
)


def _require_aether_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """Point synapse aether_bridge to built sibling ../aether if extensions aren't global."""
    aether_bridge.reset_aether_cache()
    if aether_bridge.has_aether_geo() and aether_bridge.has_aether_asset_ir():
        return
    repo_root = Path(__file__).resolve().parent.parent
    sibling = repo_root.parent / "aether"
    if (sibling / "bazel-bin" / "python").is_dir():
        monkeypatch.setenv("AETHER_ROOT", str(sibling))
        aether_bridge.reset_aether_cache()
    if not (aether_bridge.has_aether_geo() and aether_bridge.has_aether_asset_ir()):
        pytest.skip("aether_geo and aether_asset_ir native extensions are unavailable")


def _make_humanoid_proxy_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a multi-triangle dual-band humanoid mesh with valid UVs and normals."""
    verts = np.array(
        [
            [-0.2, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.2, 0.6, 0.0],
            [-0.2, 0.6, 0.0],
            [-0.25, 0.65, 0.0],
            [0.25, 0.65, 0.0],
            [0.25, 1.45, 0.0],
            [-0.25, 1.45, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 5, 6],
            [4, 6, 7],
        ],
        dtype=np.int32,
    )
    normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (len(verts), 1))
    uvs = np.clip(verts[:, :2], 0.0, 1.0)
    return verts, faces, normals, uvs


def test_bounded_video_frames_temporal_and_resolution_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR-125-06: load_video_frames caps frames <= 300 with uniform sampling & <= 2160p."""
    # 1. Temporal cap (360 frames -> uniformly subsampled to DEFAULT_MAX_VIDEO_FRAMES=300)
    arr_long = np.zeros((360, 16, 16, 3), dtype=np.uint8)
    for t in range(360):
        arr_long[t, ..., 0] = t % 256
    npy_long = tmp_path / "walk_360.npy"
    np.save(npy_long, arr_long)

    frames, meta = load_video_frames(npy_long)
    assert DEFAULT_MAX_VIDEO_FRAMES == 300
    assert DEFAULT_MAX_VIDEO_HEIGHT == 2160
    assert frames.shape[0] == 300
    assert meta.frame_count == 300
    # Verify uniform span reaches last frame (359 % 256 == 103) rather than tail truncation
    assert int(frames[0, 0, 0, 0]) == 0
    assert int(frames[-1, 0, 0, 0]) == (359 % 256)

    # 2. Resolution cap (> 2160p downscaled proportionally)
    hi_dir = tmp_path / "hi_frames"
    hi_dir.mkdir()
    np.save(hi_dir / "f_000.npy", np.full((2400, 3200, 3), 180, dtype=np.uint8))
    hi_frames, hi_meta = load_video_frames(hi_dir)
    assert hi_frames.shape[1] <= 2160
    assert hi_frames.shape[2] <= 3840
    assert hi_meta.height <= 2160

    # 3. Mock cv2 .mp4 container decoding with > 300 frames -> bounded uniform read
    class _FakeCap:
        def __init__(self, _path: str) -> None:
            self._idx = 0

        def isOpened(self) -> bool:  # noqa: N802
            return True

        def get(self, prop_id: int) -> float:
            if prop_id == 5:  # CAP_PROP_FPS
                return 24.0
            if prop_id == 7:  # CAP_PROP_FRAME_COUNT
                return 450.0
            return 0.0

        def read(self) -> tuple[bool, np.ndarray]:
            if self._idx >= 450:
                return False, np.empty((0, 0, 3), dtype=np.uint8)
            frame = np.full((24, 32, 3), self._idx % 200, dtype=np.uint8)
            self._idx += 1
            return True, frame

        def release(self) -> None:
            return

    fake_cv2 = types.SimpleNamespace(
        CAP_PROP_FPS=5,
        CAP_PROP_FRAME_COUNT=7,
        COLOR_BGR2RGB=4,
        VideoCapture=_FakeCap,
        cvtColor=lambda img, _code: img[..., ::-1].copy(),
        resize=lambda img, sz, interpolation=None: np.zeros((sz[1], sz[0], 3), dtype=img.dtype),
        INTER_AREA=3,
    )
    mp4_path = tmp_path / "walk.mp4"
    mp4_path.write_bytes(b"ftypmp42")
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "cv2", fake_cv2)
        mp4_frames, mp4_meta = load_video_frames(mp4_path)
    assert mp4_frames.shape == (300, 24, 32, 3)
    assert mp4_meta.codec == "mp4"
    assert abs(mp4_meta.fps - 24.0) < 1e-6

    # 4. Temporary frame directory cleanup helper
    created_path: Path | None = None
    with temporary_frame_extraction_dir() as ext_dir:
        created_path = ext_dir
        assert ext_dir.is_dir()
    assert created_path is not None and not created_path.exists()


def test_albedo_npy_to_png_resolution(tmp_path: Path) -> None:
    """PR-125-06: ensure_pbr_png_textures resolves fallback albedo.npy into textures/albedo.png."""
    albedo = np.full((16, 16, 3), 0.75, dtype=np.float32)
    np.save(tmp_path / "albedo.npy", albedo)
    resolved = ensure_pbr_png_textures(tmp_path)
    assert "albedo" in resolved
    assert resolved["albedo"].is_file()
    assert resolved["albedo"].name == "albedo.png"


@pytest.mark.external_data
def test_recon_export_glb_and_composable_human_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """G125-01: recon export-glb emits >=2 SubMeshes, u16 JOINTS_0, skins, animations, manifest."""
    _require_aether_root(monkeypatch)
    verts, faces, normals, uvs = _make_humanoid_proxy_mesh()
    joints = [
        {"name": "pelvis", "parent_index": -1, "position": [0.0, 0.9, 0.0]},
        {"name": "spine", "parent_index": 0, "position": [0.0, 0.2, 0.0]},
    ]
    bone_indices = np.tile(np.array([[0, 1, 0, 0]], dtype=np.int32), (len(verts), 1))
    bone_weights = np.tile(np.array([[0.7, 0.3, 0.0, 0.0]], dtype=np.float64), (len(verts), 1))

    payload_path = tmp_path / "character_payload.npz"
    np.savez(
        payload_path,
        vertices=verts,
        faces=faces,
        normals=normals,
        uvs=uvs,
        bone_indices=bone_indices,
        bone_weights=bone_weights,
        joints=np.array(json.dumps(joints)),
        submeshes=np.array(
            json.dumps(
                [
                    {"vertex_offset": 0, "index_start": 0, "index_count": 6, "material_index": 0},
                    {"vertex_offset": 0, "index_start": 6, "index_count": 6, "material_index": 1},
                ]
            )
        ),
        materials=np.array(
            json.dumps(
                [
                    {"name": "body_skin", "base_color_factor": [0.85, 0.7, 0.6, 1.0]},
                    {"name": "apparel_outer", "base_color_factor": [0.1, 0.2, 0.6, 1.0]},
                ]
            )
        ),
    )

    out_glb = tmp_path / "out" / "character.glb"
    captured = io.StringIO()
    with patch("sys.stdout", captured):
        rc = main_synapse(
            [
                "--json",
                "recon",
                "export-glb",
                "--input",
                str(payload_path),
                "--output",
                str(out_glb),
            ]
        )
    assert rc == 0, captured.getvalue()
    assert out_glb.is_file()
    manifest_file = out_glb.parent / "wardrobe_manifest.json"
    assert manifest_file.is_file()

    summary = inspect_glb_summary(out_glb)
    assert summary["submesh_count"] >= 2
    assert summary["has_u16_joints"] is True
    assert summary["skin_count"] >= 1
    assert summary["animation_count"] >= 1
    assert summary["has_wearable_manifest"] is True
    manifest_disk = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert len(manifest_disk["parts"]) == 2
    assert manifest_disk == summary["wearable_manifest"]


@pytest.mark.external_data
def test_recon_export_glb_negative_invalid_joints_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NEG-125-01: stripped skin/JOINTS_0 or NaN/-1/oob MeshIR.joints fails non-zero cleanly."""
    _require_aether_root(monkeypatch)
    verts, faces, normals, uvs = _make_humanoid_proxy_mesh()
    joints = [{"name": "pelvis", "parent_index": -1, "position": [0.0, 0.9, 0.0]}]
    good_weights = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64), (len(verts), 1))

    # Case A: stripped JOINTS_0 / skins
    stripped_npz = tmp_path / "stripped.npz"
    np.savez(stripped_npz, vertices=verts, faces=faces, normals=normals, uvs=uvs)
    out_bad = tmp_path / "bad.glb"
    rc_stripped = main_synapse(
        ["--json", "recon", "export-glb", "--input", str(stripped_npz), "--output", str(out_bad)]
    )
    assert rc_stripped == int(ExitCode.CONTRACT_ERROR)
    assert not out_bad.exists()

    # Case B: NaN, negative (-1.0), and out-of-bounds float joint indices in NPZ
    for label, bad_val in (("nan", float("nan")), ("neg", -1.0), ("oob", 5.0)):
        bad_idx = np.zeros((len(verts), 4), dtype=np.float64)
        bad_idx[0, 0] = bad_val
        bad_npz = tmp_path / f"bad_{label}.npz"
        np.savez(
            bad_npz,
            vertices=verts,
            faces=faces,
            bone_indices=bad_idx,
            bone_weights=good_weights,
            joints=np.array(json.dumps(joints)),
        )
        rc = main_synapse(
            [
                "--json",
                "recon",
                "export-glb",
                "--input",
                str(bad_npz),
                "--output",
                str(tmp_path / f"{label}.glb"),
            ]
        )
        assert rc == int(ExitCode.CONTRACT_ERROR), f"{label} should fail with CONTRACT_ERROR"

    # Case C: SceneIR JSON invalid MeshIR::joints rejected via aether_asset_ir
    scene_bad = {
        "schemaVersion": 2,
        "meshes": [
            {
                "name": "body",
                "positions": verts.flatten().tolist(),
                "indices": faces.flatten().tolist(),
                "joints": [-1.0, 0.0, 0.0, 0.0] * len(verts),
                "boneWeights": [1.0, 0.0, 0.0, 0.0] * len(verts),
            }
        ],
        "skeleton": {"bones": [{"name": "pelvis", "parentIndex": -1, "position": [0.0, 0.9, 0.0]}]},
    }
    scene_json_path = tmp_path / "scene_bad.json"
    scene_json_path.write_text(json.dumps(scene_bad), encoding="utf-8")
    with pytest.raises(ContractValidationError):
        export_composable_human_glb(
            glb_path=tmp_path / "scene_bad.glb",
            scene_ir_dict=scene_bad,
            require_skinning=True,
        )
    rc_scene = main_synapse(
        [
            "--json",
            "recon",
            "export-glb",
            "--input",
            str(scene_json_path),
            "--output",
            str(tmp_path / "scene_bad_cli.glb"),
        ]
    )
    assert rc_scene == int(ExitCode.CONTRACT_ERROR)


def _make_parallax_video(num_frames: int = 6, h: int = 64, w: int = 64) -> np.ndarray:
    """Generate multi-view video frames of a textured 3D sphere with real parallax."""
    frames = np.zeros((num_frames, h, w, 3), dtype=np.uint8)
    fx = fy = float(w) * 0.8
    cx, cy = w / 2.0, h / 2.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    dx = (xx - cx) / fx
    dy = (yy - cy) / fy
    dz = np.ones_like(dx)
    dn = np.sqrt(dx * dx + dy * dy + dz * dz)
    rd_cam = np.stack([dx / dn, dy / dn, dz / dn], axis=-1)
    for i in range(num_frames):
        theta = math.radians(-25.0 + i * (50.0 / max(num_frames - 1, 1)))
        cam_pos = np.array(
            [2.2 * math.sin(theta), 0.25 * math.sin(2.0 * theta), 2.2 * math.cos(theta)]
        )
        z_axis = -cam_pos / np.linalg.norm(cam_pos)
        up = np.array([0.0, 1.0, 0.0])
        x_axis = np.cross(up, z_axis)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        rot = np.stack([x_axis, y_axis, z_axis], axis=0)
        rd = np.einsum("ji,hwj->hwi", rot, rd_cam)
        b = np.sum(rd * cam_pos, axis=-1)
        c = float(np.dot(cam_pos, cam_pos)) - 0.85**2
        disc = b * b - c
        hit = disc > 0.0
        t_hit = np.where(hit, -b - np.sqrt(np.maximum(disc, 0.0)), 1e9)
        pts = cam_pos + rd * t_hit[..., None]
        tex_r = 128.0 + 60.0 * np.sin(14.0 * pts[..., 0]) * np.cos(14.0 * pts[..., 1])
        tex_g = 128.0 + 60.0 * np.cos(16.0 * pts[..., 1]) * np.sin(15.0 * pts[..., 2])
        tex_b = 128.0 + 60.0 * np.sin(18.0 * pts[..., 2]) * np.cos(13.0 * pts[..., 0])
        img = np.full((h, w, 3), 20, dtype=np.uint8)
        img[hit, 0] = np.clip(tex_r[hit], 30.0, 250.0).astype(np.uint8)
        img[hit, 1] = np.clip(tex_g[hit], 30.0, 250.0).astype(np.uint8)
        img[hit, 2] = np.clip(tex_b[hit], 30.0, 250.0).astype(np.uint8)
        frames[i] = img
    return frames


@pytest.mark.slow
@pytest.mark.external_data
def test_recon_invert_video_mode_composable_human_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """G125-01: synapse recon invert-video --mode composable_human produces multi-SubMesh .glb."""
    _require_aether_root(monkeypatch)

    video = _make_parallax_video(num_frames=6, h=64, w=64)
    vid_path = tmp_path / "walk.npy"
    np.save(vid_path, video)
    out_dir = tmp_path / "recon_out"

    captured = io.StringIO()
    with patch("sys.stdout", captured):
        rc = main_synapse(
            [
                "--json",
                "recon",
                "invert-video",
                "--mode",
                "composable_human",
                "--video",
                str(vid_path),
                "--output",
                str(out_dir),
                "--target-faces",
                "400",
            ]
        )
    assert rc == 0, captured.getvalue()
    payload = json.loads(captured.getvalue().strip())
    assert payload["mode"] == "composable_human"
    assert payload["submesh_count"] >= 2
    assert payload["has_u16_joints"] is True
    assert payload["has_skin"] is True
    assert payload["animation_count"] >= 1
    assert payload["has_wearable_manifest"] is True
    assert (out_dir / "character.glb").is_file()
    assert (out_dir / "wardrobe_manifest.json").is_file()
    assert (out_dir / "textures" / "albedo.png").is_file()


def test_g125_13_ast_no_python_mesh_loops_in_composable_human() -> None:
    """G125-13: composable_human.py contains zero Python for/while loops over vertices/faces."""
    repo_root = Path(__file__).resolve().parent.parent
    src_path = repo_root / "python" / "synapse" / "recon" / "composable_human.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    banned_targets = {"verts", "vertices", "faces", "tris", "bone_indices", "bone_weights"}
    for node in ast.walk(tree):
        if isinstance(node, ast.For):
            iter_dump = ast.dump(node.iter)
            for name in banned_targets:
                assert name not in iter_dump, f"Disallowed mesh loop over {name} at line {node.lineno}"


def test_neg_125_01_fail_closed_validation_and_backend_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NEG-125-01 (CI-safe): invalid joints/stripped skin fail-closed even before native GLB write."""
    verts, faces, normals, uvs = _make_humanoid_proxy_mesh()
    joints = [{"name": "pelvis", "parent_index": -1, "position": [0.0, 0.9, 0.0]}]
    good_weights = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64), (len(verts), 1))

    # Stripped skinning must raise ContractValidationError (10)
    stripped_npz = tmp_path / "stripped_ci.npz"
    np.savez(stripped_npz, vertices=verts, faces=faces, normals=normals, uvs=uvs)
    assert (
        main_synapse(
            [
                "--json",
                "recon",
                "export-glb",
                "--input",
                str(stripped_npz),
                "--output",
                str(tmp_path / "out.glb"),
            ]
        )
        == int(ExitCode.CONTRACT_ERROR)
    )

    # NaN / negative / OOB joints must raise ContractValidationError (10)
    for bad_val in (float("nan"), -1.0, 99.0):
        bad_idx = np.zeros((len(verts), 4), dtype=np.float64)
        bad_idx[0, 0] = bad_val
        with pytest.raises(ContractValidationError):
            export_composable_human_glb(
                glb_path=tmp_path / "bad.glb",
                vertices=verts,
                faces=faces,
                joints=joints,
                bone_indices=bad_idx,
                bone_weights=good_weights,
                require_skinning=True,
            )

    # When native aether_geo is missing after validation passes -> BackendUnavailableError (30)
    with monkeypatch.context() as m:
        m.setattr(aether_bridge, "get_aether_geo", lambda: None)
        valid_idx = np.zeros((len(verts), 4), dtype=np.int32)
        with pytest.raises(BackendUnavailableError):
            export_composable_human_glb(
                glb_path=tmp_path / "missing_backend.glb",
                vertices=verts,
                faces=faces,
                joints=joints,
                bone_indices=valid_idx,
                bone_weights=good_weights,
                require_skinning=True,
            )
