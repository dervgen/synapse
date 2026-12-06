"""Horizon 15 (PR-RU10) cross-repo upstream reuse parity and fail-closed gates.

Verifies G-RU1 through G-RU6 across:
  - @aether//render_math (L2 SH basis, irradiance, rotation, Cryptomatte MD5)
  - @aether//io & meshoptimizer (QEM decimation, vertex compaction, OBJ/glTF load)
  - @caelum (Cryptomatte MD5 bit parity, FGPPBatchSession Track-A export & validation)
  - @fulgur (diff_raster albedo optimization, RenderGraph Picking R32_UINT & FGPP C-ABI,
    GaussianSplatPass 256B layout & live Vulkan Lavapipe preview vs NumPy Oracle)
  - Anti-cheat static AST gates, cold-import isolation, and fail-closed exit 30/50.

Set ``SYNAPSE_REQUIRE_UPSTREAM_BACKENDS=1`` to forbid skips and fail closed if any
upstream compiled extension or runtime ICD is missing.
"""

from __future__ import annotations

import ast
import base64
import importlib
import importlib.util
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REQUIRE_ENV = "SYNAPSE_REQUIRE_UPSTREAM_BACKENDS"
_REPO_ROOT = Path(__file__).resolve().parent.parent


def _is_strict_upstream() -> bool:
    return os.environ.get(_REQUIRE_ENV, "").strip().lower() in ("1", "true", "yes")


def _require_module(module_name: str, attr_path: str | None = None) -> Any:
    """Import ``module_name`` or skip unless ``SYNAPSE_REQUIRE_UPSTREAM_BACKENDS=1``."""
    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:
        if _is_strict_upstream():
            pytest.fail(f"{_REQUIRE_ENV}=1 but {module_name!r} failed to import: {exc}")
        pytest.skip(f"Optional upstream dependency {module_name!r} unavailable: {exc}")

    if attr_path is not None:
        cur: Any = mod
        for part in attr_path.split("."):
            cur = getattr(cur, part, None)
            if cur is None:
                if _is_strict_upstream():
                    pytest.fail(f"{_REQUIRE_ENV}=1 but {module_name}.{attr_path} is missing")
                pytest.skip(f"Optional symbol {module_name}.{attr_path} unavailable")
    return mod


def _ensure_lavapipe_env() -> None:
    """Ensure headless SDL & Lavapipe Vulkan ICD are configured when Vulkan is probed."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    if "VK_ICD_FILENAMES" not in os.environ:
        for icd_path in (
            "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
            "/usr/share/vulkan/icd.d/lvp_icd.json",
            "/usr/lib/x86_64-linux-gnu/vulkan/icd.d/lvp_icd.json",
            "/usr/local/share/vulkan/icd.d/lvp_icd.x86_64.json",
        ):
            if Path(icd_path).is_file():
                os.environ["VK_ICD_FILENAMES"] = icd_path
                break


def _load_prepare_datasets() -> Any:
    script_path = _REPO_ROOT / "scripts" / "prepare_datasets.py"
    spec = importlib.util.spec_from_file_location("synapse_prepare_datasets_ru10", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_icosphere(subdivisions: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Construct a closed watertight unit icosphere for QEM decimation parity tests."""
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    raw_verts = [
        (-1.0, phi, 0.0),
        (1.0, phi, 0.0),
        (-1.0, -phi, 0.0),
        (1.0, -phi, 0.0),
        (0.0, -1.0, phi),
        (0.0, 1.0, phi),
        (0.0, -1.0, -phi),
        (0.0, 1.0, -phi),
        (phi, 0.0, -1.0),
        (phi, 0.0, 1.0),
        (-phi, 0.0, -1.0),
        (-phi, 0.0, 1.0),
    ]
    verts = np.asarray(raw_verts, dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.asarray(
        [
            (0, 11, 5),
            (0, 5, 1),
            (0, 1, 7),
            (0, 7, 10),
            (0, 10, 11),
            (1, 5, 9),
            (5, 11, 4),
            (11, 10, 2),
            (10, 7, 6),
            (7, 1, 8),
            (3, 9, 4),
            (3, 4, 2),
            (3, 2, 6),
            (3, 6, 8),
            (3, 8, 9),
            (4, 9, 5),
            (2, 4, 11),
            (6, 2, 10),
            (8, 6, 7),
            (9, 8, 1),
        ],
        dtype=np.int32,
    )

    verts_list = verts.tolist()

    def _mid(
        a: int,
        b: int,
        cache: dict[tuple[int, int], int],
    ) -> int:
        key = (a, b) if a < b else (b, a)
        if key in cache:
            return cache[key]
        pa = np.asarray(verts_list[a], dtype=np.float64)
        pb = np.asarray(verts_list[b], dtype=np.float64)
        pm = 0.5 * (pa + pb)
        pm /= max(float(np.linalg.norm(pm)), 1e-12)
        idx = len(verts_list)
        verts_list.append(pm.tolist())
        cache[key] = idx
        return idx

    for _ in range(subdivisions):
        midpoint_cache: dict[tuple[int, int], int] = {}
        new_faces: list[tuple[int, int, int]] = []
        for i0, i1, i2 in faces.tolist():
            a = _mid(i0, i1, midpoint_cache)
            b = _mid(i1, i2, midpoint_cache)
            c = _mid(i2, i0, midpoint_cache)
            new_faces.extend([(i0, a, c), (i1, b, a), (i2, c, b), (a, b, c)])
        faces = np.asarray(new_faces, dtype=np.int32)

    return np.asarray(verts_list, dtype=np.float32), faces


def _symmetric_chamfer_mean_l2(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    """Compute exact symmetric mean L2 Chamfer distance between two point sets."""
    a = np.asarray(pts_a, dtype=np.float64)
    b = np.asarray(pts_b, dtype=np.float64)
    diff = a[:, None, :] - b[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    d_ab = float(np.mean(np.min(dist, axis=1)))
    d_ba = float(np.mean(np.min(dist, axis=0)))
    return 0.5 * (d_ab + d_ba)


def _write_minimal_gltf_quad(path: Path) -> None:
    """Write a self-contained embedded glTF 2.0 two-triangle quad mesh."""
    positions = np.array(
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    ).tobytes()
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16).tobytes()
    blob = positions + indices
    uri = "data:application/octet-stream;base64," + base64.b64encode(blob).decode("ascii")
    gltf = {
        "asset": {"version": "2.0", "generator": "synapse-ru10-test"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "quad"}],
        "meshes": [
            {
                "name": "quad_mesh",
                "primitives": [{"attributes": {"POSITION": 0}, "indices": 1}],
            }
        ],
        "buffers": [{"uri": uri, "byteLength": len(blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(positions), "target": 34962},
            {
                "buffer": 0,
                "byteOffset": len(positions),
                "byteLength": len(indices),
                "target": 34963,
            },
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 4,
                "type": "VEC3",
                "min": [-1.0, -1.0, 0.0],
                "max": [1.0, 1.0, 0.0],
            },
            {
                "bufferView": 1,
                "componentType": 5123,
                "count": 6,
                "type": "SCALAR",
            },
        ],
    }
    path.write_text(json.dumps(gltf, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# G-RU3 Cross-Repo Parity Tests (7 domains)
# ---------------------------------------------------------------------------


@pytest.mark.external_data
def test_ru_gate_cryptomatte_md5_parity() -> None:
    """Bit-exact Psyop Cryptomatte MD5 hash parity across aether, caelum, and synapse."""
    aether_geo = _require_module("aether_geo", "cryptomatte_name_hash_u32")
    caelum_native = _require_module("caelum._native", "require_backend")
    from synapse.render_core.rasterizer import entity_hash

    try:
        be = caelum_native.require_backend()
    except Exception as exc:
        if _is_strict_upstream():
            pytest.fail(f"{_REQUIRE_ENV}=1 but caelum native backend unavailable: {exc}")
        pytest.skip(f"caelum native backend unavailable: {exc}")

    test_names = ["Sphere", "/World/Hero", "cube_01", "mat_metal", "材质A", ""]
    for name in test_names:
        caelum_f32 = float(be.integrators.cryptomatte_name_hash(name))
        caelum_u32 = struct.unpack("<I", struct.pack("<f", caelum_f32))[0]
        aether_u32 = int(aether_geo.cryptomatte_name_hash_u32(name))
        synapse_u32 = int(entity_hash(name))
        assert caelum_u32 == aether_u32 == synapse_u32, (
            f"Cryptomatte hash mismatch for {name!r}: "
            f"caelum={caelum_u32:#x}, aether={aether_u32:#x}, synapse={synapse_u32:#x}"
        )


@pytest.mark.external_data
def test_ru_gate_l2_sh_basis_irradiance_and_rotation_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L2 SH basis, Ramamoorthi-Hanrahan irradiance, and SO(3) norm conservation parity."""
    aether_geo = _require_module("aether_geo", "evaluate_sh_irradiance_batch")
    from synapse.bridge import aether_bridge
    from synapse.recon.delight import evaluate_spherical_harmonics_basis

    rng = np.random.default_rng(101)
    normals = rng.normal(size=(64, 3)).astype(np.float32)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    basis_native = evaluate_spherical_harmonics_basis(normals)
    with monkeypatch.context() as mp:
        mp.setattr(aether_bridge, "get_aether_geo", lambda: None)
        basis_oracle = evaluate_spherical_harmonics_basis(normals)
    np.testing.assert_allclose(basis_native, basis_oracle, atol=1e-5, rtol=1e-5)

    sh_coeffs = rng.normal(size=(9, 3)).astype(np.float32)
    sh_coeffs[0] = np.array([1.5, 1.2, 0.9], dtype=np.float32)
    irr_native = np.asarray(aether_geo.evaluate_sh_irradiance_batch(sh_coeffs, normals))
    a_weights = np.array([math.pi] + [2.0 * math.pi / 3.0] * 3 + [math.pi / 4.0] * 5)
    irr_oracle = np.maximum(0.0, basis_oracle @ (sh_coeffs * a_weights[:, None]))
    np.testing.assert_allclose(irr_native, irr_oracle, atol=1e-5, rtol=1e-5)

    rot_z_90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    theta = 0.65
    rot_x = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(theta), -math.sin(theta)],
            [0.0, math.sin(theta), math.cos(theta)],
        ],
        dtype=np.float32,
    )
    norm_orig = float(aether_geo.sh_norm(sh_coeffs))
    for rot_mat in (rot_z_90, rot_x @ rot_z_90):
        sh_rot = np.asarray(aether_geo.rotate_sh(sh_coeffs, rot_mat), dtype=np.float32)
        norm_rot = float(aether_geo.sh_norm(sh_rot))
        assert abs(norm_rot - norm_orig) <= 1e-5


@pytest.mark.external_data
def test_ru_gate_qem_simplify_manifold_and_chamfer_parity() -> None:
    """meshoptimizer QEM + vertex compaction matches topology and Chamfer <= 5% diag."""
    _require_module("aether_geo", "simplify_mesh")
    from synapse.recon.geometry import check_manifold
    from synapse.recon.geometry.decimate import decimate_mesh
    from synapse.render_core.mesh import compact_mesh_vertices

    verts, faces = _build_icosphere(subdivisions=3)
    assert len(faces) == 1280
    target_faces = 320

    v_nat, f_nat = decimate_mesh(verts, faces, target_faces, backend="native")
    v_py, _f_py = decimate_mesh(verts, faces, target_faces, backend="python")

    assert 0 < len(f_nat) <= target_faces + 32
    assert check_manifold(v_nat, f_nat) is True
    # Zero isolated vertices
    assert len(np.unique(f_nat)) == len(v_nat)
    # Zero degenerate triangles
    tris = v_nat[f_nat]
    areas = 0.5 * np.linalg.norm(
        np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]),
        axis=-1,
    )
    assert float(np.min(areas)) > 1e-7

    bbox_diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    chamfer = _symmetric_chamfer_mean_l2(v_nat, v_py)
    assert chamfer <= 0.05 * bbox_diag

    # Explicit vertex compaction sanity on orphan vertex
    v_orphan = np.vstack([v_nat, np.array([[99.0, 99.0, 99.0]], dtype=v_nat.dtype)])
    v_comp, f_comp = compact_mesh_vertices(v_orphan, f_nat)
    assert len(v_comp) == len(v_nat)
    assert int(np.max(f_comp)) == len(v_comp) - 1


@pytest.mark.external_data
def test_ru_gate_mesh_load_obj_and_gltf_no_trimesh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """@aether//io loads OBJ with Oracle bbox parity and loads glTF without trimesh."""
    _require_module("aether_geo", "load_mesh")
    from synapse.bench.model_loader import load_mesh
    from synapse.bridge import aether_bridge
    from synapse.models.loader import load_model
    from synapse.render_core.mesh import load_obj, mesh_data_from_native

    obj_path = tmp_path / "tetra.obj"
    obj_path.write_text(
        "\n".join(
            [
                "v 0.0 0.0 0.0",
                "v 1.0 0.0 0.0",
                "v 0.0 1.0 0.0",
                "v 0.0 0.0 1.0",
                "f 1 3 2",
                "f 1 2 4",
                "f 2 3 4",
                "f 3 1 4",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    native_dict = aether_bridge.native_load_mesh(obj_path)
    assert native_dict is not None
    mesh_native = mesh_data_from_native("tetra", native_dict)
    with monkeypatch.context() as mp:
        mp.setattr(aether_bridge, "get_aether_geo", lambda: None)
        mesh_py = load_obj(obj_path)

    assert mesh_native.num_faces == mesh_py.num_faces == 4
    assert mesh_native.num_vertices == mesh_py.num_vertices
    np.testing.assert_allclose(mesh_native.bounding_box()[0], mesh_py.bounding_box()[0], atol=1e-5)
    np.testing.assert_allclose(mesh_native.bounding_box()[1], mesh_py.bounding_box()[1], atol=1e-5)

    gltf_path = tmp_path / "quad.gltf"
    _write_minimal_gltf_quad(gltf_path)
    monkeypatch.setitem(sys.modules, "trimesh", None)

    asset = load_model(gltf_path, normalize=False)
    bench_mesh = load_mesh(str(gltf_path), normalize=False)
    assert len(asset.faces) == 2
    assert len(asset.vertices) == 4
    assert bench_mesh.num_faces == 2


@pytest.mark.external_data
def test_ru_gate_fulgur_diff_raster_albedo_optimization_parity() -> None:
    """fulgur.diff_raster inverse albedo matches AnalyticUVInverseOptimizer within 1 dB."""
    _require_module("fulgur.diff_raster", "optimize_albedo")
    from synapse.recon.loop import (
        AnalyticUVInverseOptimizer,
        InverseOptimConfig,
        create_inverse_optimizer,
    )

    res = 16
    img_sz = 16
    n_views = 6

    uu, vv = np.meshgrid(
        np.linspace(0.0, 1.0, res, dtype=np.float32),
        np.linspace(0.0, 1.0, res, dtype=np.float32),
        indexing="xy",
    )
    gt_albedo = np.stack(
        [
            0.15 + 0.70 * np.sin(uu * 3.0) ** 2,
            0.15 + 0.70 * np.cos(vv * 3.0) ** 2,
            0.20 + 0.60 * uu,
        ],
        axis=-1,
    ).astype(np.float32)

    pix_coord = np.clip((np.arange(img_sz, dtype=np.float32) + 0.25) / float(res - 1), 0.0, 1.0)
    pu, pv = np.meshgrid(pix_coord, pix_coord, indexing="xy")
    uv_single = np.stack([pu, pv], axis=-1)
    uv_maps = np.broadcast_to(uv_single[None, ...], (n_views, img_sz, img_sz, 2)).copy()
    normals_single = np.zeros((img_sz, img_sz, 3), dtype=np.float32)
    normals_single[..., 2] = 1.0
    normals = np.broadcast_to(normals_single[None, ...], (n_views, img_sz, img_sz, 3)).copy()

    angles = np.linspace(0.0, 1.6, n_views, dtype=np.float32)
    light_dirs = np.stack(
        [0.45 * np.cos(angles), 0.45 * np.sin(angles), np.full(n_views, 0.85, dtype=np.float32)],
        axis=-1,
    )
    light_dirs /= np.linalg.norm(light_dirs, axis=-1, keepdims=True)

    cfg_fulgur = InverseOptimConfig(
        renderer_backend="fulgur_slang_ad",
        strict_backend=True,
        texture_resolution=res,
        max_iterations=200,
        learning_rate=0.45,
        tv_weight=0.005,
        convergence_threshold=1e-6,
    )
    cfg_oracle = InverseOptimConfig(
        renderer_backend="numpy_oracle",
        texture_resolution=res,
        max_iterations=200,
        learning_rate=0.45,
        tv_weight=0.005,
        convergence_threshold=1e-6,
    )
    opt_fulgur = create_inverse_optimizer(cfg_fulgur)
    opt_oracle = create_inverse_optimizer(cfg_oracle)
    assert isinstance(opt_oracle, AnalyticUVInverseOptimizer)

    clean_frames = opt_oracle._render(gt_albedo, normals, uv_maps, light_dirs)
    rng = np.random.default_rng(7)
    frames = np.clip(
        clean_frames + rng.normal(0.0, 0.03, size=clean_frames.shape).astype(np.float32),
        0.0,
        1.0,
    )

    res_fulgur = opt_fulgur.optimize_material_from_video(
        frames, normals, uv_maps, light_dirs=light_dirs
    )
    res_oracle = opt_oracle.optimize_material_from_video(
        frames, normals, uv_maps, light_dirs=light_dirs
    )

    gain_fulgur = res_fulgur.psnr_after_db - res_fulgur.psnr_before_db
    gain_oracle = res_oracle.psnr_after_db - res_oracle.psnr_before_db
    assert gain_fulgur >= 6.0, f"fulgur gain too small: {gain_fulgur:.2f} dB"
    assert gain_oracle >= 6.0, f"oracle gain too small: {gain_oracle:.2f} dB"
    assert abs(res_fulgur.psnr_after_db - res_oracle.psnr_after_db) <= 1.0
    assert float(np.max(np.abs(res_fulgur.albedo_map - res_oracle.albedo_map))) <= 0.01
    assert res_fulgur.backend_used == "fulgur_slang_ad"
    assert isinstance(res_fulgur.used_slang_kernel, bool)


@pytest.mark.external_data
def test_ru_gate_fulgur_diff_raster_gradient_fd_parity() -> None:
    """PR-027-21 / G027-11: live fulgur.diff_raster gradient matches central finite diff < 1e-4."""
    _require_module("fulgur.diff_raster", "evaluate_albedo_gradient")
    from synapse.recon.loop import (
        FulgurSlangADRendererAdapter,
        InverseOptimConfig,
        create_inverse_optimizer,
        verify_slang_ad_gradient_finite_diff,
    )

    res = 4
    img_sz = 4
    n_views = 4

    uu, vv = np.meshgrid(
        np.linspace(0.0, 1.0, res, dtype=np.float32),
        np.linspace(0.0, 1.0, res, dtype=np.float32),
        indexing="xy",
    )
    albedo = np.stack(
        [
            0.45 + 0.40 * uu,
            0.50 + 0.35 * vv,
            0.55 + 0.30 * (uu * vv),
        ],
        axis=-1,
    ).astype(np.float32)

    pix_coord = np.clip((np.arange(img_sz, dtype=np.float32) + 0.25) / float(res - 1), 0.0, 1.0)
    pu, pv = np.meshgrid(pix_coord, pix_coord, indexing="xy")
    uv_single = np.stack([pu, pv], axis=-1)
    uv_maps = np.broadcast_to(uv_single[None, ...], (n_views, img_sz, img_sz, 2)).copy()
    normals_single = np.zeros((img_sz, img_sz, 3), dtype=np.float32)
    normals_single[..., 2] = 1.0
    normals = np.broadcast_to(normals_single[None, ...], (n_views, img_sz, img_sz, 3)).copy()

    angles = np.linspace(0.0, 1.2, n_views, dtype=np.float32)
    light_dirs = np.stack(
        [0.35 * np.cos(angles), 0.35 * np.sin(angles), np.full(n_views, 0.90, dtype=np.float32)],
        axis=-1,
    )
    light_dirs /= np.linalg.norm(light_dirs, axis=-1, keepdims=True)
    rng = np.random.default_rng(27)
    frames = rng.uniform(0.05, 0.25, (n_views, img_sz, img_sz, 3)).astype(np.float32)
    mask = np.ones((n_views, img_sz, img_sz), dtype=np.float32)

    cfg = InverseOptimConfig(
        renderer_backend="fulgur_slang_ad",
        strict_backend=True,
        texture_resolution=res,
        tv_weight=0.002,
    )
    adapter = create_inverse_optimizer(cfg)
    assert isinstance(adapter, FulgurSlangADRendererAdapter)

    single = adapter.evaluate_loss_and_gradient(
        albedo, frames, normals, uv_maps, light_dirs=light_dirs, mask=mask
    )
    assert single.has_non_finite is False
    assert np.all(np.isfinite(single.albedo_grad))
    assert isinstance(single.used_slang_kernel, bool)

    stats = verify_slang_ad_gradient_finite_diff(
        adapter,
        albedo,
        frames,
        normals,
        uv_maps,
        light_dirs=light_dirs,
        eps=1e-2,
        mask=mask,
    )
    assert stats["non_finite_count"] == 0.0
    assert stats["checked_components"] >= 12.0
    assert stats["max_abs_err"] < 1e-4, f"Live fulgur.diff_raster FD abs err >= 1e-4: {stats}"
    assert stats["max_rel_err"] < 1e-4, f"Live fulgur.diff_raster FD rel err >= 1e-4: {stats}"


@pytest.mark.external_data
def test_ru_gate_track_a_and_track_b_fgpp_e2e_and_r32u_lossless(tmp_path: Path) -> None:
    """Track-A FGPPBatchSession & Track-B Lavapipe RenderGraph pass strict validation."""
    _require_module("OpenEXR")
    _require_module("caelum.engine", "FGPPBatchSession")
    fulgur = _require_module("fulgur", "RenderGraph")
    _ensure_lavapipe_env()

    caelum_repo = _REPO_ROOT.parent / "caelum-core"
    if not caelum_repo.is_dir():
        if _is_strict_upstream():
            pytest.fail(f"{_REQUIRE_ENV}=1 but caelum-core sibling repo missing: {caelum_repo}")
        pytest.skip(f"Sibling repo missing: {caelum_repo}")

    from fulgur import render_graph as frg
    from fulgur.scene import GpuScene
    from synapse.bridge.fulgur_bridge import FulgurHeadlessAovProvider
    from synapse.cli import main as cli_main
    from synapse.fgpp import FGPPSequence, import_fgpp

    # Track-A: real Caelum path tracer FGPPBatchSession
    pd_mod = _load_prepare_datasets()
    track_a_dir = tmp_path / "track_a_fgpp"
    summary = pd_mod._export_caelum_track_a_17f(
        caelum_repo,
        track_a_dir,
        num_frames=2,
        width=48,
        height=32,
        require_real_caelum=True,
        require_full_caelum_fgpp=True,
    )
    assert summary["provenance"] == "caelum_path_tracer"
    seq_a = import_fgpp(track_a_dir, lazy=False)
    assert isinstance(seq_a, FGPPSequence)
    assert len(seq_a.frames) == 2
    assert cli_main(["fgpp", "validate", str(track_a_dir), "--check-exr"]) == 0

    # Track-B: real Fulgur Lavapipe headless RenderGraph -> R32_UINT & FGPP C-ABI
    track_b_dir = tmp_path / "track_b_fgpp"
    track_b_dir.mkdir(parents=True, exist_ok=True)
    pos = np.array(
        [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
        dtype=np.float32,
    ).ravel()
    nrm = np.array([[0.0, 0.0, 1.0]] * 4, dtype=np.float32).ravel()
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32).ravel()
    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32).ravel()
    ident = [1.0 if i % 5 == 0 else 0.0 for i in range(16)]

    with FulgurHeadlessAovProvider(backend="vulkan", width=32, height=32) as prov:
        dev = prov._device
        assert dev is not None
        sc = None
        rg = None
        try:
            sc = GpuScene.create_empty(dev)
            mid = sc.add_mesh(pos, nrm, uv, idx)
            sc.upsert_entity(0x055F09B7, ident, mid, 0)
            sc.set_camera_override(
                position=(0.0, 0.0, 2.5), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0)
            )
            rg = fulgur.RenderGraph(enable_contract_audit=False)
            rg.add_pass("GBuffer", "GBufferPass")
            rg.add_pass("Lighting", "DeferredLightingPass")
            rg.add_pass("Picking", "PickingPass")
            rg.add_edge("GBuffer.albedo", "Lighting.albedo")
            rg.add_edge("GBuffer.normal", "Lighting.normal")
            rg.add_edge("GBuffer.depth", "Lighting.depth")
            rg.add_edge("GBuffer.depth", "Picking.depth")
            rg.mark_output("Lighting.hdr_color")
            rg.compile(dev)
            prov.attach_render_graph(rg)
            rg.execute(scene=sc, device=dev, width=32, height=32)

            pick = prov.readback_cryptomatte_r32u("Picking.entity_id")
            assert pick.shape == (32, 32)
            assert pick.dtype == np.uint32
            assert len(np.unique(pick)) >= 2

            cam = frg.FgppCameraParams(
                frame_index=0,
                timestamp_sec=0.0,
                is_physical_anchor=True,
                reverse_z=False,
                fov_y_deg=50.0,
                z_near_m=0.1,
                z_far_m=500.0,
            )
            overrides = frg.FgppFramePinOverrides(
                albedo_ao_pin="GBuffer.albedo",
                normal_mr_pin="GBuffer.normal",
                motion_vectors_pin="GBuffer.motion",
                depth_pin="GBuffer.depth",
                direct_radiance_pin="Lighting.hdr_color",
                cryptomatte_id_pin="Picking.entity_id",
            )
            prov.export_fgpp_frame(cam, track_b_dir / "frame_000000.exr", pin_overrides=overrides)
            frg.write_fgpp_metadata([cam], 32, 32, 24.0, track_b_dir)
        finally:
            if rg is not None and hasattr(rg, "destroy"):
                rg.destroy()
            if sc is not None and hasattr(sc, "destroy"):
                sc.destroy()

    seq_b = import_fgpp(track_b_dir, lazy=False)
    assert isinstance(seq_b, FGPPSequence)
    assert len(seq_b.frames) == 1
    assert seq_b.frames[0].cryptomatte_id is not None
    assert np.array_equal(seq_b.frames[0].cryptomatte_id, pick)
    assert cli_main(["fgpp", "validate", str(track_b_dir), "--check-exr"]) == 0


@pytest.mark.external_data
def test_ru_gate_3dgs_256b_pack_and_live_gpu_preview_parity() -> None:
    """256B GaussianSplatPoint packing and live Lavapipe preview match NumPy Oracle."""
    _require_module("fulgur.render_graph", "RenderGraph.bind_external_gaussians")
    _ensure_lavapipe_env()
    from synapse.recon.gs_quantizer import (
        GaussianSplatCloud,
        pack_fulgur_gaussian_splat_points,
        render_3dgs_preview,
    )

    n = 12
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False, dtype=np.float32)
    xyz = np.stack(
        [
            0.25 + 0.14 * np.cos(angles),
            -0.12 + 0.14 * np.sin(angles),
            np.zeros(n, dtype=np.float32),
        ],
        axis=-1,
    )
    sh_dc = np.full((n, 3), 1.4, dtype=np.float32)
    scales = np.full((n, 3), 0.16, dtype=np.float32)
    rot_wxyz = np.tile(np.array([0.85, 0.25, -0.35, 0.30], dtype=np.float32), (n, 1))
    rot_wxyz /= np.linalg.norm(rot_wxyz, axis=1, keepdims=True)
    opacities = np.full((n,), 0.95, dtype=np.float32)
    sh_rest = np.zeros((n, 15, 3), dtype=np.float32)
    for k in range(15):
        sh_rest[:, k, 0] = 0.01 * (k + 1)
        sh_rest[:, k, 1] = 0.02 * (k + 1)
        sh_rest[:, k, 2] = 0.03 * (k + 1)

    cloud = GaussianSplatCloud(
        xyz=xyz,
        sh_dc=sh_dc,
        scales=scales,
        rotations=rot_wxyz,
        opacities=opacities,
        sh_rest=sh_rest,
    )

    packed = pack_fulgur_gaussian_splat_points(cloud)
    assert packed.shape == (n, 256)
    assert packed.dtype == np.uint8
    floats = packed.view("<f4")
    np.testing.assert_allclose(floats[:, 0:3], xyz, atol=1e-6)
    np.testing.assert_allclose(floats[:, 3], opacities, atol=1e-6)
    np.testing.assert_allclose(floats[:, 4:7], scales, atol=1e-6)
    assert np.all(floats[:, 7] == 0.0)
    np.testing.assert_allclose(floats[:, 8:12], rot_wxyz[:, [1, 2, 3, 0]], atol=1e-6)
    np.testing.assert_allclose(floats[0, 13:28], sh_rest[0, :, 0], atol=1e-6)
    np.testing.assert_allclose(floats[0, 29:44], sh_rest[0, :, 1], atol=1e-6)
    np.testing.assert_allclose(floats[0, 45:60], sh_rest[0, :, 2], atol=1e-6)
    assert np.all(floats[:, 60:64] == 0.0)

    cam = {"position": [0.0, 0.0, 3.0], "rotation_xyzw": [0.0, 0.0, 0.0, 1.0], "fov_deg": 50.0}
    img_gpu = render_3dgs_preview(cloud, width=64, height=64, camera=cam, backend="fulgur")
    img_np = render_3dgs_preview(cloud, width=64, height=64, camera=cam, backend="numpy")

    assert img_gpu.shape == (64, 64, 3)
    assert np.all(np.isfinite(img_gpu))
    diff_gpu = np.abs(img_gpu - img_gpu[0, 0])
    diff_np = np.abs(img_np - img_np[0, 0])
    mask_gpu = np.max(diff_gpu, axis=-1) > 0.12
    mask_np = np.max(diff_np, axis=-1) > 0.12
    assert int(np.sum(mask_gpu)) > 4
    assert int(np.sum(mask_np)) > 4

    iou = float(np.sum(mask_gpu & mask_np)) / float(np.sum(mask_gpu | mask_np))
    assert iou >= 0.70, f"3DGS GPU vs NumPy IoU too low: {iou:.3f}"

    yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
    w_g = np.linalg.norm(diff_gpu, axis=-1) * mask_gpu
    w_n = np.linalg.norm(diff_np, axis=-1) * mask_np
    cg = np.array([np.sum(xx * w_g), np.sum(yy * w_g)]) / float(np.sum(w_g))
    cn = np.array([np.sum(xx * w_n), np.sum(yy * w_n)]) / float(np.sum(w_n))
    shift = float(np.linalg.norm(cg - cn))
    assert shift <= 3.0, f"3DGS centroid shift too large: {shift:.2f} px"


# ---------------------------------------------------------------------------
# G-RU1 & G-RU4 Static Anti-Cheat, Cold Import, and Fail-Closed Gates
# ---------------------------------------------------------------------------


def test_ru_gate_no_legacy_cheat_imports_or_exporters() -> None:
    """Zero fulgur_slang imports and zero caelum.camera.fgpp_exporter strings."""
    offenders: list[str] = []
    for base_dir in (_REPO_ROOT / "python" / "synapse", _REPO_ROOT / "scripts"):
        for py_file in sorted(base_dir.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "fulgur_slang" or alias.name.startswith("fulgur_slang."):
                            offenders.append(f"{py_file}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    if node.module and (
                        node.module == "fulgur_slang" or node.module.startswith("fulgur_slang.")
                    ):
                        offenders.append(f"{py_file}: from {node.module}")
                elif isinstance(node, ast.Call):
                    if (
                        isinstance(node.func, ast.Attribute)
                        and node.func.attr == "import_module"
                        and node.args
                        and isinstance(node.args[0], ast.Constant)
                        and node.args[0].value == "fulgur_slang"
                    ):
                        offenders.append(f"{py_file}: import_module('fulgur_slang')")
                elif isinstance(node, ast.Constant) and node.value == "caelum.camera.fgpp_exporter":
                    offenders.append(f"{py_file}: 'caelum.camera.fgpp_exporter'")

    assert not offenders, "Forbidden legacy backend references found:\n" + "\n".join(offenders)

    from synapse.recon.loop import InverseOptimConfig

    cfg = InverseOptimConfig(renderer_backend="fulgur_slang_ad")
    assert cfg.renderer_backend == "fulgur_slang_ad"


def test_ru_gate_cold_import_zero_heavy_deps() -> None:
    """Importing synapse must not eagerly import upstream GPU or native modules."""
    probe = (
        "import json, sys, synapse; "
        "heavy = sorted({'fulgur','caelum','_caelum_core','torch','cv2',"
        "'aether_geo','aether_metrics'} & set(sys.modules)); "
        "print(json.dumps(heavy))"
    )
    env = os.environ.copy()
    py_dir = str(_REPO_ROOT / "python")
    env["PYTHONPATH"] = (
        f"{py_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else py_dir
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        check=True,
        capture_output=True,
        text=True,
        cwd=str(_REPO_ROOT),
        env=env,
    )
    loaded = json.loads(proc.stdout.strip())
    assert loaded == [], f"Unexpected heavy modules imported on `import synapse`: {loaded}"


def test_ru_gate_fail_closed_exits_30_and_50(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit upstream/GPU requests fail closed with deterministic ExitCode 30 / 50."""
    from synapse.bridge import fulgur_bridge
    from synapse.errors import BackendUnavailableError, ExitCode
    from synapse.recon.gs_quantizer import (
        GaussianSplatCloud,
        pack_fulgur_gaussian_splat_points,
        render_3dgs_preview,
    )
    from synapse.recon.loop import (
        InverseOptimConfig,
        create_inverse_optimizer,
        mitsuba_optimizer,
    )

    cloud = GaussianSplatCloud(
        xyz=np.zeros((1, 3), dtype=np.float32),
        sh_dc=np.ones((1, 3), dtype=np.float32),
        scales=np.full((1, 3), 0.1, dtype=np.float32),
        rotations=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        opacities=np.array([1.0], dtype=np.float32),
    )

    fulgur_mod: Any = None
    try:
        imported_fulgur = importlib.import_module("fulgur")
        if hasattr(imported_fulgur, "Backend"):
            fulgur_mod = imported_fulgur
    except Exception:
        fulgur_mod = None

    if _is_strict_upstream() and fulgur_mod is None:
        pytest.fail(f"{_REQUIRE_ENV}=1 but 'fulgur.Backend' is unavailable")

    if fulgur_mod is not None:
        with pytest.raises(BackendUnavailableError) as exc_null:
            fulgur_bridge.FulgurHeadlessAovProvider(
                backend=fulgur_mod.Backend.NULL, width=16, height=16
            )
        assert exc_null.value.exit_code == int(ExitCode.BACKEND_UNAVAILABLE) == 30

        packed = pack_fulgur_gaussian_splat_points(cloud)
        with pytest.raises(BackendUnavailableError) as exc_3dgs_null:
            fulgur_bridge.render_gaussian_splats(packed, 1, backend=fulgur_mod.Backend.NULL)
        assert exc_3dgs_null.value.exit_code == 30

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "fulgur", None)
        with pytest.raises(BackendUnavailableError) as exc_3dgs_missing:
            render_3dgs_preview(cloud, backend="fulgur")
        assert exc_3dgs_missing.value.exit_code == 30

    with monkeypatch.context() as mp:
        mp.setattr(mitsuba_optimizer, "_probe_fulgur_diff_raster_module", lambda: None)
        with pytest.raises(BackendUnavailableError) as exc_ad:
            opt = create_inverse_optimizer(
                InverseOptimConfig(renderer_backend="fulgur_slang_ad", strict_backend=True)
            )
            dummy = np.zeros((1, 4, 4, 3), dtype=np.float32)
            opt.optimize_material_from_video(dummy, dummy, dummy[..., :2])
        assert exc_ad.value.exit_code == 30

    pd_mod = _load_prepare_datasets()
    with monkeypatch.context() as mp:
        mp.setattr(pd_mod, "_probe_caelum_backend", lambda _repo: (None, False, "forced missing"))
        with pytest.raises(SystemExit) as exc_caelum:
            pd_mod._export_caelum_track_a_17f(
                tmp_path, tmp_path / "out_a", num_frames=1, require_real_caelum=True
            )
        assert exc_caelum.value.code == 30

    class _FakeCaelum:
        __file__ = str(tmp_path / "fake_caelum.py")

    with monkeypatch.context() as mp:
        mp.setattr(
            pd_mod,
            "_probe_caelum_backend",
            lambda _repo: (_FakeCaelum(), False, "no FGPPBatchSession"),
        )
        with pytest.raises(SystemExit) as exc_fgpp50:
            pd_mod._export_caelum_track_a_17f(
                tmp_path, tmp_path / "out_b", num_frames=1, require_full_caelum_fgpp=True
            )
        assert exc_fgpp50.value.code == 50
