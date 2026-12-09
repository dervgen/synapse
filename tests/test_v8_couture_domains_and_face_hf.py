"""Regression tests for PR-M94-04: Couture multi-part GLB, studio_adapters upstream APIs, concave SDF, FacePbrPack, and 4K HF face."""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pytest
from dervgen_serving.studio_adapters import (
    ReconModelRunnerSpec,
    _dispatch_hunyuan3d_package,
    _dispatch_trellis2_package,
    _dispatch_triposg_package,
)
from synapse.couture.synth import (
    COUTURE_SHARED_OPENPBR_PRESETS,
    CoutureSynthConfig,
    run_couture_synth,
)
from synapse.errors import BackendUnavailableError
from synapse.recon._human_glb_io import inspect_glb_summary
from synapse.recon.domains import (
    AssetDomain,
    compute_signed_distances_to_proxy,
    get_domain_pack,
    list_domain_packs,
)
from synapse.recon.face_tex.delight_pbr import extract_and_apply_4k_hf_micro_detail


def _make_box_mesh(
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float
) -> tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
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
        dtype=np.int64,
    )
    return verts, faces


def _make_concave_u_shell() -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight concave U-shaped solid (centroid lies OUTSIDE the solid, inside the cavity!)."""
    # Base slab: x in [-1, 1], y in [-1, -0.4], z in [-0.5, 0.5]
    # Left wall: x in [-1, -0.5], y in [-0.4, 1], z in [-0.5, 0.5]
    # Right wall: x in [0.5, 1], y in [-0.4, 1], z in [-0.5, 0.5]
    # Point (0.0, 0.3, 0.0) is in the OPEN CAVITY -> must be OUTSIDE (+SDF) even though near centroid!
    # Point (-0.75, 0.3, 0.0) is inside the left wall -> must be INSIDE (-SDF)!
    # Construct as clean 3 closed sub-boxes (disjoint interiors -> winding numbers add cleanly!).
    parts = [
        _make_box_mesh(-1.0, 1.0, -1.0, -0.4, -0.5, 0.5),
        _make_box_mesh(-1.0, -0.5, -0.39, 1.0, -0.5, 0.5),
        _make_box_mesh(0.5, 1.0, -0.39, 1.0, -0.5, 0.5),
    ]
    vs: list[np.ndarray] = []
    fs: list[np.ndarray] = []
    off = 0
    for v, f in parts:
        vs.append(v)
        fs.append(f + off)
        off += len(v)
    return np.concatenate(vs, axis=0), np.concatenate(fs, axis=0)


def test_couture_synth_real_multipart_glb_and_fail_closed_without_backend(tmp_path: Path) -> None:
    """couture-synth consumes real mesh_runner -> multi-part GLB + OpenPBR PNGs; fails closed (30) when unconfigured."""
    assert set(COUTURE_SHARED_OPENPBR_PRESETS.keys()) == {"apparel", "footwear", "jewelry"}

    # Fail closed with ExitCode 30 without backend / runner / dry_run_contract
    with pytest.raises(BackendUnavailableError) as exc_info:
        run_couture_synth(
            CoutureSynthConfig(category="footwear", ref="ref.png", out_dir=tmp_path / "fail")
        )
    assert exc_info.value.exit_code == 30

    # With simulated real 3D mesh runner -> writes verifiable multi-part GLB + PNG roughness maps
    box_v, box_f = _make_box_mesh(0.0, 0.25, 0.0, 0.12, 0.0, 0.10)

    def _runner(_cfg: CoutureSynthConfig) -> dict[str, Any]:
        return {"vertices": box_v.astype(np.float32), "faces": box_f.astype(np.int32)}

    res = run_couture_synth(
        CoutureSynthConfig(
            category="footwear",
            ref="shoe_ref.png",
            out_dir=tmp_path / "shoe_out",
            mesh_runner=_runner,
        )
    )
    assert res.glb_path and Path(res.glb_path).is_file()
    summary = inspect_glb_summary(Path(res.glb_path))
    assert summary["submesh_count"] == 3  # footwear has 3 parts
    assert summary["has_wearable_manifest"] is True
    assert len(res.texture_paths) == 3
    assert all(Path(p).is_file() for p in res.texture_paths.values())


def test_concave_cavity_sdf_sign_and_all_asset_domains_registered() -> None:
    """Generalized winding number gets concave cavity sign 100% right; every AssetDomain enum is registered."""
    v, f = _make_concave_u_shell()
    queries = np.array(
        [
            [0.0, 0.3, 0.0],  # inside the U cavity (OUTSIDE the solid -> positive!)
            [-0.75, 0.3, 0.0],  # inside the left wall (INSIDE solid -> negative!)
            [0.75, 0.3, 0.0],  # inside the right wall (INSIDE solid -> negative!)
            [0.0, -0.7, 0.0],  # inside the base slab (INSIDE solid -> negative!)
            [2.0, 2.0, 2.0],  # far outside (OUTSIDE -> positive!)
        ],
        dtype=np.float64,
    )
    sdf, _, _ = compute_signed_distances_to_proxy(queries, v, f)
    assert sdf[0] > 0.0, f"Cavity point must have positive SDF, got {sdf[0]}"
    assert sdf[1] < 0.0, f"Left wall interior must have negative SDF, got {sdf[1]}"
    assert sdf[2] < 0.0, f"Right wall interior must have negative SDF, got {sdf[2]}"
    assert sdf[3] < 0.0, f"Base slab interior must have negative SDF, got {sdf[3]}"
    assert sdf[4] > 0.0, f"Far exterior must have positive SDF, got {sdf[4]}"

    registered = {str(item["domain_id"]) for item in list_domain_packs()}
    expected_domains = set(get_args(AssetDomain))
    assert expected_domains.issubset(registered)
    face_pack = get_domain_pack("face_pbr")
    assert face_pack.domain_id == "face_pbr"


def test_face_tex_4k_hf_micro_detail_preserves_neg_ft03_and_upstream_3d_dispatchers(
    tmp_path: Path,
) -> None:
    """4K R6c micro-detail updates micro_normal/displacement with NEG-FT03 <= 1.5; studio_adapters dispatch upstream APIs."""
    h, w = 64, 64
    base_albedo = np.full((h, w, 3), 0.55, dtype=np.float32)
    base_normal = np.broadcast_to(np.array([0.0, 0.0, 1.0], dtype=np.float32), (h, w, 3)).copy()
    base_disp = np.full((h, w), 0.5, dtype=np.float32)
    vis = np.ones((h, w), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    detail_rgb = np.stack(
        [
            0.55 + 0.08 * np.sin(xx * 1.3) * np.cos(yy * 1.1),
            0.55 + 0.08 * np.sin(xx * 1.3) * np.cos(yy * 1.1),
            0.55 + 0.08 * np.sin(xx * 1.3) * np.cos(yy * 1.1),
        ],
        axis=-1,
    ).astype(np.float32)

    out = extract_and_apply_4k_hf_micro_detail(base_albedo, base_normal, base_disp, detail_rgb, vis)
    assert out["neg_ft03_passed"] is True
    assert out["visible_protect_delta_e00"] <= 1.5
    assert out["hf_residual_rms"] > 0.005
    assert not np.allclose(out["micro_normal"], base_normal)
    assert not np.allclose(out["displacement"], base_disp)

    # Verify studio_adapters upstream API dispatchers (TRELLIS.2, Hunyuan3D, TripoSG)
    torch = pytest.importorskip("torch")
    v_box, f_box = _make_box_mesh(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    fake_mesh = types.SimpleNamespace(vertices=v_box, faces=f_box)
    seen_calls: list[str] = []

    class _FakeTrellisPipe:
        @classmethod
        def from_pretrained(cls, _dir: str) -> _FakeTrellisPipe:
            return cls()

        def run(self, image: Any, seed: int = 0) -> dict[str, Any]:
            assert hasattr(image, "size")  # PIL.Image
            seen_calls.append(f"trellis2:{seed}")
            return {"mesh": [fake_mesh]}

    class _FakeHunyuanPipe:
        @classmethod
        def from_pretrained(cls, _dir: str) -> _FakeHunyuanPipe:
            return cls()

        def __call__(self, image: Any, num_inference_steps: int = 20) -> Any:
            assert hasattr(image, "size")
            seen_calls.append(f"hunyuan3d:{num_inference_steps}")
            return [fake_mesh]

    class _FakeTripoSGPipe:
        @classmethod
        def from_pretrained(cls, _dir: str) -> _FakeTripoSGPipe:
            return cls()

        def __call__(self, image: Any, num_inference_steps: int = 20, generator: Any = None) -> Any:
            assert hasattr(image, "size") and generator is not None
            seen_calls.append(f"triposg:{num_inference_steps}")
            return fake_mesh

    img_arr = np.full((32, 32, 3), 120, dtype=np.uint8)
    s_t2 = ReconModelRunnerSpec(
        model_id="trellis2",
        native_module="trellis2.pipelines",
        pipeline_attr="Trellis2ImageTo3DPipeline",
        env_worker_var="DERVGEN_RECON_WORKER_TRELLIS2",
    )
    s_hy = ReconModelRunnerSpec(
        model_id="hunyuan3d",
        native_module="hy3dgen.shapegen",
        pipeline_attr="Hunyuan3DDiTFlowMatchingPipeline",
        env_worker_var="DERVGEN_RECON_WORKER_HUNYUAN3D",
    )
    s_ts = ReconModelRunnerSpec(
        model_id="triposg",
        native_module="triposg.pipelines",
        pipeline_attr="TripoSGPipeline",
        env_worker_var="DERVGEN_RECON_WORKER_TRIPOSG",
    )
    r1 = _dispatch_trellis2_package(
        _FakeTrellisPipe, s_t2, tmp_path, {"image": img_arr}, {"seed": 7}, torch, "cpu"
    )
    r2 = _dispatch_hunyuan3d_package(
        _FakeHunyuanPipe,
        s_hy,
        tmp_path,
        {"image": img_arr},
        {"num_inference_steps": 15},
        torch,
        "cpu",
    )
    r3 = _dispatch_triposg_package(
        _FakeTripoSGPipe,
        s_ts,
        tmp_path,
        {"image": img_arr},
        {"num_inference_steps": 12, "seed": 9},
        torch,
        "cpu",
    )
    assert "vertices" in r1 and "vertices" in r2 and "vertices" in r3
    assert seen_calls == ["trellis2:7", "hunyuan3d:15", "triposg:12"]
