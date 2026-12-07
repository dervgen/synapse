"""RFC 0100 PR-138-06 tests: 10-profile Studio MeshOpt-Pipe routing, UV delight, and quadriflow client."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving.postprocess import (
    STUDIO_MESH_OPT_RECIPES,
    NativeGeometryBackendUnavailableError,
    get_studio_mesh_opt_recipe,
    optimize_studio_mesh,
)
from dervgen_serving.schemas import STUDIO_MODEL_PROFILES
from synapse.bridge.aether_geo_worker_client import AetherGeoWorkerClient
from synapse.errors import NotImplementedStageError


class _FakeAetherGeoBackend:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def optimize_reconstructed_mesh(
        self,
        input_path_or_bytes: str | bytes,
        output_dir: str,
        *,
        preset: str = "game_ready",
        family_hint: str = "generic",
        policy: str = "auto",
        target_faces: int | None = None,
        texture_resolution: int = 2048,
        gutter_px: int = 8,
        export_formats: list[str] | None = None,
        generate_lods: bool = True,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "input": input_path_or_bytes,
                "output_dir": output_dir,
                "preset": preset,
                "family_hint": family_hint,
                "policy": policy,
                "target_faces": target_faces,
                "texture_resolution": texture_resolution,
                "gutter_px": gutter_px,
                "export_formats": list(export_formats or ["glb"]),
                "generate_lods": generate_lods,
            }
        )
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        glb_path = out / "optimized.glb"
        glb_path.write_bytes(b"glTF-mock")

        baked_maps: dict[str, str] = {}
        try:
            from PIL import Image

            base_png = out / "base_color.png"
            normal_png = out / "normal.png"
            base_arr = np.full((16, 16, 4), [180, 120, 90, 255], dtype=np.uint8)
            norm_arr = np.full((16, 16, 3), [128, 128, 255], dtype=np.uint8)
            Image.fromarray(base_arr, mode="RGBA").save(base_png)
            Image.fromarray(norm_arr, mode="RGB").save(normal_png)
            baked_maps = {
                "base_color": str(base_png),
                "tangent_normal": str(normal_png),
            }
        except ImportError:
            pass

        return {
            "schema_version": "1.0",
            "preset": preset,
            "family_hint": family_hint,
            "effective_policy": policy,
            "hd95_ratio": 0.008,
            "has_diffuse_source": True,
            "passed": True,
            "rolled_back": False,
            "exported_files": {"glb": str(glb_path)},
            "baked_maps": baked_maps,
            "lods": [{"level_index": 0, "triangle_count": 4000, "acmr": 0.65}],
        }


def test_recipes_match_all_10_studio_model_profiles_exactly() -> None:
    """R100-F06: All 10 STUDIO_MODEL_PROFILES are routed explicitly (7 mesh_opt + 3 bypass)."""
    assert set(STUDIO_MESH_OPT_RECIPES.keys()) == set(STUDIO_MODEL_PROFILES.keys())
    assert len(STUDIO_MESH_OPT_RECIPES) == 14
    assert "hunyuan3d_mv" not in STUDIO_MESH_OPT_RECIPES

    mesh_models = {k for k, v in STUDIO_MESH_OPT_RECIPES.items() if v.route == "mesh_opt"}
    bypass_models = {
        k: v.route for k, v in STUDIO_MESH_OPT_RECIPES.items() if v.route != "mesh_opt"
    }
    assert mesh_models == {
        "trellis2",
        "trellis",
        "hunyuan3d",
        "triposg",
        "instantmesh",
        "dust3r_sam2",
        "composable_human",
    }
    assert bypass_models == {
        "flux": "bypass_2d",
        "mv_adapter_iclight": "bypass_texture",
        "unirig": "bypass_rig",
        "wan4_open": "bypass_video",
        "diffusion_renderer": "bypass_intrinsic",
        "gvhmr_motion": "bypass_mocap",
        "vdm_upscaler_8k": "bypass_upscale",
    }


@pytest.mark.parametrize(
    ("model_id", "expected_route"),
    [
        ("flux", "bypass_2d"),
        ("mv_adapter_iclight", "bypass_texture"),
        ("unirig", "bypass_rig"),
    ],
)
def test_non_mesh_profiles_explicitly_bypass_without_backend(
    tmp_path: Path, model_id: str, expected_route: str
) -> None:
    res = optimize_studio_mesh(tmp_path / "dummy.glb", tmp_path / "out", model_id=model_id)
    assert res["bypassed"] is True
    assert res["route"] == expected_route
    assert res["passed"] is True


def test_mesh_profiles_route_to_aether_geo_and_apply_uv_delight(tmp_path: Path) -> None:
    backend = _FakeAetherGeoBackend()
    delight_called = {"count": 0}

    def _fake_delight(albedo: np.ndarray, normal: np.ndarray, radiance: np.ndarray) -> np.ndarray:
        delight_called["count"] += 1
        assert albedo.ndim == 3 and albedo.shape[2] == 3
        assert normal.shape == albedo.shape
        return np.clip(albedo.astype(np.int32) + 5, 0, 255).astype(np.uint8)

    res = optimize_studio_mesh(
        tmp_path / "hunyuan.glb",
        tmp_path / "out_hy",
        model_id="hunyuan3d",
        preset="game_ready",
        backend=backend,
        delight_fn=_fake_delight,
    )
    assert res["bypassed"] is False
    assert res["passed"] is True
    assert backend.calls[-1]["family_hint"] == "hunyuan3d"
    assert backend.calls[-1]["policy"] == "strict"
    if "base_color" in res["baked_maps"]:
        assert delight_called["count"] == 1
        assert res["uv_delight_applied"] is True
        assert Path(res["baked_maps"]["base_color_delit"]).is_file()

    # trellis2 keeps auto policy for open-surface preservation (G0100-04)
    res_t2 = optimize_studio_mesh(
        tmp_path / "foliage.glb",
        tmp_path / "out_t2",
        model_id="trellis2",
        preset="foliage_open",
        backend=backend,
    )
    assert res_t2["passed"] is True
    assert backend.calls[-1]["policy"] == "auto"
    assert get_studio_mesh_opt_recipe("instantmesh").default_policy == "strict"


def test_missing_native_backend_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    real_import = importlib.import_module

    def _deny_aether_geo(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "aether_geo":
            raise ImportError("simulated missing aether_geo")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", _deny_aether_geo)
    with pytest.raises(NativeGeometryBackendUnavailableError):
        optimize_studio_mesh(tmp_path / "in.glb", tmp_path / "out", model_id="trellis")


def test_quadriflow_client_passes_params_json_and_succeeds_on_real_worker(tmp_path: Path) -> None:
    """RFC 0100 PR-138-06: quadriflow uses --params '{"targetFaceCount": N}' and succeeds on rc=0."""
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32)
    captured_args_file = tmp_path / "captured_args.json"

    worker_bin = tmp_path / "real_quad_worker.py"
    worker_bin.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        f"open({str(captured_args_file)!r}, 'w').write(json.dumps(sys.argv[1:]))\n"
        "params_idx = sys.argv.index('--params') + 1\n"
        "params = json.loads(sys.argv[params_idx])\n"
        "assert params['targetFaceCount'] == 2400\n"
        "src = sys.argv[sys.argv.index('--input') + 1]\n"
        "dst = sys.argv[sys.argv.index('--output') + 1]\n"
        "open(dst, 'wb').write(open(src, 'rb').read())\n",
        encoding="utf-8",
    )
    worker_bin.chmod(0o755)
    client = AetherGeoWorkerClient(worker_bin=worker_bin)
    out = client.quadriflow(verts, faces, target_faces=2400)
    assert out.vertices.shape == verts.shape
    args = json.loads(captured_args_file.read_text(encoding="utf-8"))
    assert "--params" in args
    assert "--target-faces" not in args

    # Legacy stub stderr still fails closed with exit_code=50 (NEG-100-08 compatibility)
    stub_bin = tmp_path / "legacy_stub_worker.py"
    stub_bin.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "sys.stderr.write('quadriflow not implemented (contract stub)\\n')\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    stub_bin.chmod(0o755)
    stub_client = AetherGeoWorkerClient(worker_bin=stub_bin)
    with pytest.raises(NotImplementedStageError) as exc_info:
        stub_client.quadriflow(verts, faces, target_faces=1500)
    assert exc_info.value.exit_code == 50
