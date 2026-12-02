"""Tests for native @aether//geo postprocess bridge and multi-model smoke runner (RFC 0099 PR-137-11)."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from dervgen_serving.postprocess import (
    SUPPORTED_EXPORT_FORMATS,
    NativeGeometryBackendUnavailableError,
    PostProcessConfig,
    postprocess_and_export_mesh,
)


class _StubNativeGeoBackend:
    """In-memory test double matching the compiled aether_geo cp312 API contract."""

    def repair_manifold_for_print(self, v: Any, f: Any, weld_epsilon_mm: float = 0.01) -> dict[str, Any]:
        return {
            "vertices": v,
            "faces": f,
            "is_manifold": True,
            "is_watertight": True,
            "non_manifold_edges": 0,
        }

    def remesh_quad_dominant(self, v: Any, f: Any, target_quads: int = 15000, feature_angle_deg: float = 35.0) -> dict[str, Any]:
        return {
            "vertices": v,
            "faces": f,
            "quad_ratio": 0.91,
            "total_polygons": len(f) // 2,
        }

    def compute_topology_stats(self, v: Any, f: Any) -> dict[str, Any]:
        return {
            "vertex_count": len(v),
            "triangle_count": len(f),
            "non_manifold_edges": 0,
            "is_manifold": True,
            "is_watertight": True,
        }

    def export_mesh_multi_format(self, path: str, v: Any, f: Any, require_watertight_stl: bool = False) -> None:
        Path(path).write_bytes(b"OK:" + Path(path).suffix.encode("ascii"))


class TestPostprocessAndSmoke(unittest.TestCase):
    def test_postprocess_exports_all_five_formats_via_native_backend(self) -> None:
        verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]], dtype=np.int32)
        with tempfile.TemporaryDirectory() as tmp:
            out = postprocess_and_export_mesh(
                verts,
                faces,
                Path(tmp),
                "hero_prop",
                config=PostProcessConfig(export_formats=SUPPORTED_EXPORT_FORMATS),
                backend=_StubNativeGeoBackend(),
            )
            self.assertEqual(set(out["exported_files"].keys()), set(SUPPORTED_EXPORT_FORMATS))
            for fp in out["exported_files"].values():
                self.assertTrue(Path(fp).exists())
            self.assertGreaterEqual(out["quad_ratio"], 0.85)
            self.assertEqual(out["topology_stats"]["non_manifold_edges"], 0)

    def test_postprocess_rejects_non_finite_mesh(self) -> None:
        verts = np.array([[np.nan, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                postprocess_and_export_mesh(verts, faces, Path(tmp), "bad", backend=_StubNativeGeoBackend())

    def test_multi_model_smoke_script_t4_rotation(self) -> None:
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_multi_model_smoke.py"
        spec = importlib.util.spec_from_file_location("run_multi_model_smoke", script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        report = mod.run_smoke(
            ["flux", "instantmesh", "triposg", "unirig"],
            profile="colab-t4",
            generate_test_checkpoints=True,
        )
        self.assertEqual(report["status"], "ok")
        self.assertLessEqual(report["peak_vram_ratio"], 0.92)
        self.assertEqual(len(report["models_verified"]), 4)


if __name__ == "__main__":
    unittest.main()
