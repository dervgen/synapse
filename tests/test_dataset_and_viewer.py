"""Unit and integration tests for synapse.bench, render_core, viewer, and legacy shims."""

import json
import urllib.error
import urllib.request
from typing import Any

import numpy as np
import pytest
from synapse.bench.dataset_gen import DatasetConfig, DatasetGenerator
from synapse.bench.dataset_visualizer import (
    colorize_depth,
    colorize_flow,
    colorize_mask,
    colorize_normal,
    make_contact_sheet,
)
from synapse.bench.model_loader import list_builtin_models, load_model
from synapse.errors import ContractValidationError, ExitCode
from synapse.render_core.rasterizer import SoftwareRasterizer
from synapse.viewer.server import export_static_html

from scripts.dev_preview_viewer import ViewerServer


class TestModels:
    """Test 3D model asset loading, normalization, and properties."""

    def test_list_builtin_models(self) -> None:
        models = list_builtin_models()
        assert len(models) >= 5
        assert "bunny" in models or "sphere" in models

    def test_load_procedural_model(self) -> None:
        model = load_model("sphere", normalize=True, target_radius=1.0)
        assert model.num_vertices > 0
        assert model.num_faces > 0
        assert model.normals is not None
        center, radius = model.bounding_sphere()
        np.testing.assert_allclose(center, [0.0, 0.0, 0.0], atol=1e-3)
        assert abs(radius - 1.0) < 1e-3

    @pytest.mark.slow
    def test_load_damaged_helmet_or_fallback(self) -> None:
        pytest.importorskip("trimesh", reason="trimesh not installed")
        models = list_builtin_models()
        target = "damaged_helmet" if "damaged_helmet" in models else "bunny"
        model = load_model(target, normalize=True, target_radius=1.0)
        assert model.num_vertices > 100
        assert model.num_faces > 100
        _center, radius = model.bounding_sphere()
        assert abs(radius - 1.0) < 1e-3

    def test_model_export_obj(self, tmp_path: Any) -> None:
        model = load_model("cube", normalize=True)
        out_path = tmp_path / "cube.obj"
        exported = model.export_obj(out_path)
        assert exported.exists()
        content = exported.read_text(encoding="utf-8")
        assert "v " in content
        assert "f " in content


class TestRasterizer:
    """Test canonical software multi-channel rasterizer and deprecated legacy shim."""

    def test_rasterizer_channels(self) -> None:
        model = load_model("cube", normalize=True, target_radius=1.0)
        from synapse.render_core.camera import CameraTrajectoryType, generate_cameras

        cameras = generate_cameras(
            CameraTrajectoryType.ORBIT, num_frames=2, radius=2.5, width=128, height=128
        )
        rasterizer = SoftwareRasterizer(width=128, height=128)
        assert model.normals is not None
        frame = rasterizer.render(
            vertices=model.vertices,
            faces=model.faces,
            normals=model.normals,
            camera=cameras[1],
            prev_camera=cameras[0],
        )

        assert frame.direct_radiance is not None and frame.direct_radiance.shape == (128, 128, 3)
        assert frame.depth is not None and frame.depth.shape == (128, 128)
        assert frame.depth.dtype == np.float32
        assert frame.world_normal is not None and frame.world_normal.shape == (128, 128, 3)
        assert frame.world_normal.dtype == np.float16
        assert frame.motion_vector is not None and frame.motion_vector.shape == (128, 128, 2)
        assert frame.motion_vector.dtype == np.float16
        assert frame.cryptomatte_id is not None and frame.cryptomatte_id.shape == (128, 128)
        assert frame.cryptomatte_id.dtype == np.uint32

        fg = frame.cryptomatte_id > 0
        assert np.any(fg)
        assert frame.depth[fg].min() > 0.5
        assert frame.depth[fg].max() < 10.0

        norms = np.linalg.norm(frame.world_normal[fg].astype(np.float32), axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-2)

    def test_sunset_generators_and_bench_shims_removed(self) -> None:
        """Removed v7.0.0 sunset shims raise ModuleNotFoundError; render_core works directly."""
        import importlib

        from synapse.render_core.camera import CameraTrajectoryType, generate_cameras
        from synapse.render_core.rasterizer import SoftwareRasterizer, entity_hash

        for removed_mod in (
            "synapse.generators",
            "synapse.generators.rasterizer",
            "synapse.bench.rasterizer",
            "synapse.bench.camera",
            "synapse.bench.conditions",
            "synapse.bench.procedural",
        ):
            with pytest.raises(ModuleNotFoundError):
                importlib.import_module(removed_mod)

        model = load_model("cube", normalize=True, target_radius=1.0)
        cameras = generate_cameras(
            CameraTrajectoryType.ORBIT, num_frames=2, radius=2.5, width=64, height=64
        )
        rasterizer = SoftwareRasterizer(width=64, height=64)
        assert entity_hash("hero_body") > 0

        frame = rasterizer.render(
            vertices=model.vertices,
            faces=model.faces,
            normals=model.normals,
            camera=cameras[1],
            prev_camera=cameras[0],
        )
        assert frame.direct_radiance is not None and frame.direct_radiance.shape == (64, 64, 3)
        assert frame.depth is not None and frame.depth.shape == (64, 64)
        assert frame.cryptomatte_id is not None and np.any(frame.cryptomatte_id > 0)


class TestVisualizer:
    """Test visualization colormapping functions."""

    def test_visualizers(self) -> None:
        pytest.importorskip("cv2", reason="cv2 not installed")
        depth = np.full((64, 64), 2.0, dtype=np.float32)
        mask = np.ones((64, 64), dtype=np.uint8)
        normal = np.zeros((64, 64, 3), dtype=np.float32)
        normal[:, :, 2] = 1.0  # (0, 0, 1)
        flow = np.ones((64, 64, 2), dtype=np.float32)

        c_depth = colorize_depth(depth, mask)
        c_normal = colorize_normal(normal, mask)
        c_flow = colorize_flow(flow, mask)
        c_mask = colorize_mask(mask)

        assert c_depth.shape == (64, 64, 3)
        assert c_normal.shape == (64, 64, 3)
        assert c_flow.shape == (64, 64, 3)
        assert c_mask.shape == (64, 64, 3)

        sheet = make_contact_sheet(c_depth, c_depth, c_normal, c_flow, c_mask, "Test")
        assert sheet.shape == (64, 64 * 5, 3)


@pytest.mark.slow
class TestDatasetGenerator:
    """Test end-to-end dataset generation pipeline."""

    def test_generate_dataset(self, tmp_path: Any) -> None:
        pytest.importorskip("cv2", reason="cv2 not installed")
        pytest.importorskip("OpenEXR", reason="OpenEXR not installed")
        out_dir = tmp_path / "test_dataset"
        cfg = DatasetConfig(
            model_name="cube",
            trajectory_type="orbit",
            num_frames=5,
            width=64,
            height=64,
            fps=12.0,
            radius=2.2,
            val_ratio=0.2,
            output_dir=out_dir,
        )

        gen = DatasetGenerator(cfg)
        dataset_path = gen.generate()

        assert dataset_path.exists()
        assert (out_dir / "manifest.json").exists()
        assert (out_dir / "contact_sheet.png").exists()
        assert (out_dir / "video_all.mp4").exists()
        assert (out_dir / "video_train.mp4").exists()
        assert (out_dir / "video_val.mp4").exists()

        # Check manifest contents
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        assert len(manifest["frames"]) == 5
        assert manifest["exr_exported"] is True
        assert manifest["splits"]["val_count"] >= 1
        assert manifest["splits"]["train_count"] >= 1
        assert (out_dir / "fgpp" / "frame_0000.npz").exists()
        assert (out_dir / "fgpp" / "frame_000000.exr").exists()
        assert (out_dir / "frames" / "frame_0000.png").exists()

    @pytest.mark.parametrize("traj_type", ["spiral", "hemisphere"])
    def test_generate_dataset_spiral_and_hemisphere(self, tmp_path: Any, traj_type: Any) -> None:
        pytest.importorskip("cv2", reason="cv2 not installed")
        pytest.importorskip("OpenEXR", reason="OpenEXR not installed")
        out_dir = tmp_path / f"test_dataset_{traj_type}"
        cfg = DatasetConfig(
            model_name="cube",
            trajectory_type=traj_type,
            num_frames=5,
            width=64,
            height=64,
            fps=12.0,
            radius=2.2,
            fov_degrees=45.0,
            val_ratio=0.2,
            output_dir=out_dir,
        )
        gen = DatasetGenerator(cfg)
        dataset_path = gen.generate()
        assert dataset_path.exists()
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        assert len(manifest["frames"]) == 5
        assert manifest["exr_exported"] is True
        assert manifest["trajectory"]["type"] == traj_type
        assert abs(manifest["frames"][0]["camera"]["fov_degrees"] - 45.0) < 1e-3


class TestViewerServer:
    """Test embedded HTTP viewer server and static HTML exporter."""

    @pytest.mark.slow
    def test_viewer_http_response(self, tmp_path: Any) -> None:
        # Create minimal dataset dir with manifest.json
        manifest_data = {
            "dataset_id": "test_ds",
            "frames": [],
            "splits": {"train_count": 0, "val_count": 0},
        }
        (tmp_path / "manifest.json").write_text(json.dumps(manifest_data), encoding="utf-8")

        server = ViewerServer(dataset_dir=tmp_path, port=0)
        url = server.start(open_browser=False)

        try:
            # Test index.html endpoint
            with urllib.request.urlopen(f"{url}/") as response:
                assert response.status == 200
                html = response.read().decode("utf-8")
                assert "SYNAPSE" in html
                assert "trajectory-canvas" in html

            # Test manifest.json endpoint
            with urllib.request.urlopen(f"{url}/manifest.json") as response:
                assert response.status == 200
                data = json.loads(response.read().decode("utf-8"))
                assert data["dataset_id"] == "test_ds"
        finally:
            server.stop()

    def test_non_loopback_host_rejected(self, tmp_path: Any) -> None:
        """Verify non-loopback host (e.g. 0.0.0.0, 192.168.x.x) is rejected."""
        manifest_data = {"dataset_id": "test_ds", "frames": []}
        (tmp_path / "manifest.json").write_text(json.dumps(manifest_data), encoding="utf-8")

        for bad_host in ["0.0.0.0", "192.168.1.1", "10.0.0.1", "example.com"]:
            with pytest.raises(ContractValidationError) as exc_info:
                ViewerServer(dataset_dir=tmp_path, host=bad_host)
            assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR
            assert "Non-loopback host" in str(exc_info.value)
            assert "127.0.0.1" in exc_info.value.agent_fix_hint

    def test_core_sdk_zero_python_server_rule(self) -> None:
        """Verify core synapse.viewer does NOT export ViewerServer or launch_viewer (Zero-Python rule)."""
        import synapse.viewer

        assert not hasattr(synapse.viewer, "ViewerServer")
        assert not hasattr(synapse.viewer, "launch_viewer")
        assert hasattr(synapse.viewer, "export_static_html")

    def test_percent_encoded_path_traversal_and_svg_csp(self, tmp_path: Any) -> None:
        """Verify URL unquoting blocks %2e%2e traversal and SVG files include CSP header."""
        manifest_data = {"dataset_id": "sec_test2", "frames": []}
        (tmp_path / "manifest.json").write_text(json.dumps(manifest_data), encoding="utf-8")
        (tmp_path / "outside.json").write_text("{}", encoding="utf-8")
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "badge.svg").write_text("<svg></svg>", encoding="utf-8")

        server = ViewerServer(dataset_dir=sub, port=0)
        url = server.start(open_browser=False)
        try:
            # %2e%2e traversal rejected
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(f"{url}/%2e%2e/outside.json")
            assert exc_info.value.code == 403

            # SVG has Content-Security-Policy header
            with urllib.request.urlopen(f"{url}/badge.svg") as resp:
                assert resp.status == 200
                csp = resp.headers.get("Content-Security-Policy", "")
                assert "default-src 'none'" in csp
        finally:
            server.stop()

    def test_security_path_traversal_and_extensions(self, tmp_path: Any) -> None:
        """Verify handler rejects path traversal, hidden files, directory listings, and forbidden extensions."""
        manifest_data = {"dataset_id": "sec_test", "frames": []}
        (tmp_path / "manifest.json").write_text(json.dumps(manifest_data), encoding="utf-8")
        (tmp_path / "secret.py").write_text("SECRET=123", encoding="utf-8")
        (tmp_path / ".hidden").write_text("hidden", encoding="utf-8")
        sub = tmp_path / "subdir"
        sub.mkdir()
        (sub / "test.png").write_bytes(b"\x89PNG\r\n\x1a\n")

        server = ViewerServer(dataset_dir=tmp_path, port=0)
        url = server.start(open_browser=False)

        try:
            # Valid PNG in subdirectory
            with urllib.request.urlopen(f"{url}/subdir/test.png") as resp:
                assert resp.status == 200

            # Path traversal rejected with 403
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(f"{url}/../test.py")
            assert exc_info.value.code == 403

            # Hidden file rejected with 403
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(f"{url}/.hidden")
            assert exc_info.value.code == 403

            # Disallowed extension (.py) rejected with 403
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(f"{url}/secret.py")
            assert exc_info.value.code == 403

            # Directory listing rejected with 403
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(f"{url}/subdir/")
            assert exc_info.value.code == 403

        finally:
            server.stop()

    def test_static_html_export(self, tmp_path: Any) -> None:
        """Verify static self-contained HTML export embeds manifest and images."""
        frames_dir = tmp_path / "frames"
        frames_dir.mkdir()
        (frames_dir / "frame_0000.png").write_bytes(b"\x89PNG\r\n\x1a\nfakeimagebytes")

        vis_dir = tmp_path / "visualizations"
        vis_dir.mkdir()
        (vis_dir / "depth_0000.png").write_bytes(b"\x89PNG\r\n\x1a\nfakedepthbytes")

        manifest_data = {
            "dataset_id": "test_static",
            "frames": [{"frame_index": 0}],
            "splits": {"train_count": 1, "val_count": 0},
        }
        (tmp_path / "manifest.json").write_text(json.dumps(manifest_data), encoding="utf-8")

        # Export static HTML
        out_html = export_static_html(tmp_path)
        assert out_html.exists()
        assert out_html.name == "viewer.html"

        content = out_html.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in content
        assert "SYNAPSE" in content
        # Check embedded manifest data is present
        assert "test_static" in content
        # Check base64 data URI is embedded
        assert "data:image/png;base64," in content


# =========================================================================
# PR-75: Viewer XSS prevention
# =========================================================================


class TestViewerXSSPrevention:
    """Verify that XSS payloads in manifest data are safely escaped
    in the exported static HTML."""

    def test_script_injection_escaped_in_static_html(
        self,
        tmp_path: Any,
    ) -> None:
        """Manifest containing '</script><script>alert(1)</script>'
        generates HTML without bare '</script>' closing tag that
        could break out of the embedded JSON script block."""
        xss_payload = "</script><script>alert(1)</script>"
        manifest_data = {
            "dataset_id": xss_payload,
            "frames": [{"frame_index": 0, "label": xss_payload}],
            "splits": {"train_count": 1, "val_count": 0},
        }
        (tmp_path / "manifest.json").write_text(
            json.dumps(manifest_data),
            encoding="utf-8",
        )

        out_html = export_static_html(tmp_path)
        content = out_html.read_text(encoding="utf-8")

        # The raw </script> must NOT appear unescaped inside the
        # embedded JSON — it should be \u003c/script\u003e
        # Count actual script tags vs expected structure
        # The HTML template has legitimate <script> and </script> tags;
        # the XSS payload must NOT introduce additional unescaped ones.

        # Find the embedded manifest section between the markers
        # The key assertion: no bare </script> inside the JSON data

        # Stronger assertion: the XSS string should be escaped
        assert "\\u003c/script\\u003e" in content or "\\u003C/script\\u003E" in content, (
            "XSS payload should be escaped with unicode escapes in embedded JSON"
        )
        # The bare XSS payload must NOT appear in the HTML
        assert xss_payload not in content, (
            "Raw XSS payload '</script><script>alert(1)</script>' "
            "must not appear unescaped in the HTML output"
        )

    def test_ampersand_and_angle_brackets_escaped(
        self,
        tmp_path: Any,
    ) -> None:
        """Verify that &, <, > in manifest values are escaped."""
        manifest_data = {
            "dataset_id": "test<>&",
            "frames": [],
            "splits": {"train_count": 0, "val_count": 0},
        }
        (tmp_path / "manifest.json").write_text(
            json.dumps(manifest_data),
            encoding="utf-8",
        )

        out_html = export_static_html(tmp_path)
        content = out_html.read_text(encoding="utf-8")

        # The < > & should be escaped in the embedded JSON
        assert "\\u003c" in content, "< should be escaped as \\u003c"
        assert "\\u003e" in content, "> should be escaped as \\u003e"
        assert "\\u0026" in content, "& should be escaped as \\u0026"

    @pytest.mark.external_data
    def test_load_model_obj_and_gltf_without_trimesh(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """load_model loads .obj and .gltf via native @aether//geo without importing trimesh."""
        import base64
        import struct
        import sys

        from synapse.bridge import aether_bridge

        if not aether_bridge.has_aether_geo():
            pytest.skip("aether_geo native extension not loaded")

        obj_path = tmp_path / "tri.obj"
        obj_path.write_text(
            "v 0.0 0.0 0.0\nv 1.0 0.0 0.0\nv 0.0 1.0 0.0\nf 1 2 3\n",
            encoding="utf-8",
        )

        # Minimal valid glTF 2.0 embedded base64 buffer with 1 triangle
        pos_bytes = struct.pack("<9f", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        idx_bytes = struct.pack("<3H", 0, 1, 2) + b"\x00\x00"
        buf_b64 = base64.b64encode(pos_bytes + idx_bytes).decode("ascii")
        gltf_doc = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
            "buffers": [
                {
                    "uri": f"data:application/octet-stream;base64,{buf_b64}",
                    "byteLength": len(pos_bytes) + len(idx_bytes),
                }
            ],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes), "target": 34962},
                {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": 6, "target": 34963},
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": 3,
                    "type": "VEC3",
                    "min": [0.0, 0.0, 0.0],
                    "max": [1.0, 1.0, 0.0],
                },
                {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
            ],
        }
        gltf_path = tmp_path / "tri.gltf"
        gltf_path.write_text(json.dumps(gltf_doc), encoding="utf-8")

        monkeypatch.setitem(sys.modules, "trimesh", None)
        from synapse.models.loader import load_model as load_model_asset

        m_obj = load_model_asset(obj_path, normalize=True)
        assert m_obj.num_vertices == 3 and m_obj.num_faces == 1
        m_gltf = load_model_asset(gltf_path, normalize=True)
        assert m_gltf.num_vertices == 3 and m_gltf.num_faces == 1
