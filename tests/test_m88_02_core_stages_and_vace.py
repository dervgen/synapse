"""Tests for PLAN-M88 PR-M88-02: core stages real wiring, WanAdapter reanchor passthrough,
and real VaceAdapter backends (FoundaryVaceBackend & DiffusersVaceBackend).
"""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image
from synapse.adapters.base import (
    PreparedConditionPayload,
    VideoGenerationConfig,
    create_adapter,
)
from synapse.adapters.vace import (
    ConditionMode,
    DiffusersVaceBackend,
    FoundaryVaceBackend,
    VaceAdapter,
    VaceTaskMode,
    VCUPayload,
    _encode_vace_ndarray,
)
from synapse.adapters.wan import LocalCallableBackend, WanAdapter
from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.fgpp.frame import CameraParams, FGPPFrame, FGPPSequence
from synapse.fgpp.schema import FGPP_SCHEMA_VERSION
from synapse.pipeline.bundle_worker import BundleManifest, HardwareBudget, JobBundleWorker
from synapse.pipeline.stages.core import (
    handle_neural_video_generate,
    handle_style_extract_and_map,
    handle_surgical_composite,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_lit_sphere_fgpp_sequence(
    *,
    num_frames: int = 3,
    height: int = 64,
    width: int = 64,
    light_dir: tuple[float, float, float] = (0.75, 0.35, 0.56),
    ambient: float = 0.15,
    include_radiance: bool = True,
) -> tuple[FGPPSequence, np.ndarray]:
    """Build an FGPPSequence of a diffuse hemisphere lit from *light_dir* + matching sRGB frames."""
    from synapse.style.aces_color import linear_to_srgb

    L = np.array(light_dir, dtype=np.float64)
    L = L / np.linalg.norm(L)

    yy, xx = np.mgrid[:height, :width]
    nx = (xx - width / 2.0) / (width * 0.42)
    ny = (height / 2.0 - yy) / (height * 0.42)
    r2 = nx * nx + ny * ny
    inside = r2 < 0.92
    nz = np.where(inside, np.sqrt(np.clip(1.0 - r2, 0.0, 1.0)), 0.0)

    normals = np.zeros((height, width, 3), dtype=np.float32)
    normals[..., 0] = np.where(inside, nx, 0.0)
    normals[..., 1] = np.where(inside, ny, 0.0)
    normals[..., 2] = np.where(inside, nz, 0.0)

    albedo = np.full((height, width, 3), 0.5, dtype=np.float32)
    rm = np.zeros((height, width, 2), dtype=np.float32)
    rm[..., 0] = 0.8  # diffuse-dominated (roughness > 0.3)

    ndotl = np.maximum(
        0.0,
        normals[..., 0] * L[0] + normals[..., 1] * L[1] + normals[..., 2] * L[2],
    )
    shading = np.where(inside, ambient + 0.7 * ndotl, 0.1)
    radiance = (albedo * shading[..., np.newaxis]).astype(np.float32)
    srgb_f = np.clip(linear_to_srgb(np.clip(radiance, 0.0, 1.0)), 0.0, 1.0)
    frame_u8 = np.rint(srgb_f * 255.0).astype(np.uint8)

    crypto = np.where(inside, 7, 0).astype(np.uint32)

    frames: list[FGPPFrame] = []
    srgb_frames: list[np.ndarray] = []
    for i in range(num_frames):
        cam = CameraParams(
            fx=float(width),
            fy=float(height),
            cx=float(width) / 2.0,
            cy=float(height) / 2.0,
            width=width,
            height=height,
            view_matrix=np.eye(4, dtype=np.float64),
            world_matrix=np.eye(4, dtype=np.float64),
        )
        frames.append(
            FGPPFrame(
                camera=cam,
                depth=np.where(inside, 2.0, 10.0).astype(np.float32),
                direct_radiance=radiance.astype(np.float16) if include_radiance else None,
                world_normal=normals.astype(np.float16),
                motion_vector=np.zeros((height, width, 2), dtype=np.float16),
                base_color=albedo.astype(np.float16),
                roughness_metallic=rm.astype(np.float16),
                cryptomatte_id=crypto.copy(),
                frame_index=i,
            )
        )
        srgb_frames.append(frame_u8.copy())

    return FGPPSequence(frames=frames, fps=24.0, scene_id="lit_sphere"), np.stack(
        srgb_frames, axis=0
    )


def _write_fgpp_metadata_stub(fgpp_dir: Path, num_frames: int, width: int, height: int) -> None:
    fgpp_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema_version": FGPP_SCHEMA_VERSION,
        "scene_id": "test_m88_02",
        "fps": 24,
        "num_frames": num_frames,
        "total_frames": num_frames,
        "resolution": [width, height],
        "frames": [{"frame_index": i} for i in range(num_frames)],
    }
    (fgpp_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")


def _save_png_sequence(target_dir: Path, frames_u8: np.ndarray) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(frames_u8.shape[0]):
        Image.fromarray(frames_u8[idx], mode="RGB").save(target_dir / f"frame_{idx:04d}.png")


def _make_shot_cut_fgpp_sequence(
    *,
    num_frames: int = 97,
    cut_frame: int = 40,
    height: int = 16,
    width: int = 16,
) -> FGPPSequence:
    """Create an FGPP sequence with a sharp scene cut at *cut_frame*."""
    frames: list[FGPPFrame] = []
    for i in range(num_frames):
        cam = CameraParams(
            fx=64.0,
            fy=64.0,
            cx=float(width) / 2.0,
            cy=float(height) / 2.0,
            width=width,
            height=height,
            view_matrix=np.eye(4, dtype=np.float64),
            world_matrix=np.eye(4, dtype=np.float64),
        )
        if i < cut_frame:
            normal = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float16), (height, width, 1))
            mv = np.zeros((height, width, 2), dtype=np.float16)
            crypto = np.zeros((height, width), dtype=np.uint32)
            crypto[: height // 2, : width // 2] = 1
        else:
            normal = np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float16), (height, width, 1))
            mv = np.full((height, width, 2), 40.0, dtype=np.float16)
            crypto = np.zeros((height, width), dtype=np.uint32)
            crypto[height // 2 :, width // 2 :] = 2

        frames.append(
            FGPPFrame(
                camera=cam,
                depth=np.full((height, width), 3.0, dtype=np.float32),
                direct_radiance=np.full((height, width, 3), 0.4, dtype=np.float16),
                world_normal=normal,
                motion_vector=mv,
                base_color=np.full((height, width, 3), 0.5, dtype=np.float16),
                cryptomatte_id=crypto,
                frame_index=i,
            )
        )
    return FGPPSequence(frames=frames, fps=24.0, scene_id="shot_cut_seq")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ===========================================================================
# 1. style_extract_and_map: FGPP intrinsic wiring vs optical-only
# ===========================================================================


class TestStyleExtractAndMapFGPP:
    """Verify style_extract_and_map wires FGPP intrinsic lighting recovery."""

    def test_fgpp_dir_produces_distinct_intrinsic_descriptor(self, tmp_path: Path) -> None:
        seq, srgb_frames = _make_lit_sphere_fgpp_sequence(
            light_dir=(0.8, 0.2, 0.55),
            ambient=0.12,
        )
        frames_dir = tmp_path / "frames"
        _save_png_sequence(frames_dir, srgb_frames)
        fgpp_dir = tmp_path / "fgpp"
        _write_fgpp_metadata_stub(fgpp_dir, num_frames=seq.num_frames, width=64, height=64)

        opt_out = tmp_path / "style_optical.json"
        m_opt = BundleManifest(
            job_id="style-opt",
            stage="style_extract_and_map",
            inputs={"frames_dir": str(frames_dir)},
            outputs={"style_profile": str(opt_out)},
            params={"num_frames": 3},
        )
        res_opt = handle_style_extract_and_map(m_opt)
        assert res_opt["extraction_mode"] == "optical"
        opt_profile = json.loads(opt_out.read_text(encoding="utf-8"))

        fgpp_out = tmp_path / "style_fgpp.json"
        m_fgpp = BundleManifest(
            job_id="style-fgpp",
            stage="style_extract_and_map",
            inputs={"frames_dir": str(frames_dir), "fgpp_dir": str(fgpp_dir)},
            outputs={"style_profile": str(fgpp_out)},
            params={"num_frames": 3},
        )
        with patch("synapse.fgpp.import_fgpp", return_value=seq):
            res_fgpp = handle_style_extract_and_map(m_fgpp)
        assert res_fgpp["extraction_mode"] == "fgpp_intrinsic"
        fgpp_profile = json.loads(fgpp_out.read_text(encoding="utf-8"))

        # Optical-only leaves default key_light_direction [0, 1, 0];
        # FGPP intrinsic recovers the angled key light vector from normals + albedo.
        opt_dir = np.array(opt_profile["shading_config"]["key_light_direction"], dtype=np.float64)
        fgpp_dir_vec = np.array(
            fgpp_profile["shading_config"]["key_light_direction"], dtype=np.float64
        )
        assert np.allclose(opt_dir, [0.0, 1.0, 0.0], atol=1e-4)
        assert float(np.linalg.norm(fgpp_dir_vec - opt_dir)) > 0.35
        assert fgpp_dir_vec[0] > 0.45

    def test_fgpp_dir_without_frames_dir_derives_from_direct_radiance(self, tmp_path: Path) -> None:
        seq, _ = _make_lit_sphere_fgpp_sequence(
            light_dir=(0.75, 0.3, 0.58),
            include_radiance=True,
        )
        fgpp_dir = tmp_path / "fgpp_only"
        _write_fgpp_metadata_stub(fgpp_dir, num_frames=seq.num_frames, width=64, height=64)
        out_json = tmp_path / "style_from_rad.json"

        manifest = BundleManifest(
            job_id="style-fgpp-only",
            stage="style_extract_and_map",
            inputs={"fgpp_dir": str(fgpp_dir)},
            outputs={"style_profile": str(out_json)},
            params={"num_frames": 3, "strict": True},
        )
        with patch("synapse.fgpp.import_fgpp", return_value=seq):
            res = handle_style_extract_and_map(manifest)

        assert res["extraction_mode"] == "fgpp_intrinsic"
        assert out_json.is_file()
        profile = json.loads(out_json.read_text(encoding="utf-8"))
        light_vec = np.array(profile["shading_config"]["key_light_direction"], dtype=np.float64)
        assert light_vec[0] > 0.4

    def test_fgpp_dir_without_frames_or_radiance_fails_closed_20(self, tmp_path: Path) -> None:
        seq, _ = _make_lit_sphere_fgpp_sequence(include_radiance=False)
        fgpp_dir = tmp_path / "fgpp_no_rad"
        _write_fgpp_metadata_stub(fgpp_dir, num_frames=seq.num_frames, width=64, height=64)

        manifest = BundleManifest(
            job_id="style-fgpp-fail",
            stage="style_extract_and_map",
            inputs={"fgpp_dir": str(fgpp_dir)},
            outputs={"style_profile": str(tmp_path / "out.json")},
            params={"strict": True},
        )
        worker = JobBundleWorker()
        with patch("synapse.fgpp.import_fgpp", return_value=seq):
            res = worker.execute(manifest)
        assert res.exit_code == 20
        assert res.status == "error"


# ===========================================================================
# 2. surgical_composite: SAM2 + FGPP + Caelum AOV + StyleProfile + NEG-M88-02
# ===========================================================================


class TestSurgicalCompositeWiring:
    """Verify surgical_composite consumes SAM2/FGPP/Caelum AOV/StyleProfile and enforces NEG-M88-02."""

    def _make_render_and_neural_dirs(
        self,
        tmp_path: Path,
        *,
        num_frames: int = 3,
        h: int = 64,
        w: int = 64,
    ) -> tuple[Path, Path, np.ndarray, np.ndarray]:
        # Distinct colors so diff > 10.0 across 100% of frame!
        rendered = np.full((num_frames, h, w, 3), [180, 120, 100], dtype=np.uint8)
        neural = np.full((num_frames, h, w, 3), [40, 80, 190], dtype=np.uint8)
        r_dir = tmp_path / "rendered"
        n_dir = tmp_path / "neural"
        _save_png_sequence(r_dir, rendered)
        _save_png_sequence(n_dir, neural)
        return r_dir, n_dir, rendered, neural

    def test_neg_m88_02_missing_mask_fails_closed_exit_20(self, tmp_path: Path) -> None:
        r_dir, n_dir, _, _ = self._make_render_and_neural_dirs(tmp_path)
        manifest = BundleManifest(
            job_id="comp-no-mask",
            stage="surgical_composite",
            inputs={"rendered_dir": str(r_dir), "neural_dir": str(n_dir)},
            outputs={"composited": str(tmp_path / "out.npy")},
            params={"num_frames": 3},
        )
        worker = JobBundleWorker()
        res = worker.execute(manifest)
        assert res.exit_code == 20
        assert res.status == "error"
        assert "sam2_mask" in (res.agent_fix_hint or "")

    def test_explicit_allow_frame_diff_fallback_succeeds(self, tmp_path: Path) -> None:
        r_dir, n_dir, _, _ = self._make_render_and_neural_dirs(tmp_path)
        out_path = tmp_path / "fallback_comp.npy"
        manifest = BundleManifest(
            job_id="comp-fallback-ok",
            stage="surgical_composite",
            inputs={"rendered_dir": str(r_dir), "neural_dir": str(n_dir)},
            outputs={"composited": str(out_path)},
            params={"num_frames": 3, "allow_frame_diff_fallback": True},
        )
        res = handle_surgical_composite(manifest)
        assert Path(res["output_paths"]["composited"]).is_file()
        arr = np.load(out_path)
        assert arr.shape == (3, 64, 64, 3)

    def test_neg_m88_02_explicit_sam2_mask_not_overwritten_by_diff(self, tmp_path: Path) -> None:
        """Even though |rendered - neural| > 100 everywhere, pixels outside SAM2 mask stay neural."""
        r_dir, n_dir, _, neural = self._make_render_and_neural_dirs(tmp_path, h=128, w=128)
        sam2 = np.zeros((3, 128, 128), dtype=np.float32)
        sam2[:, 36:92, 36:92] = 1.0  # 56x56 center patch (> 2 * 16px border ring)
        sam2_path = tmp_path / "sam2_mask.npy"
        np.save(sam2_path, sam2)

        out_path = tmp_path / "sam2_comp.npy"
        manifest = BundleManifest(
            job_id="comp-sam2-only",
            stage="surgical_composite",
            inputs={
                "rendered_dir": str(r_dir),
                "neural_dir": str(n_dir),
                "sam2_mask": str(sam2_path),
            },
            outputs={"composited": str(out_path)},
            params={"num_frames": 3, "r_base": 2, "feather_width": 2.0},
        )
        res = handle_surgical_composite(manifest)
        assert res["used_sam2_mask"] is True
        comp = np.load(out_path)

        # Far corner pixels must strictly preserve neural background (NOT overwritten by diff > 10.0)
        np.testing.assert_allclose(comp[:, :16, :16, :], neural[:, :16, :16, :], atol=2)
        # Center core must reflect foreground rendered colors (red channel ~ 180, well above neural 40)
        assert float(comp[:, 64, 64, 0].mean()) > 150.0

    def test_full_wiring_sam2_fgpp_caelum_aov_and_style_profile(self, tmp_path: Path) -> None:
        r_dir, n_dir, _, _ = self._make_render_and_neural_dirs(tmp_path, num_frames=3, h=128, w=128)

        # SAM2 mask covers upper-left patch; FGPP cryptomatte covers 56x56 center patch
        sam2 = np.zeros((3, 128, 128), dtype=np.float32)
        sam2[:, 24:44, 24:44] = 1.0
        sam2_path = tmp_path / "sam2.npy"
        np.save(sam2_path, sam2)

        fgpp_frames: list[FGPPFrame] = []
        for i in range(3):
            cam = CameraParams(fx=128.0, fy=128.0, cx=64.0, cy=64.0, width=128, height=128)
            crypto = np.zeros((128, 128), dtype=np.uint32)
            crypto[36:92, 36:92] = 5
            mv = np.zeros((128, 128, 2), dtype=np.float16)
            mv[..., 0] = np.float16(6.0)
            fgpp_frames.append(
                FGPPFrame(
                    camera=cam,
                    depth=np.full((128, 128), 2.5, dtype=np.float32),
                    direct_radiance=np.full((128, 128, 3), 0.5, dtype=np.float16),
                    motion_vector=mv,
                    cryptomatte_id=crypto,
                    frame_index=i,
                )
            )
        fgpp_seq = FGPPSequence(frames=fgpp_frames, fps=24.0)
        fgpp_dir = tmp_path / "fgpp"
        _write_fgpp_metadata_stub(fgpp_dir, num_frames=3, width=128, height=128)

        # Caelum AOV: strong contact shadow in bottom strip + bright caustics in top-right corner
        shadow = np.ones((3, 128, 128), dtype=np.float32)
        shadow[:, 104:, :] = 0.25
        caustics = np.zeros((3, 128, 128, 3), dtype=np.float32)
        caustics[:, :20, 100:, :] = 0.6
        aov_path = tmp_path / "caelum_aov.npz"
        np.savez(aov_path, contact_shadow_map=shadow, caustics_map=caustics)

        # Warm + bright StyleProfile JSON
        style_path = tmp_path / "style.json"
        style_path.write_text(
            json.dumps(
                {
                    "schema_version": "style_profile.v2.0.0",
                    "post_process_config": {
                        "exposure_ev": 0.6,
                        "color_temp_kelvin": 3500.0,
                        "tint": 0.0,
                    },
                }
            ),
            encoding="utf-8",
        )

        # Baseline without AOV or StyleProfile
        base_out = tmp_path / "base_comp.npy"
        m_base = BundleManifest(
            job_id="comp-base",
            stage="surgical_composite",
            inputs={
                "rendered_dir": str(r_dir),
                "neural_dir": str(n_dir),
                "sam2_mask": str(sam2_path),
                "fgpp_dir": str(fgpp_dir),
            },
            outputs={"composited": str(base_out)},
            params={"num_frames": 3, "r_base": 2, "feather_width": 2.0},
        )
        with patch("synapse.fgpp.import_fgpp", return_value=fgpp_seq):
            res_base = handle_surgical_composite(m_base)
        assert res_base["used_fgpp"] is True
        assert res_base["used_caelum_aov"] is False
        assert res_base["used_style_profile"] is False
        comp_base = np.load(base_out)

        # Full run with AOV + StyleProfile
        full_out = tmp_path / "full_comp.npy"
        m_full = BundleManifest(
            job_id="comp-full",
            stage="surgical_composite",
            inputs={
                "rendered_dir": str(r_dir),
                "neural_dir": str(n_dir),
                "sam2_mask": str(sam2_path),
                "fgpp_dir": str(fgpp_dir),
                "caelum_aov": str(aov_path),
                "style_profile": str(style_path),
            },
            outputs={"composited": str(full_out)},
            params={"num_frames": 3, "r_base": 2, "feather_width": 2.0},
        )
        with patch("synapse.fgpp.import_fgpp", return_value=fgpp_seq):
            res_full = handle_surgical_composite(m_full)
        assert res_full["used_sam2_mask"] is True
        assert res_full["used_fgpp"] is True
        assert res_full["used_caelum_aov"] is True
        assert res_full["used_style_profile"] is True
        comp_full = np.load(full_out)

        # Contact shadow darkens bottom region noticeably
        assert (
            float(comp_full[:, 110:124, :, :].mean())
            < float(comp_base[:, 110:124, :, :].mean()) - 15
        )
        # Caustics brightens top-right patch noticeably
        assert (
            float(comp_full[:, :14, 106:, :].mean()) > float(comp_base[:, :14, 106:, :].mean()) + 20
        )
        # Warm + bright StyleProfile boosts foreground core red channel
        assert float(comp_full[:, 64, 64, 0].mean()) > float(comp_base[:, 64, 64, 0].mean()) + 15


# ===========================================================================
# 3. WanAdapter reanchor passthrough & handle_neural_video_generate
# ===========================================================================


class TestWanReanchorAndNeuralStage:
    """Verify WanAdapter populates reanchor_requests and neural_video_generate forwards them."""

    def test_wan_97f_with_shot_cut_populates_reanchor_requests(self) -> None:
        seq = _make_shot_cut_fgpp_sequence(num_frames=97, cut_frame=40, height=16, width=16)
        rng = np.random.default_rng(123)

        def _fake_backend(
            payload: PreparedConditionPayload,
            cfg: VideoGenerationConfig,
        ) -> np.ndarray:
            return rng.integers(
                15, 240, size=(cfg.num_frames, cfg.height, cfg.width, 3), dtype=np.uint8
            )

        adapter = WanAdapter(backend=LocalCallableBackend(_fake_backend))
        cfg = VideoGenerationConfig(num_frames=97, height=16, width=16, seed=7)
        payload = adapter.prepare_conditions(seq, cfg)
        result = adapter.generate(payload, cfg)

        assert "reanchor_requests" in result.metadata
        reqs = result.metadata["reanchor_requests"]
        assert isinstance(reqs, list) and len(reqs) > 0
        frame_indices = {r["frame_index"] for r in reqs}
        assert 40 in frame_indices
        cut_rec = next(r for r in reqs if r["frame_index"] == 40)
        assert cut_rec["kappa"] > 0.65
        assert cut_rec["is_physical_anchor"] is False
        # Must be cleanly JSON-serializable
        json.dumps(reqs)

    def test_neural_video_generate_forwards_reanchor_requests_via_http(
        self, tmp_path: Path
    ) -> None:
        seq = _make_shot_cut_fgpp_sequence(num_frames=97, cut_frame=40, height=16, width=16)
        fgpp_dir = tmp_path / "fgpp"
        _write_fgpp_metadata_stub(fgpp_dir, num_frames=97, width=16, height=16)

        received_requests: list[dict[str, Any]] = []

        class _WanMockHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req_json = json.loads(raw.decode("utf-8"))
                received_requests.append(req_json)
                t = int(req_json.get("num_frames", 97))
                h = int(req_json.get("height", 16))
                w = int(req_json.get("width", 16))
                rng = np.random.default_rng(42)
                frames = rng.integers(20, 235, size=(t, h, w, 3), dtype=np.uint8)
                body = json.dumps({"status": "ok", "frames": frames.tolist()}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

        server = HTTPServer(("127.0.0.1", 0), _WanMockHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            out_video = tmp_path / "wan_video.npy"
            manifest = BundleManifest(
                job_id="nvg-wan-reanchor",
                stage="neural_video_generate",
                inputs={"fgpp_dir": str(fgpp_dir)},
                outputs={"video": str(out_video)},
                params={
                    "adapter": "wan",
                    "serving_url": f"http://127.0.0.1:{port}/v1/generate",
                    "model_variant": "wan2.1_1.3b",
                    "num_frames": 97,
                    "height": 16,
                    "width": 16,
                    "prompt": "cinematic wide shot",
                },
                hardware_budget=HardwareBudget(free_vram_gb=48.0),
            )
            worker = JobBundleWorker()
            with patch("synapse.fgpp.import_fgpp", return_value=seq):
                result_manifest = worker.execute(manifest)

            assert result_manifest.exit_code == 0
            assert len(received_requests) == 1
            assert received_requests[0]["text_prompt"] == "cinematic wide shot"
            assert result_manifest.reanchor_requests is not None
            assert any(r["frame_index"] == 40 for r in result_manifest.reanchor_requests)
            assert out_video.is_file()
        finally:
            server.shutdown()
            server.server_close()


# ===========================================================================
# 4. VaceAdapter real backends: FoundaryVaceBackend & DiffusersVaceBackend
# ===========================================================================


class TestFoundaryAndDiffusersVaceBackends:
    """E2E tests for FoundaryVaceBackend (r2v/v2v/mv2v, 503, 403, unreachable) & DiffusersVaceBackend."""

    def test_foundary_vace_e2e_r2v_v2v_mv2v_and_stage_wiring(self, tmp_path: Path) -> None:
        captured_payloads: list[dict[str, Any]] = []
        server_mode: dict[str, Any] = {"status_code": 200, "use_ndarray_envelope": True}

        class _VaceMockHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path in ("/health", "/healthz"):
                    body = json.dumps({"status": "ok"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req_json = json.loads(self.rfile.read(length).decode("utf-8"))
                captured_payloads.append(req_json)

                code = int(server_mode["status_code"])
                if code != 200:
                    err_body = json.dumps({"status": "error", "error_message": f"HTTP {code}"})
                    raw_err = err_body.encode("utf-8")
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw_err)))
                    self.end_headers()
                    self.wfile.write(raw_err)
                    return

                p = req_json["params"]
                t, h, w = int(p["num_frames"]), int(p["height"]), int(p["width"])
                mode = req_json["mode"]
                color = {"r2v": 50, "v2v": 120, "mv2v": 200}[mode]
                frames = np.full((t, h, w, 3), color, dtype=np.uint8)
                frames[..., 0] = np.arange(w, dtype=np.uint8)[None, None, :]

                if server_mode["use_ndarray_envelope"]:
                    resp_obj = {
                        "status": "ok",
                        "service": req_json.get("service", "vace"),
                        "outputs": {
                            "multiview_video_frames": _encode_vace_ndarray(
                                frames.astype(np.float32) / 255.0
                            )
                        },
                    }
                else:
                    resp_obj = {"status": "ok", "frames": frames.tolist()}
                raw_resp = json.dumps(resp_obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw_resp)))
                self.end_headers()
                self.wfile.write(raw_resp)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

        server = HTTPServer(("127.0.0.1", 0), _VaceMockHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}/v1/wan4_open"
            backend = FoundaryVaceBackend(endpoint_url=url, timeout_s=10.0)
            assert backend.is_available() is True

            seq = _make_shot_cut_fgpp_sequence(num_frames=4, cut_frame=2, height=16, width=16)
            cfg = VideoGenerationConfig(num_frames=4, height=16, width=16, seed=9)

            # 1) R2V mode with reference image
            ref_img = np.full((16, 16, 3), 170, dtype=np.uint8)
            adapter_r2v = VaceAdapter(
                backend=backend,
                task_mode=VaceTaskMode.REFERENCE_TO_VIDEO,
                reference_images=[ref_img],
            )
            cond_r2v = adapter_r2v.prepare_conditions(seq, cfg)
            cond_r2v.text_prompt = "r2v hero character"
            res_r2v = adapter_r2v.generate(cond_r2v, cfg)
            assert res_r2v.frames_srgb_u8.shape == (4, 16, 16, 3)
            assert res_r2v.frames_srgb_u8.dtype == np.uint8
            assert int(res_r2v.frames_srgb_u8[0, 0, 0, 2]) == 50
            assert captured_payloads[-1]["mode"] == "r2v"
            assert "reference_frames" in captured_payloads[-1]["inputs"]

            # 2) V2V mode (raw JSON frames response format)
            server_mode["use_ndarray_envelope"] = False
            adapter_v2v = create_adapter(
                "vace",
                serving_url=url,
                task_mode="v2v",
                condition_mode=ConditionMode.FGPP_7CH,
            )
            cond_v2v = adapter_v2v.prepare_conditions(seq, cfg)
            cond_v2v.text_prompt = "v2v anime style"
            res_v2v = adapter_v2v.generate(cond_v2v, cfg)
            assert res_v2v.frames_srgb_u8.shape == (4, 16, 16, 3)
            assert int(res_v2v.frames_srgb_u8[0, 0, 0, 2]) == 120
            assert captured_payloads[-1]["mode"] == "v2v"
            assert "control_tensor" in captured_payloads[-1]["inputs"]

            # 3) MV2V mode with spatiotemporal mask
            server_mode["use_ndarray_envelope"] = True
            adapter_mv2v = VaceAdapter(
                backend=backend,
                task_mode=VaceTaskMode.MASKED_VIDEO_TO_VIDEO,
            )
            cond_mv2v = adapter_mv2v.prepare_conditions(seq, cfg)
            cond_mv2v.text_prompt = "mv2v inpaint object"
            res_mv2v = adapter_mv2v.generate(cond_mv2v, cfg)
            assert res_mv2v.frames_srgb_u8.shape == (4, 16, 16, 3)
            assert int(res_mv2v.frames_srgb_u8[0, 0, 0, 2]) == 200
            assert captured_payloads[-1]["mode"] == "mv2v"
            assert "spatiotemporal_mask" in captured_payloads[-1]["inputs"]

            # 4) neural_video_generate stage with adapter="vace" & serving_url
            fgpp_dir = tmp_path / "fgpp_vace"
            _write_fgpp_metadata_stub(fgpp_dir, num_frames=4, width=16, height=16)
            out_vace = tmp_path / "stage_vace.npy"
            manifest = BundleManifest(
                job_id="nvg-vace-http",
                stage="neural_video_generate",
                inputs={"fgpp_dir": str(fgpp_dir)},
                outputs={"video": str(out_vace)},
                params={
                    "adapter": "vace",
                    "serving_url": url,
                    "task_mode": "mv2v",
                    "model_variant": "wan2.1_1.3b",
                    "num_frames": 4,
                    "height": 16,
                    "width": 16,
                    "prompt": "stage vace mv2v",
                },
                hardware_budget=HardwareBudget(free_vram_gb=48.0),
            )
            with patch("synapse.fgpp.import_fgpp", return_value=seq):
                stage_res = handle_neural_video_generate(manifest)
            assert Path(stage_res["output_paths"]["video"]).is_file()
            assert np.load(out_vace).shape == (4, 16, 16, 3)

            # 5) HTTP 503 -> BackendUnavailableError (exit_code=30)
            server_mode["status_code"] = 503
            with pytest.raises(BackendUnavailableError) as exc_503:
                backend.submit(VCUPayload(task_mode=VaceTaskMode.VIDEO_TO_VIDEO), cond_v2v, cfg)
            assert exc_503.value.exit_code == 30

            # 6) HTTP 403 -> ContractValidationError (exit_code=10)
            server_mode["status_code"] = 403
            with pytest.raises(ContractValidationError) as exc_403:
                backend.submit(VCUPayload(task_mode=VaceTaskMode.VIDEO_TO_VIDEO), cond_v2v, cfg)
            assert exc_403.value.exit_code == 10
        finally:
            server.shutdown()
            server.server_close()

    def test_foundary_vace_unreachable_and_ssrf_guard(self) -> None:
        dead_port = _find_free_port()
        backend = FoundaryVaceBackend(
            endpoint_url=f"http://127.0.0.1:{dead_port}/v1/vace",
            timeout_s=2.0,
        )
        assert backend.is_available() is False
        cfg = VideoGenerationConfig(num_frames=2, height=16, width=16)
        with pytest.raises(BackendUnavailableError) as exc_info:
            backend.submit(
                VCUPayload(task_mode=VaceTaskMode.VIDEO_TO_VIDEO),
                PreparedConditionPayload(),
                cfg,
            )
        assert exc_info.value.exit_code == 30

        # Cloud metadata SSRF endpoint must be blocked with exit_code=10
        with pytest.raises(ContractValidationError) as exc_ssrf:
            FoundaryVaceBackend(endpoint_url="http://169.254.169.254/latest/meta-data/")
        assert exc_ssrf.value.exit_code == 10

    def test_diffusers_vace_missing_weights_fails_closed_30(self, tmp_path: Path) -> None:
        missing_path = tmp_path / "does_not_exist_vace"
        backend = DiffusersVaceBackend(model_path=missing_path)
        assert backend.is_available() is False
        cfg = VideoGenerationConfig(num_frames=2, height=16, width=16)
        with pytest.raises(BackendUnavailableError) as exc_info:
            backend.submit(
                VCUPayload(task_mode=VaceTaskMode.REFERENCE_TO_VIDEO),
                PreparedConditionPayload(text_prompt="test"),
                cfg,
            )
        assert exc_info.value.exit_code == 30

        # Also verify via create_adapter("vace", model_path=...)
        adapter = create_adapter("vace", model_path=str(missing_path))
        with pytest.raises(BackendUnavailableError) as exc_adapter:
            adapter.generate(PreparedConditionPayload(), cfg)
        assert exc_adapter.value.exit_code == 30

    def test_diffusers_vace_with_injected_pipeline(self) -> None:
        captured_kwargs: dict[str, Any] = {}

        class _StubOutput:
            def __init__(self, frames: list[np.ndarray]) -> None:
                self.frames = frames

        class _StubVacePipeline:
            device = "cpu"

            def __call__(
                self,
                *,
                prompt: str = "",
                mode: str = "",
                mask: np.ndarray | None = None,
                num_frames: int = 2,
                height: int = 16,
                width: int = 16,
                **kwargs: Any,
            ) -> _StubOutput:
                captured_kwargs["prompt"] = prompt
                captured_kwargs["mode"] = mode
                captured_kwargs["has_mask"] = mask is not None
                arr = np.full((num_frames, height, width, 3), 0.5, dtype=np.float32)
                return _StubOutput(frames=[arr])

        backend = DiffusersVaceBackend(pipeline=_StubVacePipeline())
        assert backend.is_available() is True
        cfg = VideoGenerationConfig(num_frames=3, height=16, width=16)
        vcu = VCUPayload(
            task_mode=VaceTaskMode.MASKED_VIDEO_TO_VIDEO,
            spatiotemporal_mask=np.ones((3, 16, 16), dtype=np.float32),
        )
        frames = backend.submit(vcu, PreparedConditionPayload(text_prompt="local vace"), cfg)
        assert frames.shape == (3, 16, 16, 3)
        assert frames.dtype == np.uint8
        assert captured_kwargs == {"prompt": "local vace", "mode": "mv2v", "has_mask": True}
