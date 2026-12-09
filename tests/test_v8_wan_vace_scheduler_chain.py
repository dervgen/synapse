"""Regression tests for PR-M94-01: Wan 2.1, VACE, and Scheduler real video generation chain."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
from synapse.adapters.base import PreparedConditionPayload, VideoGenerationConfig
from synapse.adapters.scheduler import (
    compute_latent_flow_operator,
    inject_spatial_memory_control,
)
from synapse.adapters.vace import (
    ConditionMode,
    DiffusersVaceBackend,
    FoundaryVaceBackend,
    VaceAdapter,
    VaceTaskMode,
)
from synapse.adapters.wan import FoundaryHttpTransport, LocalCallableBackend, WanAdapter
from synapse.bridge.foundary_client import decode_foundary_ndarray
from synapse.fgpp.frame import CameraParams, FGPPFrame, FGPPSequence


def _make_fgpp_seq(num_frames: int, h: int = 16, w: int = 16) -> FGPPSequence:
    frames: list[FGPPFrame] = []
    vm = np.eye(4, dtype=np.float64)
    for i in range(num_frames):
        frames.append(
            FGPPFrame(
                frame_index=i,
                camera=CameraParams(
                    fx=100.0,
                    fy=100.0,
                    cx=w / 2.0,
                    cy=h / 2.0,
                    width=w,
                    height=h,
                    view_matrix=vm,
                    world_matrix=vm.copy(),
                    z_near=0.1,
                    z_far=100.0,
                ),
                depth=np.full((h, w), 5.0, dtype=np.float32),
                world_normal=np.broadcast_to(
                    np.array([0.0, 0.0, 1.0], dtype=np.float32), (h, w, 3)
                ).copy(),
                direct_radiance=np.full((h, w, 3), 0.5, dtype=np.float16),
                motion_vector=np.full((h, w, 2), 1.0, dtype=np.float16),
                cryptomatte_id=np.ones((h, w), dtype=np.uint32),
            )
        )
    return FGPPSequence(frames=frames, fps=24.0, scene_id="test_m94_01")


def test_inject_spatial_memory_rotates_world_normals_into_camera_space() -> None:
    # 90-degree yaw rotation around Y: world +X -> camera -Z, world +Z -> camera +X
    rot_y_90 = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    h, w = 8, 8
    ctrl = np.zeros((7, 5, h, w), dtype=np.float32)
    # Existing camera-space normal is already aligned with rotated world normal (+X -> -Z)
    expected_cam_normal = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    ctrl[1:4] = expected_cam_normal[:, None, None, None]

    world_ref_normal = np.broadcast_to(np.array([1.0, 0.0, 0.0], dtype=np.float32), (h, w, 3))
    ref_depth = np.full((h, w), 4.0, dtype=np.float32)

    out = inject_spatial_memory_control(
        ctrl,
        ref_depth,
        world_ref_normal,
        view_matrix=rot_y_90,
        overlap_frames=3,
        blend_weight=1.0,
    )
    blended_n = out[1:4, 0, 4, 4]
    cos_sim = float(
        np.dot(blended_n, expected_cam_normal)
        / (np.linalg.norm(blended_n) * np.linalg.norm(expected_cam_normal))
    )
    assert cos_sim > 0.999


def test_compute_latent_flow_operator_fast_pan_not_killed_and_depth_jump_occluded() -> None:
    T, H, W = 5, 32, 32
    # 8 px/frame fast rightward pan (> old 5px bug cap!) with consistent depth
    mv = np.zeros((T, H, W, 2), dtype=np.float32)
    mv[1:, :, :16, 0] = 8.0
    depths = np.full((T, H, W), 10.0, dtype=np.float32)

    flow_fast = compute_latent_flow_operator(mv, depths, spatial_block=8)
    assert flow_fast.shape == (2, 4, 4, 2)
    # 4 frames * 8px / spatial_block(8) = 4.0 latent cells (NOT zeroed by old mag < 5.0 cap!)
    np.testing.assert_allclose(flow_fast[1, :, 0, 0], 4.0, atol=1e-4)

    # Now introduce a sharp depth occlusion jump at frame 1..4 on target column x+8
    depths_occ = np.full((T, H, W), 10.0, dtype=np.float32)
    depths_occ[1:, :, 8:24] = 2.0  # foreground occluder -> 80% relative depth jump (> 25%)
    flow_occ = compute_latent_flow_operator(mv, depths_occ, spatial_block=8)
    # Occluded region must be masked out (displacement stays 0)
    np.testing.assert_allclose(flow_occ[1, :, 0, 0], 0.0, atol=1e-5)


def test_foundary_http_transport_serializes_ndarray_in_extra_without_crash() -> None:
    captured: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            captured.append(json.loads(self.rfile.read(n).decode("utf-8")))
            frames = np.zeros((2, 8, 8, 3), dtype=np.uint8).tolist()
            raw = json.dumps({"status": "ok", "frames": frames}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        transport = FoundaryHttpTransport(
            endpoint_url=f"http://127.0.0.1:{port}/v1/wan4_open",
            allow_loopback=True,
        )
        flow_occ = np.ones((2, 2, 2, 2), dtype=np.float32) * 0.5
        payload = PreparedConditionPayload(
            control_tensor=np.zeros((7, 2, 8, 8), dtype=np.float32),
            text_prompt="hero shot",
            extra={
                "flow_meta": {"flow_bias_gamma": 0.5, "occlusion_mask": flow_occ},
                "spatial_ref_depth": np.full((8, 8), 3.0, dtype=np.float32),
            },
        )
        out = transport.submit(payload, VideoGenerationConfig(num_frames=2, height=8, width=8))
        assert out.shape == (2, 8, 8, 3)
        assert len(captured) == 1
        occ_decoded = decode_foundary_ndarray(captured[0]["extra"]["flow_meta"]["occlusion_mask"])
        assert np.allclose(occ_decoded, 0.5)
    finally:
        srv.shutdown()
        srv.server_close()


def test_wan_multi_window_sets_intermediate_window_flag_for_latent_fusion() -> None:
    seen_flags: list[tuple[bool, bool]] = []

    def _fake_backend(payload: PreparedConditionPayload, cfg: VideoGenerationConfig) -> np.ndarray:
        seen_flags.append(
            (
                bool(payload.extra.get("intermediate_window", False)),
                bool(payload.extra.get("warm_start_frames")),
            )
        )
        rng = np.random.default_rng(len(seen_flags) + 1)
        return rng.integers(
            30, 225, size=(cfg.num_frames, cfg.height, cfg.width, 3), dtype=np.uint8
        )

    seq = _make_fgpp_seq(num_frames=17, h=16, w=16)
    cfg = VideoGenerationConfig(
        num_frames=17,
        height=16,
        width=16,
        extra={"window_frames": 9, "stride_frames": 8, "overlap_frames": 1},
    )
    adapter = WanAdapter(backend=LocalCallableBackend(pipeline_fn=_fake_backend))
    cond = adapter.prepare_conditions(seq, cfg)
    res = adapter.generate(cond, cfg, fgpp_frames=seq.frames)
    assert res.frames_srgb_u8.shape == (17, 16, 16, 3)
    assert len(seen_flags) >= 2
    assert seen_flags[0][0] is False  # first window is not intermediate
    assert seen_flags[1][0] is True  # second window enables latent warm-start fusion!


def test_vace_default_route_wan4_open_and_diffusers_injects_7ch_fgpp() -> None:
    # 1. FoundaryVaceBackend defaults to registered /v1/wan4_open route
    fb = FoundaryVaceBackend(endpoint_url="http://127.0.0.1:8080")
    assert fb.endpoint_url.endswith("/v1/wan4_open")

    # 2. DiffusersVaceBackend passes 7ch FGPP control_tensor into pipeline kwargs
    captured_kwargs: dict[str, Any] = {}

    class _FakeDiffusersPipe:
        def __call__(self, **kwargs: Any) -> Any:
            captured_kwargs.update(kwargs)
            t, h, w = kwargs["num_frames"], kwargs["height"], kwargs["width"]
            return np.full((t, h, w, 3), 0.5, dtype=np.float32)

    backend = DiffusersVaceBackend(pipeline=_FakeDiffusersPipe())
    adapter = VaceAdapter(
        backend=backend,
        task_mode=VaceTaskMode.VIDEO_TO_VIDEO,
        condition_mode=ConditionMode.FGPP_7CH,
    )
    seq = _make_fgpp_seq(num_frames=5, h=16, w=16)
    cfg = VideoGenerationConfig(num_frames=5, height=16, width=16)
    cond = adapter.prepare_conditions(seq, cfg)
    res = adapter.generate(cond, cfg)
    assert res.frames_srgb_u8.shape == (5, 16, 16, 3)
    assert "control_tensor" in captured_kwargs
    assert captured_kwargs["control_tensor"].shape == (7, 5, 16, 16)
    assert "conditioning_frames" in captured_kwargs
