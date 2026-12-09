"""Regression tests for PR-M93-03: 5 HTTP bridges, SAM2 transport, composite mask, @aether//style 2.1.0, and tecton CommandIR."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import pytest
from synapse.bridge import aether_bridge
from synapse.bridge.foundary_client import (
    FoundaryRequest,
    FoundaryResponse,
    FoundaryTransport,
    decode_foundary_ndarray,
    encode_foundary_ndarray,
)
from synapse.bridge.hitl import (
    CommandIRRecord,
    OperatorIdentity,
    from_tecton_command_group_ir,
    to_tecton_command_group_ir,
)
from synapse.bridge.sam2_transport import (
    FoundarySAM2Backend,
    SAM2FrameResult,
    SAM2Prompt,
    SAM2PromptType,
    SAM2SequenceResult,
    _box_dilate,
)
from synapse.composite.mask import generate_surgical_mask_sequence
from synapse.recon.bench_adapters import _make_serving_adapter
from synapse.recon.domains.base import AssetReconSpec, DomainReconContext
from synapse.recon.domains.orchestrator import build_serving_domain_generator
from synapse.recon.face_tex.ingest import ServingFaceParser
from synapse.recon.preprocess import ReconStageContext
from synapse.recon.tracking import solve_camera_trajectory
from synapse.refine.pipeline import LocalRefinementPipeline
from synapse.refine.types import AnatomicalRegion, RefinementROI
from synapse.render_core.morphology import binary_dilation
from synapse.style import aces_color
from synapse.style.descriptor import StyleDescriptor
from synapse.style.profile_mapper import (
    from_aether_style_profile_v21,
    to_aether_style_profile_v21,
)


def _start_capture_server(
    response_builder: Any,
) -> tuple[ThreadingHTTPServer, str, list[tuple[str, dict[str, Any]]]]:
    captured: list[tuple[str, dict[str, Any]]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            captured.append((self.path, body))
            code, payload = response_builder(self.path, body)
            out = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}", captured


def test_bench_adapter_posts_to_v1_service_with_encoded_views_and_unwraps_outputs() -> None:
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)

    srv, base_url, captured = _start_capture_server(
        lambda _path, _body: (
            200,
            {
                "status": "ok",
                "outputs": {
                    "vertices": encode_foundary_ndarray(verts),
                    "faces": encode_foundary_ndarray(faces),
                    "peak_vram_gb": 8.4,
                },
            },
        )
    )
    try:
        ctx = ReconStageContext(
            asset_id="cube_01",
            views_rgba=[np.full((16, 16, 4), 200, dtype=np.uint8)],
            camera_rig={"views": [{"azimuth_deg": 0.0}]},
        )
        runner = _make_serving_adapter("trellis2_4b")
        out_ctx = runner(ctx, {"serving_url": base_url})
        assert len(captured) == 1
        path, body = captured[0]
        assert path == "/v1/trellis2"
        assert body["service"] == "trellis2"
        decoded_view = decode_foundary_ndarray(body["inputs"]["views_rgba"][0])
        assert decoded_view.shape == (16, 16, 4)
        assert out_ctx.mesh_vertices is not None and out_ctx.mesh_vertices.shape == (3, 3)
        assert out_ctx.mesh_faces is not None and out_ctx.mesh_faces.shape == (1, 3)
    finally:
        srv.shutdown()
        srv.server_close()


def test_domain_serving_generator_sends_real_views_orientation_and_camera_rig() -> None:
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)

    srv, base_url, captured = _start_capture_server(
        lambda _path, _body: (
            200,
            {
                "status": "ok",
                "outputs": {
                    "vertices": verts.tolist(),
                    "faces": faces.tolist(),
                },
            },
        )
    )
    try:
        gen = build_serving_domain_generator(base_url)
        spec = AssetReconSpec(
            asset_id="jacket_01",
            domain="apparel",
            representation="open_shell_mesh",
        )
        ctx = DomainReconContext(
            asset_id="jacket_01",
            domain="apparel",
            views_rgba=[np.full((12, 12, 4), 120, dtype=np.uint8)],
            camera_rig={"views": [{"azimuth_deg": 45.0}]},
            orientation_maps=[np.full((12, 12, 2), 0.5, dtype=np.float32)],
        )
        gen(ctx, spec)
        assert len(captured) == 1
        path, body = captured[0]
        assert path.startswith("/v1/")
        assert len(body["inputs"]["views_rgba"]) == 1
        assert decode_foundary_ndarray(body["inputs"]["views_rgba"][0]).shape == (12, 12, 4)
        assert len(body["inputs"]["orientation_maps"]) == 1
        assert body["inputs"]["camera_rig"] == {"views": [{"azimuth_deg": 45.0}]}
    finally:
        srv.shutdown()
        srv.server_close()


def test_serving_face_parser_http_posts_image_and_decodes_outputs() -> None:
    lmk = np.zeros((68, 2), dtype=np.float32)
    mask = np.ones((16, 16), dtype=np.uint8)
    srv, base_url, captured = _start_capture_server(
        lambda _path, _body: (
            200,
            {
                "status": "ok",
                "outputs": {
                    "landmarks_2d": encode_foundary_ndarray(lmk),
                    "parsing_mask": encode_foundary_ndarray(mask),
                    "pose_deg": [5.0, -2.0, 1.0],
                    "arkit_weights": {"jawOpen": 0.2},
                },
            },
        )
    )
    try:
        parser = ServingFaceParser(serving_url=base_url)
        out_lmk, out_mask, pose, arkit = parser.detect_and_parse(
            np.full((16, 16, 3), 0.4, dtype=np.float32)
        )
        assert len(captured) == 1
        path, body = captured[0]
        assert path == "/v1/face_parsing"
        assert decode_foundary_ndarray(body["inputs"]["image"]).shape == (16, 16, 3)
        assert out_lmk.shape == (68, 2)
        assert out_mask.shape == (16, 16)
        assert pose == (5.0, -2.0, 1.0)
        assert arkit["jawOpen"] == pytest.approx(0.2)
    finally:
        srv.shutdown()
        srv.server_close()


def test_refine_and_tracking_foundary_calls_send_real_tensors() -> None:
    recorded: list[tuple[str, dict[str, Any]]] = []

    class _MockFoundaryClient:
        def infer(
            self, service: str, inputs: dict[str, Any], params: dict[str, Any] | None = None
        ) -> FoundaryResponse:
            recorded.append((service, inputs))
            if service == "megasam":
                return FoundaryResponse(status="ok", outputs={"metric_scale": 1.25})
            crop = decode_foundary_ndarray(inputs["crop_acescg"], dtype=np.float32)
            return FoundaryResponse(
                status="ok",
                outputs={"refined_patch": encode_foundary_ndarray(crop)},
            )

    client = _MockFoundaryClient()

    # 1. LocalRefinementPipeline sends crop_acescg + depth_crop + normal_crop
    pipe = LocalRefinementPipeline(strict=False)
    frames = np.full((1, 32, 32, 3), 0.3, dtype=np.float32)
    depth = np.full((1, 32, 32), 2.0, dtype=np.float32)
    normals = np.zeros((1, 32, 32, 3), dtype=np.float32)
    normals[..., 2] = 1.0
    roi = RefinementROI(
        bbox_xyxy=np.array([4.0, 4.0, 20.0, 20.0], dtype=np.float32),
        crop_acescg=frames[0, 4:20, 4:20, :].copy(),
        region=AnatomicalRegion.FACE,
        confidence=0.95,
        anatomical_quality_score=0.2,
        frame_index=0,
    )
    pipe.run(
        frames,
        [[roi]],
        foundary_client=client,
        depth_maps=depth,
        normal_maps=normals,
    )
    refine_calls = [inp for svc, inp in recorded if svc in ("flux", "sdxl")]
    assert len(refine_calls) >= 1
    assert decode_foundary_ndarray(refine_calls[0]["crop_acescg"]).shape == (16, 16, 3)
    assert "depth_crop" in refine_calls[0]
    assert "normal_crop" in refine_calls[0]

    # 2. solve_camera_trajectory sends real tracks_2d and frames
    tracks = np.zeros((3, 12, 2), dtype=np.float32)
    tracks[:, :, 0] = np.linspace(10.0, 50.0, 12)[None, :]
    tracks[:, :, 1] = np.linspace(10.0, 40.0, 12)[None, :]
    vid = np.full((3, 16, 16, 3), 90, dtype=np.uint8)
    traj = solve_camera_trajectory(tracks, foundary_client=client, frames=vid)
    assert traj.metric_scale == pytest.approx(1.25)
    megasam_calls = [inp for svc, inp in recorded if svc == "megasam"]
    assert len(megasam_calls) == 1
    assert decode_foundary_ndarray(megasam_calls[0]["frames"]).shape == (3, 16, 16, 3)
    assert decode_foundary_ndarray(megasam_calls[0]["tracks_2d"]).shape == (3, 12, 2)


def test_sam2_multi_point_prompts_centered_dilation_and_empty_combined_mask() -> None:
    captured_inputs: dict[str, Any] = {}

    class _StubTransport(FoundaryTransport):
        def submit(self, request: FoundaryRequest) -> FoundaryResponse:
            captured_inputs.update(request.inputs)
            masks = np.ones((2, 1, 8, 8), dtype=bool)
            return FoundaryResponse(
                status="ok",
                outputs={"masks": encode_foundary_ndarray(masks), "scores": [0.9, 0.9]},
            )

        def is_available(self) -> bool:
            return True

    prompt_mask = np.zeros((8, 8), dtype=bool)
    prompt_mask[2:6, 2:6] = True
    transport = FoundarySAM2Backend(transport=_StubTransport())
    transport.segment_video(
        np.zeros((2, 8, 8, 3), dtype=np.uint8),
        prompts=[
            SAM2Prompt(
                prompt_type=SAM2PromptType.POINT,
                points=np.array([[1.0, 2.0], [4.0, 5.0]], dtype=np.float32),
                point_labels=np.array([1, 0], dtype=np.int32),
                mask=prompt_mask,
                instance_id=3,
            )
        ],
    )
    sp = captured_inputs["prompts"][0]
    assert sp["points"] == [[1.0, 2.0], [4.0, 5.0]]
    assert sp["point_labels"] == [1, 0]
    assert np.array_equal(decode_foundary_ndarray(sp["mask"], dtype=bool), prompt_mask)

    # _box_dilate must match binary_dilation(square) bit-for-bit (zero 1px shift)
    dot = np.zeros((11, 11), dtype=bool)
    dot[5, 5] = True
    for r in (1, 2, 3):
        expected = binary_dilation(dot, np.ones((2 * r + 1, 2 * r + 1), dtype=bool))
        assert np.array_equal(_box_dilate(dot, r), expected)

    # Empty SAM2 combined_mask must not crash generate_surgical_mask_sequence
    class _EmptySam2:
        def segment_video(self, frames: np.ndarray, prompts: Any = None) -> SAM2SequenceResult:
            return SAM2SequenceResult(
                frames=[SAM2FrameResult(frame_index=i, instances=[]) for i in range(len(frames))],
                num_instances=0,
            )

    alphas, segs = generate_surgical_mask_sequence(
        frames_srgb_u8=np.zeros((2, 8, 8, 3), dtype=np.uint8),
        masks_3d_new=np.ones((2, 8, 8), dtype=bool),
        sam2_transport=_EmptySam2(),
    )
    assert segs == 1
    assert alphas.shape == (2, 8, 8)


def test_aether_style_21_roundtrip_cache_invalidation_and_ciede2000(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    desc = StyleDescriptor(
        color_temp_kelvin=5600.0,
        tint=12.0,
        exposure_ev=1.5,
        contrast=1.25,
        saturation=1.4,
        grain_sigma=0.05,
        vignette_strength=0.3,
    )
    assert desc.schema_version == "2.1.0"
    prof = to_aether_style_profile_v21(desc, profile_id="noir_01", name="Noir 01")
    assert prof["schema_version"] == "2.1.0"
    assert "shading" in prof and "material_remap" in prof and "post_process" in prof
    assert "animation_stepping" in prof and "audio_modifier" in prof
    restored = from_aether_style_profile_v21(prof)
    assert restored.color_temp_kelvin == pytest.approx(5600.0)
    assert restored.tint == pytest.approx(12.0)
    assert restored.exposure_ev == pytest.approx(1.5)
    assert restored.contrast == pytest.approx(1.25)
    assert restored.vignette_strength == pytest.approx(0.3)

    # Cache invalidation: reset_aether_cache() invalidates aces_color._HAS_NATIVE
    calls = {"count": 0}

    def _probe_color() -> bool:
        calls["count"] += 1
        return False

    monkeypatch.setattr(aces_color, "has_aether_color", _probe_color)
    aces_color.reset_native_color_cache()
    assert aces_color._has_native() is False
    assert calls["count"] == 1
    aether_bridge.reset_aether_cache()
    assert aces_color._has_native() is False
    assert calls["count"] == 2

    # ciede2000_srgb_mean delegates to native_compute_ciede2000 when available
    monkeypatch.setattr(aces_color, "native_compute_ciede2000", lambda _p, _g: 3.14)
    img = np.full((4, 4, 3), 0.5, dtype=np.float32)
    assert aces_color.ciede2000_srgb_mean(img, img) == pytest.approx(3.14)


def test_tecton_command_group_ir_roundtrip() -> None:
    rec = CommandIRRecord(
        intent_group_id="ig-42",
        intent="Refine hero hand geometry",
        state_before_uri="s3://vault/scene_v1.usd",
        actions=[
            {
                "type": "stage.set_transform",
                "targetId": "/World/Hero/Hand_L",
                "forward": {"tx": 0.1},
                "inverse": {"tx": 0.0},
            }
        ],
        state_after_uri="s3://vault/scene_v2.usd",
        feedback="approved",
        elapsed_seconds=12.5,
    )
    ir = to_tecton_command_group_ir(
        rec,
        workspace_id="ws-1",
        domain="stage",
        scope_path="/World/Hero",
        operator=OperatorIdentity(kind="human_l2", operator_id="artist-7"),
        client_seq=5,
        timestamp_ms=1700000000000,
        dirty_prim_paths=["/World/Hero/Hand_L"],
        dirty_from_time=0.5,
    )
    assert ir["kind"] == "group"
    assert ir["workspaceId"] == "ws-1"
    assert ir["scopePath"] == "/World/Hero"
    assert ir["isPortable"] is True
    assert ir["isAtomicTransaction"] is True
    assert ir["operator"] == {"id": "artist-7", "type": "human"}
    assert ir["dirtyPrimPaths"] == ["/World/Hero/Hand_L"]
    assert ir["dirtyFromTime"] == pytest.approx(0.5)
    assert len(ir["children"]) == 1
    assert ir["children"][0]["kind"] == "atomic"

    restored = from_tecton_command_group_ir(ir)
    assert restored.intent_group_id == rec.intent_group_id
    assert restored.intent == rec.intent
    assert restored.state_before_uri == rec.state_before_uri
    assert restored.state_after_uri == rec.state_after_uri
    assert restored.feedback == rec.feedback
    assert restored.elapsed_seconds == pytest.approx(12.5)
    assert len(restored.actions) == 1
    assert restored.actions[0]["type"] == "stage.set_transform"
    assert restored.actions[0]["targetId"] == "/World/Hero/Hand_L"
