"""Regression tests for PR-M93-04: ProviderRouter semantics, GoogleGenAI async polling, stdlib PNG, and engine bridges."""

from __future__ import annotations

import pathlib
import sys
import threading
import types
from typing import Any

import numpy as np
import pytest
from synapse.adapters.base import VideoGenerationConfig
from synapse.adapters.cloud import (
    DegradedSegment,
    GoogleGenAITransport,
    _encode_png_bytes,
    _encode_png_stdlib,
)
from synapse.bridge import aether_bridge, caelum_bridge
from synapse.errors import BackendUnavailableError, ContractValidationError, ExitCode
from synapse.orchestration.provider_router import (
    COMMERCIAL_SAFE_SUBSTITUTIONS,
    ProviderRouter,
)


def test_provider_router_same_modal_substitutions_and_unified_video_routing() -> None:
    router = ProviderRouter(commercial_only=True, allow_commercial_substitution=True)

    # hairstep_strand_v1 must substitute to same-modal strand solver, never mesh generator
    dec_hair = router.resolve("hairstep_strand_v1")
    assert dec_hair.model_id == "classical_orientation_strand_solver"
    assert dec_hair.substituted_from == "hairstep_strand_v1"
    assert dec_hair.commercial_allowed is True

    # hamer, composable_human, dust3r_sam2 have NO same-modal commercial substitute -> ExitCode 10
    for nc_no_sub in ("hamer", "composable_human", "dust3r_sam2"):
        assert nc_no_sub not in COMMERCIAL_SAFE_SUBSTITUTIONS
        with pytest.raises(ContractValidationError) as exc:
            router.resolve(nc_no_sub)
        assert exc.value.exit_code == ExitCode.CONTRACT_ERROR

    # Unified video routing: cloud (veo, kling1.5, seedance2.5) + local GPU (wan2.1, vace)
    for cloud_vid in ("veo", "kling1.5", "seedance2.5"):
        dec = router.resolve(cloud_vid)
        assert dec.execution_plane == "cloud_http"
        assert dec.gpu_slots_allocated == 0
        assert dec.commercial_allowed is True

    for local_vid in ("wan2.1", "vace"):
        dec = router.resolve(local_vid)
        assert dec.execution_plane == "foundary_gpu"
        assert dec.gpu_slots_allocated == 1
        assert dec.commercial_allowed is True


def test_stdlib_png_encoder_produces_valid_rfc2083_png() -> None:
    img = np.zeros((8, 12, 3), dtype=np.uint8)
    img[:, :, 0] = 255
    img[2:6, 3:9, 1] = 128
    raw = _encode_png_stdlib(img)
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    assert b"SYNAPSE_RAW_IMG" not in raw
    assert b"IHDR" in raw and b"IDAT" in raw and b"IEND" in raw

    # Verify _encode_png_bytes also returns valid PNG
    encoded = _encode_png_bytes(img)
    assert encoded.startswith(b"\x89PNG\r\n\x1a\n")


def test_google_genai_transport_async_polling_and_mp4_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    poll_calls = {"count": 0}
    captured_gen_kwargs: dict[str, Any] = {}
    downloaded_files: list[Any] = []

    class _FakeOp:
        def __init__(self, done: bool, video_obj: Any = None) -> None:
            self.done = done
            self.error = None
            self.response = (
                types.SimpleNamespace(generated_videos=[types.SimpleNamespace(video=video_obj)])
                if video_obj is not None
                else None
            )

    class _FakeClient:
        def __init__(self, *, api_key: str) -> None:
            self.api_key = api_key
            self.models = types.SimpleNamespace(generate_videos=self._generate_videos)
            self.operations = types.SimpleNamespace(get=self._get_op)
            self.files = types.SimpleNamespace(download=self._download)

        def _generate_videos(self, **kwargs: Any) -> _FakeOp:
            captured_gen_kwargs.update(kwargs)
            return _FakeOp(done=False)

        def _get_op(self, _op: _FakeOp) -> _FakeOp:
            poll_calls["count"] += 1
            if poll_calls["count"] < 3:
                return _FakeOp(done=False)
            return _FakeOp(
                done=True,
                video_obj=types.SimpleNamespace(uri="files/vid-123", video_bytes=None),
            )

        def _download(self, *, file: Any) -> bytes:
            downloaded_files.append(file.uri)
            return b"FAKE_MP4_STREAM_PAYLOAD"

    fake_genai_types = types.ModuleType("google.genai.types")
    fake_genai_types.Image = lambda *, image_bytes, mime_type: {  # type: ignore[attr-defined]
        "image_bytes": image_bytes,
        "mime_type": mime_type,
    }
    fake_genai_types.GenerateVideosConfig = lambda **kw: dict(kw)  # type: ignore[attr-defined]
    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = _FakeClient  # type: ignore[attr-defined]
    fake_genai.types = fake_genai_types  # type: ignore[attr-defined]
    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_genai_types)

    first_png = _encode_png_stdlib(np.full((8, 8, 3), 100, dtype=np.uint8))
    last_png = _encode_png_stdlib(np.full((8, 8, 3), 200, dtype=np.uint8))
    seg = DegradedSegment(
        start_frame=0,
        end_frame=15,
        first_anchor_png=first_png,
        last_anchor_png=last_png,
        camera_trajectory=np.broadcast_to(np.eye(4, dtype=np.float32), (16, 4, 4)).copy(),
        camera_motion_enum="static",
        motion_intensity=0.0,
        text_prompt="Hero walking across studio floor",
    )
    expected_frames = np.full((4, 8, 8, 3), 77, dtype=np.uint8)
    transport = GoogleGenAITransport(
        api_key="test-key-123",
        poll_interval_seconds=0.0,
        max_poll_attempts=5,
        mp4_decoder=lambda b: (
            expected_frames if b == b"FAKE_MP4_STREAM_PAYLOAD" else np.zeros((1,))
        ),
    )
    out = transport.submit_segment(seg, VideoGenerationConfig())
    assert poll_calls["count"] == 3
    assert downloaded_files == ["files/vid-123"]
    assert captured_gen_kwargs["image"]["image_bytes"] == first_png
    assert captured_gen_kwargs["config"]["last_frame"]["image_bytes"] == last_png
    assert np.array_equal(out, expected_frames)


def test_caelum_bridge_ocio_cache_batch_session_and_zero_direct_import_in_rasterizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. render_core/rasterizer.py must NOT directly import caelum._native
    rasterizer_src = (
        pathlib.Path(__file__).resolve().parent.parent
        / "python"
        / "synapse"
        / "render_core"
        / "rasterizer.py"
    ).read_text("utf-8")
    assert "caelum._native" not in rasterizer_src

    # 2. Cached OcioProcessor + FGPPBatchSession
    init_count = {"n": 0}

    class _FakeOcioProcessor:
        @classmethod
        def is_available(cls) -> bool:
            return True

        def __init__(self, config_path: str | None = None) -> None:
            init_count["n"] += 1
            self.config_path = config_path

        def transform(self, arr: np.ndarray, _src: str, _dst: str) -> np.ndarray:
            return arr * 2.0

    fake_ocio = types.ModuleType("caelum.color.ocio_processor")
    fake_ocio.OcioProcessor = _FakeOcioProcessor  # type: ignore[attr-defined]
    fake_color = types.ModuleType("caelum.color")
    fake_color.ocio_processor = fake_ocio  # type: ignore[attr-defined]
    fake_caelum = types.ModuleType("caelum")
    fake_caelum.color = fake_color  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "caelum", fake_caelum)
    monkeypatch.setitem(sys.modules, "caelum.color", fake_color)
    monkeypatch.setitem(sys.modules, "caelum.color.ocio_processor", fake_ocio)

    caelum_bridge.clear_caelum_caches()
    img = np.ones((4, 4, 3), dtype=np.float32)
    with caelum_bridge.FGPPBatchSession() as session:
        out1 = session.apply_ocio(img, "ACEScg", "sRGB")
        out2 = session.apply_ocio(img, "ACEScg", "sRGB")
    assert out1 is not None and out2 is not None
    assert np.allclose(out1, 2.0)
    assert init_count["n"] == 1  # cached across calls!
    caelum_bridge.clear_caelum_caches()


def test_aether_bridge_thread_safe_lock_and_require_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(aether_bridge, "_import_aether_extension", lambda _stem: None)
    aether_bridge.reset_aether_cache()

    errors: list[Exception] = []

    def _worker() -> None:
        try:
            aether_bridge.get_aether_metrics()
            aether_bridge.get_aether_geo()
            aether_bridge.get_aether_animation()
            aether_bridge.get_aether_compress()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []

    for req_fn in (
        aether_bridge.require_aether_metrics,
        aether_bridge.require_aether_animation,
        aether_bridge.require_aether_compress,
    ):
        with pytest.raises(BackendUnavailableError) as exc:
            req_fn()
        assert exc.value.exit_code == ExitCode.BACKEND_UNAVAILABLE
