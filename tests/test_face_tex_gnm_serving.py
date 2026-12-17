# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit & live HTTP tests for dervgen_serving face_gnm_fit route & ServingFaceFitter (PR-GNM04)."""

from __future__ import annotations

import json
import shutil
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving.schemas import SERVING_SERVICES, encode_ndarray
from dervgen_serving.server import create_http_server
from dervgen_serving.studio_adapters import (
    FACE_TEX_ADAPTER_CLASSES,
    FACE_TEX_SERVING_SPECS,
    FaceGnmFitServingAdapter,
)
from synapse.errors import AssetNotFoundError, BackendUnavailableError, ExitCode
from synapse.recon.face_tex.fitting import (
    ServingFaceFitter,
    _default_intrinsics,
    _euler_yxz_to_matrix,
    _project_points,
    select_fitting_backend_for_config,
)
from synapse.recon.face_tex.gnm_model import load_gnm_head_model, resolve_gnm_weights_path
from synapse.recon.face_tex.schemas import FaceKeyframe, FaceTexConfig


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return int(err.code), json.loads(err.read().decode("utf-8"))


class _LiveHttpServingClient:
    """Minimal HTTP client calling dervgen_serving POST /v1/{service}."""

    def __init__(self, base_url: str) -> None:
        self._base_url = base_url.rstrip("/")

    def infer(
        self,
        service: str,
        *,
        inputs: dict[str, Any],
        params: dict[str, Any],
    ) -> dict[str, Any]:
        encoded_inputs: dict[str, Any] = {}
        for k, v in inputs.items():
            encoded_inputs[k] = encode_ndarray(v) if isinstance(v, np.ndarray) else v
        code, body = _http_json(
            f"{self._base_url}/v1/{service}",
            method="POST",
            payload={"inputs": encoded_inputs, "params": params},
        )
        if code != 200:
            raise BackendUnavailableError(f"HTTP {code} from {service}: {body}")
        return dict(body.get("outputs", body))


def test_face_gnm_fit_route_registration_and_fail_closed_503(tmp_path: Path) -> None:
    assert "face_gnm_fit" in SERVING_SERVICES
    assert "face_gnm_fit" in FACE_TEX_SERVING_SPECS
    assert FACE_TEX_ADAPTER_CLASSES["face_gnm_fit"] is FaceGnmFitServingAdapter

    # Select backend for gpu_commercial_gnm without client fails closed with ExitCode 30
    cfg = FaceTexConfig(modality="multi_view", recipe="gpu_commercial_gnm", uv_space="gnm_v3")
    fitter = select_fitting_backend_for_config(cfg, serving_client=None)
    assert isinstance(fitter, ServingFaceFitter)
    assert fitter.backend_id == "face_gnm_fit"
    dummy_kf = FaceKeyframe(
        frame_index=0,
        image_linear=np.full((64, 64, 3), 0.45, dtype=np.float32),
        landmarks_2d=np.full((68, 2), 32.0, dtype=np.float32),
        parsing_mask=np.ones((64, 64), dtype=np.uint8),
        clean_skin_mask=np.ones((64, 64), dtype=np.float32),
        yaw_deg=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        sharpness_score=0.1,
        visibility_score=0.9,
        expression_magnitude=0.0,
    )
    with pytest.raises(BackendUnavailableError) as exc_no_client:
        fitter.fit([dummy_kf], cfg)
    assert exc_no_client.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    # Live HTTP server with empty CAS -> 503 Service Unavailable (NEG-FT02)
    server = create_http_server(
        "127.0.0.1",
        0,
        cas_dir=tmp_path / "cas",
        allow_mock=False,
        gpu_profile="t4",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        sc, _body = _http_json(
            f"{base}/v1/face_gnm_fit",
            method="POST",
            payload={"inputs": {}, "params": {}},
        )
        assert sc == 503
    finally:
        server.shutdown()
        server.server_close()


def test_face_gnm_fit_drive_lookup_and_default_sha256_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q127-04: Adapter discovers Drive/models mirror and fails closed HTTP 503 on tampered weights."""
    monkeypatch.delenv("SYNAPSE_GNM_WEIGHTS_PATH", raising=False)
    monkeypatch.delenv("DERVGEN_MODELS_ROOT", raising=False)
    monkeypatch.delenv("GNM_HEAD_NPZ_SHA256", raising=False)

    drive_root = tmp_path / "MyDrive" / "dervgen"
    drive_npz = drive_root / "data" / "models" / "google" / "gnm-v3" / "v3_0" / "gnm_head.npz"
    drive_npz.parent.mkdir(parents=True)
    # Write syntactically valid .npz with non-official SHA-256 (simulating tampered checkpoint)
    np.savez(
        drive_npz,
        template_vertex_positions=np.zeros((4, 3), dtype=np.float32),
        vertex_identity_basis=np.zeros((2, 4, 3), dtype=np.float32),
        expression_basis=np.zeros((2, 4, 3), dtype=np.float32),
        skinning_weights=np.ones((4, 4), dtype=np.float32),
    )
    monkeypatch.setenv("DERVGEN_DRIVE_ROOT", str(drive_root))

    adapter = FaceGnmFitServingAdapter(cas_dir=tmp_path / "empty_cas", allow_mock=False)
    assert adapter.weights_ready() is True
    assert adapter._find_weight_file() == drive_npz.resolve()

    # Tampered weights MUST fail closed with HTTP 503 even when caller omits verify_sha256/expected_sha256
    server = create_http_server(
        "127.0.0.1",
        0,
        cas_dir=tmp_path / "empty_cas",
        allow_mock=False,
        gpu_profile="t4",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        lmk_dummy = np.zeros((1, 68, 2), dtype=np.float32)
        sc_tampered, body_tampered = _http_json(
            f"{base}/v1/face_gnm_fit",
            method="POST",
            payload={"inputs": {"landmarks_2d": encode_ndarray(lmk_dummy)}, "params": {}},
        )
        assert sc_tampered == 503, (
            f"Expected 503 for tampered weights, got {sc_tampered}: {body_tampered}"
        )

        # Explicit GNM_HEAD_NPZ_SHA256 env var (injected by foundary) overrides verify_sha256=False
        monkeypatch.setenv("GNM_HEAD_NPZ_SHA256", "a" * 64)
        sc_env, body_env = _http_json(
            f"{base}/v1/face_gnm_fit",
            method="POST",
            payload={
                "inputs": {"landmarks_2d": encode_ndarray(lmk_dummy)},
                "params": {"verify_sha256": False},
            },
        )
        assert sc_env == 503, (
            f"Expected 503 for GNM_HEAD_NPZ_SHA256 mismatch, got {sc_env}: {body_env}"
        )
    finally:
        server.shutdown()
        server.server_close()


def _try_resolve_real_gnm() -> Path | None:
    try:
        return resolve_gnm_weights_path(verify_sha256=True)
    except AssetNotFoundError:
        return None


@pytest.mark.external_data
def test_face_gnm_fit_live_http_roundtrip_and_sha_fail_closed(tmp_path: Path) -> None:
    real_path = _try_resolve_real_gnm()
    if real_path is None:
        pytest.skip("Official gnm_head.npz not present in local CAS cache")

    cas_dir = tmp_path / "cas"
    svc_dir = cas_dir / "face_gnm_fit"
    svc_dir.mkdir(parents=True)
    shutil.copy2(real_path, svc_dir / "gnm_head.npz")

    model = load_gnm_head_model(real_path, verify_sha256=True)
    tpl = model.to_canonical_head_template(apply_cranial_offset=True)
    h, w = 256, 256
    cam_k = _default_intrinsics(h, w)
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = _euler_yxz_to_matrix(12.0, 0.0, 0.0)
    w2c[:3, 3] = np.array([0.0, 0.0, 0.62], dtype=np.float64)
    lmk_2d, _ = _project_points(tpl.evaluate_landmarks(), cam_k, w2c)

    kf = FaceKeyframe(
        frame_index=0,
        image_linear=np.full((h, w, 3), 0.45, dtype=np.float32),
        landmarks_2d=lmk_2d.astype(np.float32),
        parsing_mask=np.ones((h, w), dtype=np.uint8),
        clean_skin_mask=np.ones((h, w), dtype=np.float32),
        yaw_deg=12.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        sharpness_score=0.05,
        visibility_score=0.95,
        expression_magnitude=0.0,
        camera_matrix=cam_k.astype(np.float32),
        extrinsics_w2c=w2c.astype(np.float32),
    )

    server = create_http_server(
        "127.0.0.1",
        0,
        cas_dir=cas_dir,
        allow_mock=False,
        gpu_profile="t4",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"

        # 1) Wrong expected_sha256 fails closed with 503 (NEG-FT10)
        sc_bad, _ = _http_json(
            f"{base}/v1/face_gnm_fit",
            method="POST",
            payload={
                "inputs": {"landmarks_2d": encode_ndarray(lmk_2d[None].astype(np.float32))},
                "params": {"expected_sha256": "0" * 64},
            },
        )
        assert sc_bad == 503

        # 2) Valid ServingFaceFitter -> live HTTP /v1/face_gnm_fit roundtrip
        client = _LiveHttpServingClient(base)
        cfg = FaceTexConfig(
            modality="single_image",
            recipe="gpu_commercial_gnm",
            uv_space="gnm_v3",
            gnm_weights_path=str(real_path),
            commercial_only=True,
        )
        fitter = select_fitting_backend_for_config(cfg, serving_client=client)
        state = fitter.fit([kf], cfg, template=tpl)
        assert state.backend_id == "face_gnm_fit"
        assert state.internal_uv_space == "gnm_v3"
        assert state.identity_coeffs.shape == (253,)
        assert state.mean_reproj_err_px < 1.5
        assert len(state.frame_fits) == 1
        ff = state.frame_fits[0]
        assert ff.posed_vertices.shape == (12608, 3)
        assert ff.joint_rotations is not None and ff.joint_rotations.shape == (4, 3)
        assert ff.model_translation is not None and ff.model_translation.shape == (3,)
    finally:
        server.shutdown()
        server.server_close()
