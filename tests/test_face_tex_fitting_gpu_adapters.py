# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for GPU SOTA face fitting adapters & license/fail-closed gates (PR-FT06)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from synapse.errors import BackendUnavailableError, ContractValidationError, ExitCode
from synapse.recon.face_tex.fitting import (
    create_face_fitting_backend,
    select_fitting_backend_for_config,
)
from synapse.recon.face_tex.schemas import FaceKeyframe, FaceTexConfig


@dataclass
class _MockServingResp:
    outputs: dict[str, Any]


class _MockServingClient:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def infer(
        self,
        service: str,
        *,
        inputs: dict[str, Any],
        params: dict[str, Any],
    ) -> _MockServingResp:
        self.calls.append((service, params))
        return _MockServingResp(outputs=self._payload)


def _dummy_kf() -> FaceKeyframe:
    return FaceKeyframe(
        frame_index=0,
        image_linear=np.full((128, 128, 3), 0.45, dtype=np.float32),
        landmarks_2d=np.full((68, 2), 64.0, dtype=np.float32),
        parsing_mask=np.ones((128, 128), dtype=np.uint8),
        clean_skin_mask=np.ones((128, 128), dtype=np.float32),
        yaw_deg=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        sharpness_score=0.1,
        visibility_score=0.9,
        expression_magnitude=0.0,
    )


def test_gpu_fitter_commercial_gate_and_fail_closed() -> None:
    kf = _dummy_kf()

    # NEG-FT01: research adapter blocked when commercial_only=True
    vhap = create_face_fitting_backend("vhap_flame", serving_client=_MockServingClient({}))
    with pytest.raises(ContractValidationError) as exc_comm:
        vhap.fit([kf], FaceTexConfig(commercial_only=True))
    assert exc_comm.value.exit_code == ExitCode.CONTRACT_ERROR

    # NEG-FT02: commercial GPU adapter without client fails closed with ExitCode 30
    mp_no_client = create_face_fitting_backend("mediapipe_ba", serving_client=None)
    with pytest.raises(BackendUnavailableError) as exc_unavail:
        mp_no_client.fit([kf], FaceTexConfig(recipe="gpu_commercial", commercial_only=True))
    assert exc_unavail.value.exit_code == ExitCode.BACKEND_UNAVAILABLE


def test_gpu_fitter_mock_transport_roundtrip_and_routing() -> None:
    kf = _dummy_kf()
    mock_client = _MockServingClient(
        {
            "identity_coeffs": [0.5, -0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
            "frame_fits": [
                {
                    "expression_coeffs": [0.3, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0],
                    "reproj_err_px": 0.6,
                }
            ],
        }
    )

    cfg_comm = FaceTexConfig(modality="single_image", recipe="gpu_commercial", commercial_only=True)
    fitter_comm = select_fitting_backend_for_config(cfg_comm, serving_client=mock_client)
    assert fitter_comm.backend_id == "mediapipe_ba"
    state = fitter_comm.fit([kf], cfg_comm)
    assert state.internal_uv_space == "dervgen_head_v1"
    assert state.mean_reproj_err_px == pytest.approx(0.6)
    assert len(mock_client.calls) == 1

    cfg_sota_vid = FaceTexConfig(
        modality="video", recipe="gpu_sota_research", commercial_only=False
    )
    fitter_sota = select_fitting_backend_for_config(cfg_sota_vid, serving_client=mock_client)
    assert fitter_sota.backend_id == "vhap_flame"
    state_sota = fitter_sota.fit([kf], cfg_sota_vid)
    assert state_sota.internal_uv_space == "flame_2023"
