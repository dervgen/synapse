"""Anti-cheat and fail-closed tests for PR-M94-06 (scripts/_colab_real_gpu.py & NEG-V8-07)."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
from synapse.errors import BackendUnavailableError, ExitCode, QualityGateError
from synapse.fgpp import CameraParams, FGPPFrame, FGPPSequence

from scripts import _colab_real_gpu as crg
from scripts import colab_runner

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_tiny_seq() -> FGPPSequence:
    cam = CameraParams(fx=32.0, fy=32.0, cx=16.0, cy=16.0, width=32, height=32)
    return FGPPSequence(
        scene_id="m94_06_probe",
        fps=24.0,
        frames=[
            FGPPFrame(
                frame_index=0,
                camera=cam,
                depth=np.full((32, 32), 2.0, dtype=np.float32),
                world_normal=np.zeros((32, 32, 3), dtype=np.float16),
                direct_radiance=np.full((32, 32, 3), 0.5, dtype=np.float16),
                cryptomatte_id=np.ones((32, 32), dtype=np.uint32),
            )
        ],
    )


def test_colab_real_gpu_source_has_no_luminance_pseudo_depth_or_stick_figure_oracle() -> None:
    """PR-M94-06 anti-regression: E1 luminance pseudo-depth & E7 stick-figure oracle removed."""
    src = (REPO_ROOT / "scripts" / "_colab_real_gpu.py").read_text(encoding="utf-8")
    assert "Inverse-luminance relative depth" not in src
    assert "0.2126 * rgb_f" not in src
    assert "skel_kpts" not in src
    assert "def _physical_reward_oracle(" not in src
    assert "WanVaeDecodedCandidateBuilder" in src


def test_e1_estimate_geometry_fails_closed_without_real_inverse_renderer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E1 geometry estimator fails closed (Exit 30) when no inverse-renderer endpoint is set."""
    monkeypatch.delenv("SYNAPSE_INVERSE_URL", raising=False)
    monkeypatch.delenv("FOUNDARY_SERVING_URL", raising=False)
    frames = np.full((1, 32, 32, 3), 128, dtype=np.uint8)
    seq = _make_tiny_seq()

    with pytest.raises(BackendUnavailableError) as exc_info:
        crg._estimate_frame_geometry_from_rgb(frames, seq)
    assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    # Succeeds cleanly when a real FoundaryDiffusionRendererBackend responds
    monkeypatch.setenv("SYNAPSE_INVERSE_URL", "http://127.0.0.1:8080")
    fake_gb = types.SimpleNamespace(
        depth=np.full((1, 32, 32), 2.5, dtype=np.float32),
        normals=np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (1, 32, 32, 1)),
    )

    class _FakeInvBackend:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def is_available(self) -> bool:
            return True

        def inverse_render(self, _frames: np.ndarray) -> Any:
            return fake_gb

    with mock.patch(
        "synapse.bridge.diffusion_renderer.FoundaryDiffusionRendererBackend",
        _FakeInvBackend,
    ):
        pred_d, pred_n, pred_sil = crg._estimate_frame_geometry_from_rgb(frames, seq)
    assert pred_d.shape == (1, 32, 32)
    assert pred_n.shape == (1, 32, 32, 3)
    assert bool(np.all(pred_sil))


def test_e7_real_gpu_requires_real_wan_vae_and_wires_vae_candidate_builder(
    tmp_path: Path,
) -> None:
    """E7 real-gpu fails closed (Exit 30) if AutoencoderKLWan cannot load."""
    gpu_profile = {
        "cuda_available": True,
        "device_name": "MockCUDA-L4",
        "vram_gb": 24.0,
        "dtype": "float16",
        "lora_rank": 16,
    }
    fake_torch = types.SimpleNamespace(
        float16="float16",
        cuda=types.SimpleNamespace(is_available=lambda: True),
        randn=lambda *a, **kw: None,
    )
    with (
        mock.patch("scripts._colab_real_gpu._require_cuda", return_value=fake_torch),
        mock.patch("importlib.util.find_spec", return_value=object()),
        mock.patch(
            "synapse.training.backbone.load_real_dit_backbone",
            return_value=types.SimpleNamespace(config=None),
        ),
        mock.patch(
            "scripts._colab_real_gpu._load_real_wan_vae",
            side_effect=BackendUnavailableError("vae missing"),
        ),
        pytest.raises(BackendUnavailableError) as exc_info,
    ):
        crg.verify_e7_real_gpu(
            tmp_path,
            gpu_profile=gpu_profile,
            has_wan_weights_fn=lambda _mid: True,
        )
    assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE


def test_neg_v8_07_audit_real_gpu_rejects_fallback_used_true() -> None:
    """NEG-V8-07: audit_real_gpu_report raises QualityGateError (Exit 40) on fallback_used=True."""
    bad_stage_state: dict[str, Any] = {
        "mode": "real-gpu",
        "mock_fallbacks_used": [],
        "completed": {
            "e1": {
                "status": "PASS",
                "mode": "real-gpu",
                "execution_tier": "real_weights",
                "mock_fallbacks_used": [],
                "fallback_used": True,
            }
        },
    }
    with pytest.raises(QualityGateError) as exc_info:
        colab_runner.audit_real_gpu_report(bad_stage_state)
    assert exc_info.value.exit_code == ExitCode.CIRCUIT_BREAKER

    status_doc = json.loads(
        (REPO_ROOT / "data" / "manifests" / "gpu_tier_g_execution_status.json").read_text(
            encoding="utf-8"
        )
    )
    assert status_doc["provenance_tier"] in ("Tier-C", "Tier-G")
    assert status_doc["hardened_real_gpu_contracts"]["e7_wired_wan_vae_decoded_candidate_builder"]
    if status_doc["provenance_tier"] == "Tier-G":
        report_ref = REPO_ROOT / status_doc["observed_fleet"]["google_colab_l4"]["report_ref"]
        assert report_ref.is_file(), f"Missing Tier-G evidence report: {report_ref}"
        rep = json.loads(report_ref.read_text(encoding="utf-8"))
        assert rep["mock_fallbacks_used"] == []
        assert rep["accounting"]["active_assignments_after_stop"] == 0


def test_sde_explorer_detects_bf16_backbone_after_leading_fp32_params() -> None:
    """Regression from real Colab L4 E7 run: WanTransformer3DModel keeps leading rope/norm in fp32."""
    torch = pytest.importorskip("torch")
    from synapse.rl.sde_explorer import SDEExplorer

    class _MixedPrecisionWanStub(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm1_weight = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))
            self.patch_embedding = torch.nn.Conv3d(4, 4, kernel_size=1).to(dtype=torch.bfloat16)

    mod = _MixedPrecisionWanStub()
    dev, dt = SDEExplorer._resolve_module_device_and_dtype(mod, torch.zeros(1, 4, 1, 2, 2))
    assert dev == torch.device("cpu")
    assert dt == torch.bfloat16

    x_in, batch_in = SDEExplorer._prepare_forward_inputs(
        torch.zeros(1, 4, 1, 2, 2, dtype=torch.float32),
        {"t": torch.tensor([0.5], dtype=torch.float32)},
        device=dev,
        model_dtype=dt,
        autocast_enabled=True,
    )
    assert x_in.dtype == torch.bfloat16
    assert batch_in["t"].dtype == torch.bfloat16
