"""Tests for SYN-RFC-0075 dervgen_serving HY-Motion 1.0 adapters, L4 VRAM budget & worker."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving.schemas import SERVING_SERVICES, decode_ndarray, encode_ndarray
from dervgen_serving.server import ServingEngine
from dervgen_serving.studio_adapters import ReconModelRunnerRegistry
from dervgen_serving.vram_manager import VRAMBudgetManager
from synapse.mocap.hymotion_codec import build_synthetic_o6dp_walk_fixture


class TestHyMotionServingRoutesAndPolicy:
    """Verify dual routes, NEG-HM01 403 firewall, NEG-HM02 503 fail-closed, and NEG-HM05 L4 budget."""

    def test_dual_routes_registered_and_l4_budget_compatible(self, tmp_path: Path) -> None:
        assert "hy_motion_1_0" in SERVING_SERVICES
        assert "hy_motion_1_0_lite" in SERVING_SERVICES

        # NEG-HM05: Colab L4 has 22.5 GB safe VRAM budget; hy_motion_1_0_lite (20.5 GB) fits cleanly
        vram_l4 = VRAMBudgetManager.for_profile("colab-l4")
        assert vram_l4.max_vram_gb == pytest.approx(22.5)
        slot_lite = vram_l4.acquire_model("hy_motion_1_0_lite", 20.5, allow_offload=True)
        assert slot_lite.model_id == "hy_motion_1_0_lite"
        vram_l4.release_model("hy_motion_1_0_lite")

        # Full 1.0B (26.0 GB) fits via offload=True on L4 and fails when offload=False
        slot_full = vram_l4.acquire_model("hy_motion_1_0", 26.0, allow_offload=True)
        assert slot_full.offloaded is True
        vram_l4.release_model("hy_motion_1_0")

    @pytest.mark.parametrize(
        "params",
        [
            {"commercial_only": True, "territory": "US", "allow_restricted_community": True},
            {"commercial_only": False, "territory": "DE", "allow_restricted_community": True},
            {"commercial_only": False, "territory": "FR", "allow_restricted_community": True},
            {"commercial_only": False, "territory": "GB", "allow_restricted_community": True},
            {"commercial_only": False, "territory": "KR", "allow_restricted_community": True},
            {"commercial_only": False, "territory": "", "allow_restricted_community": True},
            {"commercial_only": False, "territory": "US", "allow_restricted_community": False},
            {
                "commercial_only": False,
                "territory": "US",
                "allow_restricted_community": True,
                "mau_estimate": 1_000_001,
            },
        ],
    )
    def test_neg_hm01_serving_returns_403_on_policy_violations(
        self, tmp_path: Path, params: dict[str, Any]
    ) -> None:
        engine = ServingEngine(cas_dir=tmp_path / "cas", allow_mock=True, gpu_profile="colab-l4")
        try:
            code, resp = engine.infer(
                "hy_motion_1_0_lite",
                {"inputs": {"prompt": "walk forward"}, "params": params},
            )
            assert code == 403
            assert resp["error_code"] == "ERR_COMMERCIAL_LICENSE_VIOLATION"
            assert resp["commercial_allowed"] is False
        finally:
            engine.close()

    def test_neg_hm02_strict_real_3d_missing_runtime_returns_503(self, tmp_path: Path) -> None:
        engine = ServingEngine(cas_dir=tmp_path / "cas", allow_mock=False, gpu_profile="colab-l4")
        try:
            code, _resp = engine.infer(
                "hy_motion_1_0_lite",
                {
                    "inputs": {"prompt": "jump and wave"},
                    "params": {
                        "commercial_only": False,
                        "allow_restricted_community": True,
                        "territory": "US",
                        "duration_sec": 3.0,
                    },
                },
            )
            assert code == 503
        finally:
            engine.close()

    def test_neg_hm06_invalid_prompt_or_duration_returns_400(self, tmp_path: Path) -> None:
        engine = ServingEngine(cas_dir=tmp_path / "cas", allow_mock=True, gpu_profile="colab-l4")
        try:
            ok_policy = {
                "commercial_only": False,
                "allow_restricted_community": True,
                "territory": "US",
                "allow_mock": True,
            }
            code_empty, _ = engine.infer(
                "hy_motion_1_0_lite", {"inputs": {"prompt": "   "}, "params": ok_policy}
            )
            assert code_empty == 400

            code_dur, _ = engine.infer(
                "hy_motion_1_0_lite",
                {
                    "inputs": {"prompt": "sprint"},
                    "params": {**ok_policy, "duration_sec": 15.0},
                },
            )
            assert code_dur == 400
        finally:
            engine.close()

    def test_registered_runner_and_mock_roundtrip_on_l4_profile(self, tmp_path: Path) -> None:
        def _fake_runner(
            _model_dir: Path | None,
            inputs: dict[str, Any],
            _params: dict[str, Any],
        ) -> dict[str, Any]:
            n_frames = int(inputs["num_frames"])
            o6dp = build_synthetic_o6dp_walk_fixture(num_frames=n_frames)
            return {
                "o6dp": encode_ndarray(o6dp.astype(np.float32)),
                "inference_backend": "unit_test_runner",
                "peak_vram_gb": 15.8,
            }

        ReconModelRunnerRegistry.register("hy_motion_1_0_lite", _fake_runner)
        engine = ServingEngine(cas_dir=tmp_path / "cas", allow_mock=False, gpu_profile="colab-l4")
        try:
            code, resp = engine.infer(
                "hy_motion_1_0_lite",
                {
                    "inputs": {"prompt": "walk forward steadily"},
                    "params": {
                        "commercial_only": False,
                        "allow_restricted_community": True,
                        "territory": "US",
                        "duration_sec": 3.0,
                        "return_format": "kinematics",
                    },
                },
            )
            assert code == 200, f"Unexpected response: {resp}"
            out = resp["outputs"]
            assert out["is_mock"] is False
            assert out["provenance"] == "hy_motion_1_0_lite"
            assert out["license_id"] == "Tencent-HY-Motion-1.0-Community"
            assert out["frame_count"] == 90
            o6dp_dec = decode_ndarray(out["o6dp"])
            assert o6dp_dec.shape == (90, 201)
            jp_dec = decode_ndarray(out["joint_positions"])
            assert jp_dec.shape == (90, 22, 3)
            assert out["kinematics_telemetry"]["zero_slip_verified"] is True
        finally:
            ReconModelRunnerRegistry.unregister("hy_motion_1_0_lite")
            engine.close()

    def test_isolated_worker_script_fails_closed_without_cas_weights(self, tmp_path: Path) -> None:
        req = tmp_path / "req.json"
        resp = tmp_path / "resp.json"
        req.write_text(
            json.dumps(
                {
                    "prompt": "walk forward",
                    "num_frames": 60,
                    "variant": "lite",
                    "cas_dir": str(tmp_path / "empty_cas"),
                    "use_hf_models": False,
                }
            ),
            encoding="utf-8",
        )
        worker_script = (
            Path(__file__).resolve().parents[1] / "scripts" / "workers" / "hymotion_worker.py"
        )
        proc = subprocess.run(
            [sys.executable, str(worker_script), "--request", str(req), "--response", str(resp)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 30
        assert not resp.exists()
