# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PLAN-0379 Window B-1 (PR-379-03) NEG-379-03 & Tier-G evidence archive verification."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from synapse.errors import ExitCode, QualityGateError, RewardHackingError
from synapse.rl.reward_model import CompositeRewardModel
from synapse.rl.schemas import CompositeRewardConfig

from scripts import colab_runner

REPO_ROOT = Path(__file__).resolve().parents[1]

WINDOW_B_REPORT_PATH = (
    REPO_ROOT / "data" / "manifests" / "colab_window_b_tier_g_report_2026_12_30.json"
)
TIER_G_STATUS_PATH = REPO_ROOT / "data" / "manifests" / "gpu_tier_g_execution_status.json"
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _closed_tetrahedron() -> tuple[np.ndarray, np.ndarray]:
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int32)
    return vertices, faces


def test_neg_379_03_synthetic_fallback_and_nan_reward_fail_closed() -> None:
    """NEG-379-03 Red->Green: reject synthetic Tier-G fallback (Exit 40) & NaN reward (Exit 60)."""
    # 1. RED: synthetic fallback in a Tier-G real-gpu report MUST fail closed (Exit 40)
    bad_report = {
        "mode": "real-gpu",
        "mock_fallbacks_used": ["synthetic"],
        "completed": {
            "plan0236_wan2_2_ti2v_5b": {
                "status": "PASS",
                "mock_fallbacks_used": ["synthetic"],
            }
        },
    }
    with pytest.raises(QualityGateError) as exc_fallback:
        colab_runner.audit_real_gpu_report(bad_report)
    assert int(exc_fallback.value.exit_code) == int(ExitCode.CIRCUIT_BREAKER) == 40

    # GREEN: clean Tier-G real-gpu report passes audit
    colab_runner.audit_real_gpu_report(
        {
            "mode": "real-gpu",
            "mock_fallbacks_used": [],
            "completed": {
                "plan0236_wan2_2_ti2v_5b": {
                    "status": "PASS",
                    "execution_tier": "real_weights",
                    "mock_fallbacks_used": [],
                }
            },
        }
    )

    # 2. RED: NaN metric passed to CompositeRewardModel MUST fail closed (Exit 60 in strict_real)
    vertices, faces = _closed_tetrahedron()
    rm = CompositeRewardModel(CompositeRewardConfig(mode="hard_veto"))
    soft_nan = rm.evaluate(
        {
            "vertices": vertices,
            "faces": faces,
            "metrics": {"chamfer_mm": float("nan"), "neural_score": 0.95},
        }
    )
    assert soft_nan.layer0_passed is False
    assert math.isfinite(soft_nan.total_reward) and soft_nan.total_reward < 0.0

    with pytest.raises(RewardHackingError) as exc_nan:
        rm.evaluate(
            {
                "vertices": vertices,
                "faces": faces,
                "metrics": {"chamfer_mm": float("nan"), "neural_score": 0.95},
            },
            strict_real=True,
        )
    assert int(exc_nan.value.exit_code) == int(ExitCode.REWARD_HACKING) == 60

    # GREEN: clean finite metrics pass strict_real evaluation
    clean_res = rm.evaluate(
        {
            "vertices": vertices,
            "faces": faces,
            "metrics": {"chamfer_mm": 1.15, "neural_score": 0.9947},
        },
        strict_real=True,
    )
    assert clean_res.layer0_passed is True
    assert math.isfinite(clean_res.total_reward) and clean_res.total_reward > 0.0


def test_window_b_tier_g_evidence_report_integrity_and_honesty() -> None:
    """Verify archived Window B-1 Colab GPU report passes real-gpu audit and R-GOV-03 gates."""
    assert WINDOW_B_REPORT_PATH.is_file()
    report = json.loads(WINDOW_B_REPORT_PATH.read_text(encoding="utf-8"))

    # Top-level provenance & zero-mock gate
    assert report["provenance_tier"] == "Tier-G"
    assert report["mode"] == "real-gpu"
    assert report["is_mock"] is False
    assert report["is_synthetic_fixture"] is False
    assert report["mock_fallbacks_used"] == []
    colab_runner.audit_real_gpu_report(report)

    # Colab accounting & security teardown checks
    acct = report["accounting"]
    assert acct["active_assignments_after_stop"] == 0
    assert acct["oauth_secret_scrubbed"] is True
    assert 0.0 < float(acct["cu_consumed"]) <= 2.5

    # All 5 real GPU models + 3D-VS1..3 + live NEG-379-03 probe recorded cleanly
    completed = report["completed"]
    required_keys = (
        "plan0236_alltracker",
        "plan0236_kimodo",
        "plan0236_direct3d_v3",
        "plan0236_qwen3_vl_8b_instruct",
        "plan0236_wan2_2_ti2v_5b",
        "plan0239_3d_vs1_recon_pipeline_a",
        "plan0239_3d_vs2_mocap_ik_physics",
        "plan0239_3d_vs3_wgp_visual_jev_best_of_n",
        "neg_379_03_live_gpu_probe",
    )
    for key in required_keys:
        entry = completed[key]
        assert entry["status"] == "PASS", f"{key} did not PASS"
        assert entry["mock_fallbacks_used"] == []

    # Checkpoint SHA-256 verification on single-file and sharded checkpoints
    assert HEX64_RE.match(completed["plan0236_alltracker"]["checkpoint_sha256"])
    assert HEX64_RE.match(completed["plan0236_kimodo"]["checkpoint_sha256"])
    assert HEX64_RE.match(completed["plan0236_direct3d_v3"]["checkpoint_sha256"])
    assert HEX64_RE.match(completed["plan0236_wan2_2_ti2v_5b"]["vae_sha256"])
    for shard_sha in completed["plan0236_wan2_2_ti2v_5b"]["shard_sha256"].values():
        assert HEX64_RE.match(shard_sha)

    # 3D-VS3 Best-of-N monotonic gain & Tier-0 veto
    vs3 = completed["plan0239_3d_vs3_wgp_visual_jev_best_of_n"]
    assert vs3["monotonic_gain_over_first"] > 0.0
    assert vs3["broken_candidate_tier0_vetoed"] is True

    # Honest R-GOV-03 deferral for 56 GiB Qwen4-35B-A3B-FP8 on T4 14.56 GiB VRAM
    q4 = report["deferred_workloads"]["qwen4_35b_a3b_fp8"]
    assert q4["status"] == "DEFERRED_HARDWARE_VRAM_EXCEEDED"
    assert HEX64_RE.match(q4["shard1_sha256"])
    assert q4["transformers_autoconfig_supported"] is False

    # Cross-check execution status registry points to Window B report
    status_doc = json.loads(TIER_G_STATUS_PATH.read_text(encoding="utf-8"))
    wb_fleet = status_doc["observed_fleet"]["google_colab_window_b_t4_highmem"]
    assert (REPO_ROOT / wb_fleet["report_ref"]).is_file()
    assert wb_fleet["active_assignments"] == 0
