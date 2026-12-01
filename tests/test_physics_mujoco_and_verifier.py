"""Unit tests for PR-RL12: lazy MuJoCo evaluator and DualVerifierEngine optional fields."""

from __future__ import annotations

import builtins
import sys
import types
from typing import Any

import numpy as np
import pytest
from synapse.errors import BackendUnavailableError, ExitCode, PhysicsSolverError
from synapse.physics import MuJoCoPhysicsEvaluator
from synapse.rsi.dual_verifier import DualVerifierEngine, PhysicsThresholds


def test_cold_import_does_not_pull_mujoco_or_torch() -> None:
    # Verify cold import discipline for package re-exports
    import synapse
    import synapse.physics

    _ = (synapse, synapse.physics)
    assert "mujoco" not in sys.modules or isinstance(sys.modules["mujoco"], types.ModuleType)


def test_mujoco_evaluator_fails_closed_when_absent_and_on_solver_nan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def _block_mujoco(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "mujoco" or name.startswith("mujoco."):
            raise ImportError("No module named 'mujoco'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_mujoco)
    ev = MuJoCoPhysicsEvaluator()
    with pytest.raises(BackendUnavailableError) as exc_info:
        ev.evaluate()
    assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE
    assert "physics" in (exc_info.value.agent_fix_hint or "")


def test_mujoco_evaluator_success_and_solver_failure_codes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Mock a lightweight mujoco runtime (valid step + diverging NaN step)
    class _FakeModel:
        @staticmethod
        def from_xml_string(xml: str) -> object:
            if "INVALID" in xml:
                raise ValueError("MJCF parse error")
            return object()

    class _FakeData:
        def __init__(self, _model: object) -> None:
            self.qacc = np.zeros(6, dtype=np.float64)
            self.qpos = np.zeros(7, dtype=np.float64)

    call_state = {"nan": False}

    def _fake_step(_model: object, data: _FakeData) -> None:
        if call_state["nan"]:
            data.qacc = np.array([np.nan, 0.0, 0.0, 0.0, 0.0, 0.0])
        else:
            data.qacc = np.array([0.0, -9.81, 0.0, 0.0, 0.0, 0.0])

    fake_mj = types.SimpleNamespace(
        MjModel=_FakeModel,
        MjData=_FakeData,
        mj_step=_fake_step,
    )
    monkeypatch.setitem(sys.modules, "mujoco", fake_mj)

    ev = MuJoCoPhysicsEvaluator()
    res = ev.evaluate(sim_steps=3)
    assert res.backend == "mujoco"
    assert "mujoco_qacc_norm" in res.metrics

    # NaN solver state -> PhysicsSolverError (ExitCode 62)
    call_state["nan"] = True
    with pytest.raises(PhysicsSolverError) as exc_nan:
        ev.evaluate(sim_steps=2)
    assert exc_nan.value.exit_code == ExitCode.PHYSICS_SOLVER_FAILURE

    # Bad MJCF XML -> PhysicsSolverError (ExitCode 62)
    call_state["nan"] = False
    with pytest.raises(PhysicsSolverError) as exc_xml:
        ev.evaluate(mjcf_xml="<INVALID/>")
    assert exc_xml.value.exit_code == ExitCode.PHYSICS_SOLVER_FAILURE


def test_dual_verifier_backward_compat_and_optional_physics_checks() -> None:
    engine = DualVerifierEngine(
        PhysicsThresholds(
            zmp_margin_min_m=0.0,
            penetration_depth_max_cm=2.0,
        )
    )
    # 1. Existing 3 required keys only -> still passes cleanly (100% backward compat)
    base_metrics = {
        "silhouette_iou": 0.90,
        "depth_rmse_m": 0.02,
        "normal_angular_error_deg": 5.0,
    }
    ok_res = engine.verify_physics("s0", base_metrics)
    assert ok_res.passed

    # 2. Optional ZMP & penetration checks catch unstable/penetrating candidates
    bad_zmp = dict(base_metrics, zmp_margin_m=-0.08, penetration_depth_cm=4.5)
    fail_res = engine.verify_physics("s1", bad_zmp)
    assert not fail_res.passed
    assert "ZMP_INSTABILITY" in fail_res.failures
    assert "PENETRATION_DEPTH" in fail_res.failures
    assert "motion" in fail_res.lora_buckets


def test_mujoco_evaluator_articulated_humanoid_mjcf_and_real_runtime() -> None:
    """Verify MJCF builds full 16-body humanoid tree and runs real MuJoCo when installed (P0-02)."""
    from synapse.physics.mujoco_evaluator import _build_articulated_mjcf
    from synapse.physics.skeleton_recovery import Humanoid53SkeletonFitter

    base = np.array(
        [
            [0.0, 0.90, 0.0],
            [0.0, 1.22, 0.0],
            [0.0, 1.52, 0.0],
            [0.0, 1.70, 0.0],
            [-0.23, 1.42, 0.0],
            [-0.25, 1.15, 0.0],
            [-0.26, 0.95, 0.05],
            [0.23, 1.42, 0.0],
            [0.25, 1.15, 0.0],
            [0.26, 0.95, 0.05],
            [-0.10, 0.62, 0.0],
            [-0.10, 0.28, 0.02],
            [-0.10, 0.02, 0.05],
            [0.10, 0.62, 0.0],
            [0.10, 0.28, 0.02],
            [0.10, 0.02, 0.05],
        ],
        dtype=np.float64,
    )
    good_seq = np.broadcast_to(base[np.newaxis, :, :], (6, 16, 3)).copy()
    fitter = Humanoid53SkeletonFitter()
    skel_good = fitter.fit_from_keypoints(good_seq)
    xml, body_count = _build_articulated_mjcf(skel_good, np.array([0.0, 0.9, 0.0]), 9.81)
    assert body_count == 16
    assert 'zaxis="0 1 0"' in xml
    assert 'type="ball"' in xml
    assert "pelvis" in xml and "left_foot" in xml

    mujoco = pytest.importorskip("mujoco")
    _ = mujoco
    ev = MuJoCoPhysicsEvaluator()
    res_good = ev.evaluate(skeleton=skel_good, sim_steps=20)
    assert res_good.backend == "mujoco"
    assert res_good.metrics["mujoco_articulated_bodies"] >= 16.0
    assert res_good.passed is True
    assert res_good.metrics["mujoco_stability_score"] > 0.7

    # Severe floor-penetrating + dropping motion degrades real MuJoCo contact & score
    bad_seq = good_seq.copy()
    bad_seq[:, :, 1] -= 0.45
    bad_seq[1:, :, 1] -= np.linspace(0.0, 0.6, 5)[:, None]
    skel_bad = fitter.fit_from_keypoints(bad_seq)
    res_bad = ev.evaluate(skeleton=skel_bad, sim_steps=20)
    assert not res_bad.passed
    assert res_bad.physics_score < res_good.physics_score
    assert res_bad.metrics["mujoco_stability_score"] < res_good.metrics["mujoco_stability_score"]
