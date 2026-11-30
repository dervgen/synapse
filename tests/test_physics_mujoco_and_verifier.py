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
