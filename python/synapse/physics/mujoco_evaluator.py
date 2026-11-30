"""Lazy-imported optional MuJoCo rigid/articulated physics evaluator (SYN-RFC-0070 M68).

Strictly lazy-imports ``mujoco`` (``synapse[physics]`` extra):
  - Raises ``BackendUnavailableError`` (ExitCode 30) when ``mujoco`` is absent.
  - Raises ``PhysicsSolverError`` (ExitCode 62) when MJCF compilation fails or
    solver state diverges to NaN/Inf.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from synapse.errors import BackendUnavailableError, PhysicsSolverError
from synapse.physics.analytical_evaluator import AnalyticalPhysicsEvaluator
from synapse.physics.schemas import (
    PhysicsEvaluationConfig,
    PhysicsEvaluationResult,
    RecoveredSkeleton,
)

__all__ = [
    "MuJoCoPhysicsEvaluator",
]


def _build_minimal_mjcf(com_start: np.ndarray, gravity: float) -> str:
    """Build a minimal valid MJCF XML world containing ground plane + articulated CoM proxy."""
    cx, cy, cz = float(com_start[0]), float(max(0.1, com_start[1])), float(com_start[2])
    return f"""<mujoco model="synapse_humanoid_eval">
  <option gravity="0 {-gravity:.4f} 0" timestep="0.005"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="10 10 0.1"/>
    <body name="pelvis_com" pos="{cx:.4f} {cy:.4f} {cz:.4f}">
      <joint type="free"/>
      <geom type="capsule" size="0.12 0.25" mass="65.0"/>
    </body>
  </worldbody>
</mujoco>"""


class MuJoCoPhysicsEvaluator:
    """High-precision MuJoCo physics evaluator (requires optional ``synapse[physics]``)."""

    def __init__(self, config: PhysicsEvaluationConfig | None = None) -> None:
        self.config = config or PhysicsEvaluationConfig()
        self._analytical = AnalyticalPhysicsEvaluator(self.config)

    @staticmethod
    def _import_mujoco() -> Any:
        try:
            import mujoco

            return mujoco
        except ImportError as exc:
            raise BackendUnavailableError(
                f"MuJoCo physics evaluator requires optional 'mujoco' package: {exc}",
                agent_fix_hint="Install optional physics extra via 'pip install synapse[physics]' or use AnalyticalPhysicsEvaluator.",
            ) from exc

    def evaluate(
        self,
        *,
        skeleton: RecoveredSkeleton | np.ndarray | None = None,
        vertices_seq: np.ndarray | None = None,
        bone_indices: dict[str, list[int]] | None = None,
        mjcf_xml: str | None = None,
        sim_steps: int = 20,
    ) -> PhysicsEvaluationResult:
        """Run analytical + MuJoCo contact/dynamics forward verification.

        Raises:
            BackendUnavailableError: (ExitCode 30) if ``mujoco`` is not installed.
            PhysicsSolverError: (ExitCode 62) if model build fails or simulation diverges.
        """
        mujoco = self._import_mujoco()

        base_res = self._analytical.evaluate(
            skeleton=skeleton,
            vertices_seq=vertices_seq,
            bone_indices=bone_indices,
        )
        com_traj = np.asarray(base_res.com_trajectory, dtype=np.float64)
        com0 = com_traj[0] if len(com_traj) > 0 else np.array([0.0, 0.9, 0.0], dtype=np.float64)

        xml = mjcf_xml or _build_minimal_mjcf(com0, self.config.gravity_m_s2)
        try:
            model = mujoco.MjModel.from_xml_string(xml)
            data = mujoco.MjData(model)
            for _ in range(max(1, int(sim_steps))):
                mujoco.mj_step(model, data)
                qacc = np.asarray(data.qacc, dtype=np.float64)
                qpos = np.asarray(data.qpos, dtype=np.float64)
                if not (np.all(np.isfinite(qacc)) and np.all(np.isfinite(qpos))):
                    raise PhysicsSolverError(
                        "MuJoCo solver produced non-finite qacc/qpos instability.",
                        agent_fix_hint="Reduce simulation timestep or verify non-degenerate initial body geometry.",
                    )
        except PhysicsSolverError:
            raise
        except Exception as exc:
            raise PhysicsSolverError(
                f"MuJoCo simulation failed: {exc}",
                agent_fix_hint="Check MJCF XML definition or solver constraints.",
            ) from exc

        # Combine MuJoCo energy/acceleration residual with analytical metrics
        qacc_norm = float(np.linalg.norm(np.asarray(data.qacc, dtype=np.float64)))
        if not math.isfinite(qacc_norm):
            raise PhysicsSolverError(
                "MuJoCo final acceleration norm is non-finite.",
                agent_fix_hint="Verify initial contact clearances.",
            )

        metrics = dict(base_res.metrics)
        metrics["mujoco_qacc_norm"] = round(qacc_norm, 6)
        return base_res.model_copy(
            update={
                "backend": "mujoco",
                "metrics": metrics,
            }
        )
