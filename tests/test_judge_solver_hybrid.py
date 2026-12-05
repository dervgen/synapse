"""Tests for PLAN-0160 PR-160-15: Judge–Solver Hybrid (H1–H3) engine."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
from synapse.errors import BackendUnavailableError, ExitCode, QualityGateError
from synapse.recon.judge_solver_hybrid import (
    HybridMeshCandidate,
    MeshDefectHotspot,
    MeshSurgeryState,
    SurgeryOpName,
    extract_with_neural_prior_and_solver,
    rerank_best_of_n_candidates,
    run_bounded_hybrid_surgery,
)


class _StubReadOnlyCritic:
    def __init__(
        self,
        *,
        overall: float = 0.85,
        per_probe: dict[str, float] | None = None,
        fail_unavailable: bool = False,
    ) -> None:
        self._overall = overall
        self._per_probe = per_probe or {}
        self._fail = fail_unavailable
        self.calls: list[list[str]] = []

    def compute_reward_score(
        self,
        asset_id: str,
        image_uris: list[str],
        *,
        prompt: str = "",
    ) -> Mapping[str, Any]:
        del asset_id, prompt
        self.calls.append(list(image_uris))
        if self._fail:
            raise BackendUnavailableError(
                "VLM endpoint offline",
                agent_fix_hint="Start foundary vLLM or pass allow_classical_fallback=True.",
            )
        return {
            "overall_score": self._overall,
            "category_severities": dict(self._per_probe),
        }


class _StubDeterministicSolver:
    def __init__(self, *, sabotage_edges: set[int] | None = None) -> None:
        self._sabotage_edges = sabotage_edges or set()
        self.applied_ops: list[tuple[str, int]] = []

    def apply_surgery_op(
        self,
        state: MeshSurgeryState,
        op_name: SurgeryOpName,
        hotspot: MeshDefectHotspot,
    ) -> MeshSurgeryState:
        self.applied_ops.append((op_name, hotspot.representative_edge_id))
        nxt = state.snapshot()
        if hotspot.representative_edge_id in self._sabotage_edges:
            # Simulate HD95 blowup / negative Jacobian -> must trigger rollback + tabu
            nxt.hausdorff_p95 = state.hausdorff_p95 * 1.15
            nxt.scaled_jacobian_min = -0.05
            return nxt
        nxt.quad_score = min(1.0, round(state.quad_score + 0.08, 4))
        nxt.hausdorff_p95 = round(state.hausdorff_p95 * 1.005, 6)
        nxt.hotspots = [h for h in state.hotspots if h.hotspot_id != hotspot.hotspot_id]
        return nxt


def test_h1_h2_l0_filter_and_classical_fallback_flag() -> None:
    candidates = [
        HybridMeshCandidate(
            candidate_id="bad_non_manifold",
            is_manifold=False,
            scaled_jacobian_min=0.5,
            hausdorff_p95=0.002,
            quad_score=0.99,
        ),
        HybridMeshCandidate(
            candidate_id="good_a",
            is_manifold=True,
            scaled_jacobian_min=0.42,
            hausdorff_p95=0.004,
            quad_score=0.80,
        ),
        HybridMeshCandidate(
            candidate_id="good_b",
            is_manifold=True,
            scaled_jacobian_min=0.55,
            hausdorff_p95=0.003,
            quad_score=0.88,
        ),
    ]

    # Fail-closed when VLM is offline and fallback is disabled
    offline = _StubReadOnlyCritic(fail_unavailable=True)
    with pytest.raises(BackendUnavailableError) as exc_info:
        rerank_best_of_n_candidates(candidates, jev_critic=offline, allow_classical_fallback=False)
    assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    # Explicit fallback succeeds and flags degraded_no_jev=True
    res = extract_with_neural_prior_and_solver(
        raw_mesh="mesh_stub",
        neural_prior={"rosy_field": "prior_v1"},
        extract_candidates_fn=lambda _m, _p, _n: candidates,
        jev_critic=offline,
        allow_classical_fallback=True,
    )
    assert res.selected.candidate_id == "good_b"
    assert res.degraded_no_jev is True
    assert "bad_non_manifold" not in res.ranked_ids


def test_h3_bounded_surgery_rollback_tabu_and_anytime_monotonicity() -> None:
    initial = MeshSurgeryState(
        asset_id="hero_01",
        quad_score=0.72,
        hausdorff_p95=0.005,
        scaled_jacobian_min=0.35,
        is_manifold=True,
        hotspots=[
            MeshDefectHotspot(
                hotspot_id="hs_bad_edge",
                defect_code="quad_pinch_or_bowtie",
                representative_edge_id=101,
                severity_prior=0.62,
                ortho_camera={"pos": [0, 1, 2]},
            ),
            MeshDefectHotspot(
                hotspot_id="hs_spiral",
                defect_code="quad_spiral_loop",
                representative_edge_id=202,
                severity_prior=0.55,
                ortho_camera={"pos": [1, 1, 2]},
            ),
        ],
    )
    critic = _StubReadOnlyCritic(
        per_probe={"quad_pinch_or_bowtie": 0.50, "quad_spiral_loop": 0.48}
    )
    solver = _StubDeterministicSolver(sabotage_edges={101})

    res = run_bounded_hybrid_surgery(
        initial,
        solver,
        jev_critic=critic,
        max_surgery_iters=6,
    )
    assert res.rolled_back_steps == 1
    assert 101 in res.tabu_edges
    assert res.applied_steps == 1
    assert res.final_quad_score > res.initial_quad_score
    assert res.best_state.scaled_jacobian_min > 0.0
    assert res.best_state.hausdorff_p95 <= 1.02 * initial.hausdorff_p95
    assert ("spin_quad_edge", 101) in solver.applied_ops
    assert ("unspiral_limb_loop", 202) in solver.applied_ops
    # Gray-zone severity triggered orthogonal view check
    assert any("ortho_roi:hs_bad_edge" in call for call in critic.calls)


def test_h3_high_severity_escalates_to_manual_hitl_and_invalid_initial_fails() -> None:
    severe = MeshSurgeryState(
        asset_id="hero_02",
        quad_score=0.60,
        hausdorff_p95=0.006,
        scaled_jacobian_min=0.30,
        is_manifold=True,
        hotspots=[
            MeshDefectHotspot(
                hotspot_id="hs_severe",
                defect_code="quad_joint_pole",
                representative_edge_id=303,
                severity_prior=0.80,
            )
        ],
    )
    critic = _StubReadOnlyCritic(per_probe={"quad_joint_pole": 0.82})
    solver = _StubDeterministicSolver()
    res = run_bounded_hybrid_surgery(severe, solver, jev_critic=critic)
    assert res.requires_hitl is True
    assert res.applied_steps == 0
    assert solver.applied_ops == []

    bad_init = MeshSurgeryState(
        asset_id="broken",
        quad_score=0.5,
        hausdorff_p95=0.01,
        scaled_jacobian_min=-0.2,
        is_manifold=False,
    )
    with pytest.raises(QualityGateError):
        run_bounded_hybrid_surgery(bad_init, solver, jev_critic=critic)
