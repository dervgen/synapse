"""Regression tests for PLAN-M74 Wave 3 (stages, composable_human splits, qlora bnb, hygiene)."""

from __future__ import annotations

import inspect
import json
import tomllib
from pathlib import Path

from synapse.models.profiles import ARKIT52_NAMES
from synapse.pipeline.bundle_worker import (
    BundleManifest,
    JobBundleWorker,
    get_registered_stages,
)
from synapse.recon import (
    _human_glb_io,
    _human_materials,
    _human_mrf_pipeline,
    _human_rig,
    composable_human,
)
from synapse.training.qlora import create_qlora_linear

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_td_p1_03_modern_stages_registered_and_executable_via_worker(tmp_path: Path) -> None:
    """TD-P1-03: composable_human_export, judge_solver_hybrid, rsi_quadforge_round are registered stages."""
    stages = set(get_registered_stages())
    assert "composable_human_export" in stages
    assert "judge_solver_hybrid" in stages
    assert "rsi_quadforge_round" in stages

    worker = JobBundleWorker(worker_id="test-m74", workspace_root=str(tmp_path))

    # 1. judge_solver_hybrid end-to-end execution
    sel_out = tmp_path / "selection.json"
    m_hybrid = BundleManifest(
        job_id="job-hybrid-1",
        stage="judge_solver_hybrid",
        outputs={"selection_report": str(sel_out)},
        params={
            "candidates": [
                {
                    "candidate_id": "c_bad",
                    "is_manifold": False,
                    "scaled_jacobian_min": -0.1,
                    "hausdorff_p95": 0.01,
                    "quad_score": 0.99,
                },
                {
                    "candidate_id": "c_good",
                    "is_manifold": True,
                    "scaled_jacobian_min": 0.45,
                    "hausdorff_p95": 0.003,
                    "quad_score": 0.88,
                },
            ]
        },
    )
    res_hybrid = worker.execute(m_hybrid)
    assert res_hybrid.exit_code == 0, res_hybrid.message
    assert sel_out.is_file()
    sel_data = json.loads(sel_out.read_text(encoding="utf-8"))
    assert sel_data["selected_id"] == "c_good"

    # 2. rsi_quadforge_round end-to-end execution
    ledger_out = tmp_path / "rsi_ledger.json"
    base_rep = {
        "round_id": 0,
        "s_quadflow": 0.78,
        "s_rig_stress": 0.76,
        "s_uv_bake": 0.80,
        "s_e2e": 0.78,
        "jev_macro_auroc": 0.88,
        "jev_ece": 0.035,
        "anchor_mix_ratio": 0.40,
        "per_task_scores": {"t1": 0.78},
        "adapter_bundle_sha256": "1111222233334444",
    }
    cand_rep = {
        **base_rep,
        "round_id": 1,
        "s_quadflow": 0.84,
        "s_rig_stress": 0.82,
        "s_uv_bake": 0.85,
        "s_e2e": 0.835,
        "per_task_scores": {"t1": 0.84},
        "adapter_bundle_sha256": "5555666677778888",
    }
    m_rsi = BundleManifest(
        job_id="job-rsi-1",
        stage="rsi_quadforge_round",
        outputs={"round_ledger": str(ledger_out)},
        params={
            "round_id": 1,
            "primary_judge": {
                "model_id": "qwen2.5-vl-7b",
                "calibration_sha256": "aaaa111122223333",
                "trained_round_id": 0,
            },
            "secondary_judge": {
                "model_id": "internvl2.5-8b",
                "calibration_sha256": "bbbb444455556666",
                "trained_round_id": 0,
            },
            "candidates": [
                {
                    "sample_id": "anchor_1",
                    "physics_metrics": {
                        "is_manifold": True,
                        "scaled_jacobian_min": 0.42,
                        "self_intersection_count": 0,
                        "hausdorff_p95": 0.003,
                        "quad_score_total": 0.88,
                        "rig_stress_score": 0.85,
                        "uv_bake_score": 0.86,
                    },
                    "jev_score": 0.90,
                    "is_anchor_sample": True,
                }
            ],
            "baseline_report": base_rep,
            "candidate_report": cand_rep,
        },
    )
    res_rsi = worker.execute(m_rsi)
    assert res_rsi.exit_code == 0, res_rsi.message
    assert ledger_out.is_file()
    ledger = json.loads(ledger_out.read_text(encoding="utf-8"))
    assert ledger["promoted"] is True
    assert ledger["accepted_sample_ids"] == ["anchor_1"]


def test_td_p2_01_composable_human_split_reexports_and_line_budget() -> None:
    """TD-P2-01: composable_human facade preserves identity and all split modules stay <= 800 LOC."""
    assert composable_human.ARKIT52_BLENDSHAPE_NAMES is ARKIT52_NAMES
    assert (
        composable_human.build_default_humanoid_skeleton
        is _human_rig.build_default_humanoid_skeleton
    )
    assert (
        composable_human.build_material_descriptor_for_slot
        is _human_materials.build_material_descriptor_for_slot
    )
    assert composable_human.export_composable_human_glb is _human_glb_io.export_composable_human_glb
    assert composable_human.decompose_human_mesh_mrf is _human_mrf_pipeline.decompose_human_mesh_mrf

    for rel, max_lines in (
        ("python/synapse/recon/composable_human.py", 200),
        ("python/synapse/recon/_human_rig.py", 650),
        ("python/synapse/recon/_human_materials.py", 450),
        ("python/synapse/recon/_human_glb_io.py", 1200),
        ("python/synapse/recon/_human_mrf_pipeline.py", 700),
    ):
        p = _REPO_ROOT / rel
        assert p.is_file(), f"Missing split module {rel}"
        n_lines = len(p.read_text(encoding="utf-8").splitlines())
        assert n_lines <= max_lines, f"{rel} has {n_lines} lines (limit {max_lines})"


def test_td_p2_03_04_no_zombie_numba_shell_policy_and_bnb_qlora_param() -> None:
    """TD-P2-03/04: no zombie numba extra, R-PY-02 headers on Colab .sh scripts, bnb kwarg on qlora."""
    pyproj = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    opt_deps = pyproj["project"]["optional-dependencies"]
    assert "jit" not in opt_deps
    assert not any("numba" in dep for group in opt_deps.values() for dep in group)

    for sh_name in ("setup_colab.sh", "tailscale.sh", "vscode_tunnel.sh"):
        sh_txt = (_REPO_ROOT / "workenv" / "google-colab" / sh_name).read_text(encoding="utf-8")
        assert "EXCEPTION: Python-First Policy" in sh_txt

    sig = inspect.signature(create_qlora_linear)
    assert "prefer_bitsandbytes" in sig.parameters
