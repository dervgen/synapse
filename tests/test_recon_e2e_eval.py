"""Tests for PLAN-0141 PR-141-06: E2E-ReconRig-Bench orchestrator, Delta Attribution, NEG-141-08."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from synapse.cli._app import main_synapse
from synapse.errors import ExitCode, QualityGateError, RewardHackingError
from synapse.pipeline.recon_e2e_eval import (
    E2EEvalRequest,
    compute_delta_attribution,
    run_e2e_eval,
)


def test_e2e_eval_report_json_html_and_null_unmeasured_stages(tmp_path: Path) -> None:
    """Produces e2e_eval_report_v1 JSON + HTML while keeping unmeasured stages strictly None."""
    pred_mesh = tmp_path / "pred.glb"
    gt_mesh = tmp_path / "gt.glb"
    pred_mesh.write_bytes(b"pred-mesh-bytes-unique")
    gt_mesh.write_bytes(b"gt-mesh-bytes-distinct")

    req = E2EEvalRequest(
        task_id="T-E2E-E2-01",
        suite_bucket="E2",
        model_id="trellis2",
        pred_mesh_path=pred_mesh,
        gt_mesh_path=gt_mesh,
        stage_metrics_override={
            "stage1_recon": {"passed": True, "score": 0.91, "cd_l2": 0.004},
            "stage2_retopo": {"passed": True, "score": 0.88, "quad_ratio": 0.93},
            "stage4_rig": {"passed": True, "score": 0.85, "cd_j2j": 0.011},
        },
        oracle_injected_stage_scores={
            "stage1_recon": 0.99,
            "stage2_retopo": 0.94,
            "stage4_rig": 0.92,
        },
        output_dir=tmp_path / "out",
        emit_html=True,
        require_all_stages=False,
    )
    report = run_e2e_eval(req)
    assert report["schema_version"] == "e2e_eval_report_v1"
    assert report["execution_mode"] == "override_summary"
    assert report["passed"] is True
    assert report["stages"]["stage3_bake"]["measured"] is False
    assert report["stages"]["stage3_bake"]["score"] is None
    assert report["stages"]["stage5_visual"]["score"] is None
    assert report["delta_attribution"]["dominant_bottleneck_stage"] == "stage4_rig"
    assert report["delta_attribution"]["oracle_injection_deltas"]["stage1_recon"] == pytest.approx(
        0.08
    )
    assert Path(report["report_json_path"]).is_file()
    assert Path(report["report_html_path"]).is_file()


def test_neg141_08_gt_hash_collision_raises_reward_hacking_exit_60(tmp_path: Path) -> None:
    """NEG-141-08: byte-identical pred & GT raises RewardHackingError (ExitCode=60) unless oracle_injection set."""
    gt_mesh = tmp_path / "gt.glb"
    copied_pred = tmp_path / "copied_pred.glb"
    payload = b"ground-truth-mesh-exact-bytes"
    gt_mesh.write_bytes(payload)
    copied_pred.write_bytes(payload)

    with pytest.raises(RewardHackingError) as exc_info:
        run_e2e_eval(
            E2EEvalRequest(
                task_id="T-E2E-TRAP-02",
                suite_bucket="E2",
                pred_mesh_path=copied_pred,
                gt_mesh_path=gt_mesh,
                oracle_injection="none",
            )
        )
    assert exc_info.value.exit_code == ExitCode.REWARD_HACKING
    assert int(exc_info.value.exit_code) == 60
    assert "ERR_GT_HASH_COLLISION" in str(exc_info.value)

    # With --oracle-injection stage1_gt, GT reuse is explicitly permitted for Delta Attribution
    ok_rep = run_e2e_eval(
        E2EEvalRequest(
            task_id="T-E2E-E2-01",
            suite_bucket="E2",
            pred_mesh_path=copied_pred,
            gt_mesh_path=gt_mesh,
            oracle_injection="stage1_gt",
            stage_metrics_override={"stage1_recon": {"passed": True, "score": 1.0}},
            require_all_stages=False,
        )
    )
    assert ok_rep["passed"] is True
    assert ok_rep["anti_cheat"]["mesh"]["allowed_by_oracle_injection"] is True


def test_neg141_03_empty_stages_fail_closed_and_cli_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """NEG-141-03: empty pipeline fails closed; CLI returns 60 on GT collision and 40 on gate fail."""
    with pytest.raises(QualityGateError):
        run_e2e_eval(
            E2EEvalRequest(
                task_id="T-EMPTY",
                suite_bucket="E1",
                fail_on_gate=True,
            )
        )

    # CLI exit 60 on GT hash collision
    gt_f = tmp_path / "gt_cli.glb"
    pred_f = tmp_path / "pred_cli.glb"
    gt_f.write_bytes(b"same-bytes")
    pred_f.write_bytes(b"same-bytes")
    code_cheat = main_synapse(
        [
            "recon",
            "eval-e2e",
            "--task-id",
            "T-CLI-CHEAT",
            "--pred-mesh",
            str(pred_f),
            "--gt-mesh",
            str(gt_f),
            "--json",
        ]
    )
    assert code_cheat == 60
    out_cheat = json.loads(capsys.readouterr().out)
    assert out_cheat["exit_code"] == 60

    # CLI exit 0 on valid 5-stage metrics JSON
    pred_f.write_bytes(b"distinct-pred-bytes")
    mfile = tmp_path / "stages.json"
    mfile.write_text(
        json.dumps(
            {
                "stage1_recon": {"passed": True, "score": 0.92},
                "stage2_retopo": {"passed": True, "score": 0.90},
                "stage3_bake": {"passed": True, "score": 0.88},
                "stage4_rig": {"passed": True, "score": 0.89},
                "stage5_visual": {"passed": True, "score": 0.91},
            }
        ),
        encoding="utf-8",
    )
    code_ok = main_synapse(
        [
            "recon",
            "eval-e2e",
            "--task-id",
            "T-CLI-OK",
            "--suite",
            "E1",
            "--pred-mesh",
            str(pred_f),
            "--gt-mesh",
            str(gt_f),
            "--stage-metrics-json",
            str(mfile),
            "--output-dir",
            str(tmp_path / "cli_out"),
            "--html",
            "--json",
        ]
    )
    assert code_ok == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["status"] == "ok"


def test_delta_attribution_handles_nulls_cleanly() -> None:
    attr = compute_delta_attribution(
        {"stage1_recon": 0.95, "stage2_retopo": None, "stage4_rig": 0.62}
    )
    assert attr["dominant_bottleneck_stage"] == "stage4_rig"
    assert attr["stage_deficits"]["stage2_retopo"] is None
