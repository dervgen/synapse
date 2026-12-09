#!/usr/bin/env python3
"""Standalone runner for PLAN-0141 / PLAN-M90 PR-M90-03 E2E-ReconRig-Bench evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.errors import AssetNotFoundError, ExitCode, SynapseError
from synapse.pipeline.recon_e2e_eval import E2EEvalRequest, run_e2e_eval


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage 1->5 E2E-ReconRig-Bench live or override-summary evaluation."
    )
    parser.add_argument("--task-id", default="T-E2E-CLI", help="Evaluation task ID")
    parser.add_argument(
        "--suite",
        choices=["E1", "E2", "E3", "E4"],
        default="E2",
        help="E2E-ReconRig-Bench bucket (E1..E4)",
    )
    parser.add_argument("--model-id", default="trellis2", help="Stage 1 recon model ID")
    parser.add_argument(
        "--oracle-injection",
        choices=["none", "stage1_gt", "stage2_gt", "stage3_gt", "stage4_gt"],
        default="none",
        help="Optional GT stage injection for Delta Attribution",
    )
    parser.add_argument("--pred-mesh", default=None, help="Predicted mesh path (.obj/.npz/.glb)")
    parser.add_argument("--gt-mesh", default=None, help="Ground-truth mesh path (.obj/.npz/.glb)")
    parser.add_argument("--pred-rig", default=None, help="Predicted rig JSON/GLB path")
    parser.add_argument("--gt-rig", default=None, help="Ground-truth rig JSON/GLB path")
    parser.add_argument(
        "--input-views-dir",
        default=None,
        help="Optional directory of input views for live E2E evaluation",
    )
    parser.add_argument(
        "--stage-metrics-json",
        default=None,
        help="Optional JSON file containing precomputed per-stage metrics (tagged override_summary)",
    )
    parser.add_argument(
        "--execute-live",
        action="store_true",
        default=False,
        help="Force live Stage 1->5 pipeline evaluation on pred/gt mesh & rig inputs",
    )
    parser.add_argument(
        "--allow-partial-stages",
        action="store_true",
        default=False,
        help="Allow fewer than 5/5 measured stages (sets require_all_stages=False)",
    )
    parser.add_argument(
        "--render-size",
        type=int,
        default=96,
        help="Render resolution for Stage 5 SoftwareRasterizer check (default: 96)",
    )
    parser.add_argument(
        "--output-dir", "-o", default=None, help="Output directory for JSON/HTML report"
    )
    parser.add_argument(
        "--html", action="store_true", default=False, help="Emit HTML summary report"
    )
    parser.add_argument(
        "--fail-on-gate",
        action="store_true",
        default=False,
        help="Exit with code 40 (QualityGateError) when any E2E gate fails",
    )
    parser.add_argument("--json", action="store_true", default=False, help="Emit pure JSON stdout")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        overrides: dict[str, dict[str, Any]] = {}
        if args.stage_metrics_json:
            m_path = Path(args.stage_metrics_json)
            if not m_path.is_file():
                raise AssetNotFoundError(
                    f"stage-metrics-json file not found: {m_path}",
                    agent_fix_hint="Provide a valid JSON path to --stage-metrics-json or run with --execute-live.",
                )
            overrides = json.loads(m_path.read_text(encoding="utf-8"))

        req = E2EEvalRequest(
            task_id=str(args.task_id),
            suite_bucket=str(args.suite),
            model_id=str(args.model_id),
            oracle_injection=str(args.oracle_injection),
            pred_mesh_path=Path(args.pred_mesh) if args.pred_mesh else None,
            gt_mesh_path=Path(args.gt_mesh) if args.gt_mesh else None,
            pred_rig_path=Path(args.pred_rig) if args.pred_rig else None,
            gt_rig_path=Path(args.gt_rig) if args.gt_rig else None,
            stage_metrics_override=overrides,
            output_dir=Path(args.output_dir) if args.output_dir else None,
            emit_html=bool(args.html),
            fail_on_gate=bool(args.fail_on_gate),
            execute_live=bool(args.execute_live),
            require_all_stages=not bool(args.allow_partial_stages),
            input_views_dir=Path(args.input_views_dir) if args.input_views_dir else None,
            render_size=int(args.render_size),
        )
        report = run_e2e_eval(req)
        payload: dict[str, Any] = {
            "status": "ok" if report["passed"] else "gate_failed",
            "exit_code": int(ExitCode.OK),
            "result": report,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"E2E-ReconRig-Bench [{report['execution_mode']}] task={report['task_id']} "
                f"measured={report['measured_stage_count']}/{report['total_stage_count']} "
                f"passed={report['passed']} score={report['composite_score']}"
            )
        return int(ExitCode.OK)
    except SynapseError as exc:
        err: dict[str, Any] = {
            "status": "error",
            "exit_code": int(exc.exit_code),
            "error_type": type(exc).__name__,
            "message": str(exc),
            "agent_fix_hint": exc.agent_fix_hint,
        }
        if args.json:
            print(json.dumps(err, indent=2))
        else:
            print(f"Error [{int(exc.exit_code)}]: {exc}", file=sys.stderr)
        return int(exc.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
