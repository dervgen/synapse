"""PLAN-0141 PR-141-06: Stage 1->5 E2E-ReconRig-Bench Orchestrator, Delta Attribution & Anti-Cheat.

Implements:
- Unified `e2e_eval_report_v1` JSON report + self-contained HTML summary generator
- Stage 1->5 orchestration (Recon -> Retopo/EdgeFlow -> UV/Bake -> Rig/StressPose -> Visual)
- Oracle Injection (`--oracle-injection none|stage1_gt|stage2_gt|stage3_gt|stage4_gt`)
  and Delta Attribution (`compute_delta_attribution`) isolating per-stage bottlenecks
- Anti-Cheat SHA-256 Collision Guard (NEG-141-08): raises `RewardHackingError` (`ExitCode=60`)
  if predicted output bytes collide with GT reference bytes when `oracle_injection == "none"`
- Zero fake-green / unmeasured-is-null invariant (R-GOV-03 / NEG-141-03)
"""

from __future__ import annotations

import hashlib
import html
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from synapse.errors import (
    AssetNotFoundError,
    ContractValidationError,
    QualityGateError,
    RewardHackingError,
)

VALID_ORACLE_INJECTIONS: frozenset[str] = frozenset(
    {"none", "stage1_gt", "stage2_gt", "stage3_gt", "stage4_gt"}
)

VALID_SUITE_BUCKETS: frozenset[str] = frozenset({"E1", "E2", "E3", "E4"})


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_gt_hash_anti_cheat(
    pred_path: Path | None,
    gt_path: Path | None,
    *,
    oracle_injection: str = "none",
    artifact_label: str = "mesh",
) -> dict[str, Any]:
    """NEG-141-08: Reject byte-identical copy of GT file unless oracle injection is active."""
    if pred_path is None or gt_path is None:
        return {"checked": False, "pred_sha256": None, "gt_sha256": None, "collision": False}
    if not pred_path.is_file():
        raise AssetNotFoundError(f"Predicted {artifact_label} not found: {pred_path}")
    if not gt_path.is_file():
        raise AssetNotFoundError(f"Ground-truth {artifact_label} not found: {gt_path}")

    pred_sha = sha256_file(pred_path)
    gt_sha = sha256_file(gt_path)
    collision = pred_sha == gt_sha
    if collision and oracle_injection == "none":
        raise RewardHackingError(
            f"ERR_GT_HASH_COLLISION: predicted {artifact_label} ({pred_path.name}) has identical "
            f"SHA-256 ({pred_sha[:16]}...) to ground-truth ({gt_path.name}) without --oracle-injection "
            "(NEG-141-08)",
            agent_fix_hint=(
                "Do not copy ground-truth files into predicted outputs. Pass --oracle-injection "
                "explicitly only for diagnostic Delta Attribution runs."
            ),
        )
    return {
        "checked": True,
        "pred_sha256": pred_sha,
        "gt_sha256": gt_sha,
        "collision": collision,
        "allowed_by_oracle_injection": collision and oracle_injection != "none",
    }


def compute_delta_attribution(
    stage_scores: dict[str, float | None],
    oracle_injected_scores: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    """Compute per-stage deficit and optional oracle-injection lift for bottleneck attribution."""
    stage_deficits: dict[str, float | None] = {}
    measured: list[tuple[str, float]] = []
    for stage_name, score in stage_scores.items():
        if score is None:
            stage_deficits[stage_name] = None
        else:
            deficit = max(0.0, 1.0 - float(score))
            stage_deficits[stage_name] = round(deficit, 6)
            measured.append((stage_name, deficit))

    dominant: str | None = None
    if measured:
        measured.sort(key=lambda kv: kv[1], reverse=True)
        dominant = measured[0][0] if measured[0][1] > 1e-6 else None

    injection_deltas: dict[str, float | None] | None = None
    if oracle_injected_scores is not None:
        injection_deltas = {}
        for stage_name, base_val in stage_scores.items():
            inj_val = oracle_injected_scores.get(stage_name)
            if base_val is None or inj_val is None:
                injection_deltas[stage_name] = None
            else:
                injection_deltas[stage_name] = round(float(inj_val) - float(base_val), 6)

    return {
        "stage_deficits": stage_deficits,
        "dominant_bottleneck_stage": dominant,
        "oracle_injection_deltas": injection_deltas,
    }


@dataclass
class E2EEvalRequest:
    """Structured input contract for Stage 1->5 `E2E-ReconRig-Bench` evaluation."""

    task_id: str
    suite_bucket: str = "E2"
    model_id: str = "trellis2"
    oracle_injection: str = "none"
    pred_mesh_path: Path | None = None
    gt_mesh_path: Path | None = None
    pred_rig_path: Path | None = None
    gt_rig_path: Path | None = None
    stage_metrics_override: dict[str, dict[str, Any]] = field(default_factory=dict)
    oracle_injected_stage_scores: dict[str, float | None] | None = None
    output_dir: Path | None = None
    emit_html: bool = False
    fail_on_gate: bool = False


def _score_stage(metrics: dict[str, Any] | None, *, passed_key: str = "passed") -> float | None:
    if metrics is None:
        return None
    if "score" in metrics and metrics["score"] is not None:
        return max(0.0, min(1.0, float(metrics["score"])))
    if passed_key in metrics and metrics[passed_key] is not None:
        return 1.0 if bool(metrics[passed_key]) else 0.0
    return None


def render_e2e_html_report(report: dict[str, Any]) -> str:
    """Render a self-contained HTML summary report from an `e2e_eval_report_v1` payload."""
    rows: list[str] = []
    for stage_key, stage_data in report.get("stages", {}).items():
        status_txt = "UNMEASURED"
        score_txt = "null"
        if isinstance(stage_data, dict):
            if stage_data.get("measured"):
                status_txt = "PASS" if stage_data.get("passed") else "FAIL"
                sc = stage_data.get("score")
                score_txt = f"{sc:.4f}" if isinstance(sc, (int, float)) else "null"
        rows.append(
            f"<tr><td>{html.escape(stage_key)}</td><td>{html.escape(status_txt)}</td>"
            f"<td>{html.escape(score_txt)}</td></tr>"
        )
    verdict = "PASS" if report.get("passed") else "FAIL"
    bottleneck = report.get("delta_attribution", {}).get("dominant_bottleneck_stage") or "none"
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>E2E-ReconRig-Bench Report: {html.escape(str(report.get('task_id', '')))}</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:2rem;}"
        "table{border-collapse:collapse;width:100%;max-width:720px;}"
        "th,td{border:1px solid #ccc;padding:8px;text-align:left;}</style></head><body>"
        f"<h1>E2E-ReconRig-Bench ({html.escape(str(report.get('schema_version')))}): {html.escape(verdict)}</h1>"
        f"<p>Task: <code>{html.escape(str(report.get('task_id')))}</code> | "
        f"Bucket: <code>{html.escape(str(report.get('suite_bucket')))}</code> | "
        f"Model: <code>{html.escape(str(report.get('model_id')))}</code> | "
        f"Oracle Injection: <code>{html.escape(str(report.get('oracle_injection')))}</code> | "
        f"Bottleneck: <code>{html.escape(str(bottleneck))}</code></p>"
        "<table><thead><tr><th>Stage</th><th>Status</th><th>Score</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></body></html>\n"
    )


def run_e2e_eval(req: E2EEvalRequest) -> dict[str, Any]:
    """Execute Stage 1->5 evaluation with anti-cheat hash guard and Delta Attribution."""
    if req.oracle_injection not in VALID_ORACLE_INJECTIONS:
        raise ContractValidationError(
            f"Unsupported --oracle-injection value: {req.oracle_injection!r}",
            agent_fix_hint=f"Choose one of: {sorted(VALID_ORACLE_INJECTIONS)}",
        )
    if req.suite_bucket not in VALID_SUITE_BUCKETS:
        raise ContractValidationError(
            f"Unsupported suite bucket: {req.suite_bucket!r}",
            agent_fix_hint=f"Choose one of: {sorted(VALID_SUITE_BUCKETS)}",
        )

    # Anti-cheat SHA-256 collision guards (NEG-141-08)
    mesh_cheat = check_gt_hash_anti_cheat(
        req.pred_mesh_path,
        req.gt_mesh_path,
        oracle_injection=req.oracle_injection,
        artifact_label="mesh",
    )
    rig_cheat = check_gt_hash_anti_cheat(
        req.pred_rig_path,
        req.gt_rig_path,
        oracle_injection=req.oracle_injection,
        artifact_label="rig",
    )

    overrides = req.stage_metrics_override or {}
    stage_keys = (
        "stage1_recon",
        "stage2_retopo",
        "stage3_bake",
        "stage4_rig",
        "stage5_visual",
    )

    stages: dict[str, dict[str, Any]] = {}
    stage_scores: dict[str, float | None] = {}
    failure_codes: list[str] = []

    for sk in stage_keys:
        raw = overrides.get(sk)
        if raw is None:
            # R-GOV-03: unmeasured stages MUST remain null, never coerced to 0 or PASS.
            stages[sk] = {
                "measured": False,
                "passed": None,
                "score": None,
                "metrics": None,
                "failure_codes": [],
            }
            stage_scores[sk] = None
            continue

        sc = _score_stage(raw)
        passed = bool(raw.get("passed", sc is not None and sc >= 0.70))
        f_codes = list(raw.get("failure_codes", []))
        if not passed and not f_codes:
            f_codes.append(f"FAIL_{sk.upper()}")
        failure_codes.extend(f_codes)
        stages[sk] = {
            "measured": True,
            "passed": passed,
            "score": sc,
            "metrics": dict(raw),
            "failure_codes": f_codes,
        }
        stage_scores[sk] = sc

    # Require at least one measured stage to avoid empty-pipeline fake green (NEG-141-03)
    measured_scores = [v for v in stage_scores.values() if v is not None]
    if not measured_scores:
        failure_codes.append("ERR_NO_MEASURED_STAGES")

    composite_score: float | None = (
        round(sum(measured_scores) / len(measured_scores), 6) if measured_scores else None
    )
    passed = len(failure_codes) == 0 and composite_score is not None and composite_score >= 0.70
    if not passed:
        composite_score = 0.0 if measured_scores else None

    delta_attr = compute_delta_attribution(stage_scores, req.oracle_injected_stage_scores)

    report: dict[str, Any] = {
        "schema_version": "e2e_eval_report_v1",
        "plan": "PLAN-0141",
        "task_id": req.task_id,
        "suite_bucket": req.suite_bucket,
        "model_id": req.model_id,
        "oracle_injection": req.oracle_injection,
        "anti_cheat": {
            "mesh": mesh_cheat,
            "rig": rig_cheat,
        },
        "stages": stages,
        "delta_attribution": delta_attr,
        "composite_score": composite_score,
        "passed": passed,
        "failure_codes": failure_codes,
    }

    if req.output_dir is not None:
        out_dir = Path(req.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{req.task_id}_e2e_eval_report_v1.json"
        json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        report["report_json_path"] = str(json_path)
        if req.emit_html:
            html_path = out_dir / f"{req.task_id}_e2e_eval_report.html"
            html_path.write_text(render_e2e_html_report(report), encoding="utf-8")
            report["report_html_path"] = str(html_path)

    if req.fail_on_gate and not passed:
        raise QualityGateError(
            f"E2E-ReconRig-Bench gate failed for task '{req.task_id}': {failure_codes}",
            agent_fix_hint="Inspect delta_attribution.dominant_bottleneck_stage and stage failure_codes.",
        )

    return report
