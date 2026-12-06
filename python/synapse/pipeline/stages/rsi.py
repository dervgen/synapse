"""RSI pipeline stage handlers (rsi_dual_verify)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from synapse.pipeline.bundle_worker import (
    BundleManifest,
    register_stage,
)
from synapse.rsi.dual_verifier import DualVerifierEngine


@register_stage("rsi_dual_verify")
def handle_rsi_dual_verify(
    manifest: BundleManifest,
) -> dict[str, Any]:
    """Run dual verification from a job bundle manifest."""
    from synapse.errors import ContractValidationError

    params = dict(manifest.params)
    sample_id = str(params.get("sample_id", "unknown"))
    physics = params.get("physics_metrics", {})
    prm_score = float(params.get("prm_score", 0.5))

    if not physics or not isinstance(physics, dict):
        raise ContractValidationError(
            "rsi_dual_verify stage requires non-empty 'physics_metrics' dict in manifest.params.",
            agent_fix_hint=(
                "Provide physics_metrics with at least 'silhouette_iou', "
                "'depth_rmse_m', and 'normal_angular_error_deg' values."
            ),
        )

    engine = DualVerifierEngine()
    verdict = engine.verify(
        sample_id=sample_id,
        physics_metrics=physics,
        prm_score=prm_score,
    )

    output_paths: dict[str, str] = {}
    verdict_target = manifest.outputs.get("verdict")
    if verdict_target:
        p_ver = Path(verdict_target)
        p_ver.parent.mkdir(parents=True, exist_ok=True)
        p_ver.write_text(json.dumps(verdict.model_dump(), indent=2), encoding="utf-8")
        output_paths["verdict"] = str(p_ver)

    return {
        "output_paths": output_paths,
        "verdict": verdict.model_dump(),
    }


@register_stage("rsi_quadforge_round")
def handle_rsi_quadforge_round(
    manifest: BundleManifest,
) -> dict[str, Any]:
    """Execute the 6-step anti-collapse tri-domain QuadForge RSI round (RFC 0105/0106)."""
    from synapse.errors import ContractValidationError
    from synapse.pipeline.rsi_quadforge import (
        JudgeIdentitySpec,
        QuadForgeRsiCandidate,
        run_quadforge_rsi_round,
    )
    from synapse.rsi.promotion_gate import ReconTriDomainBenchReport

    params = dict(manifest.params)
    payload_file = manifest.inputs.get("round_payload_json")
    if payload_file and Path(payload_file).is_file():
        file_params = json.loads(Path(payload_file).read_text(encoding="utf-8"))
        if isinstance(file_params, dict):
            params = {**file_params, **params}

    for req_key in ("primary_judge", "secondary_judge", "baseline_report", "candidate_report"):
        if req_key not in params or not isinstance(params[req_key], dict):
            raise ContractValidationError(
                f"rsi_quadforge_round requires dict '{req_key}' in manifest.params or inputs['round_payload_json'].",
                agent_fix_hint="Provide primary_judge, secondary_judge, baseline_report, candidate_report, and candidates.",
            )

    pj = params["primary_judge"]
    sj = params["secondary_judge"]
    primary = JudgeIdentitySpec(
        model_id=str(pj["model_id"]),
        calibration_sha256=str(pj["calibration_sha256"]),
        trained_round_id=int(pj["trained_round_id"]),
    )
    secondary = JudgeIdentitySpec(
        model_id=str(sj["model_id"]),
        calibration_sha256=str(sj["calibration_sha256"]),
        trained_round_id=int(sj["trained_round_id"]),
    )
    candidates = [
        QuadForgeRsiCandidate(
            sample_id=str(c["sample_id"]),
            physics_metrics=dict(c.get("physics_metrics", {})),
            jev_score=float(c.get("jev_score", 0.0)),
            is_anchor_sample=bool(c.get("is_anchor_sample", False)),
            image_uris=tuple(str(u) for u in c.get("image_uris", ())),
            prompt=str(c.get("prompt", "")),
        )
        for c in params.get("candidates", [])
    ]
    baseline_rep = ReconTriDomainBenchReport.model_validate(params["baseline_report"])
    candidate_rep = ReconTriDomainBenchReport.model_validate(params["candidate_report"])
    q_target = manifest.outputs.get("quarantine_manifest")
    q_path = Path(q_target) if q_target else None

    result = run_quadforge_rsi_round(
        round_id=int(params.get("round_id", candidate_rep.round_id)),
        primary_judge=primary,
        secondary_judge=secondary,
        candidates=candidates,
        baseline_report=baseline_rep,
        candidate_report=candidate_rep,
        quarantine_out_path=q_path,
        raise_on_reject=bool(params.get("raise_on_reject", True)),
    )
    summary = {
        "round_id": result.round_id,
        "accepted_sample_ids": result.accepted_sample_ids,
        "hard_negative_sample_ids": result.hard_negative_sample_ids,
        "rejected_sample_ids": result.rejected_sample_ids,
        "track_attribution_counts": result.track_attribution_counts,
        "anchor_mix_ratio": result.anchor_mix_ratio,
        "live_judged_count": result.live_judged_count,
        "promoted": bool(result.promotion.promoted) if result.promotion is not None else False,
        "quarantine_manifest_path": result.quarantine_manifest_path,
    }
    output_paths: dict[str, str] = {}
    out_ledger = manifest.outputs.get("round_ledger")
    if out_ledger:
        p_out = Path(out_ledger)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        output_paths["round_ledger"] = str(p_out)
    if result.quarantine_manifest_path:
        output_paths["quarantine_manifest"] = result.quarantine_manifest_path
    return {
        "output_paths": output_paths,
        **summary,
    }
