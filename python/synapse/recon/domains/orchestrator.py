"""Unified 6-stage domain-aware 3D reconstruction orchestrator with Tier-0 L0/L1/L2 loop.

Implements ``DESIGN-RECON-DOMAIN-UNIFIED-v1`` Layer 2:
- S0: Spec validation + SPDX commercial whitelist check (NEG-RB01) + DomainPack routing.
- S1: Common preprocess + DomainPack preprocess (orientation maps / macro crop / open-surface lock).
- S2: Model adapter / representation execution (fail-closed exit 30 on missing GPU backend).
- S3: Material / delighting plan attachment & OpenPBR part override propagation.
- S4: DomainPack geometry refinement, mirroring, cavity fitting, or scalp root snapping.
- S5: Common intrinsic quality audit + DomainPack hard-gate evaluation (NEG-RB05 / NEG-DM08).
- Tier-0 Self-Healing: Up to ``spec.execution.max_l1_repair_rounds`` deterministic L1 repair rounds,
  routing final outcome to ``L0_PASS`` / ``L1_REPAIRED_PASS`` / ``L2_MANUAL_REFINE`` (exit 40).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from synapse.errors import ContractValidationError, ExitCode
from synapse.metrics.recon_fidelity import compute_intrinsic_mesh_quality
from synapse.recon.domains.base import (
    ALLOWED_COMMERCIAL_SPDX,
    AssetReconSpec,
    DomainReconContext,
    DomainRunResult,
    RepairRoundRecord,
    TriageDecision,
    map_domain_topology_policy,
)
from synapse.recon.domains.registry import get_domain_pack
from synapse.recon.preprocess import run_preprocess_chain

GeneratorCallback = Callable[[DomainReconContext, AssetReconSpec], DomainReconContext]


def validate_asset_recon_spec(spec: AssetReconSpec) -> None:
    """Validate common SPDX/schema rules (NEG-RB01) plus target DomainPack rules."""
    if spec.execution.commercial_only and spec.spdx_license not in ALLOWED_COMMERCIAL_SPDX:
        raise ContractValidationError(
            f"Asset '{spec.asset_id}' has non-commercial SPDX license '{spec.spdx_license}' "
            "under commercial_only=True (NEG-RB01).",
            agent_fix_hint=f"Use a whitelisted SPDX license: {sorted(ALLOWED_COMMERCIAL_SPDX)}.",
        )
    pack = get_domain_pack(spec.domain)
    pack.validate_spec(spec)


def run_domain_recon_pipeline(
    spec: AssetReconSpec,
    ctx: DomainReconContext,
    *,
    generator_fn: GeneratorCallback | None = None,
    common_pre_stages: tuple[str, ...] = (),
    gt_data: Mapping[str, Any] | None = None,
) -> DomainRunResult:
    """Execute the unified 6-stage domain-aware pipeline with Tier-0 L1 self-healing."""
    timings: dict[str, float] = {}

    # S0: Spec & DomainPack routing + SPDX contract lock (NEG-RB01)
    t0 = time.perf_counter()
    validate_asset_recon_spec(spec)
    pack = get_domain_pack(spec.domain)
    ctx.domain = spec.domain
    ctx.representation = spec.representation
    ctx.spec = spec
    ctx.topology_policy = map_domain_topology_policy(spec.topology_policy)
    timings["s0_validate"] = time.perf_counter() - t0

    # S1: Common preprocess + Domain preprocess
    t1 = time.perf_counter()
    if common_pre_stages and ctx.views_rgba:
        run_preprocess_chain(ctx, list(common_pre_stages))
    ctx = pack.run_domain_preprocess(ctx, spec)
    timings["s1_preprocess"] = time.perf_counter() - t1

    # S2 & S3: Resolve plan + optional generator callback + material plan attachment
    t2 = time.perf_counter()
    plan = pack.resolve_recon_and_material_plan(spec)
    if generator_fn is not None:
        ctx = generator_fn(ctx, spec)
    ctx.provenance.update(
        {
            "schema": spec.schema_version,
            "asset_id": spec.asset_id,
            "domain": spec.domain,
            "sub_category": spec.sub_category,
            "representation": spec.representation,
            "spdx_license": spec.spdx_license,
            "primary_model": plan.primary_model,
            "part_refiner": plan.part_refiner,
            "delighter": plan.delighter,
            "seed": spec.execution.seed,
        }
    )
    timings["s2_s3_recon_material"] = time.perf_counter() - t2

    # S4: Domain postprocess & wearable slot fitting
    t4 = time.perf_counter()
    ctx = pack.run_domain_postprocess_and_fit(ctx, spec)
    timings["s4_postprocess_fit"] = time.perf_counter() - t4

    # S5: Evaluate common intrinsic mesh quality + Domain hard gates
    t5 = time.perf_counter()
    initial_report = pack.evaluate_domain_gates(ctx, spec, gt_data=gt_data)
    current_report = initial_report

    # Tier-0 Self-Healing L1 Loop (up to max_l1_repair_rounds)
    repair_records: list[RepairRoundRecord] = []
    max_rounds = int(spec.execution.max_l1_repair_rounds)
    for r_idx in range(1, max_rounds + 1):
        if current_report.passed:
            break
        actions = list(pack.plan_l1_auto_repair(ctx, spec, current_report))
        if not actions:
            break
        before_score = current_report.domain_score
        before_failed = current_report.failed_gate_ids
        ctx = pack.apply_l1_repair_actions(ctx, spec, actions)
        after_report = pack.evaluate_domain_gates(ctx, spec, gt_data=gt_data)
        improved = (len(after_report.failed_gate_ids) < len(before_failed)) or (
            after_report.domain_score > before_score + 1e-3
        )
        rec = RepairRoundRecord(
            round_index=r_idx,
            before_score=before_score,
            after_score=after_report.domain_score,
            before_failed_gates=before_failed,
            after_failed_gates=after_report.failed_gate_ids,
            actions_applied=tuple(a.action_id for a in actions),
            improved=improved,
        )
        repair_records.append(rec)
        ctx.repair_history.append(rec)
        current_report = after_report
        if not improved:
            break

    # Compute common intrinsic mesh metrics when mesh geometry is present
    common_quality: dict[str, float] = {}
    if ctx.mesh_vertices is not None and ctx.mesh_faces is not None and len(ctx.mesh_faces) > 0:
        common_quality = compute_intrinsic_mesh_quality(
            np.asarray(ctx.mesh_vertices, dtype=np.float64),
            np.asarray(ctx.mesh_faces, dtype=np.int64),
            topology_policy=ctx.topology_policy,
        )
    elif ctx.strand_curves is not None:
        common_quality = {
            "num_strands": float(ctx.strand_curves.num_strands),
            "points_per_strand": float(ctx.strand_curves.points_per_strand),
            "curve_export_contract_pass": 1.0 if ctx.strand_curves.num_strands > 0 else 0.0,
        }

    timings["s5_eval_and_l1_repair"] = time.perf_counter() - t5

    # NEG-RB05 & NEG-DM08: Domain veto gates can NEVER be overridden by visual/composite score
    passed = current_report.passed
    if passed and not repair_records:
        triage: TriageDecision = "L0_PASS"
        exit_code = int(ExitCode.OK)
    elif passed and repair_records:
        triage = "L1_REPAIRED_PASS"
        exit_code = int(ExitCode.OK)
    else:
        triage = "L2_MANUAL_REFINE"
        exit_code = int(ExitCode.CIRCUIT_BREAKER)

    return DomainRunResult(
        asset_id=spec.asset_id,
        domain=spec.domain,
        representation=spec.representation,
        triage=triage,
        exit_code=exit_code,
        passed=passed,
        common_quality=common_quality,
        domain_report=current_report,
        initial_domain_report=initial_report,
        plan=plan,
        repair_history=tuple(repair_records),
        stage_timings_sec=timings,
        provenance=dict(ctx.provenance),
    )
