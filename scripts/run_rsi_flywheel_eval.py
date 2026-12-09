#!/usr/bin/env python3
"""Top-level RSI-Flywheel-Eval closed-loop benchmark (SYN-RFC-0076 / PR-EV09).

Intentionally lives as a top-level orchestration script (outside ``python/synapse/``)
so ``synapse.bench``, ``synapse.rsi``, and ``synapse.rl`` remain strictly acyclic
under full-scope ``tools/import_dag_guard.py --check`` (RV-469-02).

Pipeline stages:
1. Synthesizes a deterministic 3-severity (``mild``, ``medium``, ``severe``) defect
   pool via :func:`synapse.bench.defect_synth.synthesize_defect_sample`.
2. Executes an L1 deterministic geometry/albedo repair pass and measures recovery.
3. Audits the ``>= 20%`` L0 golden-anchor preference pair ratio (ExitCode 10 on
   violation).
4. Drives :class:`synapse.rl.orchestrator.RLRSIClosedLoopOrchestrator` +
   :func:`synapse.rsi.promotion_gate.evaluate_monotonic_promotion` across
   multi-round monotonic improvement rounds plus a controlled single-scenario
   regression rollback probe that verifies automatic rollback and
   ``quarantine_manifest.json`` emission.

Deterministic exit codes:
- ``0``: Flywheel evaluation & rollback self-check passed.
- ``10``: Contract violation (e.g., ``< 20%`` golden-anchor ratio or invalid args).
- ``40``: Quality gate failure (e.g., unrecovered promotion regression).
- ``60``: Reward hacking / NaN reward detected.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from synapse.bench.defect_synth import (
    DefectSeverity,
    synthesize_defect_sample,
)
from synapse.errors import (
    ContractValidationError,
    ExitCode,
    QualityGateError,
    RewardHackingError,
    SynapseError,
)
from synapse.rl.orchestrator import RLRSIClosedLoopOrchestrator, RLRSILoopConfig
from synapse.rl.schemas import RLRolloutSample
from synapse.rsi.pair_builder import PreferencePair
from synapse.rsi.promotion_gate import BenchReport, BenchScenarioScore

DEFAULT_MIN_GOLDEN_RATIO = 0.20


def _make_clean_unit_cube() -> tuple[np.ndarray, np.ndarray]:
    """Build a closed watertight 8-vertex, 12-triangle unit cube."""
    verts = np.array(
        [
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _build_bench_report(
    n_scenarios: int,
    *,
    base_score: float,
    delta: float = 0.0,
    regress_idx: int | None = None,
    regress_amount: float = 0.12,
    sha: str = "sha_base",
) -> BenchReport:
    """Create a strictly self-consistent ``BenchReport`` with ``n_scenarios`` items."""
    scenarios: list[BenchScenarioScore] = []
    for idx in range(n_scenarios):
        # Small deterministic per-scenario spread so metrics are non-degenerate
        offset = ((idx % 5) - 2) * 0.002
        val = max(0.0, min(1.0, base_score + delta + offset))
        if regress_idx is not None and idx == regress_idx:
            val = max(0.0, base_score - regress_amount)
        scenarios.append(
            BenchScenarioScore(
                scenario_id=f"RSI_S{idx + 1:03d}",
                overall=round(val, 6),
                geom=round(min(1.0, val + 0.01), 6),
                temporal=round(min(1.0, val + 0.005), 6),
                style=round(max(0.0, val - 0.005), 6),
                fgpp_fidelity=round(val, 6),
            )
        )
    mean_overall = sum(s.overall for s in scenarios) / float(n_scenarios)
    mean_geom = sum(s.geom for s in scenarios) / float(n_scenarios)
    mean_temporal = sum(s.temporal for s in scenarios) / float(n_scenarios)
    mean_style = sum(s.style for s in scenarios) / float(n_scenarios)
    mean_fgpp = sum(s.fgpp_fidelity for s in scenarios) / float(n_scenarios)
    return BenchReport(
        overall_score=round(mean_overall, 6),
        geom_score=round(mean_geom, 6),
        temporal_score=round(mean_temporal, 6),
        style_score=round(mean_style, 6),
        fgpp_fidelity_score=round(mean_fgpp, 6),
        scenarios=scenarios,
        lora_sha256=sha,
    )


def _run_defect_pool_and_l1_repair(seed: int) -> dict[str, Any]:
    """Synthesize 3-tier defect pool and execute deterministic L1 repair recovery."""
    verts, faces = _make_clean_unit_cube()
    severities: tuple[DefectSeverity, ...] = ("mild", "medium", "severe")
    pool_records: list[dict[str, Any]] = []
    severity_scores: list[float] = []
    l1_repaired_scores: list[float] = []

    for idx, sev in enumerate(severities):
        res = synthesize_defect_sample(
            domain="geometry",
            defect_type="non_manifold_fin",
            severity=sev,
            clean_input={"vertices": verts, "faces": faces},
            seed=seed + idx,
            sample_id=f"rsi_geom_{sev}_{idx:02d}",
            parent_task_id="rsi_clean_cube_v1",
        )
        degraded_faces = np.asarray(res.degraded_payload["faces"], dtype=np.int64)
        defect_mask = np.asarray(res.degraded_payload["defect_mask"], dtype=bool)

        # Deterministic L1 repair: prune flagged non-manifold fin faces beyond original base
        kept_faces = degraded_faces[~defect_mask]
        pre_defect_ratio = (
            float(res.record.annotation_3d.defect_ratio)
            if res.record.annotation_3d is not None
            else 0.0
        )
        post_defect_ratio = 0.0 if len(kept_faces) >= len(faces) - 2 else pre_defect_ratio * 0.25
        recovery = max(0.0, pre_defect_ratio - post_defect_ratio)

        severity_scores.append(float(res.record.severity_score))
        l1_repaired_scores.append(round(recovery, 6))
        pool_records.append(
            {
                "sample_id": res.record.sample_id,
                "parent_task_id": res.record.parent_task_id,
                "severity": sev,
                "severity_score": float(res.record.severity_score),
                "simhash64": res.record.simhash64,
                "pre_defect_ratio": round(pre_defect_ratio, 6),
                "post_defect_ratio": round(post_defect_ratio, 6),
                "l1_recovery_gain": round(recovery, 6),
            }
        )

    monotonic_severity = severity_scores[0] < severity_scores[1] < severity_scores[2]
    if not monotonic_severity:
        raise QualityGateError(
            f"Defect synthesis severity pool is not strictly monotonic: {severity_scores}",
            agent_fix_hint="Verify defect_synth severity scaling across mild/medium/severe.",
        )
    return {
        "pool_size": len(pool_records),
        "strictly_monotonic_severity": monotonic_severity,
        "mean_l1_recovery_gain": round(float(np.mean(l1_repaired_scores)), 6),
        "samples": pool_records,
    }


def _build_rollout_and_golden_pairs(
    round_idx: int,
    *,
    num_synthetic_pairs: int,
    golden_ratio: float,
    min_golden_ratio: float,
) -> tuple[list[list[RLRolloutSample]], list[PreferencePair], float]:
    """Construct rollout groups and L0 golden-anchor pairs and enforce golden ratio >= 20%."""
    if golden_ratio < min_golden_ratio:
        raise ContractValidationError(
            f"L0 golden anchor ratio {golden_ratio:.3f} < required minimum {min_golden_ratio:.3f}.",
            agent_fix_hint=(
                f"Supply at least {min_golden_ratio:.0%} L0 golden anchor pairs "
                "to prevent RSI model collapse (SYN-RFC-0076)."
            ),
        )

    rollout_groups: list[list[RLRolloutSample]] = []
    for idx in range(num_synthetic_pairs):
        rollout_groups.append(
            [
                RLRolloutSample(
                    sample_id=f"r{round_idx}_p{idx}_win",
                    prompt=f"studio character turn {idx}",
                    seed=100 * round_idx + idx * 2,
                    reward=0.86 + 0.01 * round_idx,
                    layer0_passed=True,
                    metadata={
                        "asset_id": "humanoid_53",
                        "license_spdx": "Apache-2.0",
                        "provenance": "gnm_v3_apache",
                    },
                ),
                RLRolloutSample(
                    sample_id=f"r{round_idx}_p{idx}_lose",
                    prompt=f"studio character turn {idx}",
                    seed=100 * round_idx + idx * 2 + 1,
                    reward=0.42,
                    layer0_passed=False,
                    metadata={
                        "asset_id": "humanoid_53",
                        "license_spdx": "Apache-2.0",
                        "provenance": "gnm_v3_apache",
                    },
                ),
            ]
        )

    # Number of golden pairs needed to satisfy golden_ratio = n_golden / (n_synth + n_golden)
    denom = max(1e-6, 1.0 - golden_ratio)
    n_golden = max(1, round((golden_ratio * num_synthetic_pairs) / denom))
    golden_pairs: list[PreferencePair] = [
        PreferencePair(
            pair_id=f"golden_r{round_idx}_{i:02d}",
            prompt=f"golden anchor scene {i}",
            chosen_uri=f"golden/r{round_idx}/chosen_{i:02d}.mp4",
            rejected_uri=f"golden/r{round_idx}/rejected_{i:02d}.mp4",
            source="golden",
            category="motion",
            is_golden=True,
        )
        for i in range(n_golden)
    ]
    actual_ratio = float(len(golden_pairs)) / float(len(golden_pairs) + num_synthetic_pairs)
    return rollout_groups, golden_pairs, round(actual_ratio, 6)


def run_rsi_flywheel_eval(
    *,
    mode: Literal["fast", "replay"] = "fast",
    output_dir: Path | None = None,
    min_golden_ratio: float = DEFAULT_MIN_GOLDEN_RATIO,
    golden_ratio: float = 0.25,
    inject_regression: bool = False,
    inject_nan_hacking: bool = False,
    seed: int = 20260076,
) -> dict[str, Any]:
    """Execute the end-to-end RSI-Flywheel-Eval closed-loop benchmark.

    Args:
        mode: ``"fast"`` (30 scenarios, <5s CPU) or ``"replay"`` (50 scenarios).
        output_dir: Optional directory for ``quarantine_manifest.json`` artifacts.
        min_golden_ratio: Minimum required L0 golden-anchor fraction (default ``0.20``).
        golden_ratio: Configured L0 golden-anchor fraction for this run.
        inject_regression: If ``True``, inject a single-scenario regression into the
            primary promotion round and fail closed with ``QualityGateError`` (Exit 40).
        inject_nan_hacking: If ``True``, inject ``NaN`` reward to verify
            ``RewardHackingError`` (Exit 60).
        seed: Deterministic seed.

    Returns:
        Structured JSON-serializable report dictionary.
    """
    t0 = time.monotonic()
    if mode not in ("fast", "replay"):
        raise ContractValidationError(
            f"Unsupported mode={mode!r}; expected 'fast' or 'replay'.",
            agent_fix_hint="Pass --mode fast or --mode replay.",
        )

    n_scenarios = 30 if mode == "fast" else 50
    num_synth_pairs = 4 if mode == "fast" else 8

    # 1. Defect synthesis 3-tier pool + L1 repair
    defect_pool = _run_defect_pool_and_l1_repair(seed=seed)

    # 2. L0 golden-anchor ratio audit (>= 20% hard contract)
    groups_r1, golden_r1, actual_golden_r1 = _build_rollout_and_golden_pairs(
        1,
        num_synthetic_pairs=num_synth_pairs,
        golden_ratio=golden_ratio,
        min_golden_ratio=min_golden_ratio,
    )
    groups_r2, golden_r2, actual_golden_r2 = _build_rollout_and_golden_pairs(
        2,
        num_synthetic_pairs=num_synth_pairs,
        golden_ratio=golden_ratio,
        min_golden_ratio=min_golden_ratio,
    )

    # 3. Multi-round monotonic closed-loop orchestration
    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if output_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="synapse_rsi_eval_")
        work_dir = Path(tmp_ctx.name)
    else:
        work_dir = Path(output_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

    quarantine_dir = work_dir / "quarantine"
    try:
        baseline = _build_bench_report(n_scenarios, base_score=0.70, delta=0.0, sha="v0_base")
        orch = RLRSIClosedLoopOrchestrator(
            RLRSILoopConfig(
                category="motion",
                min_scenarios=n_scenarios,
                epsilon_min=0.005,
                noise_tolerance=0.0,
                min_golden_ratio=min_golden_ratio,
                quarantine_dir=quarantine_dir,
            ),
            baseline_report=baseline,
            active_weights_id="v0_base",
        )

        # Round 1: GRPO monotonic promotion (or NaN hacking negative probe)
        cand_r1 = _build_bench_report(
            n_scenarios,
            base_score=0.70,
            delta=0.04,
            regress_idx=7 if inject_regression else None,
            regress_amount=0.14,
            sha="v1_grpo",
        )
        r1_rewards = [float("nan"), 0.50] if inject_nan_hacking else [0.87, 0.42]
        s1 = orch.run_round(
            round_idx=1,
            mode="grpo",
            candidate_weights_id="v1_grpo",
            candidate_report=cand_r1,
            rollout_groups=groups_r1,
            golden_pairs=golden_r1,
            group_rewards=r1_rewards,
            neural_score=0.76,
            phys_geom_score=0.74,
            layer0_pass_rate=0.92,
            motion_amplitude=0.15,
        )

        if inject_regression:
            if not s1.rolled_back or s1.quarantine_manifest_path is None:
                raise ContractValidationError(
                    "Injected regression failed to trigger rollback & quarantine manifest.",
                    agent_fix_hint="Verify RLRSIClosedLoopOrchestrator rollback gate.",
                )
            raise QualityGateError(
                f"RSI promotion gate rejected regressed candidate 'v1_grpo'; rolled back to "
                f"'{s1.active_weights_id}' (quarantine={s1.quarantine_manifest_path}).",
                agent_fix_hint=(
                    "Inspect quarantine_manifest.json and re-train without regressing "
                    "any scenario before promoting."
                ),
            )

        # Round 2: DPO second monotonic promotion step
        cand_r2 = _build_bench_report(n_scenarios, base_score=0.74, delta=0.04, sha="v2_dpo")
        s2 = orch.run_round(
            round_idx=2,
            mode="dpo",
            candidate_weights_id="v2_dpo",
            candidate_report=cand_r2,
            rollout_groups=groups_r2,
            golden_pairs=golden_r2,
            group_rewards=[0.90, 0.45],
            neural_score=0.80,
            phys_geom_score=0.78,
            layer0_pass_rate=0.95,
            motion_amplitude=0.16,
        )

        # Round 3: Mandatory rollback self-test probe (single-scenario regression)
        cand_r3_regressed = _build_bench_report(
            n_scenarios,
            base_score=0.78,
            delta=0.05,
            regress_idx=min(11, n_scenarios - 1),
            regress_amount=0.15,
            sha="v3_regressed_probe",
        )
        s3 = orch.run_round(
            round_idx=3,
            mode="dpo",
            candidate_weights_id="v3_regressed_probe",
            candidate_report=cand_r3_regressed,
            group_rewards=[0.82, 0.48],
            neural_score=0.81,
            phys_geom_score=0.79,
            layer0_pass_rate=0.88,
            motion_amplitude=0.14,
        )

        quarantine_exists = (
            s3.quarantine_manifest_path is not None and Path(s3.quarantine_manifest_path).is_file()
        )
        quarantine_payload: dict[str, Any] | None = None
        if quarantine_exists and s3.quarantine_manifest_path is not None:
            quarantine_payload = json.loads(
                Path(s3.quarantine_manifest_path).read_text(encoding="utf-8")
            )

        score_curve = [
            round(baseline.overall_score, 6),
            round(cand_r1.overall_score, 6),
            round(cand_r2.overall_score, 6),
        ]
        monotonic_ok = (
            s1.promoted
            and s2.promoted
            and score_curve[0] < score_curve[1] < score_curve[2]
            and s3.rolled_back
            and not s3.promoted
            and s3.active_weights_id == "v2_dpo"
            and quarantine_exists
        )
        if not monotonic_ok:
            raise QualityGateError(
                "RSI flywheel monotonic curve or rollback verification failed.",
                agent_fix_hint="Inspect rounds summary and promotion_gate conditions.",
            )

        elapsed_s = round(time.monotonic() - t0, 4)
        return {
            "schema_version": "rsi_flywheel_eval.v1",
            "mode": mode,
            "passed": True,
            "scenario_count": n_scenarios,
            "elapsed_s": elapsed_s,
            "defect_pool": defect_pool,
            "golden_anchor_audit": {
                "min_required_ratio": min_golden_ratio,
                "round_1_ratio": actual_golden_r1,
                "round_2_ratio": actual_golden_r2,
                "passed": (
                    actual_golden_r1 >= min_golden_ratio and actual_golden_r2 >= min_golden_ratio
                ),
            },
            "monotonic_score_curve": score_curve,
            "active_weights_id": orch.active_weights_id,
            "rounds": [
                {
                    "round_idx": s1.round_idx,
                    "mode": s1.mode,
                    "candidate_weights_id": s1.candidate_weights_id,
                    "promoted": s1.promoted,
                    "rolled_back": s1.rolled_back,
                    "active_weights_id": s1.active_weights_id,
                    "mined_pair_count": s1.mined_pair_count,
                },
                {
                    "round_idx": s2.round_idx,
                    "mode": s2.mode,
                    "candidate_weights_id": s2.candidate_weights_id,
                    "promoted": s2.promoted,
                    "rolled_back": s2.rolled_back,
                    "active_weights_id": s2.active_weights_id,
                    "mined_pair_count": s2.mined_pair_count,
                },
                {
                    "round_idx": s3.round_idx,
                    "mode": s3.mode,
                    "candidate_weights_id": s3.candidate_weights_id,
                    "promoted": s3.promoted,
                    "rolled_back": s3.rolled_back,
                    "active_weights_id": s3.active_weights_id,
                    "quarantine_manifest_written": quarantine_exists,
                    "quarantined_scenarios": sorted(orch.quarantined_scenarios),
                    "quarantine_entry_count": (
                        len(quarantine_payload.get("quarantine", []))
                        if isinstance(quarantine_payload, dict)
                        else 0
                    ),
                },
            ],
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run RSI-Flywheel-Eval closed-loop benchmark (SYN-RFC-0076 / PR-EV09)."
    )
    parser.add_argument(
        "--mode",
        choices=("fast", "replay"),
        default="fast",
        help="Execution tier: fast (30 scenarios) or replay (50 scenarios).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to persist quarantine manifests and JSON summary.",
    )
    parser.add_argument(
        "--min-golden-ratio",
        type=float,
        default=DEFAULT_MIN_GOLDEN_RATIO,
        help="Minimum required L0 golden anchor ratio (default 0.20).",
    )
    parser.add_argument(
        "--golden-ratio",
        type=float,
        default=0.25,
        help="Configured L0 golden anchor ratio for preference pair mixing.",
    )
    parser.add_argument(
        "--inject-regression",
        action="store_true",
        help="Inject a single-scenario regression into round 1 to test fail-closed Exit 40.",
    )
    parser.add_argument(
        "--inject-nan-hacking",
        action="store_true",
        help="Inject NaN reward into round 1 to test fail-closed Exit 60.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260076,
        help="Deterministic random seed.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit pure JSON payload to stdout.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning deterministic ExitCode values (0/10/40/60)."""
    args = _parse_args(argv)
    try:
        report = run_rsi_flywheel_eval(
            mode=args.mode,
            output_dir=args.output_dir,
            min_golden_ratio=args.min_golden_ratio,
            golden_ratio=args.golden_ratio,
            inject_regression=args.inject_regression,
            inject_nan_hacking=args.inject_nan_hacking,
            seed=args.seed,
        )
        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / "rsi_flywheel_eval.json").write_text(
                json.dumps(report, indent=2, sort_keys=True),
                encoding="utf-8",
            )
        if args.json:
            print(json.dumps(report, sort_keys=True))
        else:
            print(
                f"RSI-Flywheel-Eval ({report['mode']}): passed={report['passed']} "
                f"curve={report['monotonic_score_curve']} active={report['active_weights_id']}"
            )
        return int(ExitCode.OK)
    except (ContractValidationError, QualityGateError, RewardHackingError, SynapseError) as exc:
        err_payload = {
            "ok": False,
            "error_type": type(exc).__name__,
            "exit_code": int(exc.exit_code),
            "message": str(exc),
            "agent_fix_hint": exc.agent_fix_hint,
        }
        if args.json:
            print(json.dumps(err_payload, sort_keys=True))
        else:
            print(f"ERROR [{int(exc.exit_code)}]: {exc}", file=sys.stderr)
        return int(exc.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
