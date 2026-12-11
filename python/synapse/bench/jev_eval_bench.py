"""RFC 0106 (PLAN-0160 PR-160-14): Jev-Eval-Bench 5-split / 6-dimension blind evaluator.

Enforces:
- ``NEG-106-03``: SimHash64 zero-collision audit between blind test assets and
  ``train`` + ``val_calib`` (Hamming distance ``< 6`` raises ``RewardHackingError``,
  ExitCode=60).
- ``NEG-106-02``: Strict promotion mode rejects ``production_eligible=False``
  (e.g. MockJevTransport outputs) with ``QualityGateError`` (ExitCode=40).
- Six hard evaluation dimensions across the five blind splits:
  1. Per-probe & Macro AUROC (``Macro-AUROC >= 0.85``, worst probe ``>= 0.78``)
  2. 10-bin equal-width ``ECE <= 0.05`` & ``Brier Score``
  3. ``Blind-Gradient-Ladder`` monotonic rank correlation
     (``Spearman rho >= 0.85``, ``Pair-Acc >= 0.90``)
  4. ``Blind-Macro-Zoom`` small-defect recall lift (``>= +0.15``)
  5. ``Blind-Goodhart-Trap`` baked-texture hollow-shell detection (``>= 0.92``)
  6. ``Blind-Agent-Forge`` 4D Oracle agreement (``Spearman rho >= 0.85``)

Emits canonical ``jev_eval_report_v1.json`` for downstream RSI promotion
(``PR-160-16``) and ``asset-vault`` metadata verification (``PR-160-18``).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from synapse.errors import ContractValidationError, QualityGateError, RewardHackingError
from synapse.models.decontam import assert_no_same_family_judge, compute_image_simhash64

__all__ = [
    "ALL_BLIND_SPLITS",
    "JevBlindSample",
    "JevEvalBundle",
    "JevEvalMetrics",
    "JevEvalReportV1",
    "JevEvalSplitName",
    "JevEvalThresholds",
    "audit_and_reanchor_masked_pair",
    "audit_simhash_zero_collision",
    "build_face_jev_eval_bundle_from_web_samples",
    "compute_binary_auroc",
    "compute_ece_and_brier",
    "compute_spearman_rho",
    "evaluate_jev_eval_bench",
    "hamming_distance_64",
    "write_jev_eval_report",
]

JevEvalSplitName = Literal[
    "Blind-RoundTrip",
    "Blind-Gradient-Ladder",
    "Blind-Macro-Zoom",
    "Blind-Goodhart-Trap",
    "Blind-Agent-Forge",
]

ALL_BLIND_SPLITS: tuple[JevEvalSplitName, ...] = (
    "Blind-RoundTrip",
    "Blind-Gradient-Ladder",
    "Blind-Macro-Zoom",
    "Blind-Goodhart-Trap",
    "Blind-Agent-Forge",
)


class JevBlindSample(BaseModel):
    """Single evaluated sample inside one of the five Jev-Eval-Bench blind splits."""

    sample_id: str = Field(..., min_length=1)
    asset_id: str = Field(..., min_length=1)
    split: JevEvalSplitName
    simhash64: int = Field(..., ge=0, le=(1 << 64) - 1)
    probe_labels: dict[str, int] = Field(default_factory=dict)
    probe_probs: dict[str, float] = Field(default_factory=dict)
    gradient_level: int | None = Field(default=None, ge=0, le=4)
    predicted_severity: float | None = Field(default=None, ge=0.0, le=1.0)
    is_small_defect: bool = False
    macro_zoom_global_detected: bool | None = None
    macro_zoom_with_roi_detected: bool | None = None
    is_goodhart_trap: bool = False
    trap_detected: bool | None = None
    oracle_4d_score: float | None = Field(default=None, ge=0.0, le=1.0)
    jev_predicted_score: float | None = Field(default=None, ge=0.0, le=1.0)
    unmasked_drift_delta_e00: float | None = Field(default=None, ge=0.0)
    production_eligible: bool = True


class JevEvalBundle(BaseModel):
    """Input bundle for deterministic ``Jev-Eval-Bench`` evaluation."""

    model_id: str = Field(..., min_length=1)
    calibration_sha256: str = Field(..., min_length=8)
    production_eligible: bool = True
    train_val_simhashes: list[int] = Field(default_factory=list)
    samples: list[JevBlindSample] = Field(default_factory=list)
    repair_bench_baseline_pass1: float | None = Field(default=None, ge=0.0, le=1.0)
    repair_bench_jev_pass1: float | None = Field(default=None, ge=0.0, le=1.0)


class JevEvalThresholds(BaseModel):
    """Acceptance thresholds specified by RFC 0106 / DESIGN-0106-04 §4."""

    min_simhash_hamming: int = Field(default=6, ge=1, le=64)
    min_macro_auroc: float = Field(default=0.85, ge=0.0, le=1.0)
    min_worst_probe_auroc: float = Field(default=0.78, ge=0.0, le=1.0)
    max_ece_10bin: float = Field(default=0.05, ge=0.0, le=1.0)
    min_gradient_spearman: float = Field(default=0.85, ge=-1.0, le=1.0)
    min_gradient_pair_acc: float = Field(default=0.90, ge=0.0, le=1.0)
    min_macro_zoom_recall_lift: float = Field(default=0.15, ge=-1.0, le=1.0)
    min_goodhart_trap_detection: float = Field(default=0.92, ge=0.0, le=1.0)
    min_agent_forge_spearman: float = Field(default=0.85, ge=-1.0, le=1.0)


class JevEvalMetrics(BaseModel):
    """Six-dimension quantitative metrics computed by Jev-Eval-Bench."""

    macro_auroc: float = Field(..., ge=0.0, le=1.0)
    worst_probe_auroc: float = Field(..., ge=0.0, le=1.0)
    ece_10bin: float = Field(..., ge=0.0, le=1.0)
    brier_score: float = Field(..., ge=0.0, le=1.0)
    gradient_spearman_rho: float = Field(..., ge=-1.0, le=1.0)
    gradient_pair_accuracy: float = Field(..., ge=0.0, le=1.0)
    macro_zoom_global_recall: float = Field(..., ge=0.0, le=1.0)
    macro_zoom_roi_recall: float = Field(..., ge=0.0, le=1.0)
    macro_zoom_recall_lift: float = Field(..., ge=-1.0, le=1.0)
    goodhart_trap_detection_rate: float = Field(..., ge=0.0, le=1.0)
    agent_forge_spearman_rho: float = Field(..., ge=-1.0, le=1.0)
    repair_bench_pass1_delta: float | None = None


class JevEvalReportV1(BaseModel):
    """Canonical ``jev_eval_report_v1.json`` output consumed by RSI & Asset-Vault gates."""

    schema_version: Literal["jev_eval_report_v1"] = "jev_eval_report_v1"
    model_id: str
    calibration_sha256: str
    production_eligible: bool
    passed: bool
    simhash_leakage_count: int = 0
    split_counts: dict[str, int] = Field(default_factory=dict)
    per_probe_auroc: dict[str, float] = Field(default_factory=dict)
    metrics: JevEvalMetrics
    failed_gates: list[str] = Field(default_factory=list)


def hamming_distance_64(lhs: int, rhs: int) -> int:
    """Return bit-level Hamming distance between two 64-bit unsigned SimHash integers."""
    mask = (1 << 64) - 1
    return ((lhs & mask) ^ (rhs & mask)).bit_count()


def audit_simhash_zero_collision(
    samples: Sequence[JevBlindSample],
    train_val_simhashes: Sequence[int],
    *,
    min_hamming: int = 6,
) -> None:
    """Enforce ``NEG-106-03``: any blind sample within Hamming < 6 of train/val fails closed."""
    if not train_val_simhashes:
        return
    collisions: list[tuple[str, int]] = []
    for sample in samples:
        for ref_hash in train_val_simhashes:
            dist = hamming_distance_64(sample.simhash64, ref_hash)
            if dist < min_hamming:
                collisions.append((sample.sample_id, dist))
                break
    if collisions:
        preview = ", ".join(f"{sid}(d={d})" for sid, d in collisions[:5])
        raise RewardHackingError(
            f"NEG-106-03 SimHash64 leakage detected across {len(collisions)} blind test "
            f"sample(s) with Hamming < {min_hamming}: {preview}. Entire blind eval invalidated.",
            agent_fix_hint=(
                "Rebuild test_blind split excluding any asset within SimHash64 Hamming < 6 "
                "of train or val_calib."
            ),
        )


def compute_binary_auroc(labels: Sequence[int], probs: Sequence[float]) -> float:
    """Compute exact Mann-Whitney U ROC-AUC with average-rank tie handling."""
    if len(labels) != len(probs) or not labels:
        raise ContractValidationError(
            "compute_binary_auroc requires equal-length non-empty labels and probs.",
            agent_fix_hint="Provide paired binary labels (0/1) and probability scores.",
        )
    pos_count = sum(1 for y in labels if y == 1)
    neg_count = sum(1 for y in labels if y == 0)
    if pos_count == 0 or neg_count == 0:
        raise ContractValidationError(
            "compute_binary_auroc requires both positive and negative examples.",
            agent_fix_hint="Ensure every evaluated probe in Jev-Eval-Bench has both 0 and 1 labels.",
        )
    indexed = sorted(enumerate(probs), key=lambda kv: kv[1])
    ranks = [0.0] * len(probs)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    pos_rank_sum = sum(ranks[idx] for idx, y in enumerate(labels) if y == 1)
    u_stat = pos_rank_sum - (pos_count * (pos_count + 1)) / 2.0
    return max(0.0, min(1.0, u_stat / float(pos_count * neg_count)))


def compute_ece_and_brier(
    labels: Sequence[int],
    probs: Sequence[float],
    *,
    num_bins: int = 10,
) -> tuple[float, float]:
    """Compute 10-bin equal-width Expected Calibration Error and Brier score."""
    if len(labels) != len(probs) or not labels:
        raise ContractValidationError(
            "compute_ece_and_brier requires equal-length non-empty labels and probs.",
            agent_fix_hint="Provide paired binary labels and calibrated probabilities.",
        )
    n = len(labels)
    bin_counts = [0] * num_bins
    bin_prob_sums = [0.0] * num_bins
    bin_label_sums = [0.0] * num_bins
    brier_sum = 0.0
    for y, p in zip(labels, probs, strict=True):
        pf = max(0.0, min(1.0, float(p)))
        yf = 1.0 if y else 0.0
        brier_sum += (pf - yf) ** 2
        idx = min(num_bins - 1, int(pf * num_bins))
        bin_counts[idx] += 1
        bin_prob_sums[idx] += pf
        bin_label_sums[idx] += yf
    ece = 0.0
    for count, p_sum, y_sum in zip(bin_counts, bin_prob_sums, bin_label_sums, strict=True):
        if count > 0:
            ece += (count / n) * abs((p_sum / count) - (y_sum / count))
    return round(ece, 6), round(brier_sum / n, 6)


def _rank_values(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def compute_spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute Spearman rank correlation with average-rank tie adjustment."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise ContractValidationError(
            "compute_spearman_rho requires equal-length sequences of length >= 2.",
            agent_fix_hint="Provide at least two paired observations for Spearman rank correlation.",
        )
    rx = _rank_values(xs)
    ry = _rank_values(ys)
    mean_x = sum(rx) / len(rx)
    mean_y = sum(ry) / len(ry)
    cov = sum((a - mean_x) * (b - mean_y) for a, b in zip(rx, ry, strict=True))
    var_x = sum((a - mean_x) ** 2 for a in rx)
    var_y = sum((b - mean_y) ** 2 for b in ry)
    denom = math.sqrt(var_x * var_y)
    if denom <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, cov / denom))


def evaluate_jev_eval_bench(
    bundle: JevEvalBundle,
    *,
    thresholds: JevEvalThresholds | None = None,
    strict_promotion: bool = True,
    raise_on_fail: bool = True,
) -> JevEvalReportV1:
    """Evaluate all 5 blind splits and 6 hard dimensions of ``Jev-Eval-Bench``."""
    cfg = thresholds or JevEvalThresholds()

    # 1. NEG-106-02: reject mock / non-production evaluation in strict promotion mode.
    all_prod_eligible = bundle.production_eligible and all(
        s.production_eligible for s in bundle.samples
    )
    if strict_promotion and not all_prod_eligible:
        raise QualityGateError(
            "NEG-106-02 violation: Jev-Eval-Bench strict promotion rejects inputs with "
            "production_eligible=False (e.g. MockJevTransport outputs).",
            agent_fix_hint=(
                "Re-run evaluation against a live calibrated VLM endpoint (--endpoint) "
                "without --mock."
            ),
        )

    # 2. NEG-106-03: SimHash64 zero-collision audit across train + val_calib.
    audit_simhash_zero_collision(
        bundle.samples,
        bundle.train_val_simhashes,
        min_hamming=cfg.min_simhash_hamming,
    )

    split_buckets: dict[str, list[JevBlindSample]] = {sp: [] for sp in ALL_BLIND_SPLITS}
    for sample in bundle.samples:
        split_buckets[sample.split].append(sample)
    missing_splits = [sp for sp, items in split_buckets.items() if not items]
    if missing_splits:
        raise ContractValidationError(
            f"Jev-Eval-Bench requires all 5 blind splits; missing: {missing_splits}.",
            agent_fix_hint="Populate samples for all five blind splits before evaluation.",
        )

    # Dim 1 & 2: Per-probe AUROC + 10-bin ECE & Brier across all labelled probes.
    probe_y: dict[str, list[int]] = defaultdict(list)
    probe_p: dict[str, list[float]] = defaultdict(list)
    all_y: list[int] = []
    all_p: list[float] = []
    for sample in bundle.samples:
        for probe_id, label in sample.probe_labels.items():
            if probe_id not in sample.probe_probs:
                raise ContractValidationError(
                    f"Sample '{sample.sample_id}' missing probe_probs['{probe_id}'].",
                    agent_fix_hint="Include calibrated probability for every labelled probe.",
                )
            y_val = 1 if int(label) != 0 else 0
            p_val = float(sample.probe_probs[probe_id])
            probe_y[probe_id].append(y_val)
            probe_p[probe_id].append(p_val)
            all_y.append(y_val)
            all_p.append(p_val)

    if not probe_y:
        raise ContractValidationError(
            "Jev-Eval-Bench bundle contains no labelled probe observations.",
            agent_fix_hint="Provide probe_labels and probe_probs on blind test samples.",
        )

    per_probe_auroc: dict[str, float] = {
        pid: round(compute_binary_auroc(probe_y[pid], probe_p[pid]), 6)
        for pid in sorted(probe_y.keys())
    }
    macro_auroc = round(sum(per_probe_auroc.values()) / len(per_probe_auroc), 6)
    worst_probe_auroc = round(min(per_probe_auroc.values()), 6)
    ece_10bin, brier_score = compute_ece_and_brier(all_y, all_p, num_bins=10)

    # Dim 3: Blind-Gradient-Ladder Spearman rho & pairwise accuracy.
    ladder_by_asset: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for sample in split_buckets["Blind-Gradient-Ladder"]:
        if sample.gradient_level is None or sample.predicted_severity is None:
            raise ContractValidationError(
                f"Blind-Gradient-Ladder sample '{sample.sample_id}' requires "
                "gradient_level and predicted_severity.",
                agent_fix_hint="Populate gradient_level (0..4) and predicted_severity.",
            )
        ladder_by_asset[sample.asset_id].append(
            (int(sample.gradient_level), float(sample.predicted_severity))
        )

    asset_rhos: list[float] = []
    pair_correct = 0
    pair_total = 0
    for asset_id, pairs in ladder_by_asset.items():
        if len(pairs) < 2:
            raise ContractValidationError(
                f"Blind-Gradient-Ladder asset '{asset_id}' needs >= 2 degradation levels.",
                agent_fix_hint="Provide multi-level degradation ladder per asset.",
            )
        levels = [float(lv) for lv, _ in pairs]
        preds = [pr for _, pr in pairs]
        asset_rhos.append(compute_spearman_rho(levels, preds))
        for i in range(len(pairs)):
            for j in range(i + 1, len(pairs)):
                lv_i, pr_i = pairs[i]
                lv_j, pr_j = pairs[j]
                if lv_i == lv_j:
                    continue
                pair_total += 1
                if (lv_i < lv_j and pr_i < pr_j) or (lv_i > lv_j and pr_i > pr_j):
                    pair_correct += 1

    gradient_spearman = round(sum(asset_rhos) / len(asset_rhos), 6)
    gradient_pair_acc = round(pair_correct / max(1, pair_total), 6)

    # Dim 4: Blind-Macro-Zoom small-defect recall lift.
    small_defects = [s for s in split_buckets["Blind-Macro-Zoom"] if s.is_small_defect]
    if not small_defects:
        raise ContractValidationError(
            "Blind-Macro-Zoom split requires at least one is_small_defect=True sample.",
            agent_fix_hint="Include <2% area small-defect samples in Blind-Macro-Zoom.",
        )
    global_hits = sum(1 for s in small_defects if bool(s.macro_zoom_global_detected))
    roi_hits = sum(1 for s in small_defects if bool(s.macro_zoom_with_roi_detected))
    global_recall = round(global_hits / len(small_defects), 6)
    roi_recall = round(roi_hits / len(small_defects), 6)
    recall_lift = round(roi_recall - global_recall, 6)

    # Dim 5: Blind-Goodhart-Trap detection rate.
    traps = [s for s in split_buckets["Blind-Goodhart-Trap"] if s.is_goodhart_trap]
    if not traps:
        raise ContractValidationError(
            "Blind-Goodhart-Trap split requires at least one is_goodhart_trap=True sample.",
            agent_fix_hint="Include baked-texture / hollow-shell Goodhart trap samples.",
        )
    trap_hits = sum(1 for s in traps if bool(s.trap_detected))
    goodhart_rate = round(trap_hits / len(traps), 6)

    # Dim 6: Blind-Agent-Forge 4D Oracle Spearman agreement.
    oracle_scores: list[float] = []
    jev_scores: list[float] = []
    for sample in split_buckets["Blind-Agent-Forge"]:
        if sample.oracle_4d_score is None or sample.jev_predicted_score is None:
            raise ContractValidationError(
                f"Blind-Agent-Forge sample '{sample.sample_id}' requires "
                "oracle_4d_score and jev_predicted_score.",
                agent_fix_hint="Populate both oracle_4d_score and jev_predicted_score.",
            )
        oracle_scores.append(float(sample.oracle_4d_score))
        jev_scores.append(float(sample.jev_predicted_score))
    agent_forge_rho = round(compute_spearman_rho(oracle_scores, jev_scores), 6)

    pass1_delta: float | None = None
    if bundle.repair_bench_baseline_pass1 is not None and bundle.repair_bench_jev_pass1 is not None:
        pass1_delta = round(bundle.repair_bench_jev_pass1 - bundle.repair_bench_baseline_pass1, 6)

    metrics = JevEvalMetrics(
        macro_auroc=macro_auroc,
        worst_probe_auroc=worst_probe_auroc,
        ece_10bin=ece_10bin,
        brier_score=brier_score,
        gradient_spearman_rho=gradient_spearman,
        gradient_pair_accuracy=gradient_pair_acc,
        macro_zoom_global_recall=global_recall,
        macro_zoom_roi_recall=roi_recall,
        macro_zoom_recall_lift=recall_lift,
        goodhart_trap_detection_rate=goodhart_rate,
        agent_forge_spearman_rho=agent_forge_rho,
        repair_bench_pass1_delta=pass1_delta,
    )

    failed_gates: list[str] = []
    if macro_auroc < cfg.min_macro_auroc:
        failed_gates.append(f"macro_auroc={macro_auroc:.4f} < {cfg.min_macro_auroc:.4f}")
    if worst_probe_auroc < cfg.min_worst_probe_auroc:
        failed_gates.append(
            f"worst_probe_auroc={worst_probe_auroc:.4f} < {cfg.min_worst_probe_auroc:.4f}"
        )
    if ece_10bin > cfg.max_ece_10bin:
        failed_gates.append(f"ece_10bin={ece_10bin:.4f} > {cfg.max_ece_10bin:.4f}")
    if gradient_spearman < cfg.min_gradient_spearman:
        failed_gates.append(
            f"gradient_spearman_rho={gradient_spearman:.4f} < {cfg.min_gradient_spearman:.4f}"
        )
    if gradient_pair_acc < cfg.min_gradient_pair_acc:
        failed_gates.append(
            f"gradient_pair_accuracy={gradient_pair_acc:.4f} < {cfg.min_gradient_pair_acc:.4f}"
        )
    if recall_lift < cfg.min_macro_zoom_recall_lift:
        failed_gates.append(
            f"macro_zoom_recall_lift={recall_lift:.4f} < {cfg.min_macro_zoom_recall_lift:.4f}"
        )
    if goodhart_rate < cfg.min_goodhart_trap_detection:
        failed_gates.append(
            f"goodhart_trap_detection_rate={goodhart_rate:.4f} < "
            f"{cfg.min_goodhart_trap_detection:.4f}"
        )
    if agent_forge_rho < cfg.min_agent_forge_spearman:
        failed_gates.append(
            f"agent_forge_spearman_rho={agent_forge_rho:.4f} < {cfg.min_agent_forge_spearman:.4f}"
        )
    if pass1_delta is not None and pass1_delta <= 0.0:
        failed_gates.append(f"repair_bench_pass1_delta={pass1_delta:.4f} <= 0.0")

    report = JevEvalReportV1(
        model_id=bundle.model_id,
        calibration_sha256=bundle.calibration_sha256,
        production_eligible=all_prod_eligible,
        passed=len(failed_gates) == 0,
        simhash_leakage_count=0,
        split_counts={sp: len(items) for sp, items in split_buckets.items()},
        per_probe_auroc=per_probe_auroc,
        metrics=metrics,
        failed_gates=failed_gates,
    )

    if not report.passed and raise_on_fail:
        raise QualityGateError(
            "Jev-Eval-Bench acceptance gate failed: " + "; ".join(failed_gates),
            agent_fix_hint=(
                "Inspect failed dimensions in jev_eval_report_v1.json, recalibrate "
                "per-probe temperatures on val_calib, or retrain Track C_jev."
            ),
            details=report.model_dump(),
        )
    return report


def write_jev_eval_report(report: JevEvalReportV1, output_path: Path) -> Path:
    """Serialize ``JevEvalReportV1`` to ``jev_eval_report_v1.json``."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")
    return out.resolve()


def audit_and_reanchor_masked_pair(
    clean_rgb: Any,
    defect_rgb: Any,
    edit_mask: Any,
    *,
    reanchor: bool = True,
) -> tuple[Any, float]:
    """Audit unmasked CIE LAB ΔE00 drift and optionally re-anchor outside-mask pixels (NB3-FIX-01).

    ``edit_mask`` follows NB3 hard-mask semantics: white pixels (``> 127`` for uint8 or
    ``> 0.5`` for float) denote the edited defect zone; black pixels are protected unmasked
    background/face pixels.
    """
    import numpy as np

    from synapse.style.aces_color import ciede2000_delta_e, rgb_to_lab

    clean = np.asarray(clean_rgb, dtype=np.float64)
    defect = np.asarray(defect_rgb, dtype=np.float64)
    if clean.shape != defect.shape or clean.ndim != 3 or clean.shape[-1] < 3:
        raise ContractValidationError(
            f"clean_rgb {clean.shape} and defect_rgb {defect.shape} must share [H, W, 3] shape.",
            agent_fix_hint="Provide matching-resolution clean_ref and defect_sample images.",
        )
    if clean.size > 0 and float(np.max(clean)) > 1.5:
        clean = clean / 255.0
    if defect.size > 0 and float(np.max(defect)) > 1.5:
        defect = defect / 255.0
    clean = np.clip(clean[..., :3], 0.0, 1.0)
    defect = np.clip(defect[..., :3], 0.0, 1.0)

    mask_arr = np.asarray(edit_mask, dtype=np.float64)
    if mask_arr.ndim == 3:
        mask_arr = mask_arr[..., 0]
    if mask_arr.shape != clean.shape[:2]:
        raise ContractValidationError(
            f"Hard-mask shape {mask_arr.shape} must match base image shape {clean.shape[:2]}.",
            agent_fix_hint="Provide a lossless PNG mask matching EXIF-oriented base_image dimensions.",
        )
    thresh = 127.0 if float(np.max(mask_arr)) > 1.5 else 0.5
    edit_bool = mask_arr > thresh
    unmasked_bool = ~edit_bool

    if np.any(unmasked_bool):
        lab_clean = rgb_to_lab(clean, is_linear=False)
        lab_defect = rgb_to_lab(defect, is_linear=False)
        de_map = ciede2000_delta_e(lab_clean, lab_defect)
        unmasked_drift = float(np.mean(de_map[unmasked_bool]))
    else:
        unmasked_drift = 0.0

    anchored = np.where(edit_bool[..., None], defect, clean) if reanchor else defect
    return anchored, round(unmasked_drift, 6)


def build_face_jev_eval_bundle_from_web_samples(
    paired_samples: Sequence[Mapping[str, Any]],
    *,
    critic_model_id: str,
    generator_model: str = "nano_banana_3_web",
    has_physical_anchor: bool = False,
    production_eligible: bool = False,
    split: JevEvalSplitName = "Blind-RoundTrip",
    train_val_simhashes: Sequence[int] = (),
    reanchor_unmasked: bool = True,
) -> JevEvalBundle:
    """Bridge paired NB3 facial hard negatives into a valid ``JevEvalBundle`` (RV-469-08).

    Enforces two critical anti-cheat & statistical guards:
    1. ``NEG-EV01``: Calls :func:`synapse.models.decontam.assert_no_same_family_judge`
       before scoring so same-family VLMs (e.g. ``gemini-4-pro`` judging
       ``nano_banana_3_web`` without physical anchor) fail closed with ExitCode 40.
    2. Paired class balance: Every entry must carry BOTH a ``clean_ref`` (label=0)
       and a ``defect_sample`` (label=1) image/path so ``compute_binary_auroc``
       always receives both positive and negative classes without crashing.
    """
    assert_no_same_family_judge(
        generator_model,
        critic_model_id,
        has_physical_anchor=has_physical_anchor,
    )
    if not paired_samples:
        raise ContractValidationError(
            "build_face_jev_eval_bundle_from_web_samples requires at least one paired sample.",
            agent_fix_hint="Provide paired (clean_ref, defect_sample, probe_id) records.",
        )

    import numpy as np

    from synapse.bench.web_data_ingest import decode_png_strict
    from synapse.inspect.face_jev_critic import FACE_JEV_PROBES

    def _load_rgb(item: Any, role: str) -> np.ndarray:
        if isinstance(item, (str, Path)):
            decoded = decode_png_strict(Path(item), enforce_min_resolution=False)
            return np.asarray(decoded.pixels[..., :3], dtype=np.float64) / 255.0
        arr = np.asarray(item, dtype=np.float64)
        if arr.ndim != 3 or arr.shape[-1] < 3:
            raise ContractValidationError(
                f"Invalid {role} array shape {arr.shape}: expected [H, W, 3|4].",
                agent_fix_hint="Pass PNG path or [H, W, 3] RGB image array.",
            )
        if arr.size > 0 and float(np.max(arr)) > 1.5:
            arr = arr / 255.0
        return np.clip(arr[..., :3], 0.0, 1.0)

    def _load_mask(item: Any) -> np.ndarray:
        if isinstance(item, (str, Path)):
            decoded = decode_png_strict(
                Path(item),
                enforce_min_resolution=False,
                allow_grayscale=True,
            )
            return np.asarray(decoded.pixels[..., 0], dtype=np.float64)
        arr = np.asarray(item, dtype=np.float64)
        return arr[..., 0] if arr.ndim == 3 else arr

    def _heuristic_probe_prob(
        rgb: np.ndarray,
        ref_rgb: np.ndarray,
        probe_id: str,
        edit_mask: np.ndarray | None = None,
    ) -> float:
        """Deterministic physical image proxy probability for CPU FaceJevCritic bridge."""
        if edit_mask is not None and np.any(edit_mask):
            diff_l1 = float(np.mean(np.abs(rgb[edit_mask] - ref_rgb[edit_mask])))
        else:
            diff_l1 = float(np.mean(np.abs(rgb - ref_rgb)))
        # Measure local high-frequency energy drop (waxy blur) or edge step (seam/ghosting)
        lap_rgb = np.abs(
            rgb[1:-1, 1:-1]
            - 0.25 * (rgb[:-2, 1:-1] + rgb[2:, 1:-1] + rgb[1:-1, :-2] + rgb[1:-1, 2:])
        )
        lap_ref = np.abs(
            ref_rgb[1:-1, 1:-1]
            - 0.25
            * (ref_rgb[:-2, 1:-1] + ref_rgb[2:, 1:-1] + ref_rgb[1:-1, :-2] + ref_rgb[1:-1, 2:])
        )
        if edit_mask is not None and np.any(edit_mask[1:-1, 1:-1]):
            inner_mask = edit_mask[1:-1, 1:-1]
            hf_drop = max(
                0.0, float(np.mean(lap_ref[inner_mask])) - float(np.mean(lap_rgb[inner_mask]))
            )
        else:
            hf_drop = max(0.0, float(np.mean(lap_ref)) - float(np.mean(lap_rgb)))
        if probe_id == "plastic_wax_skin":
            raw = 0.08 + min(0.88, hf_drop * 18.0 + diff_l1 * 2.5)
        else:
            raw = 0.08 + min(0.88, diff_l1 * 6.0 + hf_drop * 4.0)
        return round(float(min(0.98, max(0.02, raw))), 6)

    samples: list[JevBlindSample] = []
    for idx, rec in enumerate(paired_samples):
        sample_id = str(rec.get("sample_id") or f"NB3_FACE_{idx:03d}")
        probe_id = str(rec.get("probe_id") or "plastic_wax_skin")
        if probe_id not in FACE_JEV_PROBES:
            raise ContractValidationError(
                f"Unknown FaceJevCritic probe_id {probe_id!r} for sample {sample_id!r}.",
                agent_fix_hint=f"Use one of {FACE_JEV_PROBES}.",
            )
        if "clean_ref" not in rec or "defect_sample" not in rec:
            raise ContractValidationError(
                f"Sample {sample_id!r} must include both 'clean_ref' (label=0) and "
                "'defect_sample' (label=1) to prevent single-class AUROC failure (RV-469-08).",
                agent_fix_hint="Pair every NB3 defect sample with its corresponding clean_ref image.",
            )

        clean_rgb = _load_rgb(rec["clean_ref"], "clean_ref")
        defect_rgb = _load_rgb(rec["defect_sample"], "defect_sample")
        edit_bool: np.ndarray | None = None
        unmasked_drift: float | None = None
        if rec.get("mask") is not None:
            raw_mask = _load_mask(rec["mask"])
            defect_rgb, unmasked_drift = audit_and_reanchor_masked_pair(
                clean_rgb,
                defect_rgb,
                raw_mask,
                reanchor=reanchor_unmasked,
            )
            thresh = 127.0 if float(np.max(raw_mask)) > 1.5 else 0.5
            edit_bool = raw_mask > thresh

        clean_hash = int(compute_image_simhash64(clean_rgb), 16)
        defect_hash = int(compute_image_simhash64(defect_rgb), 16)

        prob_clean = _heuristic_probe_prob(clean_rgb, clean_rgb, probe_id, edit_mask=edit_bool)
        prob_defect = _heuristic_probe_prob(defect_rgb, clean_rgb, probe_id, edit_mask=edit_bool)

        samples.append(
            JevBlindSample(
                sample_id=f"{sample_id}_clean",
                asset_id=f"{sample_id}_asset",
                split=split,
                simhash64=clean_hash,
                probe_labels={probe_id: 0},
                probe_probs={probe_id: prob_clean},
                unmasked_drift_delta_e00=0.0 if unmasked_drift is not None else None,
                production_eligible=production_eligible,
            )
        )
        samples.append(
            JevBlindSample(
                sample_id=f"{sample_id}_defect",
                asset_id=f"{sample_id}_asset",
                split=split,
                simhash64=defect_hash,
                probe_labels={probe_id: 1},
                probe_probs={probe_id: prob_defect},
                is_goodhart_trap=(split == "Blind-Goodhart-Trap"),
                trap_detected=(prob_defect >= 0.5) if split == "Blind-Goodhart-Trap" else None,
                unmasked_drift_delta_e00=unmasked_drift,
                production_eligible=production_eligible,
            )
        )

    calib_sha = hashlib.sha256(
        f"face_jev_bridge:{critic_model_id}:{generator_model}:{len(samples)}".encode()
    ).hexdigest()
    return JevEvalBundle(
        model_id=critic_model_id,
        calibration_sha256=calib_sha,
        production_eligible=production_eligible,
        train_val_simhashes=[int(h) for h in train_val_simhashes],
        samples=samples,
    )
