"""RFC 0106 (PLAN-0160 PR-160-11 / DESIGN-0106-03): Per-Probe Temperature Calibrator.

Fits per-probe temperature scalars `T_{c,k} in [0.3, 5.0]` on an independent
`val_calib` split by minimizing Negative Log-Likelihood (NLL) via exact 1D
convex optimization (golden-section search to 1e-7 tolerance, pure stdlib).
Exports `CalibrationProfileV1` (`calibration_profile.json`) consumed by
`VisualJevCritic` and `QuadJevCritic`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from synapse.errors import ContractValidationError
from synapse.inspect.schemas import CalibrationProfileV1

__all__ = [
    "CALIBRATION_TEMP_MAX",
    "CALIBRATION_TEMP_MIN",
    "DEFAULT_PRIOR_TEMP",
    "MIN_CLASS_SAMPLES_PER_PROBE",
    "JevCalibrationReport",
    "ProbeCalibrationOutcome",
    "calibrate_jev_probes",
    "compute_auroc",
    "compute_ece_10bin",
    "compute_nll",
    "fit_probe_temperature",
    "sigmoid_stable",
]

CALIBRATION_TEMP_MIN: float = 0.3
CALIBRATION_TEMP_MAX: float = 5.0
DEFAULT_PRIOR_TEMP: float = 1.5
MIN_CLASS_SAMPLES_PER_PROBE: int = 10


def sigmoid_stable(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _softplus(x: float) -> float:
    if x > 30.0:
        return x
    if x < -30.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def compute_nll(
    delta_logits: Sequence[float],
    labels: Sequence[float],
    temperature: float,
) -> float:
    """Compute mean binary Negative Log-Likelihood under temperature scaling `dz / T`."""
    if len(delta_logits) != len(labels) or not delta_logits:
        raise ContractValidationError("delta_logits and labels must be non-empty and equal length")
    if not (math.isfinite(temperature) and temperature > 0.0):
        raise ContractValidationError(f"temperature must be finite > 0, got {temperature}")
    total = 0.0
    for dz, y in zip(delta_logits, labels, strict=True):
        if not (math.isfinite(dz) and math.isfinite(y)):
            raise ContractValidationError("Non-finite logit or label in compute_nll")
        s = dz / temperature
        # - (y * log(sigmoid(s)) + (1 - y) * log(1 - sigmoid(s))) == softplus(s) - y * s
        total += _softplus(s) - y * s
    return total / len(delta_logits)


def compute_ece_10bin(
    probs: Sequence[float],
    labels: Sequence[float],
    *,
    num_bins: int = 10,
) -> float:
    """Compute equal-width 10-bin Expected Calibration Error (ECE)."""
    if len(probs) != len(labels) or not probs:
        raise ContractValidationError("probs and labels must be non-empty and equal length")
    bin_sums_p = [0.0] * num_bins
    bin_sums_y = [0.0] * num_bins
    bin_counts = [0] * num_bins
    for p_raw, y_raw in zip(probs, labels, strict=True):
        p = max(0.0, min(1.0, float(p_raw)))
        y = max(0.0, min(1.0, float(y_raw)))
        b = min(num_bins - 1, int(p * num_bins))
        bin_sums_p[b] += p
        bin_sums_y[b] += y
        bin_counts[b] += 1
    n = float(len(probs))
    ece = 0.0
    for b in range(num_bins):
        if bin_counts[b] == 0:
            continue
        avg_p = bin_sums_p[b] / bin_counts[b]
        avg_y = bin_sums_y[b] / bin_counts[b]
        ece += (bin_counts[b] / n) * abs(avg_p - avg_y)
    return ece


def compute_auroc(
    scores: Sequence[float],
    labels: Sequence[float],
) -> float:
    """Compute exact ROC-AUC via average-rank Mann-Whitney U statistic."""
    if len(scores) != len(labels) or not scores:
        raise ContractValidationError("scores and labels must be non-empty and equal length")
    pairs = sorted(
        [(float(s), 1 if float(y) >= 0.5 else 0) for s, y in zip(scores, labels, strict=True)],
        key=lambda kv: kv[0],
    )
    n_pos = sum(lbl for _, lbl in pairs)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    rank_sum_pos = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j

    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return max(0.0, min(1.0, u_stat / (n_pos * n_neg)))


@dataclass(frozen=True)
class ProbeCalibrationOutcome:
    """Per-probe calibration diagnostics emitted by `fit_probe_temperature`."""

    probe_id: str
    temperature: float
    nll_prior: float
    nll_calibrated: float
    ece_prior: float
    ece_calibrated: float
    auroc: float
    num_samples: int
    fallback_prior: bool


def fit_probe_temperature(
    delta_logits: Sequence[float],
    labels: Sequence[float],
    *,
    probe_id: str = "probe",
    min_temp: float = CALIBRATION_TEMP_MIN,
    max_temp: float = CALIBRATION_TEMP_MAX,
    prior_temp: float = DEFAULT_PRIOR_TEMP,
    min_per_class: int = MIN_CLASS_SAMPLES_PER_PROBE,
    tol: float = 1e-7,
) -> ProbeCalibrationOutcome:
    """Minimize convex NLL over `T in [min_temp, max_temp]` via golden-section search.

    Falls back to `prior_temp` (`fallback_prior=True`) when positive or negative class
    count is `< min_per_class` to prevent extreme-temperature overfitting (DESIGN-0106-03 §5).
    """
    n_pos = sum(1 for y in labels if float(y) >= 0.5)
    n_neg = len(labels) - n_pos
    nll_prior = compute_nll(delta_logits, labels, prior_temp)
    probs_prior = [sigmoid_stable(dz / prior_temp) for dz in delta_logits]
    ece_prior = compute_ece_10bin(probs_prior, labels)
    auroc = compute_auroc(probs_prior, labels)

    if n_pos < min_per_class or n_neg < min_per_class:
        return ProbeCalibrationOutcome(
            probe_id=probe_id,
            temperature=prior_temp,
            nll_prior=round(nll_prior, 6),
            nll_calibrated=round(nll_prior, 6),
            ece_prior=round(ece_prior, 6),
            ece_calibrated=round(ece_prior, 6),
            auroc=round(auroc, 6),
            num_samples=len(labels),
            fallback_prior=True,
        )

    # Golden-section search on [min_temp, max_temp] (strictly unimodal in 1/T).
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    inv_phi2 = (3.0 - math.sqrt(5.0)) / 2.0
    a = min_temp
    b = max_temp
    h = b - a
    c = a + inv_phi2 * h
    d = a + inv_phi * h
    fc = compute_nll(delta_logits, labels, c)
    fd = compute_nll(delta_logits, labels, d)

    for _ in range(80):
        if abs(b - a) < tol:
            break
        if fc < fd:
            b = d
            d = c
            fd = fc
            h = inv_phi * h
            c = a + inv_phi2 * h
            fc = compute_nll(delta_logits, labels, c)
        else:
            a = c
            c = d
            fc = fd
            h = inv_phi * h
            d = a + inv_phi * h
            fd = compute_nll(delta_logits, labels, d)

    best_t = 0.5 * (a + b)
    best_nll = compute_nll(delta_logits, labels, best_t)
    # Guard monotonicity vs prior_temp.
    if best_nll > nll_prior:
        best_t = prior_temp
        best_nll = nll_prior

    probs_cal = [sigmoid_stable(dz / best_t) for dz in delta_logits]
    ece_cal = compute_ece_10bin(probs_cal, labels)
    return ProbeCalibrationOutcome(
        probe_id=probe_id,
        temperature=round(best_t, 6),
        nll_prior=round(nll_prior, 6),
        nll_calibrated=round(best_nll, 6),
        ece_prior=round(ece_prior, 6),
        ece_calibrated=round(ece_cal, 6),
        auroc=round(auroc, 6),
        num_samples=len(labels),
        fallback_prior=False,
    )


@dataclass(frozen=True)
class JevCalibrationReport:
    """Aggregate per-probe temperature calibration output + `CalibrationProfileV1`."""

    profile: CalibrationProfileV1
    per_probe: dict[str, ProbeCalibrationOutcome]
    fallback_prior_probes: tuple[str, ...]
    output_path: Path | None = None


def calibrate_jev_probes(
    probe_observations: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    *,
    model_id: str,
    val_calib_sha256: str,
    min_per_class: int = MIN_CLASS_SAMPLES_PER_PROBE,
    output_path: Path | None = None,
) -> JevCalibrationReport:
    """Fit per-probe temperatures on `val_calib`, compute macro AUROC/ECE, and write JSON."""
    if not probe_observations:
        raise ContractValidationError("probe_observations must contain at least one probe")

    per_probe: dict[str, ProbeCalibrationOutcome] = {}
    temps: dict[str, float] = {}
    fallbacks: list[str] = []
    all_cal_probs: list[float] = []
    all_labels: list[float] = []

    for probe_id, (logits, labels) in sorted(probe_observations.items()):
        outcome = fit_probe_temperature(
            logits,
            labels,
            probe_id=probe_id,
            min_per_class=min_per_class,
        )
        per_probe[probe_id] = outcome
        temps[probe_id] = outcome.temperature
        if outcome.fallback_prior:
            fallbacks.append(probe_id)
        all_cal_probs.extend(sigmoid_stable(dz / outcome.temperature) for dz in logits)
        all_labels.extend(float(y) for y in labels)

    macro_auroc = sum(o.auroc for o in per_probe.values()) / len(per_probe)
    ece_10bin = compute_ece_10bin(all_cal_probs, all_labels)

    profile = CalibrationProfileV1(
        model_id=model_id,
        val_calib_sha256=val_calib_sha256,
        ece_10bin=round(ece_10bin, 6),
        macro_auroc=round(macro_auroc, 6),
        probe_temperatures=temps,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = profile.model_dump()
        payload["fallback_prior_probes"] = list(fallbacks)
        output_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    return JevCalibrationReport(
        profile=profile,
        per_probe=per_probe,
        fallback_prior_probes=tuple(fallbacks),
        output_path=output_path,
    )
