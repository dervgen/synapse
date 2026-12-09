"""Four-track industry benchmark comparator for Synapse-Bench (PR-215 / RFC 0063 §5).

Aggregates quantitative metrics across the 4 evaluation tracks:
- Track 1 (``track1_3d_assets``): Generative 3D geometry & topology quality
- Track 2 (``track2_video_continuity``): Spatio-temporal video & control stability
- Track 3 (``track3_kinematics_mocap``): Articulated kinematics & volumetric fidelity
- Track 4 (``track4_inverse_rendering``): Physical material / lighting recovery
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.metrics.profiles import normalize_metric_dict
from synapse.observability import get_probe, traceboard_stage

Direction = Literal["lower_is_better", "higher_is_better"]

LEADERBOARD_SCHEMA_VERSION = "4track.v2"

TRACK_DEFINITIONS: dict[str, dict[str, Any]] = {
    "track1_3d_assets": {
        "title": "Track 1: Generative 3D Assets & Topology",
        "metrics": {
            "chamfer_mm": ("lower_is_better", 20.0),
            "f_score_1mm": ("higher_is_better", 1.0),
            "uv_stretch": ("lower_is_better", 2.0),
            "is_watertight": ("higher_is_better", 1.0),
        },
    },
    "track2_video_continuity": {
        "title": "Track 2: Video Spatio-Temporal Continuity",
        "metrics": {
            "fvd": ("lower_is_better", 200.0),
            "temporal_warp_error": ("lower_is_better", 0.05),
            "foot_sliding_cm": ("lower_is_better", 1.0),
        },
    },
    "track3_kinematics_mocap": {
        "title": "Track 3: Kinematics & Volumetric Rigging",
        "metrics": {
            "bone_length_drift_pct": ("lower_is_better", 5.0),
            "volume_breathing_pct": ("lower_is_better", 10.0),
            "silhouette_iou": ("higher_is_better", 1.0),
        },
    },
    "track4_inverse_rendering": {
        "title": "Track 4: Physical Relighting & Inverse Rendering",
        "metrics": {
            "depth_rmse_m": ("lower_is_better", 0.1),
            "border_ring_ciede2000": ("lower_is_better", 5.0),
            "albedo_delta_e00": ("lower_is_better", 5.0),
            "light_dir_error_deg": ("lower_is_better", 45.0),
        },
    },
}


@dataclass
class TrackScore:
    """Per-track normalized score and metric summary for one adapter/model."""

    track_id: str
    score: float
    metrics: dict[str, float] = field(default_factory=dict)
    measured_metrics: list[str] = field(default_factory=list)
    missing_metrics: list[str] = field(default_factory=list)
    coverage_ratio: float = 0.0
    incomplete: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "metrics": self.metrics,
            "measured_metrics": list(self.measured_metrics),
            "missing_metrics": list(self.missing_metrics),
            "coverage_ratio": self.coverage_ratio,
            "incomplete": self.incomplete,
        }


@dataclass
class ModelComparisonRow:
    """Aggregated 4-track leaderboard row for one evaluated model/adapter."""

    model_name: str
    overall_score: float
    track_scores: dict[str, TrackScore] = field(default_factory=dict)
    raw_metrics: dict[str, float] = field(default_factory=dict)
    measured_metrics: list[str] = field(default_factory=list)
    missing_metrics: list[str] = field(default_factory=list)
    coverage_ratio: float = 0.0
    incomplete: bool = True
    passed: bool = True
    is_mock: bool = False
    git_sha: str | None = None
    timestamp_utc: str | None = None
    hardware: str | None = None
    fvd_is_proxy: bool | None = None
    dino_is_proxy: bool | None = None
    lpips_vgg_is_proxy: bool | None = None
    provenance_tier: str | None = None
    gate_pass_rate: float | None = None
    scenarios_passed: int | None = None
    scenarios_failed: int | None = None
    ineligible_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "is_mock": self.is_mock,
            "provenance_tier": self.provenance_tier,
            "overall_score": self.overall_score,
            "coverage_ratio": self.coverage_ratio,
            "incomplete": self.incomplete,
            "passed": self.passed,
            "git_sha": self.git_sha,
            "timestamp_utc": self.timestamp_utc,
            "hardware": self.hardware,
            "fvd_is_proxy": self.fvd_is_proxy,
            "dino_is_proxy": self.dino_is_proxy,
            "lpips_vgg_is_proxy": self.lpips_vgg_is_proxy,
            "gate_pass_rate": self.gate_pass_rate,
            "scenarios_passed": self.scenarios_passed,
            "scenarios_failed": self.scenarios_failed,
            "ineligible_reasons": list(self.ineligible_reasons),
            "measured_metrics": list(self.measured_metrics),
            "missing_metrics": list(self.missing_metrics),
            "track_scores": {k: v.to_dict() for k, v in self.track_scores.items()},
            "raw_metrics": self.raw_metrics,
        }


@dataclass
class FourTrackComparisonReport:
    """Multi-model comparison leaderboard across RFC 0063 4 benchmark tracks.

    Follows the ``4track.v2`` dual-section leaderboard schema, strictly
    separating ``real_models`` (``is_mock=False``) from ``mock_references``
    (``is_mock=True``). ``real_overall_winner`` is selected solely from
    ``real_models`` and is ``None`` whenever zero real models are present.
    """

    rows: list[ModelComparisonRow]
    track_winners: dict[str, str]
    overall_winner: str | None
    real_models: list[ModelComparisonRow] = field(default_factory=list)
    mock_references: list[ModelComparisonRow] = field(default_factory=list)
    real_overall_winner: str | None = None
    mock_reference_winner: str | None = None
    real_track_winners: dict[str, str] = field(default_factory=dict)
    mock_reference_track_winners: dict[str, str] = field(default_factory=dict)
    schema_version: str = LEADERBOARD_SCHEMA_VERSION
    strict_coverage: bool = False
    strict_real_models: bool = False
    allow_mock_winner: bool = False
    incomplete: bool = False
    passed: bool = True
    coverage_ratio: float = 1.0
    measured_metrics: list[str] = field(default_factory=list)
    missing_metrics: list[str] = field(default_factory=list)

    def missing_metrics_by_model(self) -> dict[str, list[str]]:
        """Return per-model missing metric lists for structured strict-coverage diagnostics."""
        return {r.model_name: list(r.missing_metrics) for r in self.rows if r.missing_metrics}

    def to_dict(self) -> dict[str, Any]:
        serialized_rows = [r.to_dict() for r in self.rows]
        serialized_real = [r.to_dict() for r in self.real_models]
        serialized_mock = [r.to_dict() for r in self.mock_references]
        return {
            "schema_version": self.schema_version,
            "overall_winner": self.overall_winner,
            "real_overall_winner": self.real_overall_winner,
            "mock_reference_winner": self.mock_reference_winner,
            "track_winners": self.track_winners,
            "real_track_winners": self.real_track_winners,
            "mock_reference_track_winners": self.mock_reference_track_winners,
            "strict_coverage": self.strict_coverage,
            "strict_real_models": self.strict_real_models,
            "allow_mock_winner": self.allow_mock_winner,
            "incomplete": self.incomplete,
            "passed": self.passed,
            "coverage_ratio": self.coverage_ratio,
            "measured_metrics": list(self.measured_metrics),
            "missing_metrics": list(self.missing_metrics),
            "real_models": serialized_real,
            "mock_references": serialized_mock,
            "models": serialized_rows,
            "rows": serialized_rows,
            "tracks": {
                tid: {
                    "title": info["title"],
                    "metrics": list(info["metrics"].keys()),
                }
                for tid, info in TRACK_DEFINITIONS.items()
            },
        }


FourTrackSummary = FourTrackComparisonReport


def _detect_is_mock(model_name: str, payload: dict[str, Any]) -> bool:
    """Return True if a run payload or label represents a mock/synthetic reference."""
    if payload.get("is_mock") is True:
        return True
    adapter_id = str(payload.get("adapter_id") or "").strip().lower()
    if adapter_id.startswith("mock"):
        return True
    return model_name.strip().lower().startswith("mock")


def _extract_optional_str(payload: dict[str, Any], key: str) -> str | None:
    """Extract an optional non-empty string metadata field from payload or payload.metadata."""
    val = payload.get(key)
    if isinstance(val, str) and val.strip():
        return val.strip()
    meta = payload.get("metadata")
    if isinstance(meta, dict):
        mval = meta.get(key)
        if isinstance(mval, str) and mval.strip():
            return mval.strip()
    return None


def _extract_proxy_flag(
    payload: dict[str, Any],
    raw_flat: dict[str, float],
    key: str,
) -> bool | None:
    """Determine whether a neural metric proxy flag (*key*) is set on this run."""
    top = payload.get(key)
    if isinstance(top, bool):
        return top
    if isinstance(top, (int, float)) and math.isfinite(float(top)):
        return float(top) > 0.0
    if key in raw_flat and math.isfinite(raw_flat[key]):
        return raw_flat[key] > 0.0
    return None


def _extract_fvd_is_proxy(
    payload: dict[str, Any],
    raw_flat: dict[str, float],
) -> bool | None:
    """Determine whether FVD in this run was computed via a non-neural proxy."""
    return _extract_proxy_flag(payload, raw_flat, "fvd_is_proxy")


def _extract_gate_stats(payload: dict[str, Any]) -> tuple[float | None, int | None, int | None]:
    """Extract (gate_pass_rate, scenarios_passed, scenarios_failed) if available."""
    gpr = payload.get("gate_pass_rate")
    sp = payload.get("scenarios_passed")
    sf = payload.get("scenarios_failed")
    if (
        isinstance(gpr, (int, float))
        and not isinstance(gpr, bool)
        and math.isfinite(float(gpr))
        and isinstance(sp, int)
        and not isinstance(sp, bool)
        and isinstance(sf, int)
        and not isinstance(sf, bool)
    ):
        return (round(float(gpr), 6), int(sp), int(sf))

    reports = payload.get("reports")
    if isinstance(reports, list) and reports:
        has_verdict = any(isinstance(r, dict) and "gate_verdict" in r for r in reports)
        if has_verdict:
            total = len(reports)
            passed = sum(
                1
                for r in reports
                if isinstance(r, dict)
                and r.get("error") is None
                and isinstance(r.get("gate_verdict"), dict)
                and bool(r["gate_verdict"].get("passed"))
            )
            failed = total - passed
            return (round(passed / total, 6), passed, failed)
    return (None, None, None)


def _compute_track_winners(group: list[ModelComparisonRow]) -> dict[str, str]:
    """Compute per-track winners strictly within the provided row subset."""
    if not group:
        return {}
    winners: dict[str, str] = {}
    for tid in TRACK_DEFINITIONS:
        best_row = max(
            group,
            key=lambda r: r.track_scores[tid].score if tid in r.track_scores else -1.0,
        )
        winners[tid] = best_row.model_name
    return winners


def _extract_flat_metrics(payload: dict[str, Any]) -> dict[str, float]:
    """Flatten metrics from either a flat dict or a ``BenchPipelineRunner`` report JSON.

    Never double-pools keys that appear in both per-scenario ``reports[*].metrics``
    and top-level ``payload["metrics"]``: per-scenario measurements take precedence
    and top-level ``payload["metrics"]`` only fills in track-level metrics absent
    from per-scenario reports.
    """
    report_accum: dict[str, list[float]] = {}
    top_accum: dict[str, list[float]] = {}

    def _collect(src: dict[str, Any], target: dict[str, list[float]]) -> None:
        for k, v in src.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                target.setdefault(k, []).append(float(v))
            elif isinstance(v, bool):
                target.setdefault(k, []).append(1.0 if v else 0.0)

    if isinstance(payload.get("reports"), list):
        for rep in payload["reports"]:
            if isinstance(rep, dict) and isinstance(rep.get("metrics"), dict):
                _collect(rep["metrics"], report_accum)
    if isinstance(payload.get("metrics"), dict):
        _collect(payload["metrics"], top_accum)

    merged: dict[str, float] = {
        k: sum(vals) / len(vals) for k, vals in report_accum.items() if vals
    }
    for k, vals in top_accum.items():
        if k not in merged and vals:
            merged[k] = sum(vals) / len(vals)

    if not merged:
        fallback_accum: dict[str, list[float]] = {}
        _collect(payload, fallback_accum)
        merged = {k: sum(vals) / len(vals) for k, vals in fallback_accum.items() if vals}

    return merged


def _normalize_metric(
    value: float,
    direction: Direction,
    scale: float,
    metric_name: str | None = None,
) -> float:
    """Map raw metric onto ``[0.0, 1.0]`` (higher always better).

    ``uv_stretch`` has isometric optimum ``1.0`` on ``[1.0, inf)``, so it maps
    via ``clamp(1.0 - (v - 1.0) / 1.0, 0.0, 1.0)`` (``1.0 -> 1.0``, ``2.0 -> 0.0``).
    """
    if metric_name == "uv_stretch":
        return float(max(0.0, min(1.0, 1.0 - (value - 1.0) / 1.0)))
    if direction == "higher_is_better":
        return float(max(0.0, min(1.0, value / max(scale, 1e-8))))
    return float(max(0.0, min(1.0, 1.0 - (value / max(scale, 1e-8)))))


def aggregate_four_track_scores(
    run_payloads: dict[str, dict[str, Any]],
    *,
    strict_coverage: bool = False,
    strict_real_models: bool = False,
    allow_mock_winner: bool = False,
) -> FourTrackComparisonReport:
    """Compare >= 2 benchmark runs across all 4 RFC 0063 industry tracks.

    Emits a ``4track.v2`` dual-section comparison separating ``real_models``
    (``is_mock=False``) from ``mock_references`` (``is_mock=True``):

    - Never skips missing metrics or empty tracks: any missing track metric is
      penalized as ``0.0`` when computing track and overall scores, and every
      track/row records ``measured_metrics``, ``missing_metrics``,
      ``coverage_ratio``, and ``incomplete``.
    - ``real_overall_winner`` is chosen strictly from ``real_models`` (``None``
      when no real models exist). Mock runs are NEVER promoted into
      ``real_models`` or ``real_overall_winner``.
    - When real models exist, ``overall_winner == real_overall_winner``. When
      only mock runs exist, ``overall_winner`` is ``None`` unless
      ``allow_mock_winner=True`` (and ``strict_real_models=False``).
    - When ``strict_coverage=True``, any run with ``coverage_ratio < 1.0`` is
      marked ``passed=False`` and the overall report is marked ``passed=False``.
    - When ``strict_real_models=True``, zero real models forces
      ``passed=False`` and ``overall_winner=None``.
    """
    if len(run_payloads) < 2:
        raise ContractValidationError(
            f"4-track comparison requires at least 2 model runs, got {len(run_payloads)}.",
            agent_fix_hint="Provide >= 2 benchmark run files or dicts for comparison.",
        )

    total_defined_metrics = sum(len(info["metrics"]) for info in TRACK_DEFINITIONS.values())
    total_tracks = len(TRACK_DEFINITIONS)

    rows: list[ModelComparisonRow] = []
    for model_name, payload in run_payloads.items():
        raw_flat = _extract_flat_metrics(payload)
        flat = normalize_metric_dict(raw_flat)
        is_mock = _detect_is_mock(model_name, payload)
        git_sha = _extract_optional_str(payload, "git_sha")
        timestamp_utc = _extract_optional_str(payload, "timestamp_utc")
        hardware = _extract_optional_str(payload, "hardware")
        provenance_tier = _extract_optional_str(payload, "provenance_tier")
        fvd_is_proxy = _extract_fvd_is_proxy(payload, raw_flat)
        dino_is_proxy = _extract_proxy_flag(payload, raw_flat, "dino_is_proxy")
        lpips_vgg_is_proxy = _extract_proxy_flag(payload, raw_flat, "lpips_vgg_is_proxy")
        gate_pass_rate, scenarios_passed, scenarios_failed = _extract_gate_stats(payload)

        track_scores: dict[str, TrackScore] = {}
        row_measured: list[str] = []
        row_missing: list[str] = []

        for tid, info in TRACK_DEFINITIONS.items():
            track_metric_defs: dict[str, tuple[Direction, float]] = info["metrics"]
            t_metrics: dict[str, float] = {}
            t_measured: list[str] = []
            t_missing: list[str] = []
            norm_vals: list[float] = []

            for m_name, (direction, scale) in track_metric_defs.items():
                if m_name in flat and math.isfinite(flat[m_name]):
                    val = flat[m_name]
                    t_metrics[m_name] = round(val, 6)
                    t_measured.append(m_name)
                    norm_vals.append(_normalize_metric(val, direction, scale, metric_name=m_name))
                else:
                    # Penalize missing metrics as 0.0 instead of skipping them
                    t_missing.append(m_name)
                    norm_vals.append(0.0)

            n_track_defined = len(track_metric_defs)
            score = round(sum(norm_vals) / n_track_defined, 6) if n_track_defined > 0 else 0.0
            t_cov = round(len(t_measured) / n_track_defined, 6) if n_track_defined > 0 else 0.0
            track_scores[tid] = TrackScore(
                track_id=tid,
                score=score,
                metrics=t_metrics,
                measured_metrics=t_measured,
                missing_metrics=t_missing,
                coverage_ratio=t_cov,
                incomplete=(t_cov < 1.0),
            )
            row_measured.extend(t_measured)
            row_missing.extend(t_missing)

        # Average over ALL 4 tracks (never skip empty tracks!)
        overall = (
            round(sum(ts.score for ts in track_scores.values()) / total_tracks, 6)
            if total_tracks > 0
            else 0.0
        )
        row_cov = (
            round(len(row_measured) / total_defined_metrics, 6)
            if total_defined_metrics > 0
            else 0.0
        )
        row_incomplete = row_cov < 1.0

        ineligible_reasons: list[str] = []
        if gate_pass_rate is not None and gate_pass_rate <= 0.0:
            ineligible_reasons.append("gate_pass_rate_zero")
        if fvd_is_proxy is True:
            ineligible_reasons.append("fvd_is_proxy")
        if dino_is_proxy is True:
            ineligible_reasons.append("dino_is_proxy")
        if lpips_vgg_is_proxy is True:
            ineligible_reasons.append("lpips_vgg_is_proxy")
        if not is_mock:
            if provenance_tier is not None and provenance_tier != "Tier-G":
                ineligible_reasons.append(f"provenance_tier_not_tier_g:{provenance_tier}")
            elif strict_real_models and provenance_tier != "Tier-G":
                ineligible_reasons.append("provenance_tier_missing_for_strict_real")

        row_passed = ((not strict_coverage) or (not row_incomplete)) and (
            is_mock or not ineligible_reasons
        )
        rows.append(
            ModelComparisonRow(
                model_name=model_name,
                overall_score=overall,
                track_scores=track_scores,
                raw_metrics=raw_flat,
                measured_metrics=row_measured,
                missing_metrics=row_missing,
                coverage_ratio=row_cov,
                incomplete=row_incomplete,
                passed=row_passed,
                is_mock=is_mock,
                git_sha=git_sha,
                timestamp_utc=timestamp_utc,
                hardware=hardware,
                fvd_is_proxy=fvd_is_proxy,
                dino_is_proxy=dino_is_proxy,
                lpips_vgg_is_proxy=lpips_vgg_is_proxy,
                provenance_tier=provenance_tier,
                gate_pass_rate=gate_pass_rate,
                scenarios_passed=scenarios_passed,
                scenarios_failed=scenarios_failed,
                ineligible_reasons=ineligible_reasons,
            )
        )

    rows.sort(key=lambda r: r.overall_score, reverse=True)
    real_models = [r for r in rows if not r.is_mock]
    eligible_real_models = [r for r in real_models if not r.ineligible_reasons]
    mock_references = [r for r in rows if r.is_mock]

    real_overall_winner: str | None = (
        eligible_real_models[0].model_name if eligible_real_models else None
    )
    mock_reference_winner: str | None = mock_references[0].model_name if mock_references else None
    real_track_winners = _compute_track_winners(eligible_real_models)
    mock_reference_track_winners = _compute_track_winners(mock_references)

    if eligible_real_models:
        overall_winner: str | None = real_overall_winner
        track_winners = dict(real_track_winners)
    elif not real_models and allow_mock_winner and not strict_real_models:
        overall_winner = mock_reference_winner
        track_winners = dict(mock_reference_track_winners)
    else:
        overall_winner = None
        track_winners = {}

    report_incomplete = any(r.incomplete for r in rows)
    real_models_passed = all(r.passed for r in real_models)
    report_passed = (
        ((not strict_coverage) or (not report_incomplete))
        and real_models_passed
        and ((not strict_real_models) or bool(eligible_real_models))
    )
    min_cov = min((r.coverage_ratio for r in rows), default=0.0)
    all_defined_ordered = [
        m_name for info in TRACK_DEFINITIONS.values() for m_name in info["metrics"]
    ]
    common_measured = [
        m for m in all_defined_ordered if all(m in set(r.measured_metrics) for r in rows)
    ]
    any_missing = [m for m in all_defined_ordered if any(m in set(r.missing_metrics) for r in rows)]

    return FourTrackComparisonReport(
        rows=rows,
        track_winners=track_winners,
        overall_winner=overall_winner,
        real_models=real_models,
        mock_references=mock_references,
        real_overall_winner=real_overall_winner,
        mock_reference_winner=mock_reference_winner,
        real_track_winners=real_track_winners,
        mock_reference_track_winners=mock_reference_track_winners,
        schema_version=LEADERBOARD_SCHEMA_VERSION,
        strict_coverage=strict_coverage,
        strict_real_models=strict_real_models,
        allow_mock_winner=allow_mock_winner,
        incomplete=report_incomplete,
        passed=report_passed,
        coverage_ratio=round(min_cov, 6),
        measured_metrics=common_measured,
        missing_metrics=any_missing,
    )


def compare_runs(
    run_paths: list[Path],
    labels: list[str] | None = None,
    *,
    strict_coverage: bool = False,
    strict_real_models: bool = False,
    allow_mock_winner: bool = False,
) -> FourTrackComparisonReport:
    """Load >= 2 JSON benchmark reports from disk and build a 4-track leaderboard."""
    if len(run_paths) < 2:
        raise ContractValidationError(
            f"compare_runs requires at least 2 run JSON paths, got {len(run_paths)}.",
            agent_fix_hint="Pass --inputs <run_a.json> <run_b.json> [...].",
        )

    with traceboard_stage(
        "bench/compare",
        num_runs=str(len(run_paths)),
    ):
        payloads: dict[str, dict[str, Any]] = {}
        for idx, p in enumerate(run_paths):
            path = Path(p)
            if not path.is_file():
                raise AssetNotFoundError(
                    f"Benchmark run file not found: {path}",
                    agent_fix_hint="Verify all paths passed to synapse bench compare --inputs.",
                )
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ContractValidationError(
                    f"Invalid JSON in benchmark run file {path}: {exc}",
                    agent_fix_hint="Ensure input files are valid Synapse-Bench JSON reports.",
                ) from exc
            if not isinstance(data, dict):
                raise ContractValidationError(
                    f"Expected JSON object in {path}, got {type(data).__name__}.",
                    agent_fix_hint="Provide valid benchmark report dicts.",
                )
            label = (
                labels[idx]
                if labels is not None and idx < len(labels) and labels[idx]
                else str(data.get("adapter_id") or path.stem)
            )
            if label in payloads:
                label = f"{label}_{idx}"
            payloads[label] = data

        report = aggregate_four_track_scores(
            payloads,
            strict_coverage=strict_coverage,
            strict_real_models=strict_real_models,
            allow_mock_winner=allow_mock_winner,
        )

        # Log leaderboard table to Traceboard
        probe = get_probe()
        if probe is not None and probe.active:
            track_ids = list(TRACK_DEFINITIONS.keys())
            columns: list[dict[str, str]] = [
                {"name": "model", "type": "string"},
                {"name": "overall_score", "type": "float"},
                *[{"name": tid, "type": "float"} for tid in track_ids],
            ]
            table_rows: list[list[Any]] = [
                [
                    str(row.model_name),
                    f"{float(row.overall_score):.4f}",
                    *[
                        (
                            f"{float(row.track_scores[tid].score):.4f}"
                            if tid in row.track_scores
                            else "0.0000"
                        )
                        for tid in track_ids
                    ],
                ]
                for row in report.rows
            ]
            probe.log_table("bench/compare/leaderboard", columns, table_rows)

    return report
