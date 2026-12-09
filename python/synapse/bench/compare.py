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

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "overall_score": self.overall_score,
            "coverage_ratio": self.coverage_ratio,
            "incomplete": self.incomplete,
            "passed": self.passed,
            "measured_metrics": list(self.measured_metrics),
            "missing_metrics": list(self.missing_metrics),
            "track_scores": {k: v.to_dict() for k, v in self.track_scores.items()},
            "raw_metrics": self.raw_metrics,
        }


@dataclass
class FourTrackComparisonReport:
    """Multi-model comparison leaderboard across RFC 0063 4 benchmark tracks."""

    rows: list[ModelComparisonRow]
    track_winners: dict[str, str]
    overall_winner: str
    strict_coverage: bool = False
    incomplete: bool = False
    passed: bool = True
    coverage_ratio: float = 1.0
    measured_metrics: list[str] = field(default_factory=list)
    missing_metrics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_winner": self.overall_winner,
            "track_winners": self.track_winners,
            "strict_coverage": self.strict_coverage,
            "incomplete": self.incomplete,
            "passed": self.passed,
            "coverage_ratio": self.coverage_ratio,
            "measured_metrics": list(self.measured_metrics),
            "missing_metrics": list(self.missing_metrics),
            "rows": [r.to_dict() for r in self.rows],
            "tracks": {
                tid: {
                    "title": info["title"],
                    "metrics": list(info["metrics"].keys()),
                }
                for tid, info in TRACK_DEFINITIONS.items()
            },
        }


FourTrackSummary = FourTrackComparisonReport


def _extract_flat_metrics(payload: dict[str, Any]) -> dict[str, float]:
    """Flatten metrics from either a flat dict or a ``BenchPipelineRunner`` report JSON."""
    accum: dict[str, list[float]] = {}

    def _collect(src: dict[str, Any]) -> None:
        for k, v in src.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                accum.setdefault(k, []).append(float(v))
            elif isinstance(v, bool):
                accum.setdefault(k, []).append(1.0 if v else 0.0)

    if isinstance(payload.get("metrics"), dict):
        _collect(payload["metrics"])
    if isinstance(payload.get("reports"), list):
        for rep in payload["reports"]:
            if isinstance(rep, dict) and isinstance(rep.get("metrics"), dict):
                _collect(rep["metrics"])
    if not accum:
        _collect(payload)

    return {k: sum(vals) / len(vals) for k, vals in accum.items() if vals}


def _normalize_metric(value: float, direction: Direction, scale: float) -> float:
    """Map raw metric onto ``[0.0, 1.0]`` (higher always better)."""
    if direction == "higher_is_better":
        return float(max(0.0, min(1.0, value / max(scale, 1e-8))))
    return float(max(0.0, min(1.0, 1.0 - (value / max(scale, 1e-8)))))


def aggregate_four_track_scores(
    run_payloads: dict[str, dict[str, Any]],
    *,
    strict_coverage: bool = False,
) -> FourTrackComparisonReport:
    """Compare >= 2 benchmark runs across all 4 RFC 0063 industry tracks.

    Never skips missing metrics or empty tracks: any missing track metric is
    penalized as ``0.0`` when computing track and overall scores, and every
    track/row records ``measured_metrics``, ``missing_metrics``,
    ``coverage_ratio``, and ``incomplete``.

    When ``strict_coverage=True``, any run with ``coverage_ratio < 1.0`` is
    marked ``passed=False`` and the overall report is marked ``passed=False``.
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
                    norm_vals.append(_normalize_metric(val, direction, scale))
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
        row_passed = (not strict_coverage) or (not row_incomplete)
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
            )
        )

    rows.sort(key=lambda r: r.overall_score, reverse=True)
    overall_winner = rows[0].model_name

    track_winners: dict[str, str] = {}
    for tid in TRACK_DEFINITIONS:
        best_row = max(
            rows,
            key=lambda r: r.track_scores[tid].score if tid in r.track_scores else -1.0,
        )
        track_winners[tid] = best_row.model_name

    report_incomplete = any(r.incomplete for r in rows)
    report_passed = (not strict_coverage) or (not report_incomplete)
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
        strict_coverage=strict_coverage,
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

        report = aggregate_four_track_scores(payloads, strict_coverage=strict_coverage)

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
