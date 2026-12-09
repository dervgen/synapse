#!/usr/bin/env python3
"""Reproducible 4-track Synapse-Bench baseline runner & leaderboard generator (PR-TD05).

Runs all built-in Synapse-Bench scenarios across two deterministic baseline
configurations (clean ``MockVideoAdapter`` vs. defect-injected
``MockVideoAdapter``) plus real procedural Track-1 geometric probes, then
produces individual run JSONs and aggregated 4-track ``leaderboard.json`` /
``leaderboard.html`` via :func:`synapse.bench.compare.compare_runs`.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.adapters.mock import DefectInjectionConfig, MockVideoAdapter
from synapse.bench.compare import compare_runs
from synapse.bench.model_loader import load_model
from synapse.bench.report import render_comparison_html
from synapse.errors import ContractValidationError, ExitCode, SynapseError
from synapse.metrics.roundtrip import chamfer_mm, f_score_1mm, sample_mesh_surface
from synapse.pipeline.bench_runner import BenchPipelineRunner
from synapse.recon.geometry import check_watertight

SYNTHETIC_GEOMETRY_PROBE_MODE = "synthetic_self_probe"


def _resolve_git_sha() -> str:
    """Return short Git HEAD SHA if available, else 'unknown'."""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _resolve_hardware() -> str:
    """Return a concise CPU/host hardware descriptor for synthetic reference provenance."""
    sys_name = platform.system() or "unknown"
    arch = platform.machine() or "unknown"
    return f"cpu ({sys_name} {arch})"


def _validate_4k_plus_1_frames(num_frames: int) -> None:
    """Enforce video temporal contract T = 4k + 1 (T >= 5, e.g. 5, 9, 17, 33)."""
    if isinstance(num_frames, bool) or num_frames < 5 or (num_frames - 1) % 4 != 0:
        raise ContractValidationError(
            f"num_frames must satisfy T = 4k + 1 with T >= 5 (e.g. 5, 9, 17), got {num_frames}.",
            agent_fix_hint="Pass a valid 4k+1 frame count >= 5 (e.g. --num-frames 5).",
        )


def _evaluate_track1_geometry(perturbation_m: float, seed: int) -> dict[str, Any]:
    """Synthetic self-comparison Track-1 geometric probe on built-in primitive meshes.

    Tagged with ``geometry_probe_mode="synthetic_self_probe"`` so it can never be
    mistaken for real generative 3D reconstruction metrics.
    """
    rng = np.random.default_rng(seed)
    chamfer_vals: list[float] = []
    fscore_vals: list[float] = []
    watertight_vals: list[float] = []

    for model_name in ("cube", "sphere", "torus"):
        model = load_model(model_name, normalize=True)
        topo_v, topo_f = model.get_topology_mesh()
        verts = np.asarray(topo_v, dtype=np.float64)
        faces = np.asarray(topo_f, dtype=np.int64)
        gt_pts = sample_mesh_surface(verts, faces, num_samples=1024, seed=seed)

        if perturbation_m > 0.0:
            offset = rng.normal(0.0, perturbation_m, size=verts.shape)
            pred_verts = verts + offset
            # Drop one face on large perturbation to exercise non-watertight penalty
            pred_faces = faces[:-1] if perturbation_m >= 0.01 else faces
            pred_seed = seed + 1
        else:
            pred_verts = verts
            pred_faces = faces
            pred_seed = seed

        pred_pts = sample_mesh_surface(pred_verts, pred_faces, num_samples=1024, seed=pred_seed)
        chamfer_vals.append(float(chamfer_mm(gt_pts, pred_pts)))
        fscore_vals.append(float(f_score_1mm(gt_pts, pred_pts)))
        wt = check_watertight(pred_verts, pred_faces)
        watertight_vals.append(1.0 if wt else 0.0)

    return {
        "geometry_probe_mode": SYNTHETIC_GEOMETRY_PROBE_MODE,
        "chamfer_mm": round(float(np.mean(chamfer_vals)), 6),
        "f_score_1mm": round(float(np.mean(fscore_vals)), 6),
        "is_watertight": round(float(np.mean(watertight_vals)), 6),
    }


def generate_four_track_baseline(
    *,
    output_dir: Path,
    seed: int = 42,
    resolution: int = 32,
    num_frames: int = 5,
    limit: int | None = None,
) -> dict[str, Any]:
    """Execute Synapse-Bench across 2 synthetic reference adapters and emit 4track.v2 artifacts."""
    _validate_4k_plus_1_frames(num_frames)
    t0 = time.monotonic()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    git_sha = _resolve_git_sha()
    timestamp_utc = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    hardware = _resolve_hardware()

    configs: list[tuple[str, MockVideoAdapter, float]] = [
        ("mock_clean", MockVideoAdapter(), 0.0),
        (
            "mock_perturbed_baseline",
            MockVideoAdapter(
                defects=[
                    DefectInjectionConfig(
                        silhouette_shift_px=2,
                        flicker_amplitude=0.12,
                        kelvin_shift=900.0,
                    )
                ]
            ),
            0.012,
        ),
    ]

    run_files: list[Path] = []
    run_labels: list[str] = []
    gate_summary: dict[str, dict[str, Any]] = {}
    scenario_count = 0

    for label, adapter, geom_noise_m in configs:
        runner = BenchPipelineRunner(adapter, gate_profile="track_b_video")
        if limit is not None:
            from synapse.bench.scenario import list_scenarios

            selected = list_scenarios()[:limit]
            reports = [
                runner.run_scenario(
                    s.id,
                    seed=seed,
                    resolution=(resolution, resolution),
                    num_frames=num_frames,
                )
                for s in selected
            ]
        else:
            reports = runner.run_all(
                seed=seed,
                resolution=(resolution, resolution),
                num_frames=num_frames,
            )

        scenario_count = len(reports)
        scenarios_passed = sum(
            1
            for r in reports
            if r.error is None and r.gate_verdict is not None and bool(r.gate_verdict.passed)
        )
        scenarios_failed = scenario_count - scenarios_passed
        gate_pass_rate = round(scenarios_passed / scenario_count, 6) if scenario_count > 0 else 0.0
        gate_summary[label] = {
            "gate_pass_rate": gate_pass_rate,
            "scenarios_passed": scenarios_passed,
            "scenarios_failed": scenarios_failed,
        }
        geom_metrics = _evaluate_track1_geometry(geom_noise_m, seed=seed)

        payload: dict[str, Any] = {
            "adapter_id": label,
            "is_mock": True,
            "git_sha": git_sha,
            "timestamp_utc": timestamp_utc,
            "hardware": hardware,
            "geometry_probe_mode": SYNTHETIC_GEOMETRY_PROBE_MODE,
            "seed": int(seed),
            "resolution": [int(resolution), int(resolution)],
            "num_frames": int(num_frames),
            "scenario_count": scenario_count,
            "scenarios_passed": scenarios_passed,
            "scenarios_failed": scenarios_failed,
            "gate_pass_rate": gate_pass_rate,
            "metrics": geom_metrics,
            "reports": [r.to_dict() for r in reports],
        }
        run_path = out_dir / f"{label}.json"
        run_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        run_files.append(run_path)
        run_labels.append(label)

    comparison = compare_runs(run_files, labels=run_labels)
    comp_dict = comparison.to_dict()
    comp_dict["scenario_count"] = scenario_count
    comp_dict["num_frames"] = int(num_frames)
    comp_dict["git_sha"] = git_sha
    comp_dict["timestamp_utc"] = timestamp_utc
    comp_dict["hardware"] = hardware
    comp_dict["geometry_probe_mode"] = SYNTHETIC_GEOMETRY_PROBE_MODE
    comp_dict["gate_summary"] = gate_summary
    comp_dict["elapsed_sec"] = round(time.monotonic() - t0, 4)

    leaderboard_json = out_dir / "leaderboard.json"
    leaderboard_html = out_dir / "leaderboard.html"
    leaderboard_json.write_text(json.dumps(comp_dict, indent=2), encoding="utf-8")
    render_comparison_html(comparison, output_path=leaderboard_html)

    clean_gate = gate_summary.get(
        "mock_clean",
        {"gate_pass_rate": 0.0, "scenarios_passed": 0, "scenarios_failed": scenario_count},
    )
    return {
        "status": "ok",
        "exit_code": int(ExitCode.OK),
        "schema_version": comparison.schema_version,
        "scenario_count": scenario_count,
        "num_frames": int(num_frames),
        "is_mock": True,
        "git_sha": git_sha,
        "timestamp_utc": timestamp_utc,
        "hardware": hardware,
        "geometry_probe_mode": SYNTHETIC_GEOMETRY_PROBE_MODE,
        "overall_winner": comparison.overall_winner,
        "real_overall_winner": comparison.real_overall_winner,
        "mock_reference_winner": comparison.mock_reference_winner,
        "track_winners": comparison.track_winners,
        "mock_reference_track_winners": comparison.mock_reference_track_winners,
        "gate_summary": gate_summary,
        "gate_pass_rate": clean_gate["gate_pass_rate"],
        "scenarios_passed": clean_gate["scenarios_passed"],
        "scenarios_failed": clean_gate["scenarios_failed"],
        "run_files": [str(p) for p in run_files],
        "leaderboard_json": str(leaderboard_json),
        "leaderboard_html": str(leaderboard_html),
        "elapsed_sec": comp_dict["elapsed_sec"],
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for generating reproducible 4-track Synapse-Bench baseline artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "baselines" / "synapse_bench_4track",
        help="Directory to write per-model run JSONs and leaderboard artifacts.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--resolution",
        type=int,
        default=32,
        help="Square frame resolution for baseline evaluation (default: 32).",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=5,
        help="Frames per scenario for baseline evaluation, must be 4k+1 >= 5 (default: 5).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional scenario count cap (default: all 50 built-in scenarios).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit summary JSON only to stdout.",
    )
    args = parser.parse_args(argv)

    try:
        res = generate_four_track_baseline(
            output_dir=args.output_dir,
            seed=args.seed,
            resolution=args.resolution,
            num_frames=args.num_frames,
            limit=args.limit,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(
                f"[4-Track Baseline] schema={res['schema_version']} "
                f"scenarios={res['scenario_count']} "
                f"real_winner={res['real_overall_winner']} "
                f"mock_ref_winner={res['mock_reference_winner']} "
                f"gate_pass_rate={res['gate_pass_rate']:.2%} "
                f"out={res['leaderboard_json']}"
            )
        return int(ExitCode.OK)
    except SynapseError as exc:
        if args.json:
            print(json.dumps(exc.to_json_dict(), indent=2))
        else:
            print(f"Error [{exc.exit_code}]: {exc}", file=sys.stderr)
        return int(exc.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
