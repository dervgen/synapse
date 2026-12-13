"""Unified MotionBench-v1 multi-backend runner (PR Fast Gate, Nightly CPU Replay, Weekly GPU).

Default renderer is ``fulgur`` (real-time Vulkan/D3D12) with full support for
``caelum`` (offline path tracing) and ``both`` (cross-renderer parity).

Deterministic exit codes:
  0  : All Hard Gates & Baseline Delta Gates passed
  20 : Manifest or required asset missing / SHA256 mismatch
  30 : GPU backend worker unavailable when running GPU suite modes
  40 : Hard Gate violation or baseline regression detected
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from synapse.bench._motion_runner.evaluators import (
    _detect_git_sha,
    _evaluate_clip,
)
from synapse.bench.motion_bench import (
    BaselineComparisonResult,
    MotionBenchGatePolicy,
    MotionBenchManifest,
    MotionBenchRenderer,
    MotionBenchScorecard,
    MotionBenchSuiteMode,
    compare_scorecard_to_baseline,
    stage_eval_subset_as_manifest,
)
from synapse.bench.motion_report import (
    export_motion_scorecard_to_traceboard,
    render_motion_bench_html,
)
from synapse.errors import AssetNotFoundError, BackendUnavailableError
from synapse.mocap.mocap_library import DEFAULT_GDRIVE_MOCAP_LIBRARY_URI, MocapLibraryClient
from synapse.mocap.motion_extract import (
    MotionBackendName,
)


def run_benchmark_suite(
    manifest: MotionBenchManifest,
    *,
    mode: MotionBenchSuiteMode,
    backends: list[MotionBackendName],
    renderer: MotionBenchRenderer,
    data_dir: Path | None,
    hero_rigs_dir: Path | None,
    baseline_path: Path | None,
    history_dir: Path | None,
    output_dir: Path,
    policy: MotionBenchGatePolicy | None = None,
    strict_real: bool = False,
) -> tuple[list[MotionBenchScorecard], BaselineComparisonResult]:
    """Execute MotionBench-v1 across requested *backends* and write JSON/HTML/Traceboard artifacts."""
    pol = policy or MotionBenchGatePolicy()
    clips = manifest.select_clips(mode)
    git_sha = _detect_git_sha()
    ts_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    scorecards: list[MotionBenchScorecard] = []
    for be in backends:
        outcomes = [
            _evaluate_clip(
                clip,
                mode=mode,
                backend=be,
                data_dir=data_dir,
                hero_rigs_dir=hero_rigs_dir,
                policy=pol,
                strict_real=strict_real,
            )
            for clip in clips
        ]
        sc = MotionBenchScorecard(
            manifest_version=manifest.version,
            suite_mode=mode,
            backend=be,
            renderer=renderer,
            git_sha=git_sha,
            timestamp_utc=ts_utc,
            outcomes=outcomes,
        )
        sc.recompute_aggregates()
        scorecards.append(sc)

    baseline_metrics: dict[str, float] | None = None
    if baseline_path is not None and baseline_path.is_file():
        b_raw = json.loads(baseline_path.read_text(encoding="utf-8"))
        agg = b_raw.get("aggregate_metrics") if isinstance(b_raw, dict) else None
        if isinstance(agg, dict):
            baseline_metrics = {
                str(k): float(v) for k, v in agg.items() if isinstance(v, (int, float))
            }

    primary = scorecards[0]
    comparison = compare_scorecard_to_baseline(primary, baseline_metrics, policy=pol)

    history: list[dict[str, Any]] = []
    if history_dir is not None and history_dir.is_dir():
        for hp in sorted(history_dir.glob("scorecard*.json")):
            try:
                history.append(json.loads(hp.read_text(encoding="utf-8")))
            except Exception:
                continue

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "scorecard.json").write_text(
        json.dumps(primary.to_dict(), indent=2), encoding="utf-8"
    )
    (output_dir / "delta_vs_baseline.json").write_text(
        json.dumps(comparison.to_dict(), indent=2), encoding="utf-8"
    )
    html_str = render_motion_bench_html(
        primary,
        comparison=comparison,
        history=history,
        extra_scorecards=scorecards[1:],
    )
    (output_dir / "report.html").write_text(html_str, encoding="utf-8")
    export_motion_scorecard_to_traceboard(primary, log_dir=output_dir / "traceboard")
    return scorecards, comparison


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run MotionBench-v1 evaluation suite.")
    parser.add_argument(
        "--manifest",
        default="benchmarks/motion_bench/manifest_v1.json",
        help="Path to MotionBench manifest JSON.",
    )
    parser.add_argument(
        "--extra-manifest",
        action="append",
        default=[],
        help="Optional additive side-manifest JSON path(s) (e.g. manifest_commercial_v1.json) to merge.",
    )
    parser.add_argument(
        "--commercial-only",
        action="store_true",
        default=False,
        help="Filter merged manifest clips to commercial_allowed=True (non-Mixamo) clips only.",
    )
    parser.add_argument(
        "--mode",
        choices=("fast", "cpu-replay", "gpu-nightly", "gpu-weekly-all"),
        default="fast",
        help=(
            "Execution tier (fast=<30s PR gate, cpu-replay=full replay subset/21 base clips, "
            "gpu-nightly=4-8 clips GPU, gpu-weekly-all=full manifest GPU)."
        ),
    )
    parser.add_argument(
        "--backends",
        default="gvhmr",
        help="Comma-separated extraction backends (e.g. gvhmr,prompthmr).",
    )
    parser.add_argument(
        "--renderer",
        choices=("fulgur", "caelum", "both"),
        default="fulgur",
        help="Renderer target (default: fulgur).",
    )
    parser.add_argument(
        "--data-dir", default="", help="Local directory of staged MotionBench-v1 assets."
    )
    parser.add_argument(
        "--hero-rigs-dir",
        default="",
        help="Optional directory containing Soldier.glb / Michelle.glb.",
    )
    parser.add_argument(
        "--baseline", default="", help="Optional baseline_v1.json for regression delta gate."
    )
    parser.add_argument(
        "--history-dir",
        default="",
        help="Optional directory containing historical scorecard*.json files.",
    )
    parser.add_argument(
        "--output-dir",
        default="motion_bench_out",
        help="Output directory for scorecard/HTML/Traceboard.",
    )
    parser.add_argument(
        "--eval-subset",
        default="",
        help=(
            "Optional curated eval subset manifest (e.g. benchmarks/motion_bench/eval_subset_v1.json) "
            "backed by Google Drive mocap shards."
        ),
    )
    parser.add_argument(
        "--eval-tier",
        default="nightly-8",
        help="Subset tier to evaluate when --eval-subset is given (default: nightly-8; 'all' for full subset).",
    )
    parser.add_argument(
        "--gdrive-library",
        default=DEFAULT_GDRIVE_MOCAP_LIBRARY_URI,
        help="Google Drive mocap library URI (or local mirror dir) for --eval-subset staging.",
    )
    parser.add_argument(
        "--subset-cache-dir",
        default="",
        help="Optional local directory to cache staged --eval-subset assets across runs.",
    )
    parser.add_argument("--json", action="store_true", help="Emit pure JSON summary to stdout.")
    args = parser.parse_args(argv)

    tmp_subset_ctx: tempfile.TemporaryDirectory[str] | None = None
    data_dir: Path | None = None
    try:
        if args.eval_subset:
            stage_dir_str = str(args.subset_cache_dir or args.data_dir).strip()
            if stage_dir_str:
                stage_dir = Path(stage_dir_str)
            else:
                tmp_subset_ctx = tempfile.TemporaryDirectory(prefix="motion_bench_subset_")
                stage_dir = Path(tmp_subset_ctx.name)
            prebuilt_manifest = stage_dir / "manifest_v1.json"
            if prebuilt_manifest.is_file() and args.data_dir and not args.subset_cache_dir:
                manifest = MotionBenchManifest.from_json(prebuilt_manifest)
            else:
                gdrive_lib = MocapLibraryClient(remote_uri=args.gdrive_library)
                manifest, _ = stage_eval_subset_as_manifest(
                    args.eval_subset,
                    output_dir=stage_dir,
                    gdrive_library=gdrive_lib,
                    eval_tier=None if args.eval_tier == "all" else args.eval_tier,
                    commercial_only=bool(args.commercial_only),
                    default_renderer=args.renderer,
                )
            data_dir = stage_dir
        else:
            manifest = MotionBenchManifest.from_json(args.manifest)
            data_dir = Path(args.data_dir) if args.data_dir else None
        if args.extra_manifest:
            merged_clips = list(manifest.clips)
            seen_ids = {c.clip_id for c in merged_clips}
            for extra_path in args.extra_manifest:
                extra_m = MotionBenchManifest.from_json(extra_path)
                for clip in extra_m.clips:
                    if clip.clip_id not in seen_ids:
                        merged_clips.append(clip)
                        seen_ids.add(clip.clip_id)
            manifest = MotionBenchManifest(
                version=manifest.version,
                drive_root=manifest.drive_root,
                default_renderer=manifest.default_renderer,
                clips=tuple(merged_clips),
            )
        if args.commercial_only:
            comm_clips = manifest.select_clips(commercial_only=True)
            manifest = MotionBenchManifest(
                version=manifest.version,
                drive_root=manifest.drive_root,
                default_renderer=manifest.default_renderer,
                clips=tuple(comm_clips),
            )
        if data_dir is not None and args.mode in ("gpu-nightly", "gpu-weekly-all"):
            asset_errs = manifest.verify_local_assets(data_dir, suite_mode=args.mode)
            if asset_errs:
                raise AssetNotFoundError(
                    f"MotionBench asset verification failed ({len(asset_errs)} errors): {asset_errs[0]}",
                    agent_fix_hint="Re-sync MotionBench-v1 assets from Google Drive and verify SHA256.",
                )

        valid_backends: dict[str, MotionBackendName] = {
            "gvhmr": "gvhmr",
            "prompthmr": "prompthmr",
            "wham": "wham",
            "sam3d_body": "sam3d_body",
        }
        backends: list[MotionBackendName] = [
            valid_backends[b.strip().lower()]
            for b in args.backends.split(",")
            if b.strip().lower() in valid_backends
        ] or ["gvhmr"]
        scorecards, comparison = run_benchmark_suite(
            manifest,
            mode=args.mode,
            backends=backends,
            renderer=args.renderer,
            data_dir=data_dir,
            hero_rigs_dir=Path(args.hero_rigs_dir) if args.hero_rigs_dir else None,
            baseline_path=Path(args.baseline) if args.baseline else None,
            history_dir=Path(args.history_dir) if args.history_dir else None,
            output_dir=Path(args.output_dir),
        )
    except AssetNotFoundError as exc:
        err_out = {
            "status": "error",
            "exit_code": 20,
            "error": str(exc),
            "agent_fix_hint": exc.agent_fix_hint,
        }
        sys.stdout.write((str(json.dumps(err_out) if args.json else str(exc))) + "\n")
        return 20
    except BackendUnavailableError as exc:
        err_out = {
            "status": "error",
            "exit_code": 30,
            "error": str(exc),
            "agent_fix_hint": exc.agent_fix_hint,
        }
        sys.stdout.write((str(json.dumps(err_out) if args.json else str(exc))) + "\n")
        return 30
    finally:
        if tmp_subset_ctx is not None:
            tmp_subset_ctx.cleanup()

    primary = scorecards[0]
    summary = {
        "status": "ok" if comparison.passed else "failed",
        "exit_code": comparison.exit_code,
        "mode": args.mode,
        "renderer": args.renderer,
        "backends": [sc.backend for sc in scorecards],
        "clip_count": len(primary.outcomes),
        "aggregate_metrics": primary.aggregate_metrics,
        "tier_scores": primary.tier_scores,
        "hard_violations": comparison.hard_violations,
        "delta_regressions": comparison.delta_regressions,
        "output_dir": str(Path(args.output_dir).resolve()),
    }
    if args.json:
        sys.stdout.write((str(json.dumps(summary, indent=2))) + "\n")
    else:
        sys.stdout.write(
            (
                f"[MotionBench-v1] {summary['status'].upper()} | mode={args.mode} renderer={args.renderer} "
                f"clips={summary['clip_count']} score={primary.aggregate_metrics.get('composite_score', 0.0):.2f}"
            )
            + "\n"
        )
    return comparison.exit_code
