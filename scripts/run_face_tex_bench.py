#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unified FaceTexBench-v1 & FaceTexBench-v2 runner (SYN-RFC-0072 & PLAN-FACE-TEX-BENCH-V2)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PYTHON_DIR = _REPO_ROOT / "python"
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from synapse.bench.face_tex_ablation import (
    ALL_STAGE_RECIPES,
    FaceTexAblationCell,
    FaceTexBenchManifestV2,
    FaceTexTrack,
    StageRecipeId,
    compute_ablation_delta_matrix,
    evaluate_fitzpatrick_fairness_gate,
    evaluate_track_b_real_capture,
    load_stage_recipes_yaml,
    run_stage_recipe_on_bundle,
)
from synapse.bench.face_tex_bench import (
    TRACKED_FACE_TEX_METRICS,
    FaceTexBenchManifest,
    FaceTexBenchScorecard,
    FaceTexBenchSuiteMode,
    aggregate_face_tex_scorecard,
    compare_face_tex_scorecard_to_baseline,
    evaluate_procedural_face_asset,
)
from synapse.bench.face_tex_report import (
    DiagnosticVideoArtifact,
    export_face_tex_scorecard_to_traceboard,
    render_expr_turntable_video,
    render_face_tex_bench_html,
    render_face_tex_bench_v2_html,
    render_light_sweep_360_video,
)
from synapse.bench.face_tex_rig import build_gt_facial_head, render_face_benchmark_bundle
from synapse.errors import SynapseError
from synapse.inspect.face_jev_critic import (
    FaceJevAuditReport,
    FaceJevCritic,
    FaceJevObservation,
    HttpFaceJevTransport,
    merge_face_jev_with_hard_gates,
)
from synapse.metrics.face_texture import compute_face_tex_pillar_scores
from synapse.recon.face_tex.schemas import CanonicalUVSpace, FaceTexRecipe


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run FaceTexBench-v1 or FaceTexBench-v2 benchmark.")
    p.add_argument("--version", choices=["v1", "v2"], default="v1")
    p.add_argument("--manifest", default="")
    p.add_argument(
        "--recipes-yaml",
        default=str(_REPO_ROOT / "benchmarks" / "face_tex_bench" / "recipes_v2.yaml"),
    )
    p.add_argument(
        "--mode",
        choices=["fast", "cpu-replay", "gpu-nightly", "gpu-weekly-all"],
        default="fast",
    )
    p.add_argument("--recipes", default="cpu_classical")
    p.add_argument("--stage-recipes", default="")
    p.add_argument("--tracks", default="")
    p.add_argument("--tiers", default="")
    p.add_argument("--resolution", type=int, default=128)
    p.add_argument("--render-size", type=int, default=96)
    p.add_argument(
        "--gt-uv-space",
        choices=["dervgen_head_v1", "gnm_v3"],
        default="dervgen_head_v1",
        help="Ground-truth canonical head UV space for Track A/B unbiased evaluation",
    )
    p.add_argument(
        "--gnm-weights",
        default="",
        help="Optional explicit path to official gnm_head.npz weights",
    )
    p.add_argument("--data-dir", default="")
    p.add_argument(
        "--allow-synthetic-fallback",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow synthetic Track B fallback when real captures are absent (default: True only for fast mode without --data-dir)",
    )
    p.add_argument("--baseline", default="")
    p.add_argument("--output-dir", default="")
    p.add_argument(
        "--commercial-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument(
        "--enable-face-jev",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument("--vlm-url", default="")
    p.add_argument("--render-videos", action="store_true")
    p.add_argument("--export-traceboard", action="store_true")
    p.add_argument("--json", action="store_true")
    return p.parse_args(argv)


def _compare_v2_to_baseline(
    suite_mode: str,
    model_lane: str,
    primary_stage: str,
    primary_metrics: dict[str, float],
    fairness_passed: bool,
    hard_violations: list[str],
    baseline_path: Path | None,
) -> tuple[dict[str, Any], int]:
    regressions: list[str] = []
    deltas: dict[str, dict[str, Any]] = {}

    if baseline_path is not None and baseline_path.is_file():
        raw = json.loads(baseline_path.read_text(encoding="utf-8"))
        base_metrics = (
            raw.get("baselines", {})
            .get(suite_mode, {})
            .get(model_lane, {})
            .get(primary_stage, {})
            .get("metrics", {})
        )
        for key, (direction, tol) in TRACKED_FACE_TEX_METRICS.items():
            if key not in base_metrics or key not in primary_metrics:
                continue
            cur_v = float(primary_metrics[key])
            base_v = float(base_metrics[key])
            diff = cur_v - base_v
            regressed = (diff < -tol) if direction == "higher_is_better" else (diff > tol)
            improved = (diff > tol) if direction == "higher_is_better" else (diff < -tol)
            deltas[key] = {
                "current": round(cur_v, 4),
                "baseline": round(base_v, 4),
                "delta": round(diff, 4),
                "tolerance": tol,
                "status": "regressed" if regressed else ("improved" if improved else "stable"),
            }
            if regressed:
                regressions.append(
                    f"{key}: cur={cur_v:.4f} vs base={base_v:.4f} (tol={tol}, {direction})"
                )

    all_passed = (len(hard_violations) == 0) and fairness_passed and (len(regressions) == 0)
    return {
        "passed": all_passed,
        "exit_code": 0 if all_passed else 40,
        "hard_violations": list(hard_violations),
        "fairness_passed": fairness_passed,
        "regressions": regressions,
        "deltas": deltas,
    }, (0 if all_passed else 40)


def _run_v1(args: argparse.Namespace) -> int:
    manifest_p = (
        args.manifest
        if args.manifest
        else str(_REPO_ROOT / "benchmarks" / "face_tex_bench" / "manifest_v1.json")
    )
    manifest = FaceTexBenchManifest.load(manifest_p)
    suite_mode = cast(FaceTexBenchSuiteMode, args.mode)
    tiers = tuple(t.strip() for t in args.tiers.split(",") if t.strip())
    assets = manifest.select_assets(suite_mode, tiers=tiers)
    if args.data_dir:
        manifest.verify_local_assets(Path(args.data_dir), assets)

    recipes = [cast(FaceTexRecipe, r.strip()) for r in args.recipes.split(",") if r.strip()]
    scorecards: list[FaceTexBenchScorecard] = []
    for recipe in recipes:
        outcomes = [
            evaluate_procedural_face_asset(
                a,
                recipe=recipe,
                resolution=args.resolution,
                commercial_only=bool(args.commercial_only),
            )
            for a in assets
        ]
        scorecards.append(aggregate_face_tex_scorecard(suite_mode, recipe, outcomes))

    baseline_p = Path(args.baseline) if args.baseline else None
    primary_cmp, exit_code = compare_face_tex_scorecard_to_baseline(scorecards[0], baseline_p)
    for sc in scorecards[1:]:
        _, sc_rc = compare_face_tex_scorecard_to_baseline(sc, baseline_p)
        if sc_rc != 0:
            exit_code = sc_rc

    output_paths: dict[str, str] = {}
    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for sc in scorecards:
            sc_p = out_dir / f"scorecard_{sc.recipe}.json"
            sc_p.write_text(json.dumps(sc.to_dict(), indent=2), encoding="utf-8")
            output_paths[f"scorecard_{sc.recipe}"] = str(sc_p)
        html_p = out_dir / "report.html"
        render_face_tex_bench_html(scorecards, primary_cmp, output_path=html_p)
        output_paths["report_html"] = str(html_p)
        if args.export_traceboard:
            tb_ok = export_face_tex_scorecard_to_traceboard(scorecards[0], out_dir / "traceboard")
            output_paths["traceboard_exported"] = str(tb_ok)

    payload: dict[str, Any] = {
        "status": "ok" if exit_code == 0 else "gate_failed",
        "version": "v1",
        "exit_code": exit_code,
        "suite_mode": suite_mode,
        "asset_count": len(assets),
        "scorecards": [sc.to_dict() for sc in scorecards],
        "comparison": primary_cmp,
        "output_paths": output_paths,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"FaceTexBench-v1 [{suite_mode}] assets={len(assets)} "
            f"primary={scorecards[0].recipe} score={scorecards[0].composite_score:.2f} "
            f"exit_code={exit_code}"
        )
    return exit_code


def _run_v2(args: argparse.Namespace) -> int:
    manifest_p = (
        args.manifest
        if args.manifest
        else str(_REPO_ROOT / "benchmarks" / "face_tex_bench" / "manifest_v2.json")
    )
    manifest = FaceTexBenchManifestV2.load(manifest_p)
    stage_specs = load_stage_recipes_yaml(args.recipes_yaml)
    suite_mode = cast(FaceTexBenchSuiteMode, args.mode)

    tracks = tuple(cast(FaceTexTrack, t.strip()) for t in args.tracks.split(",") if t.strip())
    tiers = tuple(t.strip() for t in args.tiers.split(",") if t.strip())
    assets = manifest.select_assets(suite_mode, tracks=tracks, tiers=tiers)

    lanes = [cast(FaceTexRecipe, r.strip()) for r in args.recipes.split(",") if r.strip()]
    if args.stage_recipes:
        chosen_stages = [
            cast(StageRecipeId, s.strip())
            for s in args.stage_recipes.split(",")
            if s.strip() in ALL_STAGE_RECIPES
        ]
    elif suite_mode == "fast":
        chosen_stages = ["R0_raw_uv_bake", "R5_cross_topo_glb"]
    else:
        chosen_stages = [
            "R0_raw_uv_bake",
            "R1_laplacian_delight",
            "R3_full_pbr_2k",
            "R5_cross_topo_glb",
        ]
    primary_stage = chosen_stages[-1]

    critic: FaceJevCritic | None = None
    if args.enable_face_jev:
        critic = (
            FaceJevCritic(transport=HttpFaceJevTransport(args.vlm_url))
            if args.vlm_url
            else FaceJevCritic()
        )

    cells: list[FaceTexAblationCell] = []
    jev_reports: list[FaceJevAuditReport] = []
    videos: list[DiagnosticVideoArtifact] = []
    primary_hard_violations: list[str] = []

    out_dir = Path(args.output_dir) if args.output_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    gt_uv_space = cast(CanonicalUVSpace, getattr(args, "gt_uv_space", "dervgen_head_v1"))
    gnm_weights_raw = str(getattr(args, "gnm_weights", "") or "").strip()
    gnm_weights_path: str | None = gnm_weights_raw if gnm_weights_raw else None
    data_dir_raw = str(getattr(args, "data_dir", "") or "").strip()
    data_dir_path: Path | None = Path(data_dir_raw) if data_dir_raw else None
    allow_synth_arg = getattr(args, "allow_synthetic_fallback", None)
    allow_track_b_synth = (
        bool(allow_synth_arg)
        if allow_synth_arg is not None
        else (suite_mode == "fast" and data_dir_path is None)
    )
    strict_track_b_capture = not allow_track_b_synth

    for idx, asset in enumerate(assets):
        if asset.track == "track_a_3d_gt":
            gt = build_gt_facial_head(
                asset.asset_id,
                skin_profile=asset.skin_profile,
                resolution=args.resolution,
                uv_space=gt_uv_space,
                seed=100 + idx,
                oily_tzone_boost=asset.oily_tzone_boost,
                age_wrinkle_strength=asset.age_wrinkle_strength,
                gnm_weights_path=gnm_weights_path,
            )
            bundle = render_face_benchmark_bundle(
                gt,
                input_rig=asset.input_rig,
                input_lights=asset.input_lights,
                render_size=args.render_size,
                orbit_frames=6,
                add_glasses_occluder=asset.has_glasses_occlusion,
            )
            stage_cache: dict[tuple[Any, ...], tuple[Any, Any, Any]] = {}
            packs_for_video: list[tuple[str, Any]] = [("GT 3D", gt.gt_pack)]
            for lane in lanes:
                for st_id in chosen_stages:
                    cell = run_stage_recipe_on_bundle(
                        asset,
                        bundle,
                        stage_spec=stage_specs[st_id],
                        model_lane=lane,
                        uv_resolution=args.resolution,
                        commercial_only=bool(args.commercial_only),
                        eval_view_indices=(1,),
                        stage123_cache=stage_cache,
                        gnm_weights_path=gnm_weights_path,
                    )
                    if st_id == primary_stage and critic is not None:
                        jrep = critic.audit(
                            FaceJevObservation(
                                asset_id=asset.asset_id,
                                metrics=cell.report,
                                albedo_uv=(
                                    cell.reconstructed_pack.albedo
                                    if cell.reconstructed_pack is not None
                                    else None
                                ),
                                neck_mask=gt.regions["neck_scalp"],
                                face_core_mask=np.clip(1.0 - gt.regions["neck_scalp"], 0.0, 1.0),
                            )
                        )
                        cell.report.face_jev_cleanliness_score = jrep.cleanliness_score
                        compute_face_tex_pillar_scores(cell.report)
                        final_ok, merged_viols = merge_face_jev_with_hard_gates(
                            jrep, cell.hard_violations
                        )
                        cell.passed = final_ok
                        cell.hard_violations = merged_viols
                        jev_reports.append(jrep)
                    if st_id == primary_stage:
                        primary_hard_violations.extend(
                            f"{asset.asset_id}({lane}): {v}" for v in cell.hard_violations
                        )
                    if idx == 0 and lane == lanes[0] and cell.reconstructed_pack is not None:
                        packs_for_video.append((st_id, cell.reconstructed_pack))
                    cells.append(cell)

            if (
                args.render_videos
                and idx == 0
                and out_dir is not None
                and len(packs_for_video) >= 2
            ):
                vid_dir = out_dir / "videos"
                videos.append(
                    render_light_sweep_360_video(
                        gt, packs_for_video[:4], vid_dir, n_frames=16, render_size=args.render_size
                    )
                )
                videos.append(
                    render_expr_turntable_video(
                        gt,
                        packs_for_video[-1][1],
                        vid_dir,
                        n_frames=12,
                        render_size=args.render_size,
                    )
                )
        else:
            # Track B real-capture evaluation (primary stage)
            for lane in lanes:
                cell = evaluate_track_b_real_capture(
                    asset,
                    stage_spec=stage_specs[primary_stage],
                    model_lane=lane,
                    uv_resolution=args.resolution,
                    render_size=args.render_size,
                    commercial_only=bool(args.commercial_only),
                    gt_uv_space=gt_uv_space,
                    gnm_weights_path=gnm_weights_path,
                    data_dir=data_dir_path,
                    allow_synthetic_fallback=allow_track_b_synth,
                    strict_real_capture=strict_track_b_capture,
                )
                if critic is not None:
                    jrep = critic.audit(
                        FaceJevObservation(asset_id=asset.asset_id, metrics=cell.report)
                    )
                    cell.report.face_jev_cleanliness_score = jrep.cleanliness_score
                    compute_face_tex_pillar_scores(cell.report)
                    final_ok, merged_viols = merge_face_jev_with_hard_gates(
                        jrep, cell.hard_violations
                    )
                    cell.passed = final_ok
                    cell.hard_violations = merged_viols
                    jev_reports.append(jrep)
                primary_hard_violations.extend(
                    f"{asset.asset_id}({lane}): {v}" for v in cell.hard_violations
                )
                cells.append(cell)

    ablation_matrix = compute_ablation_delta_matrix(cells)
    fairness = evaluate_fitzpatrick_fairness_gate(cells, stage_recipe=primary_stage)

    prim_cells = [c for c in cells if c.stage_recipe == primary_stage and c.model_lane == lanes[0]]
    prim_metrics = {
        k: round(float(np.mean([c.report.to_flat_metrics().get(k, 0.0) for c in prim_cells])), 4)
        for k in TRACKED_FACE_TEX_METRICS
    }
    baseline_p = Path(args.baseline) if args.baseline else None
    cmp_res, exit_code = _compare_v2_to_baseline(
        suite_mode,
        lanes[0],
        primary_stage,
        prim_metrics,
        bool(fairness["fairness_passed"]),
        primary_hard_violations,
        baseline_p,
    )

    output_paths: dict[str, str] = {}
    if out_dir is not None:
        sc_p = out_dir / "scorecards_v2.json"
        sc_p.write_text(json.dumps([c.to_dict() for c in cells], indent=2), encoding="utf-8")
        output_paths["scorecards_v2"] = str(sc_p)

        ab_p = out_dir / "ablation_deltas.json"
        ab_p.write_text(json.dumps(ablation_matrix, indent=2), encoding="utf-8")
        output_paths["ablation_deltas"] = str(ab_p)

        fair_p = out_dir / "fairness_neg_ft09.json"
        fair_p.write_text(json.dumps(fairness, indent=2), encoding="utf-8")
        output_paths["fairness_neg_ft09"] = str(fair_p)

        if jev_reports:
            jev_p = out_dir / "face_jev_audit.json"
            jev_p.write_text(
                json.dumps([j.to_dict() for j in jev_reports], indent=2), encoding="utf-8"
            )
            output_paths["face_jev_audit"] = str(jev_p)

        html_p = out_dir / "report.html"
        render_face_tex_bench_v2_html(
            suite_mode=suite_mode,
            cells=cells,
            ablation_matrix=ablation_matrix,
            fairness_summary=fairness,
            jev_reports=jev_reports,
            videos=videos,
            baseline_comparison=cmp_res,
            output_path=html_p,
        )
        output_paths["report_html"] = str(html_p)
        for vid in videos:
            if vid.mp4_path:
                output_paths[f"video_{vid.name}"] = vid.mp4_path
            if vid.strip_png_path:
                output_paths[f"strip_{vid.name}"] = vid.strip_png_path

    payload: dict[str, Any] = {
        "status": "ok" if exit_code == 0 else "gate_failed",
        "version": "v2",
        "exit_code": exit_code,
        "suite_mode": suite_mode,
        "asset_count": len(assets),
        "primary_lane": lanes[0],
        "primary_stage": primary_stage,
        "primary_metrics": prim_metrics,
        "ablation_matrix": ablation_matrix,
        "fairness_neg_ft09": fairness,
        "face_jev_count": len(jev_reports),
        "comparison": cmp_res,
        "output_paths": output_paths,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"FaceTexBench-v2 [{suite_mode}] assets={len(assets)} "
            f"primary={lanes[0]}/{primary_stage} score={prim_metrics['composite_score']:.2f} "
            f"light_flip={prim_metrics['light_flip_albedo_delta_e00']:.2f} "
            f"fairness_spread={fairness['max_min_spread']:.2f} exit_code={exit_code}"
        )
    return exit_code


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return _run_v2(args) if args.version == "v2" else _run_v1(args)
    except SynapseError as exc:
        err = {
            "status": "error",
            "exit_code": int(exc.exit_code),
            "error_type": type(exc).__name__,
            "message": str(exc),
            "agent_fix_hint": exc.agent_fix_hint,
        }
        if args.json:
            print(json.dumps(err, indent=2))
        else:
            print(f"Error [{int(exc.exit_code)}]: {exc}", file=sys.stderr)
        return int(exc.exit_code)


if __name__ == "__main__":
    sys.exit(main())
