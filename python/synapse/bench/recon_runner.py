"""Unified ReconBench-v1 multi-model × multi-recipe execution engine (PR-RB10).

Shared Tier-3 core consumed by ``scripts/run_recon_bench.py``, the ``synapse bench recon``
CLI subcommand, and the ``recon_bench_eval`` JobBundleWorker stage.
"""

from __future__ import annotations

import base64
import json
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from synapse.bench.recon_bench import (
    AssetEvalOutcome,
    ReconBaselineComparisonResult,
    ReconBenchAsset,
    ReconBenchGatePolicy,
    ReconBenchManifest,
    ReconBenchRenderer,
    ReconBenchScorecard,
    ReconBenchSuiteMode,
    audit_recon_simhash_zero_collision,
    compare_recon_scorecard_to_baseline,
)
from synapse.bench.recon_report import (
    export_recon_scorecard_to_traceboard,
    render_recon_bench_html,
)
from synapse.bench.whitebox_rig import (
    CameraRigPreset,
    assert_novel_views_disjoint,
    build_camera_rig,
    generate_recon_bench_procedural_mesh,
    render_whitebox_views_software,
)
from synapse.errors import AssetNotFoundError, BackendUnavailableError, ContractValidationError
from synapse.inspect.mesh_align_3d import align_mesh_to_gt
from synapse.metrics.recon_fidelity import (
    ShadingMode,
    compute_intrinsic_mesh_quality,
    compute_novel_view_visual_metrics,
    evaluate_recon_fidelity,
)
from synapse.recon.bench_adapters import RECON_ADAPTER_REGISTRY
from synapse.recon.postprocess_pipeline import (
    ReconPipelineRecipe,
    execute_recon_recipe,
    load_recipes_file,
)
from synapse.recon.preprocess import ReconStageContext
from synapse.render_core.mesh import load_obj, weld_positional_topology


def _encode_png_rgb_b64(rgb: np.ndarray) -> str:
    from synapse.io.png import encode_png_stdlib

    arr = np.asarray(rgb, dtype=np.uint8)
    return base64.b64encode(encode_png_stdlib(arr)).decode("ascii")


def _detect_git_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


@dataclass(frozen=True)
class PreflightSmokeResult:
    """Result of the 3-asset preflight smoke gate preventing blind GPU runs (PLAN-M87)."""

    model_id: str
    passed: bool
    checked_assets: tuple[str, ...]
    failures: tuple[str, ...]
    remediation_hints: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "passed": self.passed,
            "checked_assets": list(self.checked_assets),
            "failures": list(self.failures),
            "remediation_hints": list(self.remediation_hints),
        }


def run_recon_preflight_smoke(
    model_id: str,
    sample_meshes: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    max_roughness_var: float = 0.35,
    min_bbox_flatness: float = 0.03,
) -> PreflightSmokeResult:
    """Validate 2-3 smoke-test predicted meshes before launching a full 24-asset GPU sweep.

    Catches catastrophic environment / post-processing regressions immediately:
    - Broken export contract (NaN, empty faces, zero-volume collapse);
    - High ``surface_roughness_var > 0.35`` (cleanly separates sharp 90-deg hard-surface
      primitives ``<= 0.25`` from mixed-winding O-Voxel normal tears ``>= 0.50``);
    - Flat-card / pancake collapse (``min_extent / max_extent < 0.03`` on volumetric assets).
    """
    failures: list[str] = []
    hints: list[str] = []
    checked = tuple(sorted(sample_meshes.keys()))
    if not checked:
        return PreflightSmokeResult(
            model_id=model_id,
            passed=False,
            checked_assets=(),
            failures=("preflight_empty: no smoke meshes provided",),
            remediation_hints=("Run 2-3 hero assets (e.g. R08, R14, R15) before full sweep.",),
        )

    for aid in checked:
        verts, faces = sample_meshes[aid]
        v = np.asarray(verts, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int64)
        q = compute_intrinsic_mesh_quality(v, f)
        if q.get("glb_export_contract_pass", 0.0) < 0.5:
            failures.append(f"{aid}: export_contract_failed (verts={len(v)}, faces={len(f)})")
            hints.append("Check model decoder dtype/NaN handling and non-empty mesh extraction.")
            continue
        rough = float(q.get("surface_roughness_var", 0.0))
        if rough > max_roughness_var:
            failures.append(
                f"{aid}: surface_roughness_var={rough:.4f} > {max_roughness_var:.2f} "
                "(suspected mixed face winding / normal tears)"
            )
            hints.append(
                "Verify sparse conv backend (e.g. FlexGEMM not spconv) and enable "
                "winding-preserving remeshing (CuMesh / consistent orientation) before QEM."
            )
        span = np.max(v, axis=0) - np.min(v, axis=0)
        max_dim = float(np.max(span))
        min_dim = float(np.min(span))
        flatness = min_dim / max(max_dim, 1e-8)
        if flatness < min_bbox_flatness:
            failures.append(
                f"{aid}: bbox_flatness={flatness:.4f} < {min_bbox_flatness:.2f} "
                "(suspected flat-card / 2D-plane collapse)"
            )
            hints.append(
                "Check image preprocessing alpha mask compositing and vision encoder "
                "(DINOv2/DINOv3 RoPE) version compatibility."
            )

    dedup_hints = tuple(dict.fromkeys(hints))
    return PreflightSmokeResult(
        model_id=model_id,
        passed=len(failures) == 0,
        checked_assets=checked,
        failures=tuple(failures),
        remediation_hints=dedup_hints,
    )


def _classify_outcome_failure(
    report: Any,
    alignment_warning: str | None,
) -> str | None:
    if alignment_warning is not None:
        return "alignment_warning"
    if not report.tier0_topology_passed:
        return "topology_failure"
    if report.sim3_chamfer_mm is not None and report.sim3_chamfer_mm > 25.0:
        return "geometric_collapse"
    return None


@dataclass(frozen=True)
class ReconBenchRunConfig:
    """Configuration for one stateless ReconBench-v1 execution."""

    manifest_path: Path
    recipes_path: Path
    mode: ReconBenchSuiteMode = "fast"
    renderer: ReconBenchRenderer = "fulgur"
    shading_mode: ShadingMode = "clay_matte"
    models: tuple[str, ...] = ("replay",)
    recipes: tuple[str, ...] = ("raw_baseline", "post_meshopt_game")
    tiers: tuple[str, ...] = ()
    commercial_only: bool = False
    data_dir: Path | None = None
    baseline_path: Path | None = None
    output_dir: Path | None = None
    serving_url: str = ""
    train_simhashes: tuple[int, ...] = ()
    eval_resolution: int = 64
    surface_samples: int = 1024
    allow_synthetic_replay: bool = False
    strict_real: bool = False
    render_thumbnails: bool = True
    export_traceboard: bool = False


def _load_gt_mesh(asset: ReconBenchAsset, data_dir: Path | None) -> tuple[np.ndarray, np.ndarray]:
    if data_dir is not None and asset.gt_mesh_relpath:
        p = data_dir / asset.gt_mesh_relpath
        if p.is_file() and p.suffix.lower() == ".obj":
            md = load_obj(p)
            return md.vertices.astype(np.float32), md.faces.astype(np.int32)
    recipe = asset.procedural_recipe or "chamfer_cube"
    return generate_recon_bench_procedural_mesh(recipe, metric_height_m=asset.metric_height_m)


def _measure_cross_renderer_iou(
    verts: np.ndarray,
    faces: np.ndarray,
    ev_rig: Any,
    primary_views: list[Any],
    *,
    strict_real: bool = False,
) -> float | None:
    """Measure dual-renderer silhouette IoU strictly from two distinct hardware renderers.

    Never compares ``render_whitebox_views_software(..., clay_matte)`` against
    ``render_whitebox_views_software(..., clay_normal)`` (same rasterizer = tautological 1.0).
    In CPU/software mode without dual hardware AOVs, returns ``None`` (unverified); when
    ``strict_real=True``, raises :class:`BackendUnavailableError` (Exit 30).
    """
    _ = (verts, faces, ev_rig, primary_views)
    if strict_real:
        raise BackendUnavailableError(
            "ReconBench strict_real=True renderer='both' requires live Fulgur + Caelum hardware AOV renders.",
            agent_fix_hint="Provide dual hardware AOV renders rather than software whitebox silhouettes (NEG-239-11).",
        )
    return None


def _synthesize_fast_replay_mesh(
    asset: ReconBenchAsset,
    gt_verts: np.ndarray,
    gt_faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    wv, wf = weld_positional_topology(gt_verts.astype(np.float32), gt_faces.astype(np.int32))
    seed = abs(hash(f"recon_fast_{asset.asset_id}")) % (2**31)
    rng = np.random.default_rng(seed)
    perturbed = wv.astype(np.float64) * 1.01 + rng.normal(0.0, 0.0025, size=wv.shape)
    return perturbed.astype(np.float32), wf.astype(np.int32)


def _load_baseline_metrics(
    baseline_path: Path | None,
    *,
    mode: str,
    model_id: str,
    recipe_id: str,
) -> dict[str, float] | None:
    if baseline_path is None or not baseline_path.is_file():
        return None
    raw = json.loads(baseline_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None
    # Support nested baseline[mode][f"{model_id}:{recipe_id}"] or flat dict
    mode_block = raw.get(mode)
    if isinstance(mode_block, dict):
        pair = mode_block.get(f"{model_id}:{recipe_id}") or mode_block.get(model_id)
        if isinstance(pair, dict):
            return {str(k): float(v) for k, v in pair.items() if isinstance(v, (int, float))}
    if "sim3_chamfer_mm" in raw or "composite_score" in raw:
        return {str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float))}
    return None


def run_recon_bench(
    config: ReconBenchRunConfig,
    *,
    policy: ReconBenchGatePolicy | None = None,
    recon_transport: Any | None = None,
    preprocess_transport: Any | None = None,
) -> dict[str, Any]:
    """Execute ReconBench-v1 across ``models × recipes`` and return structured verdict envelope."""
    manifest = ReconBenchManifest.from_json(config.manifest_path)
    all_recipes = load_recipes_file(config.recipes_path)

    selected_recipes: list[ReconPipelineRecipe] = []
    for rid in config.recipes:
        if rid not in all_recipes:
            raise ContractValidationError(
                f"Unknown recipe '{rid}'. Valid: {sorted(all_recipes)}",
                agent_fix_hint="Pass recipe IDs defined in benchmarks/recon_bench/recipes_v1.yaml.",
            )
        selected_recipes.append(all_recipes[rid])

    assets = manifest.select_assets(
        config.mode,
        tiers=config.tiers or None,
        commercial_only=config.commercial_only,
    )
    if not assets:
        raise AssetNotFoundError(
            f"No ReconBench assets matched mode={config.mode!r}, tiers={config.tiers!r}.",
            agent_fix_hint="Check manifest suites and tier filter.",
        )

    # NEG-RB02: SimHash64 zero-collision anti-contamination guard
    audit_recon_simhash_zero_collision(assets, config.train_simhashes, min_hamming=6)

    # Verify local assets when running strict data-backed modes
    if config.mode in ("gpu-nightly", "gpu-weekly-all") and config.data_dir is not None:
        errs = manifest.verify_local_assets(config.data_dir, suite_mode=config.mode)
        if errs:
            raise AssetNotFoundError(
                "ReconBench asset verification failed: " + "; ".join(errs[:5]),
                agent_fix_hint="Stage missing assets via scripts/build_recon_bench_dataset.py or rclone.",
            )

    # Fail-closed GPU model check in GPU suite modes (NEG-RB04)
    for mid in config.models:
        if mid not in RECON_ADAPTER_REGISTRY:
            raise ContractValidationError(
                f"Unknown ReconBench model '{mid}'. Valid: {sorted(RECON_ADAPTER_REGISTRY)}",
                agent_fix_hint="Select registered model IDs from RECON_ADAPTER_REGISTRY.",
            )
        spec = RECON_ADAPTER_REGISTRY[mid]
        if config.commercial_only and not spec.commercial_allowed:
            raise ContractValidationError(
                f"Model '{mid}' is not commercially licensed (NEG-RB01).",
                agent_fix_hint="Remove non-commercial models or omit --commercial-only.",
            )
        if (
            config.mode in ("gpu-nightly", "gpu-weekly-all")
            and spec.requires_gpu
            and not config.serving_url
            and recon_transport is None
        ):
            raise BackendUnavailableError(
                f"GPU suite mode '{config.mode}' requires live serving for '{mid}' (NEG-RB04).",
                agent_fix_hint="Pass --serving-url http://127.0.0.1:8080 or run on a Colab GPU node.",
            )

    pol = policy or ReconBenchGatePolicy()
    git_sha = _detect_git_sha()
    ts_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Pre-load GT meshes & render held-out evaluation views once per asset
    asset_cache: dict[str, dict[str, Any]] = {}
    for asset in assets:
        gt_v, gt_f = _load_gt_mesh(asset, config.data_dir)
        vmin = np.min(gt_v, axis=0)
        vmax = np.max(gt_v, axis=0)
        center = tuple(float(x) for x in (0.5 * (vmin + vmax)))
        bsphere = float(np.max(np.linalg.norm(gt_v - np.asarray(center), axis=1)))
        in_rig_preset: CameraRigPreset = (
            "rig_4v_ortho" if config.mode == "fast" else asset.default_camera_rig  # type: ignore[assignment]
        )
        in_rig = build_camera_rig(
            in_rig_preset,
            bbox_center=(center[0], center[1], center[2]),
            bsphere_radius=bsphere,
            width=config.eval_resolution,
            height=config.eval_resolution,
        )
        ev_rig = build_camera_rig(
            "rig_eval_novel_12v",
            bbox_center=(center[0], center[1], center[2]),
            bsphere_radius=bsphere,
            width=config.eval_resolution,
            height=config.eval_resolution,
        )
        # NEG-RB03 hard separation check against the full 12-view novel rig
        assert_novel_views_disjoint(in_rig, ev_rig, min_angle_deg=15.0)
        # In fast mode, slice evaluation rig to 3 representative views BEFORE rendering (<12s budget)
        if config.mode == "fast":
            ev_rig_sub = type(ev_rig)(
                preset=ev_rig.preset,
                width=ev_rig.width,
                height=ev_rig.height,
                fov_deg=ev_rig.fov_deg,
                fx=ev_rig.fx,
                fy=ev_rig.fy,
                cx=ev_rig.cx,
                cy=ev_rig.cy,
                radius=ev_rig.radius,
                target=ev_rig.target,
                convention=ev_rig.convention,
                views=ev_rig.views[:3],
            )
            in_rig_render = (
                type(in_rig)(
                    preset=in_rig.preset,
                    width=in_rig.width,
                    height=in_rig.height,
                    fov_deg=in_rig.fov_deg,
                    fx=in_rig.fx,
                    fy=in_rig.fy,
                    cx=in_rig.cx,
                    cy=in_rig.cy,
                    radius=in_rig.radius,
                    target=in_rig.target,
                    convention=in_rig.convention,
                    views=in_rig.views[:1],
                )
                if config.models == ("replay",)
                else in_rig
            )
        else:
            ev_rig_sub = ev_rig
            in_rig_render = in_rig

        in_views = render_whitebox_views_software(
            gt_v, gt_f, in_rig_render, shading_mode=config.shading_mode
        )
        ev_views = render_whitebox_views_software(
            gt_v, gt_f, ev_rig_sub, shading_mode=config.shading_mode
        )
        asset_cache[asset.asset_id] = {
            "gt_v": gt_v,
            "gt_f": gt_f,
            "in_rig": in_rig_render,
            "in_views": in_views,
            "ev_rig": ev_rig_sub,
            "ev_views": ev_views,
        }

    scorecards: list[ReconBenchScorecard] = []
    comparisons: dict[str, ReconBaselineComparisonResult] = {}
    worst_exit = 0

    for model_id in config.models:
        spec = RECON_ADAPTER_REGISTRY[model_id]
        for recipe in selected_recipes:
            sc = ReconBenchScorecard(
                manifest_version=manifest.version,
                suite_mode=config.mode,
                model_id=model_id,
                recipe_id=recipe.recipe_id,
                renderer=config.renderer,
                shading_mode=config.shading_mode,
                git_sha=git_sha,
                timestamp_utc=ts_utc,
                commercial_allowed=spec.commercial_allowed,
            )

            for asset in assets:
                cached = asset_cache[asset.asset_id]
                gt_v = cached["gt_v"]
                gt_f = cached["gt_f"]
                in_rig = cached["in_rig"]
                in_views = cached["in_views"]
                ev_rig = cached["ev_rig"]
                ev_views = cached["ev_views"]

                base_ctx = ReconStageContext(
                    asset_id=asset.asset_id,
                    views_rgba=[v.rgba for v in in_views],
                    camera_rig=in_rig.to_dict(),
                    topology_policy=asset.topology_policy,
                    shading_mode=config.shading_mode,
                    is_humanoid=asset.is_humanoid,
                    is_symmetric_x=asset.is_symmetric_x,
                )

                recon_params: dict[str, Any] = {
                    "serving_url": config.serving_url,
                    "transport": recon_transport,
                    "grid_res": 24 if config.mode == "fast" else 32,
                }
                if model_id == "replay":
                    replay_file = (
                        (config.data_dir / asset.replay_mesh_relpath)
                        if (config.data_dir is not None and asset.replay_mesh_relpath)
                        else None
                    )
                    if replay_file is not None and replay_file.is_file():
                        recon_params["replay_mesh_path"] = str(replay_file)
                    elif config.strict_real:
                        raise BackendUnavailableError(
                            f"ReconBench strict_real=True forbids synthetic perturbed-GT replay on {asset.asset_id!r}.",
                            agent_fix_hint="Run real 3D model weights via Foundary serving sidecar (NEG-239-11).",
                        )
                    elif config.mode == "fast" or config.allow_synthetic_replay:
                        # Inject deterministic fast-replay mesh directly via synthetic transport
                        rv, rf = _synthesize_fast_replay_mesh(asset, gt_v, gt_f)

                        def _fast_replay(
                            c: ReconStageContext,
                            _p: dict[str, Any],
                            _v: np.ndarray = rv,
                            _f: np.ndarray = rf,
                        ) -> ReconStageContext:
                            c.mesh_vertices = _v
                            c.mesh_faces = _f
                            c.stage_metadata["recon"] = {
                                "model_id": "replay",
                                "source": "fast_fixture",
                            }
                            return c

                        # Run pre -> synthetic replay -> post cleanly
                        from synapse.recon.postprocess_pipeline import run_postprocess_chain
                        from synapse.recon.preprocess import run_preprocess_chain

                        after_pre = run_preprocess_chain(
                            base_ctx, recipe.pre_stages, transport=preprocess_transport
                        )
                        after_recon = _fast_replay(after_pre, {})
                        out_ctx = run_postprocess_chain(after_recon, recipe.post_stages)
                    else:
                        raise AssetNotFoundError(
                            f"Missing replay mesh for '{asset.asset_id}' under {config.data_dir}.",
                            agent_fix_hint="Generate replay pack via build_recon_bench_dataset.py --emit-replay-pack.",
                        )
                if not (
                    model_id == "replay"
                    and (config.mode == "fast" or config.allow_synthetic_replay)
                    and "replay_mesh_path" not in recon_params
                ):
                    out_ctx = execute_recon_recipe(
                        base_ctx,
                        model_id,
                        recipe,
                        commercial_only=config.commercial_only,
                        recon_params=recon_params,
                        preprocess_transport=preprocess_transport,
                    )

                assert out_ctx.mesh_vertices is not None
                assert out_ctx.mesh_faces is not None
                pred_v = out_ctx.mesh_vertices
                pred_f = out_ctx.mesh_faces

                # Step 0: Canonical SE(3) + Sim(3) registration
                aln = align_mesh_to_gt(
                    pred_v,
                    pred_f,
                    gt_v,
                    gt_f,
                    n_samples=min(config.surface_samples, 512 if config.mode == "fast" else 1024),
                    coarse_samples=160 if config.mode == "fast" else 256,
                    top_k_starts=2 if config.mode == "fast" else 8,
                    max_icp_iters=12 if config.mode == "fast" else 25,
                )

                # Held-out novel view re-rendering on Sim(3)-aligned mesh
                pred_ev_views = render_whitebox_views_software(
                    aln.aligned_verts_sim3, pred_f, ev_rig, shading_mode=config.shading_mode
                )
                novel_vis = compute_novel_view_visual_metrics(
                    [v.rgba[..., :3] for v in pred_ev_views],
                    [v.rgba[..., :3] for v in ev_views],
                    [v.mask for v in pred_ev_views],
                    [v.mask for v in ev_views],
                    pred_depths=[v.depth for v in pred_ev_views],
                    gt_depths=[v.depth for v in ev_views],
                    pred_normals=[v.normal for v in pred_ev_views],
                    gt_normals=[v.normal for v in ev_views],
                )

                quad_score = out_ctx.stage_metadata.get("quad_retopo", {}).get(
                    "quad_score_composite"
                )
                report = evaluate_recon_fidelity(
                    aln.aligned_verts_sim3,
                    pred_f,
                    gt_v,
                    gt_f,
                    topology_policy=asset.topology_policy,
                    shading_mode=config.shading_mode,
                    metric_scale_abs_err=aln.metric_scale_abs_err,
                    evaluate_metric_scale=spec.metric_scale_calibrated,
                    is_humanoid=asset.is_humanoid,
                    anatomy_rois=asset.anatomy_rois or None,
                    novel_view_metrics=novel_vis,
                    quad_score_composite=quad_score,
                    cross_renderer_iou=(
                        _measure_cross_renderer_iou(
                            aln.aligned_verts_sim3,
                            pred_f,
                            ev_rig,
                            pred_ev_views,
                            strict_real=config.strict_real,
                        )
                        if config.renderer == "both"
                        else None
                    ),
                    n_samples=config.surface_samples,
                )
                viols = pol.evaluate_asset_hard_gates(report, asset)
                fail_cat = _classify_outcome_failure(report, aln.alignment_warning)

                pre_sec = sum(
                    v for k, v in out_ctx.stage_timings_sec.items() if k.startswith("pre:")
                )
                rec_sec = sum(
                    v for k, v in out_ctx.stage_timings_sec.items() if k.startswith("recon:")
                )
                post_sec = sum(
                    v for k, v in out_ctx.stage_timings_sec.items() if k.startswith("post:")
                )

                thumbs: dict[str, str] = {}
                if config.render_thumbnails and in_views and ev_views and pred_ev_views:
                    thumbs = {
                        "Input Whitebox": _encode_png_rgb_b64(in_views[0].rgba[..., :3]),
                        "GT Novel View": _encode_png_rgb_b64(ev_views[0].rgba[..., :3]),
                        "Pred Novel View": _encode_png_rgb_b64(pred_ev_views[0].rgba[..., :3]),
                    }

                sc.outcomes.append(
                    AssetEvalOutcome(
                        asset_id=asset.asset_id,
                        asset_name=asset.name,
                        tier=asset.tier,
                        report=report,
                        pre_sec=pre_sec,
                        recon_sec=rec_sec,
                        post_sec=post_sec,
                        peak_vram_gb=out_ctx.stage_metadata.get("recon", {}).get("peak_vram_gb"),
                        hard_violations=viols,
                        preview_thumbnails_b64=thumbs,
                        alignment_warning=aln.alignment_warning,
                        failure_category=fail_cat,
                    )
                )

            sc.recompute_aggregates()
            scorecards.append(sc)
            pair_key = f"{model_id}:{recipe.recipe_id}"
            base_m = _load_baseline_metrics(
                config.baseline_path,
                mode=config.mode,
                model_id=model_id,
                recipe_id=recipe.recipe_id,
            )
            cmp = compare_recon_scorecard_to_baseline(sc, base_m, policy=pol)
            comparisons[pair_key] = cmp
            if cmp.exit_code != 0:
                worst_exit = max(worst_exit, cmp.exit_code)

    out_paths: dict[str, str] = {}
    tb_exported = False
    if config.output_dir is not None:
        odir = config.output_dir
        odir.mkdir(parents=True, exist_ok=True)
        for sc in scorecards:
            sp = odir / f"scorecard_{sc.model_id}_{sc.recipe_id}.json"
            sp.write_text(json.dumps(sc.to_dict(), indent=2), encoding="utf-8")
        html_path = odir / "report.html"
        primary_cmp = comparisons.get(f"{scorecards[0].model_id}:{scorecards[0].recipe_id}")
        render_recon_bench_html(scorecards, primary_cmp, output_path=html_path)
        out_paths["report_html"] = str(html_path)

        summary_path = odir / "ablation_summary.json"
        summary_payload = {
            "status": "ok" if worst_exit == 0 else "gate_failed",
            "exit_code": worst_exit,
            "suite_mode": config.mode,
            "renderer": config.renderer,
            "shading_mode": config.shading_mode,
            "git_sha": git_sha,
            "timestamp_utc": ts_utc,
            "scorecards": [sc.to_dict() for sc in scorecards],
            "comparisons": {k: v.to_dict() for k, v in comparisons.items()},
        }
        summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
        out_paths["ablation_summary"] = str(summary_path)

        if config.export_traceboard:
            tb_dir = odir / "traceboard"
            tb_exported = bool(export_recon_scorecard_to_traceboard(scorecards[0], log_dir=tb_dir))
            if tb_exported and tb_dir.exists():
                out_paths["traceboard_dir"] = str(tb_dir)

    return {
        "status": "ok" if worst_exit == 0 else "gate_failed",
        "exit_code": worst_exit,
        "suite_mode": config.mode,
        "renderer": config.renderer,
        "shading_mode": config.shading_mode,
        "models": list(config.models),
        "recipes": list(config.recipes),
        "asset_count": len(assets),
        "scorecards": [sc.to_dict() for sc in scorecards],
        "comparisons": {k: v.to_dict() for k, v in comparisons.items()},
        "traceboard_exported": tb_exported,
        "output_paths": out_paths,
    }


__all__ = [
    "PreflightSmokeResult",
    "ReconBenchRunConfig",
    "run_recon_bench",
    "run_recon_preflight_smoke",
]
