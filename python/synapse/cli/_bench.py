"""Bench subcommand handlers: list, run, evaluate, export-fgpp."""

from __future__ import annotations

import logging

from synapse.cli.common import (
    Any,
    AssetNotFoundError,
    Path,
    QualityGateError,
    _run_with_json_mode,
    argparse,
)

logger = logging.getLogger(__name__)


def _cmd_bench_list(args: argparse.Namespace) -> dict[str, Any]:
    """List available Synapse-Bench scenarios."""
    from synapse.bench.scenario import ScenarioTier, list_scenarios

    tier = None
    if hasattr(args, "tier") and args.tier:
        tier = ScenarioTier(args.tier)

    scenarios = list_scenarios(tier=tier)

    items = []
    for s in scenarios:
        items.append(
            {
                "id": s.id,
                "tier": s.tier.value,
                "description": s.description,
                "tags": s.tags,
            }
        )

    if not args.json:
        if not items:
            print("No scenarios found.")
        else:
            for item in items:
                print(f"  [{item['tier']}] {item['id']}: {item['description']}")

    return {"scenarios": items, "count": len(items)}


def _cmd_bench_run(args: argparse.Namespace) -> dict[str, Any]:
    """Run benchmark scenario(s) through an adapter."""
    from synapse.video_legacy import assert_video_legacy_enabled

    assert_video_legacy_enabled("bench_run")
    from synapse.adapters import MockVideoAdapter, create_adapter
    from synapse.pipeline.bench_runner import BenchPipelineRunner

    # Create adapter
    adapter_name = getattr(args, "adapter", "mock")
    adapter: Any
    adapter = MockVideoAdapter() if adapter_name == "mock" else create_adapter(adapter_name)

    gate_profile = getattr(args, "profile", None)
    tb_media = bool(getattr(args, "tb_media", False))
    runner = BenchPipelineRunner(
        adapter,
        gate_profile=gate_profile,
        log_images=tb_media,
        log_histograms=tb_media,
    )

    seed = getattr(args, "seed", 42)
    res = getattr(args, "resolution", 512)
    resolution = (res, res)

    if getattr(args, "all", False) or not getattr(args, "scenario", None):
        reports = runner.run_all(
            seed=seed,
            resolution=resolution,
        )
    else:
        reports = [
            runner.run_scenario(
                scenario_name=args.scenario,
                seed=seed,
                resolution=resolution,
            )
        ]

    items = [r.to_dict() for r in reports]
    otlp_jsonl_out: str | None = None
    tb_dir_arg = getattr(args, "traceboard", None)
    if tb_dir_arg:
        from synapse.bench.traceboard_export import export_reports_to_otlp_jsonl

        otlp_file = export_reports_to_otlp_jsonl(
            reports,
            output_path=Path(str(tb_dir_arg)),
            run_name=f"synapse-bench-{adapter_name}",
            engine="synapse-bench",
        )
        otlp_jsonl_out = str(otlp_file)

    # Export InspectionBundle if requested
    export_dir = getattr(args, "export_bundle", None)
    if export_dir is not None:
        from synapse.bench.bundle_exporter import (
            export_inspection_bundle,
        )

        export_path = Path(export_dir).resolve()
        export_path.mkdir(parents=True, exist_ok=True)
        if not export_path.is_dir():
            raise AssetNotFoundError(
                f"Cannot create export bundle directory: {export_path}",
                agent_fix_hint=(f"Ensure '{export_dir}' is a valid writable directory path."),
            )
        for r in reports:
            # Resolve source model from scenario asset via AssetRegistry
            source_model: Path | None = None
            try:
                from synapse.bench.registry import AssetRegistry
                from synapse.bench.scenario import load_scenario

                sc = load_scenario(r.scenario_name)
                if hasattr(sc, "asset") and hasattr(sc.asset, "id"):
                    source_model = AssetRegistry().resolve(sc.asset.id)
            except (AssetNotFoundError, KeyError, OSError, ValueError) as exc:
                logger.warning(
                    "Could not resolve source model for scenario '%s' (%s); "
                    "falling back to 'cube'.",
                    r.scenario_name,
                    exc,
                )
            if source_model is None or not source_model.is_file():
                from synapse.bench.registry import AssetRegistry

                source_model = AssetRegistry().resolve("cube")
            export_inspection_bundle(
                scenario_name=r.scenario_name,
                source_model_path=source_model,
                output_dir=export_path / r.scenario_name,
                metrics_dict=r.metrics,
            )

    if not args.json:
        for r in reports:
            status = "OK" if r.error is None else "FAIL"
            print(
                f"  [{status}] {r.scenario_name}: {len(r.metrics)} metrics, {r.num_frames} frames"
            )
            if r.error:
                print(f"    Error: {r.error}")
            if r.gate_verdict is not None:
                verdict = "PASS" if r.gate_verdict.passed else "FAIL"
                print(f"    Gate: {verdict}")

    if not gate_profile:
        errored = [r for r in reports if r.error]
        if errored:
            first_err = str(errored[0].error)
            if "not found" in first_err.lower() or "no such file" in first_err.lower():
                raise AssetNotFoundError(
                    f"Benchmark scenario failed: {errored[0].scenario_name}: {first_err}",
                    agent_fix_hint="Run 'synapse bench list' to inspect valid scenario names.",
                )
            from synapse.errors import ContractValidationError

            raise ContractValidationError(
                f"Benchmark scenario execution failed for {len(errored)} scenario(s): "
                + "; ".join(f"{r.scenario_name}: {r.error}" for r in errored),
                agent_fix_hint="Inspect scenario configuration and adapter inputs, then retry.",
            )

    if gate_profile:
        failed_scenarios: list[str] = []
        for r in reports:
            if r.error:
                failed_scenarios.append(f"{r.scenario_name}: error {r.error}")
            elif r.gate_verdict is not None and not r.gate_verdict.passed:
                failed_scenarios.append(
                    f"{r.scenario_name}: gate not passed ("
                    f"{', '.join(v.metric_name for v in r.gate_verdict.violations)})"
                )
        if failed_scenarios:
            raise QualityGateError(
                f"Quality gate '{gate_profile}' failed for {len(failed_scenarios)} scenario(s): "
                + "; ".join(failed_scenarios),
                agent_fix_hint=(
                    f"Adjust video generation or refinement output to satisfy "
                    f"'{gate_profile}' quality gate thresholds."
                ),
                details={"gate_profile": gate_profile, "failures": failed_scenarios},
            )

    result_payload: dict[str, Any] = {"reports": items, "count": len(items)}
    if otlp_jsonl_out is not None:
        result_payload["otlp_jsonl"] = otlp_jsonl_out
    return result_payload


def _cmd_bench_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate a pre-rendered InspectionBundle."""
    from synapse.pipeline.bench_runner import evaluate_bundle

    bundle_dir = Path(args.bundle)
    if not bundle_dir.is_dir():
        raise AssetNotFoundError(
            f"Bundle directory does not exist: {bundle_dir}",
            agent_fix_hint=(
                f"Ensure '{bundle_dir}' exists and contains frames/, fgpp/, and metadata.json."
            ),
        )

    profile = getattr(args, "profile", "track_b_video")
    metrics = evaluate_bundle(bundle_dir, profile=profile)

    if not args.json:
        print("[Evaluate Bundle]")
        for k, v in metrics.items():
            print(f"  {k}: {v}")

    if getattr(args, "strict", False) and metrics.get("gate_passed", 1.0) == 0.0:
        raise QualityGateError(
            f"InspectionBundle failed quality gate for profile '{profile}'",
            agent_fix_hint=(
                f"Review metrics against '{profile}' profile thresholds in comparison.json."
            ),
            details={"metrics": metrics, "profile": profile},
        )

    return {"metrics": metrics, "bundle_dir": str(bundle_dir)}


def _cmd_bench_compare(args: argparse.Namespace) -> dict[str, Any]:
    """Compare >= 2 benchmark run JSON files across all 4 RFC 0063 tracks (PR-215)."""
    import json

    from synapse.bench.compare import compare_runs
    from synapse.bench.report import render_comparison_html

    input_paths = [Path(p) for p in (getattr(args, "inputs", None) or [])]
    labels = getattr(args, "labels", None)
    report = compare_runs(input_paths, labels=labels)
    payload = report.to_dict()

    out_html = getattr(args, "output_html", None)
    if out_html:
        html_path = Path(out_html)
        render_comparison_html(report, output_path=html_path)
        payload["output_html"] = str(html_path)

    out_json = getattr(args, "output_json", None)
    if out_json:
        json_path = Path(out_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        payload["output_json"] = str(json_path)

    if not getattr(args, "json", False):
        print(f"[Synapse-Bench Compare] Winner: {report.overall_winner}")
        for row in report.rows:
            print(f"  - {row.model_name}: overall={row.overall_score:.3f}")
    return payload


def _cmd_bench_export_fgpp(args: argparse.Namespace) -> dict[str, Any]:
    """Export a scenario to FGPP output directory."""
    from synapse.bench.model_loader import load_mesh
    from synapse.bench.scenario import load_scenario
    from synapse.fgpp.frame import FGPPFrame, FGPPSequence
    from synapse.fgpp.io import export_fgpp
    from synapse.render_core.camera import generate_cameras
    from synapse.render_core.rasterizer import SoftwareRasterizer

    try:
        scenario = load_scenario(args.scenario)
    except FileNotFoundError as exc:
        raise AssetNotFoundError(
            str(exc),
            agent_fix_hint=(
                f"Run 'synapse-bench list' to see available scenarios. "
                f"Scenario '{args.scenario}' was not found."
            ),
        ) from exc

    num_frames = args.frames or scenario.camera_params.get("num_frames", 97)
    fps = scenario.camera_params.get("fps", 24)
    width = scenario.width
    height = scenario.height

    output_arg = getattr(args, "output_dir", None) or getattr(args, "output", None)
    output_dir = Path(output_arg) if output_arg else Path(f"./data/bench_export/{scenario.id}")

    cameras = generate_cameras(
        scenario,
        num_frames=num_frames,
        width=width,
        height=height,
    )

    mesh = load_mesh(scenario.asset.id, normalize=True)

    rasterizer = SoftwareRasterizer(width=width, height=height)
    frames: list[FGPPFrame] = []
    for i, cam in enumerate(cameras):
        frame = rasterizer.render(
            vertices=mesh.vertices,
            faces=mesh.faces,
            normals=mesh.normals,
            camera=cam,
            base_color=mesh.base_color,
            entity_name=scenario.asset.id,
            prev_camera=cameras[i - 1] if i > 0 else None,
        )
        frame.frame_index = i
        frames.append(frame)

    seq = FGPPSequence(frames=frames, fps=fps, scene_id=scenario.id)
    export_fgpp(seq, output_dir)
    meta_path = output_dir / "metadata.json"

    result_info: dict[str, Any] = {
        "scenario_id": scenario.id,
        "output_dir": str(output_dir),
        "num_frames": len(frames),
        "metadata_path": str(meta_path),
    }

    if not args.json:
        print(f"[OK] Exported {len(frames)} frames to {output_dir}")
        print(f"     Metadata: {meta_path}")

    return result_info


def register_bench_subparsers(
    subparsers: argparse._SubParsersAction,  # type: ignore[type-arg]
    json_parent: argparse.ArgumentParser | None = None,
) -> None:
    """Register subcommands for the ``synapse-bench`` CLI."""
    parents = [json_parent] if json_parent is not None else []

    list_parser = subparsers.add_parser(
        "list",
        help="List available scenarios",
        parents=parents,
    )
    list_parser.add_argument(
        "--tier",
        choices=["T1", "T2", "T3", "T4", "T5"],
        default=None,
        help="Filter by scenario tier",
    )

    export_parser = subparsers.add_parser(
        "export-fgpp",
        help="Render scenario to FGPP output directory",
        parents=parents,
    )
    export_parser.add_argument(
        "--scenario",
        required=True,
        help="Scenario ID",
    )
    export_parser.add_argument(
        "--output-dir",
        "--output",
        dest="output_dir",
        default=None,
        help="Output directory",
    )
    export_parser.add_argument(
        "--frames",
        type=int,
        default=None,
        help="Number of frames to render",
    )

    run_parser = subparsers.add_parser(
        "run",
        help="Run benchmark scenario(s) through an adapter",
        parents=parents,
    )
    run_parser.add_argument(
        "--scenario",
        default=None,
        help="Scenario ID to run",
    )
    run_parser.add_argument(
        "--all",
        action="store_true",
        default=False,
        help="Run all available scenarios",
    )
    run_parser.add_argument(
        "--adapter",
        default="mock",
        help="Adapter ID (default: mock)",
    )
    run_parser.add_argument(
        "--profile",
        default=None,
        help="Quality gate profile name",
    )
    run_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed (default: 42)",
    )
    run_parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help="Square resolution (default: 512)",
    )
    run_parser.add_argument(
        "--export-bundle",
        default=None,
        metavar="DIR",
        help="Export an InspectionBundle to DIR after running",
    )
    run_parser.add_argument(
        "--tb-media",
        action="store_true",
        default=False,
        help="Log bounded keyframe images and depth residual histograms to Traceboard",
    )

    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate a pre-rendered InspectionBundle",
        parents=parents,
    )
    eval_parser.add_argument(
        "--bundle",
        required=True,
        help="Path to InspectionBundle directory",
    )
    eval_parser.add_argument(
        "--profile",
        default="track_b_video",
        help="Quality gate profile (default: track_b_video)",
    )
    eval_parser.add_argument(
        "--strict",
        action="store_true",
        default=False,
        help="Fail closed with exit code 40 if quality gate fails",
    )

    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare >= 2 benchmark run JSONs across RFC 0063 4 tracks (PR-215)",
        parents=parents,
    )
    compare_parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Paths to benchmark run JSON reports (>= 2 files)",
    )
    compare_parser.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="Optional model/adapter display labels corresponding to --inputs",
    )
    compare_parser.add_argument(
        "--output-html",
        default=None,
        help="Optional output HTML path for leaderboard",
    )
    compare_parser.add_argument(
        "--output-json",
        default=None,
        help="Optional output JSON path for leaderboard",
    )

    recon_parser = subparsers.add_parser(
        "recon",
        help="Run ReconBench-v1 whitebox multi-view 3D reconstruction & ablation benchmark (SYN-RFC-0071)",
        parents=parents,
    )
    recon_parser.add_argument(
        "--manifest",
        default=str(Path("benchmarks") / "recon_bench" / "manifest_v1.json"),
        help="Path to ReconBench-v1 manifest_v1.json",
    )
    recon_parser.add_argument(
        "--recipes-file",
        default=str(Path("benchmarks") / "recon_bench" / "recipes_v1.yaml"),
        help="Path to ReconBench-v1 recipes_v1.yaml",
    )
    recon_parser.add_argument(
        "--mode",
        choices=("fast", "cpu-replay", "gpu-nightly", "gpu-weekly-all"),
        default="fast",
    )
    recon_parser.add_argument("--renderer", choices=("fulgur", "caelum", "both"), default="fulgur")
    recon_parser.add_argument(
        "--shading-mode",
        choices=("clay_matte", "clay_normal", "textured_pbr"),
        default="clay_matte",
    )
    recon_parser.add_argument(
        "--models", default="replay", help="Comma-separated model adapter IDs"
    )
    recon_parser.add_argument(
        "--recipes",
        default="raw_baseline,post_meshopt_game",
        help="Comma-separated ablation recipe IDs",
    )
    recon_parser.add_argument("--tiers", default="", help="Optional comma-separated tier filter")
    recon_parser.add_argument("--commercial-only", action="store_true", default=False)
    recon_parser.add_argument("--data-dir", default=None)
    recon_parser.add_argument("--baseline", default=None)
    recon_parser.add_argument("--output-dir", default=None)
    recon_parser.add_argument("--serving-url", default="")
    recon_parser.add_argument("--eval-resolution", type=int, default=64)
    recon_parser.add_argument("--allow-synthetic-replay", action="store_true", default=False)
    recon_parser.add_argument(
        "--strict-real",
        action="store_true",
        default=False,
        help="Fail closed if software-only/synthetic replay paths are reached (NEG-239-11).",
    )
    recon_parser.add_argument("--export-traceboard", action="store_true", default=False)

    recon_dom_parser = subparsers.add_parser(
        "recon-domain",
        help="Run multi-domain 3D reconstruction benchmark suites (hair/apparel/footwear/jewelry)",
        parents=parents,
    )
    recon_dom_parser.add_argument(
        "--domain",
        default="all",
        help="Comma-separated domains (hair_groom,apparel,footwear,jewelry) or 'all'",
    )
    recon_dom_parser.add_argument(
        "--suites-dir",
        default=str(Path("benchmarks") / "recon_bench" / "domains"),
        help="Directory containing *_suite_v1.json domain manifests",
    )
    recon_dom_parser.add_argument(
        "--mode",
        choices=("fast", "full", "cpu-replay", "gpu-nightly", "gpu-weekly"),
        default="fast",
    )
    recon_dom_parser.add_argument(
        "--data-dir",
        default=None,
        help="Path to staged real Domain Recon assets (required for cpu-replay/gpu-*).",
    )
    recon_dom_parser.add_argument(
        "--strict-real-assets",
        action="store_true",
        default=False,
        help="Forbid procedural fallback and require staged real assets (fail-closed Exit 20).",
    )
    recon_dom_parser.add_argument(
        "--allow-procedural-fallback",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly allow or forbid procedural fallback when --data-dir is omitted.",
    )
    recon_dom_parser.add_argument("--inject-degradation", action="store_true", default=False)
    recon_dom_parser.add_argument("--output-dir", default=None)
    recon_dom_parser.add_argument(
        "--include-ext",
        action="store_true",
        default=False,
        help="Include extended *_suite_ext_v1.json domain manifests alongside core v1 suites.",
    )
    from synapse.cli._bench_domains import register_canonical_domain_subparsers

    register_canonical_domain_subparsers(subparsers, parents)


def _cmd_bench_recon(args: argparse.Namespace) -> dict[str, Any]:
    """Run ReconBench-v1 3D reconstruction evaluation & pre/post ablation suite."""
    from synapse.bench.recon_runner import ReconBenchRunConfig, run_recon_bench

    def _csv(raw: Any) -> tuple[str, ...]:
        return tuple(x.strip() for x in str(raw or "").split(",") if x.strip())

    baseline_raw = getattr(args, "baseline", None)
    data_raw = getattr(args, "data_dir", None)
    out_raw = getattr(args, "output_dir", None)
    cfg = ReconBenchRunConfig(
        manifest_path=Path(str(args.manifest)),
        recipes_path=Path(str(args.recipes_file)),
        mode=args.mode,
        renderer=args.renderer,
        shading_mode=args.shading_mode,
        models=_csv(getattr(args, "models", "replay")),
        recipes=_csv(getattr(args, "recipes", "raw_baseline")),
        tiers=_csv(getattr(args, "tiers", "")),
        commercial_only=bool(getattr(args, "commercial_only", False)),
        data_dir=Path(str(data_raw)) if data_raw else None,
        baseline_path=Path(str(baseline_raw)) if baseline_raw else None,
        output_dir=Path(str(out_raw)) if out_raw else None,
        serving_url=str(getattr(args, "serving_url", "")),
        eval_resolution=int(getattr(args, "eval_resolution", 64)),
        allow_synthetic_replay=bool(getattr(args, "allow_synthetic_replay", False)),
        strict_real=bool(getattr(args, "strict_real", False)),
        export_traceboard=bool(getattr(args, "export_traceboard", False)),
    )
    res = run_recon_bench(cfg)
    if not args.json:
        for sc in res["scorecards"]:
            agg = sc["aggregate_metrics"]
            print(
                f"  [{sc['model_id']} / {sc['recipe_id']}] passed={sc['passed']} "
                f"composite={agg.get('composite_score', 0.0):.2f}"
            )
    if int(res["exit_code"]) == 40:
        raise QualityGateError(
            "ReconBench-v1 Hard Gate or Baseline Delta Gate failed.",
            agent_fix_hint="Inspect scorecards and comparisons in output_dir/ablation_summary.json.",
            details=res,
        )
    return res


def _cmd_bench_recon_domain(args: argparse.Namespace) -> dict[str, Any]:
    """Run multi-domain 3D reconstruction benchmark suites (hair/apparel/footwear/jewelry)."""
    from synapse.bench.domain_recon_bench import run_domain_recon_bench
    from synapse.cli._bench_domains import resolve_domain_suite_paths

    suites_dir = Path(
        str(getattr(args, "suites_dir", Path("benchmarks") / "recon_bench" / "domains"))
    )
    raw_dom = str(getattr(args, "domain", "all")).strip().lower()
    include_ext = bool(getattr(args, "include_ext", False))
    paths = resolve_domain_suite_paths(suites_dir, raw_dom, include_ext=include_ext)

    out_raw = getattr(args, "output_dir", None)
    data_raw = getattr(args, "data_dir", None)
    allow_proc_raw = getattr(args, "allow_procedural_fallback", None)
    res = run_domain_recon_bench(
        paths,
        mode=str(getattr(args, "mode", "fast")),
        inject_degradation=bool(getattr(args, "inject_degradation", False)),
        output_dir=Path(str(out_raw)) if out_raw else None,
        data_dir=Path(str(data_raw)) if data_raw else None,
        allow_procedural_fallback=(None if allow_proc_raw is None else bool(allow_proc_raw)),
        strict_real_assets=bool(getattr(args, "strict_real_assets", False)),
    )
    if not getattr(args, "json", False):
        for s in res["suites"]:
            print(
                f"  [{s['domain']}] passed={s['passed']} mean_score={s['mean_domain_score']:.2f} "
                f"(L0={s['l0_pass_count']}, L1={s['l1_repaired_pass_count']}, L2={s['l2_failed_count']})"
            )
    if int(res["exit_code"]) == 40:
        raise QualityGateError(
            "One or more domain reconstruction suites failed hard gates.",
            agent_fix_hint="Inspect suites[].results[].domain_report.failed_gate_ids.",
            details=res,
        )
    return res


def register_bench_subparser(
    subparsers: argparse._SubParsersAction,  # type: ignore[type-arg]
    json_parent: argparse.ArgumentParser | None = None,
) -> argparse.ArgumentParser:
    """Register the ``bench`` subcommand tree under ``synapse bench``."""
    from typing import cast

    parents = [json_parent] if json_parent is not None else []
    bench_parser = subparsers.add_parser("bench", help="Benchmark operations", parents=parents)
    bench_sub = bench_parser.add_subparsers(dest="bench_command")
    register_bench_subparsers(bench_sub, json_parent=json_parent)
    return cast(argparse.ArgumentParser, bench_parser)


def dispatch_bench(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: Any,
    bench_parser: argparse.ArgumentParser | None = None,
) -> int:
    """Dispatch ``synapse-bench`` or ``synapse bench`` subcommands."""
    cmd = getattr(parsed, "bench_command", None) or getattr(parsed, "command", None)
    if cmd == "list":
        parsed.json = json_mode
        return _run_with_json_mode(
            _cmd_bench_list,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif cmd == "export-fgpp":
        parsed.json = json_mode
        return _run_with_json_mode(
            _cmd_bench_export_fgpp,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif cmd == "run":
        parsed.json = json_mode
        return _run_with_json_mode(
            _cmd_bench_run,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif cmd == "evaluate":
        parsed.json = json_mode
        return _run_with_json_mode(
            _cmd_bench_evaluate,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif cmd == "compare":
        parsed.json = json_mode
        return _run_with_json_mode(
            _cmd_bench_compare,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif cmd == "recon":
        parsed.json = json_mode
        return _run_with_json_mode(
            _cmd_bench_recon,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif cmd == "recon-domain":
        parsed.json = json_mode
        return _run_with_json_mode(
            _cmd_bench_recon_domain,
            parsed,
            json_mode,
            trace_ctx,
        )
    else:
        from synapse.cli._bench_domains import dispatch_canonical_domain_bench

        canonical_rc = dispatch_canonical_domain_bench(str(cmd or ""), parsed, json_mode, trace_ctx)
        if canonical_rc is not None:
            return canonical_rc
        from synapse.errors import ExitCode, SynapseError

        err = SynapseError(
            "Missing bench sub-command (list|export-fgpp|run|evaluate|compare|video|recon|recon-domain|face|motion|quality)",
            ExitCode.CONTRACT_ERROR,
            "Use 'synapse bench video|recon|face|motion|quality' or 'synapse-bench list'.",
        )
        if json_mode:
            import json
            import sys

            json.dump(
                err.to_json_dict(trace_ctx.trace_id),
                sys.stdout,
                default=str,
            )
            print()
            return int(err.exit_code)
        if bench_parser is not None:
            bench_parser.print_help()
        return int(ExitCode.CONTRACT_ERROR)
