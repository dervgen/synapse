# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Canonical 5-domain benchmark CLI handlers (PR-M95-04 / GAP-EVAL-05).

Unifies the 15 benchmark suites into 5 clean domain subcommands under ``synapse bench``:
  - ``synapse bench video``   (Synapse-Bench 4-Track)
  - ``synapse bench recon``   (ReconBench-v1 + DomainRecon + *_suite_ext_v1.json + Couture)
  - ``synapse bench face``    (FaceTexBench-v2 + GenTex-Bench; v1 formally deprecated)
  - ``synapse bench motion``  (MotionBench-v1.1 + HY-Motion + Dynamic4D)
  - ``synapse bench quality`` (Jev-Eval-Bench + OmniMorph + RSI-Flywheel-Eval)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Literal

from synapse.cli.common import AssetNotFoundError, QualityGateError, _run_with_json_mode
from synapse.errors import ContractValidationError

_DEFAULT_DOMAINS_DIR = Path("benchmarks") / "recon_bench" / "domains"
_CORE_DOMAIN_FILES: tuple[str, ...] = (
    "hair_suite_v1.json",
    "apparel_suite_v1.json",
    "footwear_suite_v1.json",
    "jewelry_suite_v1.json",
)
_EXT_DOMAIN_FILES: tuple[str, ...] = (
    "hair_suite_ext_v1.json",
    "apparel_suite_ext_v1.json",
    "footwear_suite_ext_v1.json",
    "jewelry_suite_ext_v1.json",
)


def resolve_domain_suite_paths(
    suites_dir: Path,
    domain: str = "all",
    *,
    include_ext: bool = False,
) -> list[Path]:
    """Resolve core and optional extended ``*_suite_ext_v1.json`` manifests."""
    core_map = {
        "hair_groom": suites_dir / "hair_suite_v1.json",
        "hair": suites_dir / "hair_suite_v1.json",
        "apparel": suites_dir / "apparel_suite_v1.json",
        "footwear": suites_dir / "footwear_suite_v1.json",
        "jewelry": suites_dir / "jewelry_suite_v1.json",
    }
    ext_map = {
        "hair_groom": suites_dir / "hair_suite_ext_v1.json",
        "hair": suites_dir / "hair_suite_ext_v1.json",
        "apparel": suites_dir / "apparel_suite_ext_v1.json",
        "footwear": suites_dir / "footwear_suite_ext_v1.json",
        "jewelry": suites_dir / "jewelry_suite_ext_v1.json",
    }
    raw_dom = domain.strip().lower()
    if raw_dom == "all":
        paths = [suites_dir / name for name in _CORE_DOMAIN_FILES]
        if include_ext:
            paths.extend(
                suites_dir / name for name in _EXT_DOMAIN_FILES if (suites_dir / name).is_file()
            )
        return paths

    paths = []
    for token in [t.strip() for t in raw_dom.split(",") if t.strip()]:
        if token not in core_map:
            raise ContractValidationError(
                f"Unknown domain filter '{token}'. Expected: all, hair_groom, apparel, footwear, jewelry.",
                agent_fix_hint="Pass --domain all or a comma-separated subset of hair_groom,apparel,footwear,jewelry.",
            )
        paths.append(core_map[token])
        if include_ext and ext_map[token].is_file():
            paths.append(ext_map[token])
    return paths


def _cmd_bench_video(args: argparse.Namespace) -> dict[str, Any]:
    """Canonical ``synapse bench video`` (4-Track Synapse-Bench)."""
    from synapse.video_legacy import assert_video_legacy_enabled

    assert_video_legacy_enabled("bench_video")
    from synapse.adapters import MockVideoAdapter, create_adapter
    from synapse.pipeline.bench_runner import BenchPipelineRunner

    adapter_name = str(getattr(args, "adapter", "mock"))
    adapter: Any = MockVideoAdapter() if adapter_name == "mock" else create_adapter(adapter_name)
    profile = getattr(args, "profile", None)
    runner = BenchPipelineRunner(adapter, gate_profile=profile)
    res = int(getattr(args, "resolution", 64))
    seed = int(getattr(args, "seed", 42))
    limit = int(getattr(args, "limit", 3))

    from synapse.bench.scenario import list_scenarios

    scenarios = list_scenarios()[: max(1, limit)]
    reports = [
        runner.run_scenario(scenario_name=s.id, seed=seed, resolution=(res, res)) for s in scenarios
    ]
    items = [r.to_dict() for r in reports]
    provenance_tier = "Tier-S" if adapter_name == "mock" else "Tier-G"
    return {
        "schema_version": "synapse.bench.video.v1",
        "domain": "video",
        "provenance_tier": provenance_tier,
        "adapter": adapter_name,
        "count": len(items),
        "passed": all(r.error is None for r in reports),
        "reports": items,
    }


def _cmd_bench_face(args: argparse.Namespace) -> dict[str, Any]:
    """Canonical ``synapse bench face`` (FaceTexBench-v2 + GenTex-Bench; v1 deprecated)."""
    from synapse.bench.gen_tex_bench import run_gentex_bench

    suite = str(getattr(args, "suite", "gentex")).strip().lower()
    mode_raw = str(getattr(args, "mode", "fast")).strip().lower()
    mode: Literal["fast", "replay"] = "replay" if mode_raw == "replay" else "fast"
    recipes_raw = getattr(args, "recipes_yaml", None)
    default_recipes = Path("benchmarks") / "face_tex_bench" / "gentex_recipes_v1.yaml"
    recipes_yaml = (
        Path(str(recipes_raw))
        if recipes_raw
        else (default_recipes if default_recipes.is_file() else None)
    )
    out_raw = getattr(args, "output_dir", None)
    out_dir = Path(str(out_raw)) if out_raw else None

    results: dict[str, Any] = {}
    all_passed = True

    if suite in ("gentex", "all"):
        gt_rep = run_gentex_bench(
            mode=mode,
            recipes_yaml=recipes_yaml,
            output_dir=out_dir,
            raise_on_fail=False,
        )
        results["gentex"] = gt_rep.to_dict()
        all_passed = all_passed and gt_rep.passed

    if suite in ("v2", "all"):
        from synapse.errors import NotImplementedStageError

        raise NotImplementedStageError(
            "ERR_BENCH_RUNNER_NOT_WIRED: 'synapse bench face --suite v2' requires GPU "
            "FaceTexBench-v2 inference runner (manifest-only fake-green is forbidden by R-GOV-03).",
            agent_fix_hint=(
                "Run 'synapse bench face --suite gentex' for fast CPU verification, or "
                "invoke scripts/run_face_tex_bench.py on GPU with staged tracks."
            ),
        )

    payload: dict[str, Any] = {
        "schema_version": "synapse.bench.face.v1",
        "domain": "face",
        "suite": suite,
        "provenance_tier": "Tier-S" if mode == "fast" else "Tier-C",
        "passed": all_passed,
        "results": results,
    }
    if not all_passed:
        raise QualityGateError(
            "Face benchmark suite failed one or more gates.",
            agent_fix_hint="Inspect results.gentex.failed_assertions.",
            details=payload,
        )
    return payload


def _cmd_bench_motion(args: argparse.Namespace) -> dict[str, Any]:
    """Canonical ``synapse bench motion`` (MotionBench-v1.1 + HY-Motion + Dynamic4D)."""
    from synapse.bench.dynamic_4d_bench import run_dynamic_4d_bench

    suite = str(getattr(args, "suite", "dynamic_4d")).strip().lower()
    mode_raw = str(getattr(args, "mode", "fast")).strip().lower()
    mode: Literal["fast", "replay"] = "replay" if mode_raw == "replay" else "fast"
    num_frames_raw = getattr(args, "num_frames", None)
    num_frames = int(num_frames_raw) if num_frames_raw is not None else None
    motion_source = str(getattr(args, "motion_source", "apache2_humanoid53"))
    seq_npz_raw = getattr(args, "sequence_npz", None)
    seq_npz = Path(str(seq_npz_raw)) if seq_npz_raw else None

    results: dict[str, Any] = {}
    all_passed = True

    if suite in ("dynamic_4d", "all"):
        d4_rep = run_dynamic_4d_bench(
            mode=mode,
            num_frames=num_frames,
            motion_source=motion_source,
            sequence_npz=seq_npz,
            raise_on_fail=False,
        )
        results["dynamic_4d"] = d4_rep.to_dict()
        all_passed = all_passed and d4_rep.passed

    if suite in ("motion_v1", "hymotion", "all"):
        from synapse.errors import NotImplementedStageError

        raise NotImplementedStageError(
            f"ERR_BENCH_RUNNER_NOT_WIRED: 'synapse bench motion --suite {suite}' requires GPU "
            "motion inference runner (manifest clip-count fake-green is forbidden by R-GOV-03).",
            agent_fix_hint=(
                "Run 'synapse bench motion --suite dynamic_4d' for CPU/replay verification, or "
                "invoke synapse.bench.motion_runner on GPU."
            ),
        )

    tier = "Tier-C" if seq_npz is not None else "Tier-S"
    payload: dict[str, Any] = {
        "schema_version": "synapse.bench.motion.v1",
        "domain": "motion",
        "suite": suite,
        "provenance_tier": tier,
        "passed": all_passed,
        "results": results,
    }
    if not all_passed:
        raise QualityGateError(
            "Motion benchmark suite failed one or more gates.",
            agent_fix_hint="Inspect results.dynamic_4d.failed_gates.",
            details=payload,
        )
    return payload


def _cmd_bench_quality(args: argparse.Namespace) -> dict[str, Any]:
    """Canonical ``synapse bench quality`` (Jev-Eval-Bench + OmniMorph + RSI-Flywheel-Eval)."""
    suite = str(getattr(args, "suite", "jev")).strip().lower()
    mode_raw = str(getattr(args, "mode", "fast")).strip().lower()
    results: dict[str, Any] = {}
    all_passed = True

    if suite in ("jev", "all"):
        from synapse.bench.jev_eval_bench import JevEvalBundle, evaluate_jev_eval_bench

        bundle_p = Path(
            str(
                getattr(
                    args,
                    "bundle",
                    Path("benchmarks") / "jev_eval_bench" / "blind_eval_bundle_v1.json",
                )
            )
        )
        if not bundle_p.is_file():
            raise AssetNotFoundError(
                f"Jev-Eval-Bench bundle not found: {bundle_p}",
                agent_fix_hint="Pass --bundle benchmarks/jev_eval_bench/blind_eval_bundle_v1.json.",
            )
        bundle = JevEvalBundle.model_validate_json(bundle_p.read_text(encoding="utf-8"))
        rep = evaluate_jev_eval_bench(
            bundle,
            strict_promotion=not bool(getattr(args, "allow_non_production", False)),
            raise_on_fail=False,
        )
        results["jev_eval"] = rep.model_dump()
        all_passed = all_passed and bool(rep.passed)

    if suite in ("rsi", "all"):
        from synapse.errors import NotImplementedStageError
        from synapse.rsi.promotion_gate import BenchReport, evaluate_monotonic_promotion

        base_json_raw = getattr(args, "baseline_json", None)
        cand_json_raw = getattr(args, "candidate_json", None)
        if not base_json_raw or not cand_json_raw:
            raise NotImplementedStageError(
                "ERR_BENCH_RUNNER_NOT_WIRED: 'synapse bench quality --suite rsi' requires real "
                "--baseline-json and --candidate-json BenchReport artifacts (hardcoded synthetic "
                "promotion scores are forbidden by R-GOV-03).",
                agent_fix_hint=(
                    "Pass --baseline-json <path> --candidate-json <path>, or run "
                    "'synapse bench quality --suite jev'."
                ),
            )
        base_p = Path(str(base_json_raw))
        cand_p = Path(str(cand_json_raw))
        if not base_p.is_file() or not cand_p.is_file():
            raise AssetNotFoundError(
                f"RSI BenchReport artifact missing: baseline={base_p}, candidate={cand_p}",
                agent_fix_hint="Provide existing JSON BenchReport files for both baseline and candidate.",
            )
        base_rep = BenchReport.model_validate_json(base_p.read_text(encoding="utf-8"))
        cand_rep = BenchReport.model_validate_json(cand_p.read_text(encoding="utf-8"))
        decision = evaluate_monotonic_promotion(
            baseline=base_rep,
            candidate=cand_rep,
            min_scenarios=0,
            raise_on_reject=False,
        )
        results["rsi_flywheel"] = {
            "promoted": bool(decision.promoted),
            "mode": mode_raw,
            "failures": list(decision.failures),
        }
        all_passed = all_passed and bool(decision.promoted)

    if suite in ("morph", "all"):
        from synapse.errors import NotImplementedStageError

        raise NotImplementedStageError(
            "ERR_BENCH_RUNNER_NOT_WIRED: 'synapse bench quality --suite morph' requires live "
            "OmniMorph execution harness (catalog-count fake-green is forbidden by R-GOV-03).",
            agent_fix_hint="Run 'synapse bench quality --suite jev' or invoke synapse.morph.benchmarks runner.",
        )

    payload: dict[str, Any] = {
        "schema_version": "synapse.bench.quality.v1",
        "domain": "quality",
        "suite": suite,
        "provenance_tier": "Tier-S" if mode_raw == "fast" else "Tier-C",
        "passed": all_passed,
        "results": results,
    }
    if not all_passed:
        raise QualityGateError(
            "Quality benchmark suite failed one or more gates.",
            agent_fix_hint="Inspect results.<suite> gate diagnostics.",
            details=payload,
        )
    return payload


def _cmd_bench_wgp(args: argparse.Namespace) -> dict[str, Any]:
    """Canonical ``synapse bench wgp`` (BlueprintBench-v1 / WGP-RoundTrip / WGP-Calib-v1)."""
    suite = str(getattr(args, "suite", "calib"))
    mode = str(getattr(args, "mode", "fast"))
    out_dir = Path(args.output_dir) if getattr(args, "output_dir", None) else None
    manifest_path = Path(args.manifest) if getattr(args, "manifest", None) else None
    staged_dir = Path(args.staged_dir) if getattr(args, "staged_dir", None) else None

    if suite == "blueprint":
        from synapse.bench.blueprint_bench import BenchMode, run_blueprint_bench_ablation

        bmode: BenchMode = "curated" if mode == "curated" else "fast"
        rep = run_blueprint_bench_ablation(
            mode=bmode, manifest_path=manifest_path, output_dir=out_dir
        )
        payload = rep.to_dict()
        all_passed = rep.all_passed
    elif suite == "roundtrip":
        if mode == "replay":
            from synapse.bench.wgp_roundtrip_catalog import run_wgp_roundtrip_24slot_replay

            rep24 = run_wgp_roundtrip_24slot_replay(
                manifest_path=manifest_path, staged_dir=staged_dir, output_dir=out_dir
            )
            payload = rep24.to_dict()
            all_passed = rep24.all_passed
        else:
            from synapse.bench.wgp_roundtrip_bench import run_wgp_roundtrip_pilot_suite

            rep_rt = run_wgp_roundtrip_pilot_suite(manifest_path=manifest_path, output_dir=out_dir)
            payload = rep_rt.to_dict()
            all_passed = rep_rt.all_passed
    else:
        from synapse.bench.wgp_calib_verifier import run_wgp_calib_verification_suite

        oracle_arg = getattr(args, "aether_oracle", None)
        models_arg = str(getattr(args, "models", "") or "")
        selected = [s.strip() for s in models_arg.split(",") if s.strip()] or None
        rep_cal = run_wgp_calib_verification_suite(
            aether_oracle_bin=Path(oracle_arg) if oracle_arg else None,
            require_aether_oracle=bool(getattr(args, "require_aether_oracle", False)),
            output_dir=out_dir,
            render_html_report=bool(getattr(args, "html", False)),
            calib_ids=selected,
        )
        payload = rep_cal.to_dict()
        all_passed = rep_cal.all_passed

    payload["domain"] = "wgp"
    payload["suite"] = suite
    if not all_passed:
        raise QualityGateError(
            f"WGP benchmark suite '{suite}' failed one or more gates.",
            agent_fix_hint="Inspect failure diagnostics in the JSON report.",
            details=payload,
        )
    return payload


def register_canonical_domain_subparsers(
    subparsers: argparse._SubParsersAction,  # type: ignore[type-arg]
    parents: list[argparse.ArgumentParser],
) -> None:
    """Register canonical ``video``, ``face``, ``motion``, and ``quality`` domain bench subcommands."""
    vp = subparsers.add_parser(
        "video",
        help="Canonical Video domain benchmark suite (Synapse-Bench 4-Track)",
        parents=parents,
    )
    vp.add_argument("--adapter", default="mock")
    vp.add_argument("--limit", type=int, default=3)
    vp.add_argument("--resolution", type=int, default=64)
    vp.add_argument("--seed", type=int, default=42)
    vp.add_argument("--profile", default=None)

    fp = subparsers.add_parser(
        "face",
        help="Canonical Face domain benchmark suite (FaceTexBench-v2 + GenTex-Bench)",
        parents=parents,
    )
    fp.add_argument("--suite", choices=["gentex", "v2", "all"], default="gentex")
    fp.add_argument("--mode", choices=["fast", "replay"], default="fast")
    fp.add_argument("--recipes-yaml", default=None)
    fp.add_argument(
        "--manifest", default=str(Path("benchmarks") / "face_tex_bench" / "manifest_v2.json")
    )
    fp.add_argument("--output-dir", default=None)

    mp = subparsers.add_parser(
        "motion",
        help="Canonical Motion domain benchmark suite (MotionBench-v1.1 + HY-Motion + Dynamic4D)",
        parents=parents,
    )
    mp.add_argument(
        "--suite", choices=["dynamic_4d", "motion_v1", "hymotion", "all"], default="dynamic_4d"
    )
    mp.add_argument("--mode", choices=["fast", "replay"], default="fast")
    mp.add_argument("--num-frames", type=int, default=None)
    mp.add_argument("--motion-source", default="apache2_humanoid53")
    mp.add_argument("--sequence-npz", default=None)
    mp.add_argument(
        "--manifest", default=str(Path("benchmarks") / "motion_bench" / "manifest_v1.json")
    )

    qp = subparsers.add_parser(
        "quality",
        help="Canonical Quality domain benchmark suite (Jev-Eval-Bench + OmniMorph + RSI-Flywheel-Eval)",
        parents=parents,
    )
    qp.add_argument("--suite", choices=["jev", "rsi", "morph", "all"], default="jev")
    qp.add_argument("--mode", choices=["fast", "replay"], default="fast")
    qp.add_argument(
        "--bundle",
        default=str(Path("benchmarks") / "jev_eval_bench" / "blind_eval_bundle_v1.json"),
    )
    qp.add_argument("--baseline-json", default=None)
    qp.add_argument("--candidate-json", default=None)
    qp.add_argument("--allow-non-production", action="store_true", default=False)

    wp = subparsers.add_parser(
        "wgp",
        help="Canonical WGP/Blueprint geometry benchmark suite (BlueprintBench-v1 + WGP-RoundTrip + WGP-Calib-v1)",
        parents=parents,
    )
    wp.add_argument("--suite", choices=["calib", "roundtrip", "blueprint"], default="calib")
    wp.add_argument("--mode", choices=["fast", "replay", "curated"], default="fast")
    wp.add_argument("--manifest", default=None)
    wp.add_argument("--staged-dir", default=None)
    wp.add_argument("--output-dir", "-o", default=None)
    wp.add_argument("--aether-oracle", default=None)
    wp.add_argument("--require-aether-oracle", action="store_true", default=False)
    wp.add_argument("--html", action="store_true", default=False)
    wp.add_argument("--models", default="")


def dispatch_canonical_domain_bench(
    cmd: str,
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: Any,
) -> int | None:
    """Dispatch canonical ``video|face|motion|quality|wgp`` bench subcommands, or return None."""
    handlers = {
        "video": _cmd_bench_video,
        "face": _cmd_bench_face,
        "motion": _cmd_bench_motion,
        "quality": _cmd_bench_quality,
        "wgp": _cmd_bench_wgp,
    }
    handler = handlers.get(cmd)
    if handler is None:
        return None
    parsed.json = json_mode
    return _run_with_json_mode(handler, parsed, json_mode, trace_ctx)
