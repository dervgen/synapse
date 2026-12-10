# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""``synapse morph`` CLI subcommand (RFC 0124 v1.3 / PLAN-0192 PR-192-12).

Supports::

    synapse morph --spec <spec.json> [--out <report.json>] [--dry-run]
    synapse morph --slice0 [--out <report.json>] [--json]
    synapse morph --benchmark [--suite all|glassware|face|character] [--out <report.json>] [--json]

Deterministic exit codes (aligned with ``synapse.errors.ExitCode``)::

    0  — OK (all gates passed / dry-run valid)
    10 — Contract, input schema, commercial SPDX (NEG-FT01), DualLevelFreeze, or unexpected CLI error
    20 — Irreconcilable AbortConflict or missing spec/asset file
    30 — Inference / geometry backend unavailable (fail-closed)
    40 — Quality gate failure, budget/stagnation, or 15-min wall-clock circuit breaker (NEG-124-05)
    50 — Unimplemented command or stage (NotImplementedStageError)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import shlex
import sys
import warnings
from pathlib import Path
from typing import Any, cast

from synapse.errors import ExitCode, SynapseError
from synapse.morph.ai_planner import VlmMorphPlanner
from synapse.morph.benchmarks import (
    BENCHMARK_SUITE_NAMES,
    BenchmarkSuiteName,
    run_benchmark_suite,
    run_slice0_pilots,
)
from synapse.morph.controller import ForgeKitRouteExecutor, OmniMorphController
from synapse.morph.mcp_executor import LiveForgeKitMcpExecutor
from synapse.morph.perception import (
    inspect_glb_for_sanitizer,
    inspect_photos_for_sanitizer,
    load_photo_view,
)
from synapse.morph.sanitizer import ReferenceSanitizer, compile_dual_level_freeze
from synapse.morph.schemas import (
    EXIT_CONTRACT_OR_SPDX_VIOLATION,
    EXIT_OK,
    OmniMorphExitError,
)
from synapse.morph.spec_loader import _build_executor_from_sim, load_morph_spec_payload
from synapse.telemetry import TraceContext

__all__ = [
    "dispatch_morph",
    "load_morph_spec_payload",
    "register_morph_subparser",
]

_SUITE_ALIASES: dict[str, tuple[BenchmarkSuiteName, ...]] = {
    "all": BENCHMARK_SUITE_NAMES,
    "glassware": ("Glassware-Morph-Bench",),
    "face": ("Face-Expr-3View-Bench",),
    "character": ("Character-Morph-Bench",),
}


def register_morph_subparser(
    subparsers: Any,
    *,
    json_parent: argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    """Register ``synapse morph`` on the top-level ``synapse`` CLI."""
    parser = cast(
        argparse.ArgumentParser,
        subparsers.add_parser(
            "morph",
            help="RFC 0124 OmniMorph-Forge multimodal asset morphing, Slice-0 pilots & 46-case benchmarks",
            parents=[json_parent],
        ),
    )
    parser.add_argument(
        "--spec",
        default=None,
        help="Path to MorphTargetSpec JSON file.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional output path to write structured JSON report.",
    )
    parser.add_argument(
        "--out-glb",
        default=None,
        help="Optional output path to write the committed morphed .glb mesh (live MCP mode).",
    )
    parser.add_argument(
        "--out-contact-sheet",
        default=None,
        help="Optional output path to write a multi-view target/before/after PNG contact sheet.",
    )
    parser.add_argument(
        "--forgekit-mcp-cmd",
        default=None,
        help="Explicit command to spawn forgekit-mcp stdio server (overrides FORGEKIT_MCP_CLI).",
    )
    parser.add_argument(
        "--vlm-url",
        default=None,
        help="Optional multimodal VLM endpoint URL (Gemini/OpenAI-compatible/Foundary).",
    )
    parser.add_argument(
        "--foundary-url",
        default=None,
        help="Optional Foundary/dervgen_serving base URL for live SAM2 / DINOv2 / FaceLandmarkBA perception.",
    )
    parser.add_argument(
        "--allow-preview-tier2",
        action="store_true",
        help="Allow cpu_preview_rasterizer for Tier-2 gate evaluation when caelum_core_cli is absent (still reports renderer_backend honestly).",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Opt-in offline simulated execution mode (for legacy contract tests without forgekit-mcp).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Execute --slice0 / --benchmark via live forgekit-mcp stdio server (fail-closed Exit 30 if unavailable).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate Phase 0 ReferenceSanitizer, SPDX compliance, freeze contract & route without mutating.",
    )
    parser.add_argument(
        "--slice0",
        action="store_true",
        help="Execute Slice-0 Dual Pilots (Pilot A Glassware M1-A + Pilot B 3-View Face M1-C, S0-1..6).",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Execute RFC 0124 46-case golden benchmark suites (Glassware 12 + Face 16 + Character 18).",
    )
    parser.add_argument(
        "--suite",
        default="all",
        choices=["all", "glassware", "face", "character"],
        help="Subset of benchmark suites to run with --benchmark (default: all).",
    )
    return parser


def _write_json_out(out_path: str | None, payload: dict[str, Any]) -> None:
    if not out_path:
        return
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def _emit_output(
    payload: dict[str, Any],
    *,
    json_mode: bool,
    exit_code: int,
    summary_line: str,
) -> None:
    if json_mode:
        sys.stdout.write(json.dumps(payload, default=str) + "\n")
    elif exit_code == EXIT_OK:
        sys.stdout.write(summary_line + "\n")
    else:
        sys.stderr.write(f"Error [{exit_code}]: {summary_line}\n")


def dispatch_morph(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: TraceContext,
    parser: argparse.ArgumentParser,
) -> int:
    """Execute ``synapse morph`` subcommand with deterministic exit codes."""
    del parser
    out_path: str | None = getattr(parsed, "out", None)
    run_slice0 = bool(getattr(parsed, "slice0", False))
    run_bench = bool(getattr(parsed, "benchmark", False))
    spec_arg: str | None = getattr(parsed, "spec", None)
    dry_run = bool(getattr(parsed, "dry_run", False))
    suite_key = str(getattr(parsed, "suite", "all"))
    live_flag = bool(getattr(parsed, "live", False))
    simulate_flag = bool(getattr(parsed, "simulate", False))
    mcp_cmd_arg: str | None = getattr(parsed, "forgekit_mcp_cmd", None)
    explicit_mcp_cmd = shlex.split(mcp_cmd_arg) if mcp_cmd_arg else None
    foundary_url_arg: str | None = getattr(parsed, "foundary_url", None)
    allow_preview_tier2 = bool(getattr(parsed, "allow_preview_tier2", False))

    prev_log_disable = logging.root.manager.disable
    if json_mode:
        logging.disable(logging.CRITICAL)
    try:
        cm = warnings.catch_warnings() if json_mode else contextlib.nullcontext()
        with cm:
            if json_mode:
                warnings.simplefilter("ignore")
            return _dispatch_morph_inner(
                parsed=parsed,
                json_mode=json_mode,
                trace_ctx=trace_ctx,
                out_path=out_path,
                run_slice0=run_slice0,
                run_bench=run_bench,
                spec_arg=spec_arg,
                dry_run=dry_run,
                suite_key=suite_key,
                live_flag=live_flag,
                simulate_flag=simulate_flag,
                explicit_mcp_cmd=explicit_mcp_cmd,
                foundary_url_arg=foundary_url_arg,
                allow_preview_tier2=allow_preview_tier2,
            )
    finally:
        if json_mode:
            logging.disable(prev_log_disable)


def _dispatch_morph_inner(
    *,
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: TraceContext,
    out_path: str | None,
    run_slice0: bool,
    run_bench: bool,
    spec_arg: str | None,
    dry_run: bool,
    suite_key: str,
    live_flag: bool,
    simulate_flag: bool,
    explicit_mcp_cmd: list[str] | None,
    foundary_url_arg: str | None,
    allow_preview_tier2: bool,
) -> int:
    try:
        if live_flag and simulate_flag:
            raise OmniMorphExitError(
                "Cannot combine --live and --simulate in the same synapse morph invocation.",
                exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
                agent_fix_hint="Pass either --live or --simulate, not both.",
            )

        if run_slice0:
            s0_report = run_slice0_pilots(
                simulate=not live_flag,
                mcp_command=explicit_mcp_cmd,
            )
            code = EXIT_OK if s0_report.all_passed else int(ExitCode.CIRCUIT_BREAKER)
            payload: dict[str, Any] = {
                "status": "ok" if code == EXIT_OK else "error",
                "exit_code": code,
                "trace_id": trace_ctx.trace_id,
                "mode": "slice0",
                **s0_report.to_dict(),
            }
            _write_json_out(out_path, payload)
            _emit_output(
                payload,
                json_mode=json_mode,
                exit_code=code,
                summary_line=(
                    f"[synapse morph --slice0] mode={s0_report.execution_mode} "
                    f"{payload['passed_count']}/{payload['total_checks']} "
                    f"checks passed (all_passed={s0_report.all_passed})."
                ),
            )
            return code

        if run_bench:
            suites = _SUITE_ALIASES.get(suite_key, BENCHMARK_SUITE_NAMES)
            bench_report = run_benchmark_suite(
                suites=suites,
                simulate=not live_flag,
                mcp_command=explicit_mcp_cmd,
            )
            code = EXIT_OK if bench_report.all_passed else int(ExitCode.CIRCUIT_BREAKER)
            payload = {
                "status": "ok" if code == EXIT_OK else "error",
                "exit_code": code,
                "trace_id": trace_ctx.trace_id,
                "mode": "benchmark",
                **bench_report.to_dict(),
            }
            _write_json_out(out_path, payload)
            _emit_output(
                payload,
                json_mode=json_mode,
                exit_code=code,
                summary_line=(
                    f"[synapse morph --benchmark] mode={bench_report.execution_mode} "
                    f"{bench_report.passed_cases}/{bench_report.total_cases} cases passed, "
                    f"tier_git={bench_report.total_tier_git_size_mib:.2f} MiB, "
                    f"pii_free={bench_report.all_pii_free}."
                ),
            )
            return code

        if not spec_arg:
            raise OmniMorphExitError(
                "Must specify one of --spec <spec.json>, --slice0, or --benchmark.",
                exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
                agent_fix_hint="Pass --spec <file.json>, --slice0, or --benchmark.",
            )

        spec_path = Path(spec_arg).resolve()
        spec, extras = load_morph_spec_payload(spec_path)
        use_simulate = bool(getattr(parsed, "simulate", False)) or bool(extras["simulation"])
        out_glb_arg: str | None = getattr(parsed, "out_glb", None)
        out_sheet_arg: str | None = getattr(parsed, "out_contact_sheet", None)
        mcp_cmd_arg: str | None = getattr(parsed, "forgekit_mcp_cmd", None)
        vlm_url_arg: str | None = getattr(parsed, "vlm_url", None)

        mesh_signals = extras["mesh_signals"]
        image_signals = extras["image_signals"]
        if not use_simulate:
            if mesh_signals is None and spec.base_asset_uri:
                base_cand = Path(spec.base_asset_uri.removeprefix("file://"))
                if not base_cand.is_absolute():
                    base_cand = spec_path.parent / base_cand
                if base_cand.is_file():
                    mesh_signals = {spec.base_asset_uri: inspect_glb_for_sanitizer(base_cand)}
            if image_signals is None and spec.image_refs:
                existing_views = []
                for iref in spec.image_refs:
                    img_cand = Path(iref.image_uri.removeprefix("file://"))
                    if not img_cand.is_absolute():
                        img_cand = spec_path.parent / img_cand
                    if img_cand.is_file():
                        existing_views.append(
                            load_photo_view(iref, base_dir=spec_path.parent, target_size=160)
                        )
                if existing_views:
                    image_signals = inspect_photos_for_sanitizer(existing_views)

        if dry_run:
            sanitizer = ReferenceSanitizer()
            pack = sanitizer.sanitize(
                spec,
                requested_models=extras["requested_models"],
                requested_uv_spaces=extras["requested_uv_spaces"],
                donor=extras["donor"],
                mesh_signals=mesh_signals,
                image_signals=image_signals,
                multiview_ba_reproj_px=extras["multiview_ba_reproj_px"],
                primary_view_uri=extras["primary_view_uri"],
                raise_on_abort=True,
            )
            freeze = compile_dual_level_freeze(spec.text_constraint, category=spec.category)
            planned_route = OmniMorphController.select_initial_route(spec)
            payload = {
                "status": "ok",
                "exit_code": EXIT_OK,
                "trace_id": trace_ctx.trace_id,
                "mode": "dry_run",
                "task_id": spec.task_id,
                "category": spec.category,
                "license_lane": pack.license_lane,
                "resolved_base_uri": pack.resolved_base_uri,
                "planned_initial_route": planned_route,
                "frozen_scope_paths": list(freeze.frozen_scope_paths),
                "frozen_region_ids": list(freeze.frozen_region_ids),
                "conflict_warnings": list(pack.conflict_warnings),
            }
            _write_json_out(out_path, payload)
            _emit_output(
                payload,
                json_mode=json_mode,
                exit_code=EXIT_OK,
                summary_line=(
                    f"[synapse morph --dry-run] task={spec.task_id} lane={pack.license_lane} "
                    f"route={planned_route} OK."
                ),
            )
            return EXIT_OK

        live_executor: LiveForgeKitMcpExecutor | None = None
        executor: ForgeKitRouteExecutor
        if use_simulate:
            executor = _build_executor_from_sim(extras["simulation"])
        else:
            explicit_cmd = shlex.split(mcp_cmd_arg) if mcp_cmd_arg else None
            live_executor = LiveForgeKitMcpExecutor(
                spec_base_dir=spec_path.parent,
                output_glb_path=Path(out_glb_arg).resolve() if out_glb_arg else None,
                output_contact_sheet_path=(
                    Path(out_sheet_arg).resolve() if out_sheet_arg else None
                ),
                forgekit_mcp_cmd=explicit_cmd,
                vlm_planner=VlmMorphPlanner(vlm_endpoint_url=vlm_url_arg),
                foundary_serving_url=foundary_url_arg,
            )
            executor = live_executor

        try:
            controller = OmniMorphController(
                executor=executor,
                max_iterations=extras["max_iterations"],
                max_wall_clock_sec=extras["max_wall_clock_sec"],
                allow_preview_tier2=allow_preview_tier2,
            )
            run_res = controller.run(
                spec,
                requested_models=extras["requested_models"],
                requested_uv_spaces=extras["requested_uv_spaces"],
                donor=extras["donor"],
                mesh_signals=mesh_signals,
                image_signals=image_signals,
                multiview_ba_reproj_px=extras["multiview_ba_reproj_px"],
                primary_view_uri=extras["primary_view_uri"],
            )
        finally:
            if live_executor is not None:
                live_executor.close()

        payload = {
            "trace_id": trace_ctx.trace_id,
            "mode": "run",
            "execution_mode": "simulated" if use_simulate else "live_mcp",
            **run_res.to_dict(),
        }
        if live_executor is not None:
            payload["output_glb"] = (
                str(live_executor.committed_glb_path)
                if live_executor.committed_glb_path is not None
                else None
            )
            payload["contact_sheet_png"] = out_sheet_arg
            payload["renderer_backend"] = live_executor.last_renderer_backend
            payload["is_preview_render"] = (
                live_executor.last_renderer_backend.strip().lower() != "caelum-core"
            )
            payload["action_plans"] = [
                {
                    "route_id": p.route_id,
                    "planner_source": p.planner_source,
                    "deformer_kind": p.deformer_kind,
                    "rationale": p.rationale,
                }
                for p in live_executor.action_plans
            ]
        _write_json_out(out_path, payload)
        _emit_output(
            payload,
            json_mode=json_mode,
            exit_code=run_res.exit_code,
            summary_line=(
                f"[synapse morph] task={run_res.task_id} route={run_res.final_route} "
                f"exit={run_res.exit_code} ({run_res.status}): {run_res.message}"
            ),
        )
        return run_res.exit_code

    except OmniMorphExitError as exc:
        err_payload = exc.to_dict()
        err_payload["trace_id"] = trace_ctx.trace_id
        _write_json_out(out_path, err_payload)
        _emit_output(
            err_payload,
            json_mode=json_mode,
            exit_code=exc.exit_code_int,
            summary_line=str(exc),
        )
        return exc.exit_code_int
    except SynapseError as exc:
        err_payload = exc.to_json_dict(trace_id=trace_ctx.trace_id)
        _write_json_out(out_path, err_payload)
        _emit_output(
            err_payload,
            json_mode=json_mode,
            exit_code=int(exc.exit_code),
            summary_line=str(exc),
        )
        return int(exc.exit_code)
    except Exception as exc:
        err = OmniMorphExitError(
            f"Internal error in synapse morph CLI: {type(exc).__name__}: {exc}",
            exit_code=int(ExitCode.CONTRACT_ERROR),
            agent_fix_hint="Check input arguments or inspect stack trace and retry.",
        )
        err_payload = err.to_dict()
        err_payload["trace_id"] = trace_ctx.trace_id
        _write_json_out(out_path, err_payload)
        _emit_output(
            err_payload,
            json_mode=json_mode,
            exit_code=int(ExitCode.CONTRACT_ERROR),
            summary_line=str(err),
        )
        return int(ExitCode.CONTRACT_ERROR)
