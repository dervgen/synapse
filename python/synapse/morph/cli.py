# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""``synapse morph`` CLI subcommand (RFC 0124 v1.3 / PLAN-0192 PR-192-12).

Supports::

    synapse morph --spec <spec.json> [--out <report.json>] [--dry-run]
    synapse morph --slice0 [--out <report.json>] [--json]
    synapse morph --benchmark [--suite all|glassware|face|character] [--out <report.json>] [--json]

Deterministic exit codes (``DESIGN-0124-03 §3``)::

    0  — OK (all gates passed / dry-run valid)
    10 — Contract, input schema, commercial SPDX (NEG-FT01), or DualLevelFreeze violation
    20 — Irreconcilable AbortConflict, missing spec file, or terminal gate abort
    30 — Inference / geometry backend unavailable (fail-closed)
    40 — Budget / stagnation / 15-min wall-clock circuit breaker (NEG-124-05)
    50 — Unexpected internal runtime error
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

from synapse.errors import SynapseError
from synapse.morph.ai_planner import VlmMorphPlanner
from synapse.morph.benchmarks import (
    BENCHMARK_SUITE_NAMES,
    BenchmarkSuiteName,
    run_benchmark_suite,
    run_slice0_pilots,
)
from synapse.morph.controller import (
    MAX_ITERATIONS_HARD_CAP,
    MAX_WALL_CLOCK_SEC_HARD_CAP,
    ForgeKitRouteExecutor,
    OmniMorphController,
    SimulatedForgeKitExecutor,
    SimulatedStepPlan,
    Tier0AnatomyReport,
    Tier2OpticalReport,
)
from synapse.morph.mcp_executor import LiveForgeKitMcpExecutor
from synapse.morph.perception import (
    inspect_glb_for_sanitizer,
    inspect_photos_for_sanitizer,
    load_photo_view,
)
from synapse.morph.sanitizer import ReferenceSanitizer, compile_dual_level_freeze
from synapse.morph.schemas import (
    EXIT_BACKEND_UNAVAILABLE,
    EXIT_CONFLICT_OR_GATE_ABORT,
    EXIT_CONTRACT_OR_SPDX_VIOLATION,
    EXIT_INTERNAL_ERROR,
    EXIT_OK,
    AssetCategory,
    DonorAssetMetadata,
    ImageInspectionSignal,
    ImageReference,
    IntentLayer,
    MeshInspectionSignal,
    ModelReference,
    MorphTargetSpec,
    OmniMorphExitError,
    SourceProvenance,
    TextDeltaConstraint,
    ViewHint,
)
from synapse.telemetry import TraceContext

__all__ = [
    "dispatch_morph",
    "load_morph_spec_payload",
    "register_morph_subparser",
]

_VALID_CATEGORIES: frozenset[str] = frozenset(
    {
        "axisymmetric_prop",
        "rigid_prop",
        "character_face",
        "character_hand",
        "character_foot",
        "character_hair",
        "character_fullbody",
    }
)
_VALID_PROVENANCES: frozenset[str] = frozenset(
    {"studio_scan", "real_photo", "curated_asset", "ai_generated", "unknown"}
)
_VALID_VIEW_HINTS: frozenset[str] = frozenset(
    {"front", "three_quarter", "side_70", "profile_90", "top", "back", "auto"}
)
_VALID_INTENT_LAYERS: frozenset[str] = frozenset(
    {"auto", "rest_shape", "pose_expr", "appearance", "mixed"}
)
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
        "--serve",
        action="store_true",
        help="Run the live HTTP OmniMorph server (POST /api/v1/morph/run, GET /api/v1/morph/health) for asset-forge / grand-studio.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host when running --serve (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8090,
        help="Bind port when running --serve (default: 8090).",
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


def _parse_step_plan(raw: dict[str, Any]) -> SimulatedStepPlan:
    tier0_raw = raw.get("tier0") or {}
    tier2_raw = raw.get("tier2") or {}
    return SimulatedStepPlan(
        silhouette_iou=float(raw.get("silhouette_iou", 0.97)),
        contour_chamfer_norm=float(raw.get("contour_chamfer_norm", 0.008)),
        radial_profile_rmse=(
            float(raw["radial_profile_rmse"])
            if raw.get("radial_profile_rmse") is not None
            else None
        ),
        topology_switch_hint=raw.get("topology_switch_hint", "homeomorphic_morph"),
        frozen_vertex_max_disp_mm=float(raw.get("frozen_vertex_max_disp_mm", 0.0)),
        uv_albedo_frozen_delta_e00=float(raw.get("uv_albedo_frozen_delta_e00", 0.35)),
        turntable_roundness_err_pct=(
            float(raw["turntable_roundness_err_pct"])
            if raw.get("turntable_roundness_err_pct") is not None
            else None
        ),
        rest_mesh_modified=bool(raw.get("rest_mesh_modified", False)),
        frozen_scope_violated=bool(raw.get("frozen_scope_violated", False)),
        frozen_scope_violation_path=str(raw.get("frozen_scope_violation_path", "")),
        raw_rgb_uncalibrated_bypass=bool(raw.get("raw_rgb_uncalibrated_bypass", False)),
        vlm_override_attempted=bool(raw.get("vlm_override_attempted", False)),
        tier0=Tier0AnatomyReport(
            is_manifold=bool(tier0_raw.get("is_manifold", True)),
            is_open_surface=bool(tier0_raw.get("is_open_surface", False)),
            min_dual_wall_clearance_mm=(
                float(tier0_raw["min_dual_wall_clearance_mm"])
                if tier0_raw.get("min_dual_wall_clearance_mm") is not None
                else None
            ),
            monotonic_profile_warp_valid=bool(tier0_raw.get("monotonic_profile_warp_valid", True)),
            unconstrained_axisymmetric_sculpt=bool(
                tier0_raw.get("unconstrained_axisymmetric_sculpt", False)
            ),
        ),
        tier2=Tier2OpticalReport(
            renderer_backend=str(tier2_raw.get("renderer_backend", "caelum-core")),
            sim_cache_pin_sha256=str(tier2_raw.get("sim_cache_pin_sha256", "a" * 64)),
            thin_walled=bool(tier2_raw.get("thin_walled", False)),
            medium_priority=int(tier2_raw.get("medium_priority", 20)),
            lpips=float(tier2_raw.get("lpips", 0.08)),
            ssim=float(tier2_raw.get("ssim", 0.92)),
            microsurface_b256_passed=bool(tier2_raw.get("microsurface_b256_passed", True)),
            jev_cleanliness_score=float(tier2_raw.get("jev_cleanliness_score", 0.95)),
        ),
    )


def load_morph_spec_payload(spec_path: Path) -> tuple[MorphTargetSpec, dict[str, Any]]:
    """Load and validate a ``MorphTargetSpec`` JSON file plus optional runtime options."""
    if not spec_path.is_file():
        raise OmniMorphExitError(
            f"Morph spec file not found: {spec_path}",
            exit_code=EXIT_CONFLICT_OR_GATE_ABORT,
            diagnostics={"spec_path": str(spec_path)},
            agent_fix_hint="Provide an existing --spec JSON file path.",
        )

    try:
        raw = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise OmniMorphExitError(
            f"Invalid JSON in morph spec {spec_path}: {exc}",
            exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
            diagnostics={"spec_path": str(spec_path)},
            agent_fix_hint="Fix JSON syntax in the --spec file.",
        ) from exc

    if not isinstance(raw, dict):
        raise OmniMorphExitError(
            "Morph spec JSON root must be an object.",
            exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
        )

    task_id = str(raw.get("task_id", "")).strip()
    category_raw = str(raw.get("category", "")).strip()
    if not task_id or category_raw not in _VALID_CATEGORIES:
        raise OmniMorphExitError(
            f"Morph spec requires valid 'task_id' and 'category' in {sorted(_VALID_CATEGORIES)}.",
            exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
            diagnostics={"task_id": task_id, "category": category_raw},
            agent_fix_hint="Set task_id and a valid RFC 0124 AssetCategory in spec JSON.",
        )

    model_refs: list[ModelReference] = []
    for m in raw.get("model_refs", []):
        prov = str(m.get("provenance", "unknown"))
        if prov not in _VALID_PROVENANCES:
            prov = "unknown"
        model_refs.append(
            ModelReference(
                mesh_uri=str(m["mesh_uri"]),
                provenance=cast(SourceProvenance, prov),
                trust_prior=float(m.get("trust_prior", 0.85)),
            )
        )

    image_refs: list[ImageReference] = []
    for im in raw.get("image_refs", []):
        vh = str(im.get("view_hint", "auto"))
        if vh not in _VALID_VIEW_HINTS:
            vh = "auto"
        prov = str(im.get("provenance", "unknown"))
        if prov not in _VALID_PROVENANCES:
            prov = "unknown"
        image_refs.append(
            ImageReference(
                image_uri=str(im["image_uri"]),
                view_hint=cast(ViewHint, vh),
                provenance=cast(SourceProvenance, prov),
                foreground_mask_uri=im.get("foreground_mask_uri"),
                trust_prior=float(im.get("trust_prior", 0.80)),
            )
        )

    tc_raw = raw.get("text_constraint")
    text_constraint: TextDeltaConstraint | None = None
    if isinstance(tc_raw, dict):
        ilayer = str(tc_raw.get("intent_layer", "auto"))
        if ilayer not in _VALID_INTENT_LAYERS:
            ilayer = "auto"
        text_constraint = TextDeltaConstraint(
            raw_prompt=str(tc_raw.get("raw_prompt", "")),
            target_regions=tuple(str(r) for r in tc_raw.get("target_regions", ())),
            frozen_regions=tuple(str(r) for r in tc_raw.get("frozen_regions", ())),
            intent_layer=cast(IntentLayer, ilayer),
        )

    spec = MorphTargetSpec(
        task_id=task_id,
        category=cast(AssetCategory, category_raw),
        base_asset_uri=raw.get("base_asset_uri"),
        model_refs=tuple(model_refs),
        image_refs=tuple(image_refs),
        text_constraint=text_constraint,
        commercial_only=bool(raw.get("commercial_only", True)),
    )

    # Parse optional runtime extras
    donor_raw = raw.get("donor")
    donor: DonorAssetMetadata | None = None
    if isinstance(donor_raw, dict):
        donor = DonorAssetMetadata(
            donor_id=str(donor_raw["donor_id"]),
            uri=str(donor_raw["uri"]),
            license_id=str(donor_raw.get("license_id", "CC0-1.0")),
            cosine_similarity=float(donor_raw.get("cosine_similarity", 1.0)),
            research_only=bool(donor_raw.get("research_only", False)),
        )

    mesh_signals: dict[str, MeshInspectionSignal] = {}
    for uri, ms in (raw.get("mesh_signals") or {}).items():
        mesh_signals[str(uri)] = MeshInspectionSignal(
            mesh_uri=str(ms.get("mesh_uri", uri)),
            region_id=str(ms.get("region_id", "global")),
            connected_component_count=int(ms.get("connected_component_count", 1)),
            has_floating_components=bool(ms.get("has_floating_components", False)),
            is_manifold=bool(ms.get("is_manifold", True)),
            has_inner_wall=bool(ms.get("has_inner_wall", True)),
            min_dual_wall_clearance_mm=float(ms.get("min_dual_wall_clearance_mm", 2.0)),
            fused_digits_detected=bool(ms.get("fused_digits_detected", False)),
            digit_count=int(ms["digit_count"]) if ms.get("digit_count") is not None else None,
        )

    image_signals: dict[str, ImageInspectionSignal] = {}
    for uri, ims in (raw.get("image_signals") or {}).items():
        image_signals[str(uri)] = ImageInspectionSignal(
            image_uri=str(ims.get("image_uri", uri)),
            region_id=str(ims.get("region_id", "global")),
            detected_finger_count=(
                int(ims["detected_finger_count"])
                if ims.get("detected_finger_count") is not None
                else None
            ),
            palm_chirality_sign=(
                float(ims["palm_chirality_sign"])
                if ims.get("palm_chirality_sign") is not None
                else None
            ),
            expected_chirality_sign=(
                float(ims["expected_chirality_sign"])
                if ims.get("expected_chirality_sign") is not None
                else None
            ),
            multiview_ba_reproj_px=(
                float(ims["multiview_ba_reproj_px"])
                if ims.get("multiview_ba_reproj_px") is not None
                else None
            ),
            is_primary_view=bool(ims.get("is_primary_view", False)),
        )

    extras: dict[str, Any] = {
        "requested_models": tuple(str(m) for m in raw.get("requested_models", ())),
        "requested_uv_spaces": tuple(str(u) for u in raw.get("requested_uv_spaces", ())),
        "donor": donor,
        "mesh_signals": mesh_signals or None,
        "image_signals": image_signals or None,
        "multiview_ba_reproj_px": (
            float(raw["multiview_ba_reproj_px"])
            if raw.get("multiview_ba_reproj_px") is not None
            else None
        ),
        "primary_view_uri": raw.get("primary_view_uri"),
        "max_iterations": int(raw.get("max_iterations", MAX_ITERATIONS_HARD_CAP)),
        "max_wall_clock_sec": float(raw.get("max_wall_clock_sec", MAX_WALL_CLOCK_SEC_HARD_CAP)),
        "simulation": raw.get("simulation") if isinstance(raw.get("simulation"), dict) else {},
    }
    return spec, extras


def _build_executor_from_sim(sim: dict[str, Any]) -> SimulatedForgeKitExecutor:
    plans_raw = sim.get("step_plans") or []
    step_plans = tuple(_parse_step_plan(p) for p in plans_raw if isinstance(p, dict))
    return SimulatedForgeKitExecutor(
        step_plans=step_plans,
        backend_available=bool(sim.get("backend_available", True)),
        unavailable_service=str(sim.get("unavailable_service", "foundary:sam2")),
        raise_internal_error=bool(sim.get("raise_internal_error", False)),
    )


def dispatch_morph(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: TraceContext,
    parser: argparse.ArgumentParser,
) -> int:
    """Execute ``synapse morph`` and return exact deterministic exit code ``0/10/20/30/40/50``."""
    out_path: str | None = getattr(parsed, "out", None)
    run_slice0: bool = bool(getattr(parsed, "slice0", False))
    run_bench: bool = bool(getattr(parsed, "benchmark", False))
    spec_arg: str | None = getattr(parsed, "spec", None)
    dry_run: bool = bool(getattr(parsed, "dry_run", False))
    suite_key: str = str(getattr(parsed, "suite", "all"))
    live_flag: bool = bool(getattr(parsed, "live", False))
    simulate_flag: bool = bool(getattr(parsed, "simulate", False))
    mcp_cmd_raw: str | None = getattr(parsed, "forgekit_mcp_cmd", None)
    explicit_mcp_cmd: list[str] | None = shlex.split(mcp_cmd_raw) if mcp_cmd_raw else None
    foundary_url_arg: str | None = getattr(parsed, "foundary_url", None)
    allow_preview_tier2: bool = bool(getattr(parsed, "allow_preview_tier2", False))
    serve_flag: bool = bool(getattr(parsed, "serve", False))

    try:
        if serve_flag:
            host = str(getattr(parsed, "host", "127.0.0.1"))
            port = int(getattr(parsed, "port", 8090))
            sys.stdout.write(
                json.dumps(
                    {
                        "status": "listening",
                        "host": host,
                        "port": port,
                        "endpoint": f"http://{host}:{port}/api/v1/morph/run",
                    }
                )
                + "\n"
            )
            sys.stdout.flush()
            try:
                proc = subprocess.run(  # noqa: S603
                    [
                        sys.executable,
                        "-m",
                        "dervgen_serving.server",
                        "--host",
                        host,
                        "--port",
                        str(port),
                    ],
                    check=False,
                )
            except KeyboardInterrupt:
                return EXIT_OK
            return EXIT_OK if proc.returncode == 0 else EXIT_BACKEND_UNAVAILABLE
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
            code = EXIT_OK if s0_report.all_passed else EXIT_CONFLICT_OR_GATE_ABORT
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
            code = EXIT_OK if bench_report.all_passed else EXIT_CONFLICT_OR_GATE_ABORT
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

        # Real file-backed signal extraction when running live (non-simulated) without pre-supplied signals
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
            exit_code=EXIT_INTERNAL_ERROR,
            agent_fix_hint="Inspect stack trace or report internal bug.",
        )
        err_payload = err.to_dict()
        err_payload["trace_id"] = trace_ctx.trace_id
        _write_json_out(out_path, err_payload)
        _emit_output(
            err_payload,
            json_mode=json_mode,
            exit_code=EXIT_INTERNAL_ERROR,
            summary_line=str(err),
        )
        return EXIT_INTERNAL_ERROR
