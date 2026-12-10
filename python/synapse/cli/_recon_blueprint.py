# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Blueprint-guided 3D modeling CLI subcommands (``synapse recon blueprint ...``, SYN-RFC-0077)."""

from __future__ import annotations

from typing import Any, cast

from synapse.cli.common import (
    ContractValidationError,
    ExitCode,
    Path,
    SynapseError,
    _run_with_json_mode,
    argparse,
    json,
    sys,
)


def register_blueprint_subparser(
    recon_sub: argparse._SubParsersAction,  # type: ignore[type-arg]
    parents: list[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    """Register ``synapse recon blueprint`` subcommand group."""
    bp_parser = recon_sub.add_parser(
        "blueprint",
        help="2D wireframe blueprint validation, 512-slice growth & multi-part assembly (SYN-RFC-0077)",
        parents=parents,
    )
    bp_sub = bp_parser.add_subparsers(dest="blueprint_command")

    bp_val = bp_sub.add_parser(
        "validate",
        help="Validate a wireframe_blueprint_pack.v1 or assembly_blueprint.v1 directory/manifest",
        parents=parents,
    )
    bp_val.add_argument(
        "pack_path",
        help="Path to part/assembly directory or manifest JSON file",
    )
    bp_val.add_argument(
        "--decontam-lock",
        default=None,
        help="Optional DecontamLock JSON path for 2D SimHash64 collision checks (NEG-BP03)",
    )
    bp_val.add_argument(
        "--max-view-drift",
        type=float,
        default=0.08,
        help="Maximum allowed orthographic cross-view height/width drift ratio (default: 0.08)",
    )
    bp_val.add_argument(
        "--max-slice-drift",
        type=float,
        default=0.10,
        help="Maximum allowed Contact Sheet cell envelope drift ratio (default: 0.10)",
    )
    bp_val.add_argument(
        "--enforce-resolution-tier",
        action="store_true",
        default=False,
        help="Enforce 2K/4K minimum pixel dimensions declared in manifest entries",
    )

    bp_grow = bp_sub.add_parser(
        "grow-part",
        help="Grow a 512-layer single-axis or tri-planar SDF 3D mesh from a blueprint part pack",
        parents=parents,
    )
    bp_grow.add_argument(
        "part_path",
        help="Path to single-part blueprint directory or part_manifest.v1.json",
    )
    bp_grow.add_argument(
        "--layers",
        type=int,
        default=512,
        help="Number of interpolated SDF growth layers along primary axis (default: 512)",
    )
    bp_grow.add_argument(
        "--grid-res",
        type=int,
        default=64,
        help="Lateral voxel grid resolution (default: 64 for fast CPU; 128/256 for high detail)",
    )
    bp_grow.add_argument(
        "--mode",
        choices=["auto", "single", "triplanar", "quad-loft"],
        default="auto",
        help="Growth engine mode: auto, single, triplanar, or quad-loft (default: auto)",
    )
    bp_grow.add_argument(
        "--ring-vertices",
        type=int,
        default=24,
        help="Target vertices per cross-section ring for quad-loft mode (default: 24)",
    )
    bp_grow.add_argument(
        "--num-rings",
        type=int,
        default=32,
        help="Longitudinal quad ring count for quad-loft mode (default: 32)",
    )
    bp_grow.add_argument(
        "--output",
        "-o",
        default="./output/blueprint_growth",
        help="Output directory for .glb, .obj, growth_report.json, and optional slice volume",
    )
    bp_grow.add_argument(
        "--save-volume",
        action="store_true",
        default=False,
        help="Also export compressed float16 SDF slice stack (.npz) for ForgeKit 512-layer scrubber",
    )

    bp_proj = bp_sub.add_parser(
        "project-guides",
        help="Project 4-color 2D semantic topology guide images onto a 3D mesh (guides.v1.json)",
        parents=parents,
    )
    bp_proj.add_argument(
        "part_path",
        help="Path to blueprint part directory or part_manifest.v1.json",
    )
    bp_proj.add_argument(
        "--mesh",
        required=True,
        help="Target 3D mesh (.glb or .obj) onto which 2D guides are raycast-projected",
    )
    bp_proj.add_argument(
        "--output",
        "-o",
        default="./output/blueprint_guides",
        help="Output directory for guides.v1.json and optional guides.obj",
    )
    bp_proj.add_argument(
        "--no-obj",
        action="store_true",
        default=False,
        help="Skip exporting Wavefront .obj polyline preview file",
    )

    bp_asm = bp_sub.add_parser(
        "assemble",
        help="Grow all parts in an assembly_blueprint.v1 pack, weld/attach connectors & export GLB",
        parents=parents,
    )
    bp_asm.add_argument(
        "assembly_path",
        help="Path to assembly directory or assembly_blueprint.v1.json",
    )
    bp_asm.add_argument(
        "--layers",
        type=int,
        default=256,
        help="SDF growth layer count for volumetric parts (default: 256)",
    )
    bp_asm.add_argument(
        "--grid-res",
        type=int,
        default=44,
        help="Lateral voxel grid resolution per part (default: 44)",
    )
    bp_asm.add_argument(
        "--sdf-union-grid-res",
        type=int,
        default=32,
        help="Grid resolution for local sdf_smooth_union welding (default: 32)",
    )
    bp_asm.add_argument(
        "--output",
        "-o",
        default="./output/blueprint_assembly",
        help="Output directory for assembled multi-node .glb and assembly_report.json",
    )

    bp_cur = bp_sub.add_parser(
        "curate",
        help="BlueprintBench-v1 testset curation: build review dashboard & human Rubric sign-off",
        parents=parents,
    )
    cur_sub = bp_cur.add_subparsers(dest="curate_command")

    cur_build = cur_sub.add_parser(
        "build-review",
        help="Validate staged pack, grow/assemble 3D GLB & emit zero-CDN HTML review dashboard",
        parents=parents,
    )
    cur_build.add_argument(
        "slot_id", help="Slot ID from manifest_v1.json (e.g. BP01_ceramic_mug_hollow)"
    )
    cur_build.add_argument(
        "staging_dir", help="Path to staged blueprint pack directory or manifest JSON"
    )
    cur_build.add_argument(
        "--output",
        "-o",
        default="./output/blueprint_review",
        help="Output directory for mesh/, review_dashboard.html, and review_bundle.json",
    )
    cur_build.add_argument(
        "--manifest",
        default=None,
        help="Optional manifest_v1.json path (used for hint & --update-manifest)",
    )
    cur_build.add_argument(
        "--update-manifest",
        action="store_true",
        default=False,
        help="Update slot review_status in manifest_v1.json to mesh_generated_pending_review",
    )
    cur_build.add_argument(
        "--layers", type=int, default=128, help="SDF growth layers (default: 128)"
    )
    cur_build.add_argument(
        "--grid-res", type=int, default=44, help="Lateral grid resolution (default: 44)"
    )
    cur_build.add_argument(
        "--max-view-drift",
        type=float,
        default=0.08,
        help="Maximum allowed orthographic cross-view drift ratio (default: 0.08)",
    )
    cur_build.add_argument(
        "--max-slice-drift",
        type=float,
        default=0.10,
        help="Maximum allowed Contact Sheet cell envelope drift ratio (default: 0.10)",
    )

    cur_app = cur_sub.add_parser(
        "approve",
        help="Sign off all 6 human Rubric items (NEG-BP09) & lock hashes into manifest_v1.json",
        parents=parents,
    )
    cur_app.add_argument("slot_id", help="Slot ID to promote to approved curated gold")
    cur_app.add_argument(
        "--manifest",
        default="benchmarks/blueprint_bench/manifest_v1.json",
        help="Path to BlueprintBench manifest_v1.json",
    )
    cur_app.add_argument("--reviewer", required=True, help="Human reviewer identifier")
    cur_app.add_argument(
        "--bundle-dir",
        default=None,
        help="Directory produced by curate build-review (reads hashes from review_bundle.json)",
    )
    cur_app.add_argument(
        "--rubric-json",
        default=None,
        help="JSON object mapping R1..R6 to 'pass'|'fail'|'not_applicable'",
    )
    cur_app.add_argument(
        "--pass-all",
        action="store_true",
        default=False,
        help="Convenience flag setting R1..R6='pass' (combine with --r6-na for non-hair single parts)",
    )
    cur_app.add_argument(
        "--r6-na",
        action="store_true",
        default=False,
        help="With --pass-all, set R6_hair_and_slot_isolation='not_applicable'",
    )
    cur_app.add_argument(
        "--input-pack-sha256", default="", help="Explicit pack SHA-256 (overrides bundle)"
    )
    cur_app.add_argument(
        "--reference-mesh-sha256", default="", help="Explicit GLB SHA-256 (overrides bundle)"
    )
    cur_app.add_argument(
        "--simhash64-2d", default="", help="Explicit 16-hex SimHash64 (overrides bundle)"
    )
    cur_app.add_argument("--notes", default="", help="Optional human review notes")
    cur_app.add_argument(
        "--human-review-out", default=None, help="Optional path to write human_review.json"
    )

    cur_rej = cur_sub.add_parser(
        "reject",
        help="Mark a candidate slot as needs_regen or rejected after human inspection",
        parents=parents,
    )
    cur_rej.add_argument("slot_id", help="Slot ID to reject or return for regeneration")
    cur_rej.add_argument(
        "--manifest",
        default="benchmarks/blueprint_bench/manifest_v1.json",
        help="Path to BlueprintBench manifest_v1.json",
    )
    cur_rej.add_argument("--reviewer", required=True, help="Human reviewer identifier")
    cur_rej.add_argument(
        "--status",
        choices=["needs_regen", "rejected"],
        default="needs_regen",
        help="Outcome status (default: needs_regen)",
    )
    cur_rej.add_argument(
        "--rubric-json", default=None, help="Optional partial/full rubric verdicts JSON"
    )
    cur_rej.add_argument(
        "--notes", default="", help="Reason for rejection or prompt refinement notes"
    )
    cur_rej.add_argument(
        "--human-review-out", default=None, help="Optional path to write human_review.json"
    )

    return cast(argparse.ArgumentParser, bp_parser)


def _cmd_blueprint_validate(args: argparse.Namespace) -> dict[str, Any]:
    from synapse.recon.blueprint.ingest import validate_blueprint_pack

    pack_path = Path(str(args.pack_path))
    lock_raw = getattr(args, "decontam_lock", None)
    lock_path = Path(str(lock_raw)) if lock_raw else None
    max_view_drift = float(getattr(args, "max_view_drift", 0.08))
    max_slice_drift = float(getattr(args, "max_slice_drift", 0.10))
    enforce_res = bool(getattr(args, "enforce_resolution_tier", False))

    if max_view_drift <= 0.0 or max_slice_drift <= 0.0:
        raise ContractValidationError(
            "Drift thresholds (--max-view-drift, --max-slice-drift) must be > 0.",
            agent_fix_hint="Use positive ratios such as --max-view-drift 0.08 --max-slice-drift 0.10.",
        )

    report = validate_blueprint_pack(
        pack_path,
        decontam_lock_path=lock_path,
        max_view_drift=max_view_drift,
        max_slice_drift=max_slice_drift,
        enforce_resolution_tier=enforce_res,
    )
    payload = report.to_dict()
    payload["status"] = "ok"
    return payload


def _cmd_blueprint_grow_part(args: argparse.Namespace) -> dict[str, Any]:
    from synapse.recon.blueprint.quad_loft import QuadLoftConfig, loft_part_from_blueprint
    from synapse.recon.blueprint.schema import load_part_manifest
    from synapse.recon.blueprint.slice_sdf import (
        GrowthMode,
        SliceGrowthConfig,
        grow_part_from_blueprint,
    )

    part_path = Path(str(args.part_path))
    out_dir = Path(str(getattr(args, "output", "./output/blueprint_growth")))
    mode_str = str(getattr(args, "mode", "auto"))

    use_quad_loft = mode_str == "quad-loft"
    if mode_str == "auto":
        manifest, _ = load_part_manifest(part_path)
        use_quad_loft = manifest.growth_engine == "quad_loft"

    if use_quad_loft:
        qcfg = QuadLoftConfig(
            ring_vertex_count=int(getattr(args, "ring_vertices", 24)),
            num_rings=int(getattr(args, "num_rings", 32)),
        )
        qres = loft_part_from_blueprint(part_path, config=qcfg, output_dir=out_dir)
        payload = qres.to_summary_dict()
        payload["status"] = "ok"
        return payload

    mode_val: GrowthMode = (
        "triplanar" if mode_str == "triplanar" else ("single" if mode_str == "single" else "auto")
    )
    cfg = SliceGrowthConfig(
        target_layers=int(getattr(args, "layers", 512)),
        lateral_resolution=int(getattr(args, "grid_res", 64)),
        mode=mode_val,
        save_volume_npz=bool(getattr(args, "save_volume", False)),
    )
    res = grow_part_from_blueprint(part_path, config=cfg, output_dir=out_dir)
    payload = res.to_summary_dict()
    payload["status"] = "ok"
    return payload


def _cmd_blueprint_project_guides(args: argparse.Namespace) -> dict[str, Any]:
    from synapse.recon.blueprint.guide_project import project_blueprint_guides_onto_mesh

    res = project_blueprint_guides_onto_mesh(
        Path(str(args.part_path)),
        Path(str(args.mesh)),
        output_dir=Path(str(getattr(args, "output", "./output/blueprint_guides"))),
        export_obj=not bool(getattr(args, "no_obj", False)),
    )
    payload = res.to_summary_dict()
    payload["status"] = "ok"
    return payload


def _cmd_blueprint_assemble(args: argparse.Namespace) -> dict[str, Any]:
    from synapse.recon.blueprint.assembler import assemble_blueprint_pack
    from synapse.recon.blueprint.slice_sdf import SliceGrowthConfig

    gcfg = SliceGrowthConfig(
        target_layers=int(getattr(args, "layers", 256)),
        lateral_resolution=int(getattr(args, "grid_res", 44)),
    )
    res = assemble_blueprint_pack(
        Path(str(args.assembly_path)),
        output_dir=Path(str(getattr(args, "output", "./output/blueprint_assembly"))),
        growth_config=gcfg,
        sdf_union_grid_res=int(getattr(args, "sdf_union_grid_res", 32)),
    )
    payload = res.to_summary_dict()
    payload["status"] = "ok"
    return payload


def _cmd_blueprint_curate_build(args: argparse.Namespace) -> dict[str, Any]:
    from synapse.bench.blueprint_curator import build_review_bundle

    manifest_raw = getattr(args, "manifest", None)
    res = build_review_bundle(
        str(args.slot_id),
        Path(str(args.staging_dir)),
        Path(str(getattr(args, "output", "./output/blueprint_review"))),
        manifest_path=Path(str(manifest_raw)) if manifest_raw else None,
        target_layers=int(getattr(args, "layers", 128)),
        lateral_resolution=int(getattr(args, "grid_res", 44)),
        max_view_drift=float(getattr(args, "max_view_drift", 0.08)),
        max_slice_drift=float(getattr(args, "max_slice_drift", 0.10)),
        update_manifest_status=bool(getattr(args, "update_manifest", False)),
    )
    payload = res.to_dict()
    payload["status"] = "ok"
    return payload


def _parse_rubric_arg(args: argparse.Namespace) -> dict[str, str]:
    from synapse.bench.blueprint_curator import RUBRIC_ITEMS

    raw_json = getattr(args, "rubric_json", None)
    if raw_json:
        try:
            parsed = json.loads(str(raw_json))
        except json.JSONDecodeError as exc:
            raise ContractValidationError(
                f"Invalid --rubric-json payload: {exc}",
                agent_fix_hint="Pass a valid JSON object mapping R1..R6 to 'pass'/'fail'/'not_applicable'.",
            ) from exc
        if not isinstance(parsed, dict):
            raise ContractValidationError(
                "--rubric-json must decode to a JSON object.",
                agent_fix_hint="Pass a JSON object mapping R1..R6 keys.",
            )
        return {str(k): str(v) for k, v in parsed.items()}

    if bool(getattr(args, "pass_all", False)):
        rubric = dict.fromkeys(RUBRIC_ITEMS, "pass")
        if bool(getattr(args, "r6_na", False)):
            rubric["R6_hair_and_slot_isolation"] = "not_applicable"
        return rubric

    raise ContractValidationError(
        "Either --rubric-json or --pass-all is required for curate approve.",
        agent_fix_hint="Pass --rubric-json '{...}' or --pass-all [--r6-na] after completing visual review.",
    )


def _cmd_blueprint_curate_approve(args: argparse.Namespace) -> dict[str, Any]:
    from synapse.bench.blueprint_curator import approve_slot

    rubric = _parse_rubric_arg(args)
    bdir_raw = getattr(args, "bundle_dir", None)
    h_out_raw = getattr(args, "human_review_out", None)
    payload = approve_slot(
        Path(str(args.manifest)),
        str(args.slot_id),
        reviewer=str(args.reviewer),
        rubric=rubric,
        bundle_dir=Path(str(bdir_raw)) if bdir_raw else None,
        input_pack_sha256=str(getattr(args, "input_pack_sha256", "")),
        reference_mesh_sha256=str(getattr(args, "reference_mesh_sha256", "")),
        simhash64_2d=str(getattr(args, "simhash64_2d", "")),
        notes=str(getattr(args, "notes", "")),
        human_review_out=Path(str(h_out_raw)) if h_out_raw else None,
    )
    payload["status"] = "ok"
    return payload


def _cmd_blueprint_curate_reject(args: argparse.Namespace) -> dict[str, Any]:
    from synapse.bench.blueprint_curator import ReviewRejectStatus, reject_slot

    raw_json = getattr(args, "rubric_json", None)
    rubric: dict[str, str] | None = None
    if raw_json:
        try:
            parsed = json.loads(str(raw_json))
        except json.JSONDecodeError as exc:
            raise ContractValidationError(
                f"Invalid --rubric-json payload: {exc}",
                agent_fix_hint="Pass a valid JSON object.",
            ) from exc
        if isinstance(parsed, dict):
            rubric = {str(k): str(v) for k, v in parsed.items()}

    status_raw = str(getattr(args, "status", "needs_regen"))
    status_val: ReviewRejectStatus = "rejected" if status_raw == "rejected" else "needs_regen"
    h_out_raw = getattr(args, "human_review_out", None)
    payload = reject_slot(
        Path(str(args.manifest)),
        str(args.slot_id),
        reviewer=str(args.reviewer),
        status=status_val,
        rubric=rubric,
        notes=str(getattr(args, "notes", "")),
        human_review_out=Path(str(h_out_raw)) if h_out_raw else None,
    )
    payload["status"] = "ok"
    return payload


def dispatch_recon_blueprint(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: Any,
) -> int:
    """Dispatch ``synapse recon blueprint <subcmd>``."""
    bp_cmd = getattr(parsed, "blueprint_command", None)
    if bp_cmd == "validate":
        return _run_with_json_mode(_cmd_blueprint_validate, parsed, json_mode, trace_ctx)
    if bp_cmd == "grow-part":
        return _run_with_json_mode(_cmd_blueprint_grow_part, parsed, json_mode, trace_ctx)
    if bp_cmd == "project-guides":
        return _run_with_json_mode(_cmd_blueprint_project_guides, parsed, json_mode, trace_ctx)
    if bp_cmd == "assemble":
        return _run_with_json_mode(_cmd_blueprint_assemble, parsed, json_mode, trace_ctx)
    if bp_cmd == "curate":
        cur_cmd = getattr(parsed, "curate_command", None)
        if cur_cmd == "build-review":
            return _run_with_json_mode(_cmd_blueprint_curate_build, parsed, json_mode, trace_ctx)
        if cur_cmd == "approve":
            return _run_with_json_mode(_cmd_blueprint_curate_approve, parsed, json_mode, trace_ctx)
        if cur_cmd == "reject":
            return _run_with_json_mode(_cmd_blueprint_curate_reject, parsed, json_mode, trace_ctx)
        err = SynapseError(
            "Missing curate sub-command (build-review|approve|reject)",
            ExitCode.CONTRACT_ERROR,
            "Use 'synapse recon blueprint curate build-review|approve|reject --help'.",
        )
        if json_mode:
            json.dump(err.to_json_dict(trace_ctx.trace_id), sys.stdout, default=str)
            print()
        else:
            print(f"[Synapse] {err}. {err.agent_fix_hint}", file=sys.stderr)
        return int(err.exit_code)

    err = SynapseError(
        "Missing blueprint sub-command (validate|grow-part|project-guides|assemble|curate)",
        ExitCode.CONTRACT_ERROR,
        "Use 'synapse recon blueprint validate|grow-part|project-guides|assemble|curate --help'.",
    )
    if json_mode:
        json.dump(err.to_json_dict(trace_ctx.trace_id), sys.stdout, default=str)
        print()
    else:
        print(f"[Synapse] {err}. {err.agent_fix_hint}", file=sys.stderr)
    return int(err.exit_code)


__all__ = [
    "dispatch_recon_blueprint",
    "register_blueprint_subparser",
]
