"""Recon subcommand handlers: invert-video, closed-loop."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast

from synapse.cli.common import (
    Any,
    AssetNotFoundError,
    ExitCode,
    Path,
    SynapseError,
    _run_with_json_mode,
    argparse,
    json,
    sys,
)

if TYPE_CHECKING:
    pass
from synapse.cli._recon_cmds_3d import (
    _cmd_recon_closed_loop,
    _cmd_recon_compress_3dgs,
    _cmd_recon_convert_3dgs,
    _cmd_recon_export_glb,
    _cmd_recon_export_gltf_3dgs,
    _cmd_recon_invert_video,
)
from synapse.cli._recon_cmds_motion import (
    _cmd_recon_run_interaction_experiment,
    _cmd_recon_track_combat_weapons,
)


def _cmd_recon_text_to_motion(args: argparse.Namespace) -> dict[str, Any]:
    """Generate grounded SMPL22 3D human motion from text via HY-Motion 1.0 (SYN-RFC-0075)."""
    from synapse.mocap.hymotion_client import (
        HyMotionModelId,
        TextToMotionConfig,
        generate_text_to_motion,
    )

    model_raw = str(getattr(args, "model", "hy_motion_1_0_lite")).strip().lower()
    model_id: HyMotionModelId = (
        "hy_motion_1_0" if model_raw == "hy_motion_1_0" else "hy_motion_1_0_lite"
    )
    cfg = TextToMotionConfig(
        model_id=model_id,
        duration_sec=float(getattr(args, "duration", 4.0)),
        seed=int(getattr(args, "seed", 42)),
        serving_url=getattr(args, "serving_url", None),
        stats_dir=getattr(args, "stats_dir", None),
        output_dir=Path(str(getattr(args, "output", "./output/text_to_motion"))),
        commercial_only=bool(getattr(args, "commercial_only", True)),
        allow_restricted_community=bool(getattr(args, "allow_restricted_community", False)),
        territory=getattr(args, "territory", None),
        mau_estimate=getattr(args, "mau_estimate", None),
        strict_slip_gate=bool(getattr(args, "strict_slip_gate", False)),
        allow_mock=bool(getattr(args, "allow_mock", False)),
    )
    res = generate_text_to_motion(str(getattr(args, "prompt", "")), config=cfg)
    summary = res.to_summary_dict()
    summary["status"] = "ok"
    return summary


def _cmd_recon_extract_motion(args: argparse.Namespace) -> dict[str, Any]:
    """Extract world-grounded 3D skeleton motion and optionally export dual GLB + UsdSkel."""
    from synapse.mocap.glb_anim_injector import inject_motion_into_glb
    from synapse.mocap.motion_extract import (
        CameraMode,
        MotionBackendName,
        MotionExtractionConfig,
        extract_video_motion,
    )
    from synapse.mocap.retargeting import (
        RetargetConfig,
        extract_glb_skeleton_spec,
        retarget_motion_to_rig,
    )
    from synapse.recon.usd_packager import export_hero_glb_motion_to_usda, validate_usd_package
    from synapse.render_core.coord_bridge import CoordConvention

    out_dir = Path(str(getattr(args, "output", "./output/motion_extract")))
    backend_val = cast(MotionBackendName, str(getattr(args, "backend", "gvhmr")))
    cam_mode_val = cast(CameraMode, str(getattr(args, "camera_mode", "auto")))
    cfg = MotionExtractionConfig(
        backend=backend_val,
        camera_mode=cam_mode_val,
        fps_override=getattr(args, "fps", None),
        max_frames=getattr(args, "max_frames", None),
        apply_zero_slip_ik=True,
        strict_slip_gate=bool(getattr(args, "strict_slip_gate", False)),
        allow_mock=bool(getattr(args, "allow_mock", False)),
    )
    ext = extract_video_motion(Path(str(args.video)), output_dir=out_dir, config=cfg)
    payload = ext.to_summary_dict()

    hero_raw = getattr(args, "hero_glb", None)
    if hero_raw:
        hero_path = Path(str(hero_raw))
        target_rig = extract_glb_skeleton_spec(hero_path)
        retarget_backend_val = cast(
            Literal["fulgur", "python_oracle"],
            str(getattr(args, "retarget_backend", "fulgur")),
        )
        rt_res = retarget_motion_to_rig(
            ext.kinematics,
            target_rig,
            config=RetargetConfig(
                apply_zero_slip_ik=True,
                strict_slip_gate=bool(getattr(args, "strict_slip_gate", False)),
            ),
            backend=retarget_backend_val,
        )
        rt_npz = rt_res.kinematics.to_npz(out_dir / "retargeted_motion.npz")
        glb_info = inject_motion_into_glb(
            hero_path, rt_res.kinematics, out_dir / "animated_hero.glb"
        )
        usda_path = export_hero_glb_motion_to_usda(
            hero_path,
            rt_res.kinematics,
            out_dir,
            camera_trajectory=(
                ext.camera_trajectory.to_convention(CoordConvention.DERVGEN_CANONICAL)
                if ext.camera_trajectory is not None
                else None
            ),
            filename="animated_hero.usda",
            include_studio_stage=True,
        )
        usd_val = validate_usd_package(usda_path, strict=True)
        payload["retargeting"] = {
            "retargeted_npz": str(rt_npz),
            "target_convention": target_rig.convention,
            "mapped_joint_count": len(rt_res.mapped_joint_pairs),
            "leg_scale_ratio": round(rt_res.leg_scale_ratio, 4),
            "max_bone_length_drift_m": round(rt_res.max_bone_length_drift_m, 6),
        }
        payload["dual_export"] = {
            **glb_info,
            "output_usda": str(usda_path),
            "usd_valid": bool(usd_val.valid and usd_val.has_usd_skel),
        }
    return payload


def _cmd_recon_eval_e2e(args: argparse.Namespace) -> dict[str, Any]:
    """Run PLAN-0141 E2E-ReconRig-Bench Stage 1->5 evaluation."""
    from synapse.pipeline.recon_e2e_eval import E2EEvalRequest, run_e2e_eval

    overrides: dict[str, dict[str, Any]] = {}
    metrics_json = getattr(args, "stage_metrics_json", None)
    if metrics_json:
        p = Path(metrics_json)
        if not p.is_file():
            raise AssetNotFoundError(f"stage-metrics-json file not found: {p}")
        overrides = json.loads(p.read_text(encoding="utf-8"))

    req = E2EEvalRequest(
        task_id=str(getattr(args, "task_id", "T-E2E-CLI")),
        suite_bucket=str(getattr(args, "suite", "E2")),
        model_id=str(getattr(args, "model_id", "trellis2")),
        oracle_injection=str(getattr(args, "oracle_injection", "none")),
        pred_mesh_path=Path(args.pred_mesh) if getattr(args, "pred_mesh", None) else None,
        gt_mesh_path=Path(args.gt_mesh) if getattr(args, "gt_mesh", None) else None,
        pred_rig_path=Path(args.pred_rig) if getattr(args, "pred_rig", None) else None,
        gt_rig_path=Path(args.gt_rig) if getattr(args, "gt_rig", None) else None,
        stage_metrics_override=overrides,
        output_dir=Path(args.output_dir) if getattr(args, "output_dir", None) else None,
        emit_html=bool(getattr(args, "html", False)),
        fail_on_gate=bool(getattr(args, "fail_on_gate", False)),
    )
    return run_e2e_eval(req)


def _cmd_recon_face_texture(args: argparse.Namespace) -> dict[str, Any]:
    """Run FaceTexRecon-v1 facial PBR texture reconstruction (SYN-RFC-0072 / PR-FT11)."""
    from synapse.recon.face_tex.pipeline import FaceTexturePipeline
    from synapse.recon.face_tex.schemas import FaceTexConfig

    input_raw = str(getattr(args, "input", "") or "")
    if not input_raw or not Path(input_raw).exists():
        raise AssetNotFoundError(
            f"Facial texture input path not found: {input_raw!r}",
            agent_fix_hint="Provide '--input <path>' pointing to an image, multi-view directory, or video.",
        )

    cfg = FaceTexConfig(
        modality=getattr(args, "mode", "single_image"),
        recipe=getattr(args, "recipe", "cpu_classical"),
        uv_space=getattr(args, "uv_space", "dervgen_head_v1"),
        resolution=int(getattr(args, "resolution", 2048)),
        normal_convention=getattr(args, "normal_convention", "opengl_plus_y"),
        commercial_only=bool(getattr(args, "commercial_only", True)),
        extract_wrinkles=bool(getattr(args, "extract_wrinkles", True)),
        extract_eye=bool(getattr(args, "extract_eye", True)),
        export_exr=bool(getattr(args, "export_exr", False)),
        fitting_backend=getattr(args, "fitting_backend", None),
        gnm_weights_path=getattr(args, "gnm_weights", None),
        serving_url=getattr(args, "serving_url", None),
    )
    out_dir = Path(str(getattr(args, "output", "./output/face_texture")))
    attach_glb_raw = getattr(args, "attach_glb", None)

    pipe = FaceTexturePipeline(cfg)
    result = pipe.run(
        Path(input_raw),
        output_dir=out_dir,
        attach_glb=Path(attach_glb_raw) if attach_glb_raw else None,
    )
    qr = result.quality_report
    payload: dict[str, Any] = {
        "uv_space": result.pbr_pack.uv_space,
        "resolution": result.pbr_pack.resolution,
        "recipe": cfg.recipe,
        "modality": cfg.modality,
        "neutral_keyframes": result.neutral_keyframe_count,
        "expression_keyframes": result.expr_keyframe_count,
        "wrinkle_source": result.pbr_pack.wrinkle_bank.source,
        "has_eye_subpack": result.pbr_pack.eye_subpack is not None,
        "toksvig_variance": result.pbr_pack.toksvig_variance,
        "stage_timings_sec": result.stage_timings_sec,
        "quality_passed": qr.passed if qr is not None else True,
        "output_paths": result.output_paths,
        "warnings": result.warnings,
    }
    if qr is not None and not qr.passed:
        from synapse.errors import QualityGateError

        raise QualityGateError(
            f"face-texture quality gate failed (warnings={result.warnings}).",
            agent_fix_hint=(
                "Inspect face-texture quality_report metrics (visible_protect_delta_e00, "
                "albedo physical range, normal unit error) and re-run with higher-quality inputs."
            ),
            details=payload,
        )
    return payload


def _cmd_recon_list_domains(args: argparse.Namespace) -> dict[str, Any]:
    """List registered DomainPacks in the Common Backbone + Domain Packs architecture."""
    from synapse.recon.domains import list_domain_packs

    packs = list_domain_packs()
    if not getattr(args, "json", False):
        for p in packs:
            print(
                f"  - {p['domain_id']}: reps={p['supported_representations']} policy={p['default_topology_policy']}"
            )
    return {"domains": packs, "count": len(packs)}


def _cmd_recon_run_domain(args: argparse.Namespace) -> dict[str, Any]:
    """Run unified 6-stage domain-aware 3D reconstruction + Tier-0 L1 self-healing."""
    import os

    from synapse.bench.domain_recon_bench import build_procedural_domain_context
    from synapse.errors import BackendUnavailableError, QualityGateError
    from synapse.recon.domains import AssetReconSpec, DomainReconContext, run_domain_recon_pipeline
    from synapse.recon.domains.orchestrator import (
        GeneratorCallback,
        build_serving_domain_generator,
        load_domain_recon_context_from_inputs,
    )

    spec = AssetReconSpec.from_file(Path(str(args.spec)))
    input_dir_raw = getattr(args, "input_dir", None)
    mesh_raw = getattr(args, "mesh", None)
    views_dir_raw = getattr(args, "views_dir", None)
    serving_url = str(
        getattr(args, "serving_url", "") or os.environ.get("DERVGEN_SERVING_URL", "")
    ).strip()
    procedural_smoke = bool(getattr(args, "procedural_smoke", False))
    has_real_input = bool(
        input_dir_raw
        or mesh_raw
        or views_dir_raw
        or spec.inputs.gt_mesh_path
        or spec.inputs.views_dir
    )

    gt_data: dict[str, Any] | None = None
    generator_fn: GeneratorCallback | None = None
    allow_procedural_fallback = False

    if has_real_input:
        ctx = load_domain_recon_context_from_inputs(
            spec,
            input_dir=str(input_dir_raw) if input_dir_raw else None,
            mesh_path=str(mesh_raw) if mesh_raw else None,
            views_dir=str(views_dir_raw) if views_dir_raw else None,
        )
        if serving_url:
            generator_fn = build_serving_domain_generator(serving_url)
    elif serving_url:
        ctx = DomainReconContext(
            asset_id=spec.asset_id,
            views_rgba=[],
            camera_rig={},
            domain=spec.domain,
            representation=spec.representation,
            spec=spec,
        )
        generator_fn = build_serving_domain_generator(serving_url)
    elif procedural_smoke:
        ctx, gt_data = build_procedural_domain_context(
            spec,
            inject_degradation=bool(getattr(args, "inject_degradation", False)),
        )
        ctx.provenance["procedural_smoke"] = True
        ctx.provenance["execution_mode"] = "procedural_smoke"
        allow_procedural_fallback = True
    else:
        raise BackendUnavailableError(
            f"synapse recon run-domain for '{spec.asset_id}' ({spec.domain}) requires real input "
            "(--input-dir / --mesh / --views-dir), a reachable --serving-url / DERVGEN_SERVING_URL, "
            "or explicit --procedural-smoke.",
            agent_fix_hint=(
                "Pass --input-dir <mesh_or_dir>, --serving-url http://host:8080, or "
                "--procedural-smoke for synthetic smoke testing."
            ),
            details={"asset_id": spec.asset_id, "domain": spec.domain},
        )

    result = run_domain_recon_pipeline(
        spec,
        ctx,
        generator_fn=generator_fn,
        gt_data=gt_data,
        allow_procedural_fallback=allow_procedural_fallback,
    )
    payload = result.to_dict()

    out_raw = getattr(args, "output_dir", None)
    if out_raw:
        out_dir = Path(str(out_raw))
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "domain_run_result.json"
        out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        payload["result_json"] = str(out_file)

    if not getattr(args, "json", False):
        print(
            f"  [{result.domain}/{result.asset_id}] triage={result.triage} "
            f"score={result.domain_report.domain_score:.2f} passed={result.passed}"
        )

    if not result.passed:
        raise QualityGateError(
            f"Domain reconstruction gate failed for '{result.asset_id}' "
            f"({result.domain_report.failed_gate_ids}).",
            agent_fix_hint="Inspect failed_gate_ids and repair_history; export L2 refinement bundle.",
            details=payload,
        )
    return payload


def dispatch_recon(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: Any,
    recon_parser: argparse.ArgumentParser,
) -> int:
    """Dispatch ``synapse recon <sub-command>``."""
    recon_cmd = getattr(parsed, "recon_command", None)
    if recon_cmd == "invert-video":
        return _run_with_json_mode(
            _cmd_recon_invert_video,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "closed-loop":
        return _run_with_json_mode(
            _cmd_recon_closed_loop,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "compress-3dgs":
        return _run_with_json_mode(
            _cmd_recon_compress_3dgs,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "export-gltf-3dgs":
        return _run_with_json_mode(
            _cmd_recon_export_gltf_3dgs,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "convert-3dgs":
        return _run_with_json_mode(
            _cmd_recon_convert_3dgs,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "export-glb":
        return _run_with_json_mode(
            _cmd_recon_export_glb,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "run-interaction-experiment":
        return _run_with_json_mode(
            _cmd_recon_run_interaction_experiment,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "track-combat-weapons":
        return _run_with_json_mode(
            _cmd_recon_track_combat_weapons,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "eval-e2e":
        return _run_with_json_mode(
            _cmd_recon_eval_e2e,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "extract-motion":
        return _run_with_json_mode(
            _cmd_recon_extract_motion,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "text-to-motion":
        return _run_with_json_mode(
            _cmd_recon_text_to_motion,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "face-texture":
        return _run_with_json_mode(
            _cmd_recon_face_texture,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "list-domains":
        return _run_with_json_mode(
            _cmd_recon_list_domains,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "run-domain":
        return _run_with_json_mode(
            _cmd_recon_run_domain,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "blueprint":
        from synapse.cli._recon_blueprint import dispatch_recon_blueprint

        return dispatch_recon_blueprint(parsed, json_mode, trace_ctx)
    elif recon_cmd == "wgp-geo":
        from synapse.cli._recon_wgp_geo import dispatch_recon_wgp_geo

        return dispatch_recon_wgp_geo(parsed, json_mode, trace_ctx)
    elif recon_cmd == "skin-detail":
        from synapse.cli._recon_skin_detail import dispatch_recon_skin_detail

        return dispatch_recon_skin_detail(parsed, json_mode, trace_ctx)
    elif recon_cmd == "muscle-detail":
        from synapse.cli._recon_muscle_detail import dispatch_recon_muscle_detail

        return dispatch_recon_muscle_detail(parsed, json_mode, trace_ctx)
    elif recon_cmd == "oral-groom":
        from synapse.cli._recon_oral_groom import dispatch_recon_oral_groom

        return dispatch_recon_oral_groom(parsed, json_mode, trace_ctx)
    elif recon_cmd == "invert-gravity":
        from synapse.cli._recon_gravity_dermal import dispatch_recon_invert_gravity

        return dispatch_recon_invert_gravity(parsed, json_mode, trace_ctx)
    elif recon_cmd == "decouple-makeup":
        from synapse.cli._recon_gravity_dermal import dispatch_recon_decouple_makeup

        return dispatch_recon_decouple_makeup(parsed, json_mode, trace_ctx)
    else:
        if json_mode:
            err = SynapseError(
                "Missing recon sub-command (invert-video|closed-loop|compress-3dgs)",
                ExitCode.CONTRACT_ERROR,
                "Use 'synapse recon invert-video --help', 'closed-loop --help', or 'compress-3dgs --help'.",
            )
            json.dump(
                err.to_json_dict(trace_ctx.trace_id),
                sys.stdout,
                default=str,
            )
            print()
            return int(err.exit_code)
        recon_parser.print_help()
        return int(ExitCode.CONTRACT_ERROR)
