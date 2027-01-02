"""Pipeline stage adapters for couture synthesis, OmniMorph-Forge, and Video-to-Asset.

Registers 3 high-level workflow stages onto :class:`~synapse.pipeline.registry.JobBundleWorker`
(expanding the worker registry from 28 to 31 stages):

- ``couture_synth``: SYN-RFC-0073 / RFC 0120 couture synthesis (:mod:`synapse.couture.synth`)
- ``morph_run``: RFC 0124 OmniMorph-Forge controller execution (:mod:`synapse.morph`)
- ``video_to_asset``: RFC 0116 4-stage video-to-asset orchestration (:mod:`synapse.pipeline.video_to_asset`)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from synapse.couture.synth import CoutureSynthConfig, run_couture_synth
from synapse.errors import AssetNotFoundError, ContractValidationError, ExitCode, SynapseError
from synapse.morph.ai_planner import VlmMorphPlanner
from synapse.morph.controller import ForgeKitRouteExecutor, OmniMorphController
from synapse.morph.mcp_executor import LiveForgeKitMcpExecutor
from synapse.morph.perception import (
    inspect_glb_for_sanitizer,
    inspect_photos_for_sanitizer,
    load_photo_view,
)
from synapse.morph.sanitizer import ReferenceSanitizer, compile_dual_level_freeze
from synapse.morph.schemas import EXIT_OK, _to_synapse_exit_code
from synapse.morph.spec_loader import _build_executor_from_sim, load_morph_spec_payload
from synapse.pipeline.registry import BundleManifest, register_stage
from synapse.pipeline.video_to_asset import STAGE2_TIMEOUT_LIMIT_S, run_video_to_asset
from synapse.recon.donor_probe_router import ProbeBackend


def _resolve_stage_output_dir(
    manifest: BundleManifest,
    *,
    preferred_keys: tuple[str, ...],
    file_keys: tuple[str, ...],
    default_subdir: str,
) -> Path:
    """Resolve a sandbox-compliant output directory from manifest outputs/params."""
    for key in preferred_keys:
        val = manifest.outputs.get(key)
        if val:
            return Path(val)
    for key in file_keys:
        val = manifest.outputs.get(key)
        if val:
            return Path(val).parent
    for param_key in ("out_dir", "output_dir"):
        val = manifest.params.get(param_key)
        if isinstance(val, str) and val.strip():
            return Path(val.strip())
    for base_key in ("_bundle_dir", "_workspace_root"):
        base = manifest.params.get(base_key)
        if isinstance(base, str) and base.strip():
            return Path(base) / f"{default_subdir}_{manifest.job_id}"
    raise ContractValidationError(
        f"Stage '{manifest.stage}' requires an output directory or report path in manifest.outputs.",
        agent_fix_hint=(f"Provide one of {preferred_keys} or {file_keys} in manifest.outputs."),
    )


@register_stage("couture_synth")
def handle_couture_synth(manifest: BundleManifest) -> dict[str, Any]:
    """Execute SYN-RFC-0073 / RFC 0120 couture synthesis via ``run_couture_synth``."""
    ref = (
        manifest.inputs.get("ref")
        or manifest.inputs.get("reference_image")
        or str(manifest.params.get("ref", ""))
    )
    out_dir = _resolve_stage_output_dir(
        manifest,
        preferred_keys=("out_dir", "output_dir"),
        file_keys=("manifest", "provenance", "report"),
        default_subdir="couture_synth",
    )

    cfg = CoutureSynthConfig(
        ref=ref,
        category=str(manifest.params.get("category", "blouse")),
        out_dir=out_dir,
        asset_id=str(manifest.params.get("asset_id", manifest.job_id)),
        generator_backend=str(manifest.params.get("generator_backend", "trellis2_4b")),
        delight_enabled=bool(manifest.params.get("delight_enabled", True)),
        shoe_last_clearance_mm=float(manifest.params.get("shoe_last_clearance_mm", 2.0)),
        spdx_id=str(manifest.params.get("spdx_id", "CC-BY-4.0")),
        commercial_allowed=bool(manifest.params.get("commercial_allowed", True)),
        seed=int(manifest.params.get("seed", 42)),
        dry_run_contract=bool(manifest.params.get("dry_run_contract", False)),
        serving_url=str(manifest.params.get("serving_url", "")),
        roughness_grid=manifest.params.get("roughness_grid"),
        uv_mask=manifest.params.get("uv_mask"),
    )
    res = run_couture_synth(cfg)

    output_paths: dict[str, str] = {
        "manifest": res.manifest_path,
        "provenance": res.provenance_path,
    }
    microsurface_path = out_dir / "microsurface_quality_report.json"
    if microsurface_path.is_file():
        output_paths["microsurface_report"] = str(microsurface_path)

    report_out = manifest.outputs.get("report")
    if report_out:
        rp = Path(report_out)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(
            json.dumps(
                {
                    "asset_id": res.asset_id,
                    "category": res.category,
                    "parts_count": len(res.parts),
                    "manifest_path": res.manifest_path,
                    "provenance_path": res.provenance_path,
                    "provenance": res.provenance,
                    "microsurface_report": res.microsurface_report,
                },
                indent=2,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )
        output_paths["report"] = str(rp)

    return {
        "output_paths": output_paths,
        "asset_id": res.asset_id,
        "category": res.category,
        "execution_mode": res.provenance.get("execution_mode", "unknown"),
    }


@register_stage("morph_run")
def handle_morph_run(manifest: BundleManifest) -> dict[str, Any]:
    """Execute RFC 0124 OmniMorph-Forge controller (dry-run, simulated, or live MCP)."""
    out_dir = _resolve_stage_output_dir(
        manifest,
        preferred_keys=("out_dir", "output_dir"),
        file_keys=("report", "glb", "out_glb", "contact_sheet"),
        default_subdir="morph_run",
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    spec_path_raw = (
        manifest.inputs.get("spec")
        or manifest.inputs.get("morph_spec")
        or manifest.params.get("spec_path")
    )
    inline_spec = manifest.params.get("spec")

    if isinstance(spec_path_raw, str) and spec_path_raw.strip():
        spec_path = Path(spec_path_raw).resolve()
        if not spec_path.is_file():
            raise AssetNotFoundError(
                f"Morph spec file not found: {spec_path}",
                agent_fix_hint="Provide an existing morph spec JSON in manifest.inputs['spec'].",
            )
    elif isinstance(inline_spec, dict):
        spec_path = (out_dir / f"{manifest.job_id}_morph_spec.json").resolve()
        spec_path.write_text(
            json.dumps(inline_spec, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
    else:
        raise ContractValidationError(
            "morph_run stage requires manifest.inputs['spec'] (path) or manifest.params['spec'] (dict).",
            agent_fix_hint="Provide a valid RFC 0124 MorphTargetSpec JSON file or inline dict.",
        )

    spec, extras = load_morph_spec_payload(spec_path)
    dry_run = bool(manifest.params.get("dry_run", False))
    use_simulate = bool(manifest.params.get("simulate", False)) or bool(extras["simulation"])
    out_glb_arg = manifest.outputs.get("glb") or manifest.outputs.get("out_glb")
    out_sheet_arg = manifest.outputs.get("contact_sheet") or manifest.outputs.get(
        "out_contact_sheet"
    )
    mcp_cmd_arg = manifest.params.get("forgekit_mcp_cmd")
    vlm_url_arg = manifest.params.get("vlm_url")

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

    report_path = Path(manifest.outputs.get("report") or (out_dir / "morph_report.json"))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    output_paths: dict[str, str] = {"report": str(report_path)}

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
        payload: dict[str, Any] = {
            "status": "ok",
            "exit_code": EXIT_OK,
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
        report_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
        return {
            "output_paths": output_paths,
            "task_id": spec.task_id,
            "mode": "dry_run",
            "planned_initial_route": planned_route,
        }

    live_executor: LiveForgeKitMcpExecutor | None = None
    executor: ForgeKitRouteExecutor
    if mcp_cmd_arg:
        raise ContractValidationError(
            "Untrusted manifest.params['forgekit_mcp_cmd'] is disallowed (NEG-239-10).",
            agent_fix_hint=(
                "Remove 'forgekit_mcp_cmd' from JobBundle manifest.params; "
                "use @dervgen/forgekit-spatial-agent or pass simulate=True."
            ),
        )
    if use_simulate:
        sim_cfg = extras["simulation"]
        if isinstance(manifest.params.get("simulation"), dict):
            sim_cfg = {**sim_cfg, **manifest.params["simulation"]}
        executor = _build_executor_from_sim(sim_cfg)
    else:
        live_executor = LiveForgeKitMcpExecutor(
            spec_base_dir=spec_path.parent,
            output_glb_path=Path(out_glb_arg).resolve() if out_glb_arg else None,
            output_contact_sheet_path=(Path(out_sheet_arg).resolve() if out_sheet_arg else None),
            forgekit_mcp_cmd=None,
            vlm_planner=VlmMorphPlanner(vlm_endpoint_url=str(vlm_url_arg) if vlm_url_arg else None),
        )
        executor = live_executor

    try:
        controller = OmniMorphController(
            executor=executor,
            max_iterations=int(manifest.params.get("max_iterations", extras["max_iterations"])),
            max_wall_clock_sec=float(
                manifest.params.get("max_wall_clock_sec", extras["max_wall_clock_sec"])
            ),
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
        "mode": "run",
        "execution_mode": "simulated" if use_simulate else "live_mcp",
        **run_res.to_dict(),
    }
    if live_executor is not None and live_executor.committed_glb_path is not None:
        payload["output_glb"] = str(live_executor.committed_glb_path)
        output_paths["glb"] = str(live_executor.committed_glb_path)
    if out_sheet_arg and Path(out_sheet_arg).is_file():
        output_paths["contact_sheet"] = str(Path(out_sheet_arg))

    report_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")

    if run_res.exit_code != EXIT_OK:
        raise SynapseError(
            f"morph_run failed for task '{run_res.task_id}' (exit={run_res.exit_code}): "
            f"{run_res.message}",
            exit_code=_to_synapse_exit_code(run_res.exit_code),
            agent_fix_hint=run_res.message or "Inspect morph_report.json diagnostics.",
            details={"task_id": run_res.task_id, "final_route": run_res.final_route},
        )

    return {
        "output_paths": output_paths,
        "task_id": run_res.task_id,
        "final_route": run_res.final_route,
        "execution_mode": payload["execution_mode"],
    }


@register_stage("video_to_asset")
def handle_video_to_asset(manifest: BundleManifest) -> dict[str, Any]:
    """Execute RFC 0116 4-stage video-to-asset orchestration via ``run_video_to_asset``."""
    input_path = (
        manifest.inputs.get("input")
        or manifest.inputs.get("video")
        or manifest.inputs.get("frames_dir")
        or manifest.inputs.get("image")
        or manifest.params.get("input")
    )
    out_dir = _resolve_stage_output_dir(
        manifest,
        preferred_keys=("output_dir", "out_dir"),
        file_keys=("summary", "report"),
        default_subdir="video_to_asset",
    )

    cloud_eps_raw = manifest.params.get("cloud_endpoints")
    cloud_endpoints: dict[str, str] | None = (
        {str(k): str(v) for k, v in cloud_eps_raw.items()}
        if isinstance(cloud_eps_raw, dict)
        else None
    )

    result = run_video_to_asset(
        input_path=str(input_path) if input_path is not None else None,
        stage=str(manifest.params.get("stage", "all")),
        models=manifest.params.get("models", "gemini-4-hydrogen,wan4_open,trellis2"),
        commercial_only=bool(manifest.params.get("commercial_only", True)),
        asset_id=str(manifest.params.get("asset_id", manifest.job_id)),
        category=str(manifest.params.get("category", "hero_asset")),
        probe_backend=cast(
            ProbeBackend, str(manifest.params.get("probe_backend", "cpu_deterministic"))
        ),
        dinov2_weights=manifest.params.get("dinov2_weights"),
        require_live_gpu=bool(manifest.params.get("require_live_gpu", False)),
        http_timeout_s=float(manifest.params.get("http_timeout_s", 30.0)),
        stage2_elapsed_s=float(manifest.params.get("stage2_elapsed_s", 0.0)),
        stage2_timeout_s=float(manifest.params.get("stage2_timeout_s", STAGE2_TIMEOUT_LIMIT_S)),
        foundary_url=str(manifest.params.get("foundary_url", "")),
        asset_vault_url=str(manifest.params.get("asset_vault_url", "")),
        forgekit_gateway_url=str(manifest.params.get("forgekit_gateway_url", "")),
        render_farm_url=str(manifest.params.get("render_farm_url", "")),
        aether_geo_worker_bin=str(manifest.params.get("aether_geo_worker_bin", "")),
        cloud_endpoints=cloud_endpoints,
        output_dir=out_dir,
        similarity=float(manifest.params.get("similarity", 0.0)),
        donor_id=str(manifest.params.get("donor_id", "donor_hero_001")),
        donor_license=str(manifest.params.get("donor_license", "CC0-1.0")),
        max_jacobian=float(manifest.params.get("max_jacobian", 1.5)),
        allow_partial_skip=bool(manifest.params.get("allow_partial_skip", False)),
        dry_run_plan=bool(manifest.params.get("dry_run_plan", False)),
        prompt=str(manifest.params.get("prompt", "")),
    )

    output_paths: dict[str, str] = dict(result.get("artifacts", {}))
    explicit_summary = manifest.outputs.get("summary") or manifest.outputs.get("report")
    if explicit_summary:
        sp = Path(explicit_summary)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
        output_paths["summary"] = str(sp)

    return {
        "output_paths": output_paths,
        "commercial_allowed": result["commercial_allowed"],
        "route": result["probe"]["route"],
        "exit_code": int(ExitCode.OK),
    }


@register_stage("reverse_extract")
def handle_reverse_extract(manifest: BundleManifest) -> dict[str, Any]:
    """Execute RFC 0104 reverse-world extraction via ``synapse.reverse``."""
    from synapse.errors import AssetNotFoundError, BackendUnavailableError, ContractValidationError
    from synapse.reverse._prompt_profiles import resolve_prompt_profile
    from synapse.reverse.fullbook_extractor import (
        FullBookExtractor,
        atomic_write_json,
        parse_chapter_range,
    )
    from synapse.reverse.llm_backend import (
        BackendConfigError,
        BackendError,
        ModelConfig,
        create_backend,
    )

    corpus_raw = manifest.inputs.get("corpus") or manifest.params.get("corpus")
    if not corpus_raw:
        raise AssetNotFoundError(
            "reverse_extract requires inputs['corpus'] or params['corpus'].",
            agent_fix_hint="Provide a readable corpus file path in manifest.inputs['corpus'].",
        )
    corpus_path = Path(str(corpus_raw))
    if not corpus_path.is_file():
        raise AssetNotFoundError(
            f"Corpus file not found: {corpus_path}",
            agent_fix_hint="Verify the corpus path exists inside the job workspace.",
        )
    out_dir = _resolve_stage_output_dir(
        manifest,
        preferred_keys=("output_dir", "out_dir"),
        file_keys=("bundle", "report"),
        default_subdir="reverse_extract",
    )
    provider = str(manifest.params.get("provider", "offline"))
    model = str(manifest.params.get("model", "default"))
    try:
        cfg = ModelConfig(
            provider=provider,
            model=model,
            api_key_env=manifest.params.get("api_key_env"),
            base_url=manifest.params.get("base_url"),
            timeout_s=float(manifest.params.get("timeout_s", 90.0)),
        )
        backend = create_backend(cfg)
    except BackendConfigError as exc:
        raise ContractValidationError(str(exc)) from exc

    chapter_range_raw = manifest.params.get("chapters")
    chapter_range = parse_chapter_range(str(chapter_range_raw)) if chapter_range_raw else None
    work_id = str(manifest.params.get("work_id") or corpus_path.stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        extractor = FullBookExtractor(
            backend,
            work_id=work_id,
            book_title=str(manifest.params.get("book_title") or corpus_path.stem),
        )
        extractor.extract_file(
            corpus_path,
            out_dir=out_dir,
            chapter_range=chapter_range,
            max_chapters=(
                int(manifest.params["max_chapters"])
                if manifest.params.get("max_chapters") is not None
                else None
            ),
        )
    except BackendConfigError as exc:
        raise ContractValidationError(str(exc)) from exc
    except BackendError as exc:
        raise BackendUnavailableError(str(exc)) from exc

    profile = resolve_prompt_profile(model)
    structure_path = out_dir / "book_structure.json"
    outlines_path = out_dir / "chapter_outlines.json"
    bundle_path = out_dir / "reverse_outline_bundle.json"
    book_structure = json.loads(structure_path.read_text(encoding="utf-8"))
    chapter_outlines = json.loads(outlines_path.read_text(encoding="utf-8"))
    bundle = {
        "schema_version": "synapse.reverse_outline.v1",
        "work_id": str(book_structure.get("work_id") or work_id),
        "provider": provider,
        "model": model,
        "prompt_profile_tier": profile.tier,
        "provenance_tier": "Tier-S" if provider.lower() in ("offline", "mock") else "Tier-C",
        "book_structure": book_structure,
        "chapter_outlines": chapter_outlines,
        "artifacts": {
            "book_structure": str(structure_path),
            "chapter_outlines": str(outlines_path),
            "bundle_json": str(bundle_path),
        },
    }
    atomic_write_json(bundle_path, bundle)
    return {
        "output_paths": {
            "book_structure": str(structure_path),
            "chapter_outlines": str(outlines_path),
            "bundle_json": str(bundle_path),
        },
        "work_id": bundle["work_id"],
        "prompt_profile_tier": profile.tier,
        "exit_code": int(ExitCode.OK),
    }


@register_stage("terrain_generate")
def handle_terrain_generate(manifest: BundleManifest) -> dict[str, Any]:
    """Execute deterministic TerrainIR / .flst baseline synthesis."""
    from synapse.terrain.generator import TerrainGenerationConfig, generate_terrain_bundle

    out_dir = _resolve_stage_output_dir(
        manifest,
        preferred_keys=("output_dir", "out_dir"),
        file_keys=("terrain_ir", "flst"),
        default_subdir="terrain_generate",
    )
    cfg = TerrainGenerationConfig(
        terrain_id=str(manifest.params.get("terrain_id", manifest.job_id)),
        name=str(manifest.params.get("name", "SynapseGeneratedTerrain")),
        prompt=str(manifest.params.get("prompt", "alpine mountain valley")),
        seed=int(manifest.params.get("seed", 266)),
        tiles_per_axis=int(manifest.params.get("tiles_per_axis", 2)),
        tile_cells=int(manifest.params.get("tile_cells", 16)),
        world_size_x=float(manifest.params.get("world_size_x", 1024.0)),
        world_size_z=float(manifest.params.get("world_size_z", 1024.0)),
        amplitude_m=float(manifest.params.get("amplitude_m", 180.0)),
        octaves=int(manifest.params.get("octaves", 5)),
        hydraulic_iterations=int(manifest.params.get("hydraulic_iterations", 24)),
        thermal_iterations=int(manifest.params.get("thermal_iterations", 12)),
        lod_count=int(manifest.params.get("lod_count", 2)),
    )
    result = generate_terrain_bundle(
        cfg,
        output_dir=out_dir,
        include_inline_arrays=bool(manifest.params.get("include_inline", False)),
    )
    output_paths: dict[str, str] = {}
    if result.terrain_ir_path is not None:
        output_paths["terrain_ir"] = str(result.terrain_ir_path)
    if result.flst_path is not None:
        output_paths["flst"] = str(result.flst_path)
    return {
        "output_paths": output_paths,
        "schema_version": result.terrain_ir["schema_version"],
        "generator_backend": result.terrain_ir["generator_backend"],
        "flst_sha256": result.flst_sha256,
        "exit_code": int(ExitCode.OK),
    }


@register_stage("scene_layer_nb3_edit")
def handle_scene_layer_nb3_edit(manifest: BundleManifest) -> dict[str, Any]:
    """Execute RFC 0146 SceneLayerNb3Bridge preserving ExitCode 42/43 and .meta.json sidecar."""
    from typing import Literal

    from synapse.adapters.nano_banana3 import NanoBanana3Adapter
    from synapse.adapters.scene_layer_nb3_bridge import (
        EditMode,
        SceneLayerNb3Bridge,
        SceneLayerNb3Request,
    )

    out_dir = _resolve_stage_output_dir(
        manifest,
        preferred_keys=("output_dir", "out_dir"),
        file_keys=("edited_rgba", "sidecar"),
        default_subdir="scene_layer_nb3_edit",
    )
    target_path = (
        manifest.inputs.get("target_layer_rgba")
        or manifest.inputs.get("target")
        or manifest.params.get("target_layer_rgba_path")
        or ""
    )
    mask_path = (
        manifest.inputs.get("cryptomatte_mask")
        or manifest.inputs.get("mask")
        or manifest.params.get("cryptomatte_mask_png_path")
    )
    mat_raw = manifest.params.get("camera_view_proj")
    mat_tuple = tuple(float(v) for v in mat_raw) if isinstance(mat_raw, list | tuple) else None
    edit_mode = cast(EditMode, str(manifest.params.get("edit_mode", "camera_reproject_decal_3d")))
    output_res = cast(
        Literal["2K", "4K", "8K"], str(manifest.params.get("output_resolution", "4K"))
    )
    req = SceneLayerNb3Request(
        stack_id=str(manifest.params.get("stack_id", manifest.job_id)),
        edit_mode=edit_mode,
        prompt=str(manifest.params.get("prompt", "Localized look-dev edit")),
        target_layer_rgba_path=str(target_path),
        cryptomatte_mask_png_path=str(mask_path) if mask_path is not None else None,
        camera_view_proj=mat_tuple,
        camera_is_moving=bool(manifest.params.get("camera_is_moving", False)),
        frame_count=int(manifest.params.get("frame_count", 1)),
        output_resolution=output_res,
        training_allowed=bool(manifest.params.get("training_allowed", False)),
        output_dir=str(out_dir),
    )
    bridge = SceneLayerNb3Bridge(adapter=NanoBanana3Adapter())
    result = bridge.execute(req)
    output_paths: dict[str, str] = {
        "edited_rgba": result.edited_rgba_png_path,
    }
    if result.sidecar_meta_path:
        output_paths["sidecar_meta"] = result.sidecar_meta_path
    return {
        "output_paths": output_paths,
        "training_allowed": result.training_allowed,
        "max_abs_unmasked_diff": result.max_abs_unmasked_diff,
        "unmasked_drift_delta_e00": result.unmasked_drift_delta_e00,
        "exit_code": int(ExitCode.OK),
    }


__all__ = [
    "handle_couture_synth",
    "handle_morph_run",
    "handle_reverse_extract",
    "handle_scene_layer_nb3_edit",
    "handle_terrain_generate",
    "handle_video_to_asset",
]
