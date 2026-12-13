# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Stateless JobBundleWorker stages for SYN-RFC-0077 blueprint growth & assembly (PR-BP06)."""

from __future__ import annotations

from pathlib import Path

from synapse.errors import ContractValidationError
from synapse.pipeline.registry import BundleManifest, register_stage


@register_stage("blueprint_grow_part")
def handle_blueprint_grow_part(manifest: BundleManifest) -> dict[str, object]:
    """Execute single-part 512-layer SDF growth or QuadLoft via stateless JobBundleWorker."""
    from synapse.recon.blueprint.quad_loft import QuadLoftConfig, loft_part_from_blueprint
    from synapse.recon.blueprint.schema import load_part_manifest
    from synapse.recon.blueprint.slice_sdf import (
        GrowthMode,
        SliceGrowthConfig,
        grow_part_from_blueprint,
    )

    part_raw = manifest.inputs.get("part_path") or manifest.params.get("part_path")
    if not part_raw:
        raise ContractValidationError(
            "Stage 'blueprint_grow_part' requires inputs['part_path'] or params['part_path'].",
            agent_fix_hint="Provide part_path pointing to a part directory or part_manifest.v1.json.",
        )
    part_path = Path(str(part_raw))
    out_raw = manifest.outputs.get("output_dir") or manifest.params.get("output_dir")
    out_dir = Path(str(out_raw)) if out_raw else None

    mode_str = str(manifest.params.get("mode", "auto"))
    use_quad = mode_str == "quad-loft"
    if mode_str == "auto":
        p_spec, _ = load_part_manifest(part_path)
        use_quad = p_spec.growth_engine == "quad_loft"

    if use_quad:
        qcfg = QuadLoftConfig(
            ring_vertex_count=int(manifest.params.get("ring_vertices", 24)),
            num_rings=int(manifest.params.get("num_rings", 32)),
        )
        qres = loft_part_from_blueprint(part_path, config=qcfg, output_dir=out_dir)
        q_summary = dict(qres.to_summary_dict())
        q_outputs: dict[str, str] = {}
        if qres.mesh_glb_path:
            q_outputs["glb"] = str(qres.mesh_glb_path)
        if qres.mesh_obj_path:
            q_outputs["obj"] = str(qres.mesh_obj_path)
        if qres.report_json_path:
            q_outputs["report_json"] = str(qres.report_json_path)
        q_summary["output_paths"] = q_outputs
        return q_summary

    mode_val: GrowthMode = (
        "triplanar" if mode_str == "triplanar" else ("single" if mode_str == "single" else "auto")
    )
    scfg = SliceGrowthConfig(
        target_layers=int(manifest.params.get("layers", 512)),
        lateral_resolution=int(manifest.params.get("grid_res", 64)),
        mode=mode_val,
        save_volume_npz=bool(manifest.params.get("save_volume", False)),
    )
    sres = grow_part_from_blueprint(part_path, config=scfg, output_dir=out_dir)
    s_summary = dict(sres.to_summary_dict())
    s_outputs: dict[str, str] = {}
    if sres.mesh_glb_path:
        s_outputs["glb"] = str(sres.mesh_glb_path)
    if sres.mesh_obj_path:
        s_outputs["obj"] = str(sres.mesh_obj_path)
    if sres.volume_npz_path:
        s_outputs["volume_npz"] = str(sres.volume_npz_path)
    if sres.report_json_path:
        s_outputs["report_json"] = str(sres.report_json_path)
    s_summary["output_paths"] = s_outputs
    return s_summary


@register_stage("blueprint_assemble")
def handle_blueprint_assemble(manifest: BundleManifest) -> dict[str, object]:
    """Execute multi-part modular blueprint assembly via stateless JobBundleWorker."""
    from synapse.recon.blueprint.assembler import assemble_blueprint_pack
    from synapse.recon.blueprint.slice_sdf import SliceGrowthConfig

    asm_raw = manifest.inputs.get("assembly_path") or manifest.params.get("assembly_path")
    if not asm_raw:
        raise ContractValidationError(
            "Stage 'blueprint_assemble' requires inputs['assembly_path'] or params['assembly_path'].",
            agent_fix_hint="Provide assembly_path pointing to an assembly_blueprint.v1.json directory.",
        )
    out_raw = manifest.outputs.get("output_dir") or manifest.params.get("output_dir")
    out_dir = Path(str(out_raw)) if out_raw else None
    gcfg = SliceGrowthConfig(
        target_layers=int(manifest.params.get("layers", 128)),
        lateral_resolution=int(manifest.params.get("grid_res", 40)),
    )
    res = assemble_blueprint_pack(
        Path(str(asm_raw)),
        output_dir=out_dir,
        growth_config=gcfg,
        sdf_union_grid_res=int(manifest.params.get("sdf_union_grid_res", 32)),
    )
    summary = dict(res.to_summary_dict())
    output_paths: dict[str, str] = {}
    if res.glb_path:
        output_paths["glb"] = str(res.glb_path)
    if res.report_json_path:
        output_paths["report_json"] = str(res.report_json_path)
    summary["output_paths"] = output_paths
    return summary


@register_stage("wgp_geo_compile")
def handle_wgp_geo_compile(manifest: BundleManifest) -> dict[str, object]:
    """Execute deterministic WGP-Geo v1.0 compilation via stateless JobBundleWorker."""
    from synapse.recon.wgp_geo import compile_wgp_geo_blueprint, parse_wgp_geo_dsl
    from synapse.recon.wgp_geo.schema import safe_output_path

    bp_raw = manifest.inputs.get("blueprint_path") or manifest.params.get("blueprint_path")
    if not bp_raw:
        raise ContractValidationError(
            "Stage 'wgp_geo_compile' requires inputs['blueprint_path'] or params['blueprint_path'].",
            agent_fix_hint="Provide blueprint_path pointing to a .wgp or .wgp.json file.",
        )
    bp_path = Path(str(bp_raw))
    bp = parse_wgp_geo_dsl(bp_path.read_text(encoding="utf-8"))
    raw_overrides = manifest.params.get("param_overrides")
    overrides: dict[str, float] | None = (
        {str(k): float(v) for k, v in raw_overrides.items()}
        if isinstance(raw_overrides, dict)
        else None
    )
    out_raw = manifest.outputs.get("output_dir") or manifest.params.get("output_dir")
    glb_path = safe_output_path(Path(str(out_raw)), f"{bp.blueprint_id}.glb") if out_raw else None
    compiled = compile_wgp_geo_blueprint(
        bp,
        base_dir=bp_path.parent,
        param_overrides=overrides,
        export_glb_path=glb_path,
        strict_determinism_check=bool(manifest.params.get("strict_determinism", False)),
    )
    summary = dict(compiled.to_summary_dict())
    output_paths: dict[str, str] = {}
    if compiled.glb_path:
        output_paths["glb"] = str(compiled.glb_path)
    summary["output_paths"] = output_paths
    return summary


@register_stage("wgp_geo_decompose")
def handle_wgp_geo_decompose(manifest: BundleManifest) -> dict[str, object]:
    """Execute Image -> WGP-Geo inverse decomposition via stateless JobBundleWorker."""
    from synapse.recon.blueprint.assembler import export_assembled_glb
    from synapse.recon.wgp_geo import decompose_views_to_wgp_geo, format_wgp_geo_dsl
    from synapse.recon.wgp_geo.vision_ingest import load_mask_array as _load_mask_array

    vdir_raw = manifest.inputs.get("views_dir") or manifest.params.get("views_dir")
    if not vdir_raw:
        raise ContractValidationError(
            "Stage 'wgp_geo_decompose' requires inputs['views_dir'] or params['views_dir'].",
            agent_fix_hint="Provide views_dir containing orthographic PNG/NPY views.",
        )
    vdir = Path(str(vdir_raw))
    masks = {}
    for vid in ("front", "back", "left", "right", "top", "bottom"):
        for cand in (vdir / f"ortho_{vid}.png", vdir / f"{vid}.png", vdir / f"{vid}.npy"):
            if cand.is_file():
                masks[vid] = _load_mask_array(cand)
                break
    if "right" not in masks and (vdir / "ortho_side.png").is_file():
        masks["right"] = _load_mask_array(vdir / "ortho_side.png")
    raw_bbox = manifest.params.get("metric_bbox_m", [0.12, 0.12, 0.12])
    bbox = (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]))
    res = decompose_views_to_wgp_geo(
        blueprint_id=str(manifest.params.get("blueprint_id", "decomposed_asset")),
        category=str(manifest.params.get("category", "prop.generic")),
        metric_bbox_m=bbox,
        ortho_masks=masks,
        max_rounds=int(manifest.params.get("max_rounds", 3)),
    )
    summary = dict(res.to_summary_dict())
    output_paths: dict[str, str] = {}
    out_raw = manifest.outputs.get("output_dir") or manifest.params.get("output_dir")
    if out_raw:
        from synapse.recon.wgp_geo.schema import safe_output_path

        out_dir = Path(str(out_raw))
        out_dir.mkdir(parents=True, exist_ok=True)
        wgp_p = safe_output_path(out_dir, f"{res.blueprint.blueprint_id}.wgp")
        wgp_p.write_text(format_wgp_geo_dsl(res.blueprint), encoding="utf-8")
        glb_p = safe_output_path(out_dir, f"{res.blueprint.blueprint_id}.glb")
        export_assembled_glb(glb_p, res.compiled.parts, assembly_id=res.blueprint.blueprint_id)
        summary["wgp_path"] = str(wgp_p)
        summary["glb_path"] = str(glb_p)
        output_paths["wgp"] = str(wgp_p)
        output_paths["glb"] = str(glb_p)
    summary["output_paths"] = output_paths
    return summary


@register_stage("skin_detail_bake")
def handle_skin_detail_bake(manifest: BundleManifest) -> dict[str, object]:
    """Execute SYN-RFC-0079 dual-pose skin micro-wrinkle baking via stateless JobBundleWorker."""
    from typing import Literal, cast

    from synapse.recon.skin_detail.baker import SkinDetailBakeConfig, bake_dual_pose_from_files

    neu_raw = manifest.inputs.get("neutral_plate") or manifest.params.get("neutral_plate")
    flx_raw = manifest.inputs.get("flexed_plate") or manifest.params.get("flexed_plate")
    out_raw = manifest.outputs.get("output_dir") or manifest.params.get("output_dir")
    if not neu_raw or not flx_raw or not out_raw:
        raise ContractValidationError(
            "Stage 'skin_detail_bake' requires neutral_plate, flexed_plate, and output_dir.",
            agent_fix_hint="Provide neutral_plate, flexed_plate in inputs and output_dir in outputs/params.",
        )
    domain_str = str(manifest.params.get("domain", "hand"))
    side_str = str(manifest.params.get("side", "l"))
    domain_val: Literal["hand", "body"] = "body" if domain_str == "body" else "hand"
    side_val: Literal["l", "r"] = "r" if side_str == "r" else "l"
    lm_raw = manifest.inputs.get("landmarks_json") or manifest.params.get("landmarks_json")
    res = bake_dual_pose_from_files(
        neutral_plate_path=Path(str(neu_raw)),
        flexed_plate_path=Path(str(flx_raw)),
        output_dir=Path(str(out_raw)),
        config=SkinDetailBakeConfig(
            anatomical_domain=domain_val,
            side=side_val,
            displacement_max_mm=float(manifest.params.get("displacement_max_mm", 1.6)),
            strict_native=bool(manifest.params.get("strict_native", False)),
        ),
        landmarks_json_path=Path(str(lm_raw)) if lm_raw else None,
    )
    summary = cast(dict[str, object], res.to_summary_dict())
    output_paths: dict[str, str] = {"output_dir": str(res.output_dir)}
    if res.bank_json_path:
        output_paths["bank_json"] = str(res.bank_json_path)
    summary["output_paths"] = output_paths
    return summary


@register_stage("extremity_skin_bake")
def handle_extremity_skin_bake(manifest: BundleManifest) -> dict[str, object]:
    """Execute SYN-RFC-0080 extremity (5-finger/nail/foot-ankle) dual-pose PBR baking."""
    from typing import Literal, cast

    from synapse.recon.skin_detail.extremity_baker import (
        ExtremityBakeConfig,
        bake_extremity_from_files,
    )
    from synapse.recon.skin_detail.extremity_contracts import ExtremityDomain

    neu_raw = manifest.inputs.get("neutral_plate") or manifest.params.get("neutral_plate")
    flx_raw = manifest.inputs.get("flexed_plate") or manifest.params.get("flexed_plate")
    out_raw = manifest.outputs.get("output_dir") or manifest.params.get("output_dir")
    if not neu_raw or not flx_raw or not out_raw:
        raise ContractValidationError(
            "Stage 'extremity_skin_bake' requires neutral_plate, flexed_plate, and output_dir.",
            agent_fix_hint="Provide neutral_plate, flexed_plate in inputs and output_dir in outputs/params.",
        )
    domain_str = str(manifest.params.get("domain", "hand_full"))
    if domain_str not in ("hand_full", "foot_ankle", "elbow_knee"):
        raise ContractValidationError(
            f"Unsupported extremity_skin_bake domain: {domain_str!r}.",
            agent_fix_hint="Set domain to 'hand_full', 'foot_ankle', or 'elbow_knee'.",
        )
    domain_val = cast(ExtremityDomain, domain_str)
    side_val: Literal["l", "r"] = "r" if str(manifest.params.get("side", "l")) == "r" else "l"
    default_disp = {"hand_full": 1.8, "foot_ankle": 2.5, "elbow_knee": 3.0}[domain_val]
    lm_raw = manifest.inputs.get("landmarks_json") or manifest.params.get("landmarks_json")
    res = bake_extremity_from_files(
        neutral_plate_path=Path(str(neu_raw)),
        flexed_plate_path=Path(str(flx_raw)),
        output_dir=Path(str(out_raw)),
        config=ExtremityBakeConfig(
            anatomical_domain=domain_val,
            side=side_val,
            displacement_max_mm=float(manifest.params.get("displacement_max_mm", default_disp)),
            strict_native=bool(manifest.params.get("strict_native", False)),
        ),
        landmarks_json_path=Path(str(lm_raw)) if lm_raw else None,
    )
    summary = cast(dict[str, object], res.to_summary_dict())
    output_paths: dict[str, str] = {"output_dir": str(res.output_dir)}
    if res.bank_json_path:
        output_paths["bank_json"] = str(res.bank_json_path)
    summary["output_paths"] = output_paths
    return summary


__all__ = [
    "handle_blueprint_assemble",
    "handle_blueprint_grow_part",
    "handle_extremity_skin_bake",
    "handle_skin_detail_bake",
    "handle_wgp_geo_compile",
    "handle_wgp_geo_decompose",
]
