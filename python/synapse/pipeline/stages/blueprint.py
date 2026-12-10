# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Stateless JobBundleWorker stages for SYN-RFC-0077 blueprint growth & assembly (PR-BP06)."""

from __future__ import annotations

from pathlib import Path

from synapse.errors import ContractValidationError
from synapse.pipeline.bundle_worker import BundleManifest, register_stage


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
        return dict(qres.to_summary_dict())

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
    return dict(sres.to_summary_dict())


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
    return dict(res.to_summary_dict())


__all__ = [
    "handle_blueprint_assemble",
    "handle_blueprint_grow_part",
]
