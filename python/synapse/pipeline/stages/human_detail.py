# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Pipeline stages for SYN-RFC-0081 (muscle_detail_recon) & SYN-RFC-0082 (oral_auricular_micro_groom)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, cast

from synapse.errors import ContractValidationError
from synapse.pipeline.registry import BundleManifest, register_stage


@register_stage("muscle_detail_recon")
def handle_muscle_detail_recon(manifest: BundleManifest) -> dict[str, object]:
    """Execute SYN-RFC-0081 inverse muscle, soft-tissue & subdermal detail reconstruction."""
    from synapse.recon.muscle_detail.muscle_ingest import load_pose_mesh_file
    from synapse.recon.muscle_detail.pipeline import (
        MuscleDetailReconConfig,
        run_muscle_detail_recon,
    )

    rel_raw = manifest.inputs.get("relaxed_mesh") or manifest.params.get("relaxed_mesh")
    flx_raw = manifest.inputs.get("flexed_mesh") or manifest.params.get("flexed_mesh")
    out_raw = manifest.outputs.get("output_dir") or manifest.params.get("output_dir")
    if not rel_raw or not flx_raw or not out_raw:
        raise ContractValidationError(
            "Stage 'muscle_detail_recon' requires relaxed_mesh, flexed_mesh, and output_dir.",
            agent_fix_hint="Provide relaxed_mesh, flexed_mesh in inputs and output_dir in outputs/params.",
        )

    profile_str = str(manifest.params.get("body_profile", "average"))
    if profile_str not in ("athletic", "average", "high_adipose"):
        raise ContractValidationError(
            f"Unsupported body_profile: {profile_str!r}.",
            agent_fix_hint="Set body_profile to 'athletic', 'average', or 'high_adipose'.",
        )
    profile_val = cast(Literal["athletic", "average", "high_adipose"], profile_str)

    relaxed_obs = load_pose_mesh_file(str(rel_raw), pose_label="relaxed", frame_index=0)
    flexed_obs = load_pose_mesh_file(str(flx_raw), pose_label="flexed", frame_index=1)
    cfg = MuscleDetailReconConfig(
        character_id=str(manifest.params.get("character_id", manifest.job_id or "character_01")),
        body_profile=profile_val,
        commercial_only=bool(manifest.params.get("commercial_only", True)),
        require_gpu_backend=bool(manifest.params.get("require_gpu_backend", False)),
        output_dir=Path(str(out_raw)),
    )
    res = run_muscle_detail_recon(
        relaxed_obs=relaxed_obs,
        flexed_obs=flexed_obs,
        config=cfg,
    )
    return cast(dict[str, object], res.to_summary_dict())


__all__ = [
    "handle_muscle_detail_recon",
]
