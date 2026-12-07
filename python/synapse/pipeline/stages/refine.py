# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Pipeline stage adapter for anatomical local refinement (RFC 0061).

Registers ``anatomical_refine`` stage with the
:func:`~synapse.pipeline.bundle_worker.register_stage` decorator
so it is discoverable by the ``JobBundleWorker``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from synapse.pipeline.bundle_worker import BundleManifest, register_stage
from synapse.pipeline.sandbox import resolve_stage_output_path


@register_stage("anatomical_refine")
def handle_anatomical_refine(
    manifest: BundleManifest,
) -> dict[str, Any]:
    """Execute anatomical local refinement stage via the shared refinement job runner."""
    from synapse.errors import ContractValidationError
    from synapse.refine.pipeline import run_anatomical_refine_job

    params = dict(manifest.params)
    group_id = str(
        params.get("shot_id") or params.get("intent_group_id") or manifest.job_id or ""
    ).strip()
    if not group_id:
        raise ContractValidationError(
            "Missing required 'shot_id' or 'job_id' identifier for anatomical refinement stage. "
            "HITL budget tracking requires a non-empty identifier.",
            agent_fix_hint=(
                'Add params.shot_id to the bundle manifest, e.g. \'"shot_id": "shot_001"\'.'
            ),
        )

    region_names = params.get("regions", ["HAND", "FACE"])
    if isinstance(region_names, str):
        region_names = [region_names]

    res = run_anatomical_refine_job(
        video_path=manifest.inputs.get("video_frames", ""),
        roi_path=manifest.inputs.get("rois", ""),
        group_id=group_id,
        regions=[str(r) for r in region_names],
        fusion_method_name=str(params.get("fusion_method", "LAPLACIAN_FREQUENCY")),
        refined_frames_path=resolve_stage_output_path(
            manifest,
            "refined_frames",
            Path("output") / "refined_frames.npy",
        ),
        diagnostics_path=resolve_stage_output_path(
            manifest,
            "diagnostics",
            Path("output") / "refine_diagnostics.json",
        ),
        hitl_ledger_path=params.get("hitl_ledger_path"),
        hitl_intent="anatomical_refine_stage",
        max_elapsed_seconds=float(params.get("max_elapsed_seconds", 900.0)),
        elapsed_seconds_override=float(params.get("elapsed_seconds", 0.0)),
        missing_video_error="asset",
        video_missing_hint=(
            "Provide manifest.inputs['video_frames'] pointing to "
            "a valid .npy file of shape (T, H, W, 3) float32 ACEScg."
        ),
        roi_missing_hint=(
            "Provide manifest.inputs['rois'] pointing to a valid "
            "JSON or .npy file with per-frame ROI annotations."
        ),
    )
    return {
        "output_paths": res["output_paths"],
        "diagnostics": res["diagnostics"],
    }
