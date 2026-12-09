"""3D Inspection pipeline stage handlers (asset_inspect_3d, inspect_refine, inspect_export_rl)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from synapse.errors import (
    AssetNotFoundError,
    BackendUnavailableError,
    NotImplementedStageError,
)
from synapse.inspect.auto_fix import build_mesh_auto_fix_callbacks
from synapse.inspect.flywheel_exporter import (
    export_rl_flywheel_dataset,
    run_targeted_refinement,
)
from synapse.inspect.jev_critic import (
    HttpJevTransport,
    JevTransportProtocol,
    MockJevTransport,
    VisualJevCritic,
)
from synapse.pipeline.bundle_worker import (
    BundleManifest,
    register_stage,
)
from synapse.pipeline.sandbox import resolve_stage_optional_path, resolve_stage_output_path


@register_stage("asset_inspect_3d")
def handle_asset_inspect_3d(
    manifest: BundleManifest,
) -> dict[str, Any]:
    """Run 3D asset inspection using Visual Jev critic."""
    params = dict(manifest.params)
    asset_id = str(params.get("asset_id", "unknown"))
    asset_name = str(params.get("asset_name", "Unknown Asset"))
    image_uris = list(params.get("image_uris", []))

    endpoint_url = str(params.get("vlm_endpoint_url") or "").strip()
    allow_mock = params.get("allow_mock") is True
    if endpoint_url:
        transport: JevTransportProtocol = HttpJevTransport(
            endpoint_url=endpoint_url,
            model=str(params.get("vlm_model", "default")),
            api_key=str(params.get("vlm_api_key", "")),
        )
        transport_kind = "http"
        production_eligible = True
    elif allow_mock:
        transport = MockJevTransport(
            defect_overrides=params.get("defect_overrides"),
        )
        transport_kind = "mock"
        production_eligible = False
    else:
        raise BackendUnavailableError(
            "asset_inspect_3d stage requires 'vlm_endpoint_url' for real VLM transport; "
            "silent MockJevTransport fallback is forbidden (NEG-106-02).",
            agent_fix_hint=(
                "Configure params['vlm_endpoint_url'] pointing to an OpenAI/vLLM endpoint, "
                "or explicitly pass params['allow_mock'] = True for offline test harnesses."
            ),
            details={"asset_id": asset_id, "stage": "asset_inspect_3d"},
        )
    critic = VisualJevCritic(transport=transport)
    report = critic.evaluate(
        asset_id,
        asset_name,
        image_uris,
    )

    output_paths: dict[str, str] = {}
    report_target = manifest.outputs.get("report")
    if report_target:
        p_rep = Path(report_target)
        p_rep.parent.mkdir(parents=True, exist_ok=True)
        p_rep.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")
        output_paths["report"] = str(p_rep)

    return {
        "output_paths": output_paths,
        "report": report.model_dump(),
        "transport_kind": transport_kind,
        "production_eligible": production_eligible,
    }


@register_stage("inspect_refine")
def handle_inspect_refine(
    manifest: BundleManifest,
) -> dict[str, Any]:
    """Run targeted refinement from a job bundle manifest."""
    from synapse.errors import ContractValidationError

    params = dict(manifest.params)
    report = params.get("report", {})
    if not report or not isinstance(report, dict):
        raise ContractValidationError(
            "inspect_refine stage requires a non-empty 'report' dict "
            "in manifest.params (from a prior asset_inspect_3d run).",
            agent_fix_hint=(
                "Run 'asset_inspect_3d' first and pass its output report "
                "as params.report in the inspect_refine manifest."
            ),
        )

    mesh_raw = (
        manifest.inputs.get("mesh")
        or params.get("mesh_path")
        or params.get("mesh")
        or report.get("mesh_path")
    )
    refined_target = manifest.outputs.get("refined_mesh") or manifest.outputs.get("refinement")
    remediate_dir = (
        Path(refined_target).parent
        if refined_target
        else resolve_stage_output_path(
            manifest,
            "remediated_mesh",
            Path("output") / "remediated.obj",
            param_keys=("output_dir",),
        ).parent
    )

    auto_fix_fn: Any | None = None
    manifold_check_fn: Any | None = None
    if mesh_raw and str(mesh_raw).strip():
        mesh_path = Path(str(mesh_raw))
        if not mesh_path.is_file():
            raise AssetNotFoundError(
                f"inspect_refine input mesh not found: {mesh_path}",
                agent_fix_hint="Provide an existing mesh file via manifest.inputs['mesh'].",
            )
        auto_fix_fn, manifold_check_fn = build_mesh_auto_fix_callbacks(
            mesh_path=mesh_path,
            out_dir=remediate_dir,
        )

    result = run_targeted_refinement(
        report=report,
        auto_fix_fn=auto_fix_fn,
        manifold_check_fn=manifold_check_fn,
    )
    if result.get("unfixed_auto_count", 0) > 0:
        raise NotImplementedStageError(
            f"inspect_refine stage found {result['unfixed_auto_count']} auto-fixable defect(s), "
            "but no input mesh / auto_fix_fn was provided in runtime.",
            agent_fix_hint=(
                "Provide manifest.inputs['mesh'] (or params['mesh_path']) for default geometric "
                "auto-fix, or escalate to manual HITL."
            ),
        )

    output_paths: dict[str, str] = {}
    remediated_paths = [
        str(act["fix_result"]["remediated_mesh_path"])
        for act in result.get("defect_actions", [])
        if isinstance(act.get("fix_result"), dict) and act["fix_result"].get("remediated_mesh_path")
    ]
    if remediated_paths:
        output_paths["remediated_mesh"] = remediated_paths[-1]
        result["remediated_mesh_path"] = remediated_paths[-1]

    mesh_extensions = frozenset({".glb", ".gltf", ".obj", ".ply", ".stl"})
    explicit_report_target = manifest.outputs.get("refine_report")

    if refined_target:
        p_ref = Path(refined_target)
        p_ref.parent.mkdir(parents=True, exist_ok=True)
        if p_ref.suffix.lower() in mesh_extensions:
            # Never overwrite a mesh output path (.glb/.obj/etc.) with JSON metadata.
            import shutil

            src_mesh: Path | None = None
            if remediated_paths and Path(remediated_paths[-1]).is_file():
                src_mesh = Path(remediated_paths[-1])
            elif mesh_raw and str(mesh_raw).strip() and Path(str(mesh_raw)).is_file():
                src_mesh = Path(str(mesh_raw))

            if src_mesh is None:
                raise AssetNotFoundError(
                    f"inspect_refine cannot write mesh output '{p_ref}': no remediated or input mesh exists.",
                    agent_fix_hint=(
                        "Provide manifest.inputs['mesh'] so inspect_refine can write a valid mesh "
                        "to outputs['refined_mesh'], and use outputs['refine_report'] for JSON."
                    ),
                )
            if src_mesh.resolve() != p_ref.resolve():
                if src_mesh.suffix.lower() == p_ref.suffix.lower():
                    shutil.copy2(src_mesh, p_ref)
                else:
                    try:
                        import trimesh

                        loaded: Any = trimesh.load(str(src_mesh), force="mesh")
                        loaded.export(str(p_ref))
                    except Exception as exc:
                        raise ContractValidationError(
                            f"Failed to convert remediated mesh '{src_mesh}' to '{p_ref}': {exc}",
                            agent_fix_hint=(
                                "Install trimesh or use a matching mesh extension between "
                                "manifest.inputs['mesh'] and manifest.outputs['refined_mesh']."
                            ),
                        ) from exc
            output_paths["refined_mesh"] = str(p_ref)

            report_path = (
                Path(explicit_report_target)
                if explicit_report_target
                else p_ref.parent / "refine_report.json"
            )
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
            output_paths["refine_report"] = str(report_path)
        else:
            # Explicit .json output path (legacy report target)
            p_ref.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
            output_paths["refined_mesh"] = str(p_ref)
            output_paths["refine_report"] = str(p_ref)
    elif explicit_report_target:
        report_path = Path(explicit_report_target)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        output_paths["refine_report"] = str(report_path)

    return {
        "output_paths": output_paths,
        **result,
    }


@register_stage("inspect_export_rl")
def handle_inspect_export_rl(
    manifest: BundleManifest,
) -> dict[str, Any]:
    """Export RL flywheel data from a job bundle manifest."""
    params = dict(manifest.params)
    log_dir = resolve_stage_optional_path(
        manifest,
        params.get("log_dir"),
        label="log_dir",
        default_rel=".",
    )
    assert log_dir is not None
    output_path = resolve_stage_output_path(
        manifest,
        "rl_data",
        "rl_data.jsonl",
        param_keys=("output_path",),
    )
    fmt = params.get("format", "dpo")

    result = export_rl_flywheel_dataset(
        log_dir=log_dir,
        output_path=output_path,
        format=fmt,
    )
    return {
        "output_paths": {
            "rl_data": str(output_path),
        },
        **result,
    }
