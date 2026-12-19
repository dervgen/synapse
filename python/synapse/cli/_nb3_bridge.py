# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""CLI handlers for ``synapse nb3-bridge <reproject-decal|uv-bake|recomposite|blocking>`` (PR-M106-02)."""

from __future__ import annotations

import argparse
import json
from typing import Any, Literal, cast

from synapse.adapters.nano_banana3 import NanoBanana3Adapter
from synapse.adapters.scene_layer_nb3_bridge import (
    EditMode,
    SceneLayerNb3Bridge,
    SceneLayerNb3Request,
)
from synapse.cli.common import TraceContext, _run_with_json_mode
from synapse.errors import ContractValidationError

_CLI_MODE_MAP: dict[str, EditMode] = {
    "reproject-decal": "camera_reproject_decal_3d",
    "uv-bake": "uv_bake_patch_3d",
    "recomposite": "hard_mask_recomposite_2d",
    "blocking": "multiplane_2_5d_blocking",
}


def _parse_mat4(raw: str | None) -> tuple[float, ...] | None:
    if raw is None or not str(raw).strip():
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parts = [p.strip() for p in str(raw).split(",") if p.strip()]
        try:
            return tuple(float(p) for p in parts)
        except ValueError as exc:
            raise ContractValidationError(
                f"Invalid --camera-view-proj matrix: {raw!r}",
                agent_fix_hint="Pass a JSON array or comma-separated list of 16 floats.",
            ) from exc
    if not isinstance(parsed, list):
        raise ContractValidationError(
            "--camera-view-proj JSON must be a list of 16 floats.",
            agent_fix_hint="Pass '[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]'.",
        )
    return tuple(float(v) for v in parsed)


def _cmd_nb3_bridge(args: argparse.Namespace) -> dict[str, Any]:
    sub_cmd = str(args.nb3_bridge_command)
    edit_mode = _CLI_MODE_MAP[sub_cmd]
    res_raw = str(getattr(args, "resolution", "4K"))
    output_res = cast(Literal["2K", "4K", "8K"], res_raw)
    req = SceneLayerNb3Request(
        stack_id=str(args.stack_id),
        edit_mode=edit_mode,
        prompt=str(args.prompt),
        target_layer_rgba_path=str(args.target),
        cryptomatte_mask_png_path=args.mask,
        camera_view_proj=_parse_mat4(args.camera_view_proj),
        camera_is_moving=bool(args.camera_is_moving),
        frame_count=int(args.frame_count),
        output_resolution=output_res,
        training_allowed=bool(args.training_allowed),
        output_dir=args.out,
    )
    bridge = SceneLayerNb3Bridge(adapter=NanoBanana3Adapter())
    result = bridge.execute(req)
    return {
        "schema_version": "synapse.scene_layer_nb3.v1",
        "stack_id": req.stack_id,
        "edit_mode": req.edit_mode,
        "training_allowed": result.training_allowed,
        "edited_rgba_png_path": result.edited_rgba_png_path,
        "sidecar_meta_path": result.sidecar_meta_path,
        "projective_decal_ir_json": result.projective_decal_ir_json,
        "multiplane_cards_manifest_json": result.multiplane_cards_manifest_json,
        "max_abs_unmasked_diff": result.max_abs_unmasked_diff,
        "unmasked_drift_delta_e00": result.unmasked_drift_delta_e00,
    }


def register_nb3_bridge_subparser(
    subparsers: argparse._SubParsersAction,  # type: ignore[type-arg]
    json_parent: argparse.ArgumentParser | None = None,
) -> argparse.ArgumentParser:
    """Register ``synapse nb3-bridge <reproject-decal|uv-bake|recomposite|blocking>``."""
    parents = [json_parent] if json_parent is not None else []
    parser = subparsers.add_parser(
        "nb3-bridge",
        help="RFC 0146 bidirectional 3D scene-layer <-> Nano Banana 3 bridge",
        parents=parents,
    )
    sub = parser.add_subparsers(dest="nb3_bridge_command")
    for name in _CLI_MODE_MAP:
        sp = sub.add_parser(name, help=f"Run {_CLI_MODE_MAP[name]}", parents=parents)
        sp.add_argument("--stack-id", required=True)
        sp.add_argument("--target", required=True, help="Target layer RGBA PNG path")
        sp.add_argument("--prompt", default="Localized look-dev edit")
        sp.add_argument("--mask", default=None, help="Cryptomatte binary mask PNG path")
        sp.add_argument("--camera-view-proj", default=None, help="16-float column-major matrix")
        sp.add_argument("--camera-is-moving", action="store_true")
        sp.add_argument("--frame-count", type=int, default=1)
        sp.add_argument("--resolution", default="4K", choices=["2K", "4K", "8K"])
        sp.add_argument("--training-allowed", action="store_true")
        sp.add_argument("--out", default=None, help="Output directory")
    return parser  # type: ignore[no-any-return]


def dispatch_nb3_bridge(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: TraceContext,
    nb3_parser: argparse.ArgumentParser,
) -> int:
    """Dispatch ``synapse nb3-bridge`` subcommands."""
    if getattr(parsed, "nb3_bridge_command", None) in _CLI_MODE_MAP:
        return _run_with_json_mode(_cmd_nb3_bridge, parsed, json_mode, trace_ctx)
    nb3_parser.print_help()
    return 0


__all__ = [
    "dispatch_nb3_bridge",
    "register_nb3_bridge_subparser",
]
