# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""CLI subcommands ``synapse recon {invert-gravity,decouple-makeup}`` (SYN-RFC-0083)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from synapse.cli.common import (
    AssetNotFoundError,
    ContractValidationError,
    _run_with_json_mode,
)


def register_gravity_dermal_subparser(
    recon_sub: Any,
    parents: list[argparse.ArgumentParser],
) -> None:
    """Register ``synapse recon invert-gravity`` and ``synapse recon decouple-makeup``."""
    grav_p = recon_sub.add_parser(
        "invert-gravity",
        help="SYN-RFC-0083 fixed-point inverse FEM gravity-free rest pose solver",
        parents=parents,
    )
    grav_p.add_argument(
        "--mesh-npz",
        required=True,
        help="Pickle-free NPZ with scan_positions (N,3), tets (T,4), fixed_mask (N,), zone_ids (T,)",
    )
    grav_p.add_argument("--out", "-o", required=True, help="Output directory")
    grav_p.add_argument("--character-id", default="actor_01")
    grav_p.add_argument("--omega", type=float, default=0.70)
    grav_p.add_argument("--max-iterations", type=int, default=20)

    mk_p = recon_sub.add_parser(
        "decouple-makeup",
        help="SYN-RFC-0083 3-layer cosmetics vs. bare-skin spectral/chroma decoupling",
        parents=parents,
    )
    mk_p.add_argument(
        "--input-npz",
        required=True,
        help="Pickle-free NPZ with observed_rgb, lip_mask, eye_mask, foundation_mask, bare_ref_mask",
    )
    mk_p.add_argument("--out", "-o", required=True, help="Output directory")
    mk_p.add_argument("--character-id", default="actor_01")
    mk_p.add_argument("--fitzpatrick", type=int, default=3)
    mk_p.add_argument("--expect-bare-skin", action="store_true", default=False)


def _cmd_recon_invert_gravity(args: argparse.Namespace) -> dict[str, Any]:
    from synapse.recon.gravity_dermal import GravityInversionConfig, invert_gravity_rest_pose

    src = Path(str(args.mesh_npz))
    if not src.is_file():
        raise AssetNotFoundError(
            f"Gravity inversion input NPZ not found: {src}",
            agent_fix_hint="Provide a valid tetrahedral scan NPZ via --mesh-npz.",
        )
    with np.load(src, allow_pickle=False) as data:
        required = ("scan_positions", "tets", "fixed_mask", "zone_ids")
        missing = [k for k in required if k not in data]
        if missing:
            raise ContractValidationError(
                f"Input NPZ {src} missing required keys: {missing}",
                agent_fix_hint="Include scan_positions, tets, fixed_mask, and zone_ids arrays.",
            )
        scan_pos = np.asarray(data["scan_positions"], dtype=np.float64)
        tets = np.asarray(data["tets"], dtype=np.int32)
        fixed_mask = np.asarray(data["fixed_mask"], dtype=np.bool_)
        zone_ids = np.asarray(data["zone_ids"], dtype=np.int32)

    cfg = GravityInversionConfig(
        character_id=str(args.character_id),
        omega=float(args.omega),
        max_iterations=int(args.max_iterations),
    )
    pack = invert_gravity_rest_pose(
        scan_pos, tets, fixed_mask, zone_ids, cfg, raise_on_quality_fail=True
    )
    out_dir = Path(str(args.out))
    npz_path = pack.save_npz(out_dir / "gravity_free_rest_pose.npz")
    summary = pack.to_summary_dict()
    json_path = out_dir / "gravity_free_rest_pose.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["status"] = "ok"
    summary["npz_path"] = str(npz_path)
    summary["json_path"] = str(json_path)
    return summary


def _cmd_recon_decouple_makeup(args: argparse.Namespace) -> dict[str, Any]:
    from synapse.recon.gravity_dermal import MakeupDecoupleConfig, decouple_makeup_layers

    src = Path(str(args.input_npz))
    if not src.is_file():
        raise AssetNotFoundError(
            f"Makeup decoupling input NPZ not found: {src}",
            agent_fix_hint="Provide an input NPZ containing observed_rgb and semantic masks.",
        )
    with np.load(src, allow_pickle=False) as data:
        required = ("observed_rgb", "lip_mask", "eye_mask", "foundation_mask", "bare_ref_mask")
        missing = [k for k in required if k not in data]
        if missing:
            raise ContractValidationError(
                f"Input NPZ {src} missing required keys: {missing}",
                agent_fix_hint="Include observed_rgb, lip_mask, eye_mask, foundation_mask, bare_ref_mask.",
            )
        obs = np.asarray(data["observed_rgb"], dtype=np.float32)
        lip_m = np.asarray(data["lip_mask"], dtype=np.bool_)
        eye_m = np.asarray(data["eye_mask"], dtype=np.bool_)
        fnd_m = np.asarray(data["foundation_mask"], dtype=np.bool_)
        ref_m = np.asarray(data["bare_ref_mask"], dtype=np.bool_)

    cfg = MakeupDecoupleConfig(
        character_id=str(args.character_id),
        fitzpatrick_type=int(args.fitzpatrick),
    )
    pack = decouple_makeup_layers(
        obs,
        lip_mask=lip_m,
        eye_mask=eye_m,
        foundation_mask=fnd_m,
        bare_ref_mask=ref_m,
        config=cfg,
        expect_bare_skin=bool(args.expect_bare_skin),
        raise_on_quality_fail=True,
    )
    out_dir = Path(str(args.out))
    npz_path = pack.save_npz(out_dir / "makeup_decouple_pack.npz")
    summary = pack.to_summary_dict()
    json_path = out_dir / "makeup_decouple_pack.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["status"] = "ok"
    summary["npz_path"] = str(npz_path)
    summary["json_path"] = str(json_path)
    return summary


def dispatch_recon_invert_gravity(
    parsed: argparse.Namespace, json_mode: bool, trace_ctx: Any
) -> int:
    """Dispatch ``synapse recon invert-gravity``."""
    return _run_with_json_mode(_cmd_recon_invert_gravity, parsed, json_mode, trace_ctx)


def dispatch_recon_decouple_makeup(
    parsed: argparse.Namespace, json_mode: bool, trace_ctx: Any
) -> int:
    """Dispatch ``synapse recon decouple-makeup``."""
    return _run_with_json_mode(_cmd_recon_decouple_makeup, parsed, json_mode, trace_ctx)
