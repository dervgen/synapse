#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Materialize Track A 3D->2D FaceTexBench-v2 dataset bundles with NEG-FT08 isolation (Phase E1)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import cast

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PYTHON_DIR = _REPO_ROOT / "python"
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from synapse.bench.face_tex_rig import (
    FaceCameraRigPreset,
    FaceRendererBackend,
    build_gt_facial_head,
    render_face_benchmark_bundle,
)
from synapse.errors import SynapseError


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build isolated Track A 3D->2D facial benchmark bundles (NEG-FT08)."
    )
    p.add_argument("--output-dir", required=True, help="Root output directory for bundles.")
    p.add_argument("--assets", default="FT01:fitz_i,FT02:fitz_iii,FT03:fitz_iv,FT04:fitz_vi")
    p.add_argument(
        "--input-rig",
        choices=["rig_1v_front", "rig_5v_arc", "rig_orbit_60f_expr"],
        default="rig_5v_arc",
    )
    p.add_argument("--render-size", type=int, default=128)
    p.add_argument("--uv-resolution", type=int, default=128)
    p.add_argument("--renderer", choices=["preview_sw", "fulgur", "caelum"], default="preview_sw")
    p.add_argument("--json", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        out_root = Path(args.output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        rig = cast(FaceCameraRigPreset, args.input_rig)
        renderer = cast(FaceRendererBackend, args.renderer)

        summaries = []
        for idx, token in enumerate(args.assets.split(",")):
            tok = token.strip()
            if not tok:
                continue
            if ":" in tok:
                aid, skin = tok.split(":", 1)
            else:
                aid, skin = tok, "fitz_iii"
            gt = build_gt_facial_head(
                aid.strip(),
                skin_profile=skin.strip(),
                resolution=args.uv_resolution,
                seed=100 + idx,
            )
            bundle = render_face_benchmark_bundle(
                gt,
                input_rig=rig,
                render_size=args.render_size,
                output_root=out_root,
                renderer=renderer,
            )
            summaries.append(
                {
                    "asset_id": bundle.asset_id,
                    "skin_profile": gt.skin_profile,
                    "input_rig": bundle.input_rig,
                    "input_view_count": len(bundle.input_views),
                    "eval_view_count": len(bundle.eval_views),
                    "min_view_separation_deg": round(bundle.min_view_separation_deg, 3),
                    "input_dir": str(bundle.input_dir),
                    "eval_dir": str(bundle.eval_dir),
                }
            )

        payload = {"status": "ok", "bundle_count": len(summaries), "bundles": summaries}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Built {len(summaries)} isolated FaceTexBench-v2 bundles in {out_root}")
        return 0
    except SynapseError as exc:
        err = {
            "status": "error",
            "exit_code": int(exc.exit_code),
            "message": str(exc),
            "agent_fix_hint": exc.agent_fix_hint,
        }
        if args.json:
            print(json.dumps(err, indent=2))
        else:
            print(f"Error [{int(exc.exit_code)}]: {exc}", file=sys.stderr)
        return int(exc.exit_code)


if __name__ == "__main__":
    sys.exit(main())
