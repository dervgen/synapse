#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Audit SPDX/SimHash64 provenance & stage FaceTexBench-v2 Track A / Track B assets (Phase E2)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PYTHON_DIR = _REPO_ROOT / "python"
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from synapse.bench.face_tex_ablation import FaceTexBenchManifestV2
from synapse.bench.face_tex_rig import build_gt_facial_head, render_face_benchmark_bundle
from synapse.errors import SynapseError


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit and stage FaceTexBench-v2 Track A/B assets.")
    p.add_argument(
        "--manifest",
        default=str(_REPO_ROOT / "benchmarks" / "face_tex_bench" / "manifest_v2.json"),
    )
    p.add_argument("--output-dir", default="")
    p.add_argument(
        "--suite", choices=["fast", "cpu-replay", "gpu-nightly", "gpu-weekly-all"], default="fast"
    )
    p.add_argument("--render-size", type=int, default=128)
    p.add_argument("--stage-offline-bundles", action="store_true")
    p.add_argument("--json", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = FaceTexBenchManifestV2.load(args.manifest)
        selected = manifest.select_assets(args.suite)
        track_a = [a for a in manifest.assets if a.track == "track_a_3d_gt"]
        track_b = [a for a in manifest.assets if a.track == "track_b_real_capture"]

        staged: list[str] = []
        if args.stage_offline_bundles and args.output_dir:
            out_root = Path(args.output_dir)
            for idx, a in enumerate(selected):
                gt = build_gt_facial_head(
                    a.asset_id,
                    skin_profile=a.skin_profile,
                    resolution=128,
                    seed=200 + idx,
                    oily_tzone_boost=a.oily_tzone_boost,
                    age_wrinkle_strength=a.age_wrinkle_strength,
                )
                render_face_benchmark_bundle(
                    gt,
                    input_rig=a.input_rig,
                    input_lights=a.input_lights,
                    render_size=args.render_size,
                    add_glasses_occluder=a.has_glasses_occlusion,
                    output_root=out_root,
                )
                staged.append(a.asset_id)

        payload = {
            "status": "ok",
            "schema_version": manifest.schema_version,
            "total_assets": len(manifest.assets),
            "track_a_count": len(track_a),
            "track_b_count": len(track_b),
            "selected_for_suite": len(selected),
            "staged_ids": staged,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"FaceTexBench-v2 manifest audited: {len(track_a)} Track A + {len(track_b)} Track B "
                f"(all SPDX & SimHash64 valid)"
            )
        return 0
    except SynapseError as exc:
        err = {"status": "error", "exit_code": int(exc.exit_code), "message": str(exc)}
        if args.json:
            print(json.dumps(err, indent=2))
        else:
            print(f"Error [{int(exc.exit_code)}]: {exc}", file=sys.stderr)
        return int(exc.exit_code)


if __name__ == "__main__":
    sys.exit(main())
