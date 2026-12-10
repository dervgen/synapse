#!/usr/bin/env python3
"""Generate a deterministic, stratified fixed evaluation subset manifest from the full GDrive library.

Reads either a local ``library_index.json[.gz]`` or syncs ``library_index.json.gz`` via
``MocapLibraryClient``, applies the quality floor & stratified quota selection strategy across all
dataset families (1P + 2P), and writes ``benchmarks/motion_bench/eval_subset_v1.json`` containing
both ``nightly-8`` and full ``eval-40`` clip pointers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.mocap.mocap_library import (
    DEFAULT_EVAL_SUBSET_QUOTAS_V1,
    DEFAULT_GDRIVE_MOCAP_LIBRARY_URI,
    MocapLibraryClient,
    MocapLibraryIndex,
    export_eval_subset_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build deterministic stratified MotionBench evaluation subset manifest."
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=None,
        help="Optional local path to library_index.json[.gz] (default: pull via MocapLibraryClient).",
    )
    parser.add_argument("--remote-uri", default=DEFAULT_GDRIVE_MOCAP_LIBRARY_URI)
    parser.add_argument("--rclone-config", default="")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "motion_bench" / "eval_subset_v1.json",
    )
    parser.add_argument("--total", type=int, default=40, help="Total subset size (default 40).")
    parser.add_argument("--nightly", type=int, default=8, help="Nightly subset count (default 8).")
    parser.add_argument("--seed", type=int, default=20261209, help="Deterministic sampling seed.")
    parser.add_argument("--min-frames", type=int, default=45)
    parser.add_argument("--max-frames", type=int, default=1800)
    parser.add_argument("--min-height", type=float, default=0.95)
    parser.add_argument("--max-height", type=float, default=2.20)
    parser.add_argument(
        "--quotas-json",
        type=Path,
        default=None,
        help="Optional JSON dict overriding DEFAULT_EVAL_SUBSET_QUOTAS_V1.",
    )
    parser.add_argument(
        "--commercial-only",
        action="store_true",
        default=False,
        help="Restrict sampling to permissive commercial licenses (e.g. CC-BY-4.0, CMU-Mocap-Open).",
    )
    parser.add_argument("--json", action="store_true", help="Emit summary JSON to stdout.")
    args = parser.parse_args()

    if args.index is not None:
        idx = MocapLibraryIndex.from_json(args.index)
    else:
        client = MocapLibraryClient(
            remote_uri=args.remote_uri,
            rclone_config=args.rclone_config or None,
        )
        idx = client.sync_index(force=False)

    quotas = (
        json.loads(args.quotas_json.read_text(encoding="utf-8"))
        if args.quotas_json is not None
        else dict(DEFAULT_EVAL_SUBSET_QUOTAS_V1)
    )

    chosen = idx.sample_stratified(
        total=args.total,
        seed=args.seed,
        min_frames=args.min_frames,
        max_frames=args.max_frames,
        min_head_foot_height_m=args.min_height,
        max_head_foot_height_m=args.max_height,
        quotas=quotas,
        min_ratio_2p=0.20,
        commercial_only=args.commercial_only,
    )

    policy = {
        "seed": int(args.seed),
        "total_target": int(args.total),
        "nightly_target": int(args.nightly),
        "commercial_only": bool(args.commercial_only),
        "min_frames": int(args.min_frames),
        "max_frames": int(args.max_frames),
        "head_foot_height_m_range": [float(args.min_height), float(args.max_height)],
        "dynamics_regimes_mps": {"low": "<3.0", "medium": "3.0..7.0", "high": ">=7.0"},
        "source_family_quotas": quotas,
        "min_ratio_2p": 0.20,
    }
    out_path = export_eval_subset_manifest(
        chosen,
        args.output,
        subset_name="mocap_eval_subset_v1",
        remote_uri=args.remote_uri,
        nightly_count=args.nightly,
        selection_policy=policy,
    )
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    if args.json:
        print(
            json.dumps(
                {"output": str(out_path), "clip_count": len(chosen), "stats": payload["stats"]},
                indent=2,
            )
        )
    else:
        print(f"Wrote {len(chosen)} stratified clips -> {out_path}")
        print(json.dumps(payload["stats"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
