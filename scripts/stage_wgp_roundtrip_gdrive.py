#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Stage Google Drive 3D Ground-Truth quartets for WGP-RoundTrip-Bench v1 (SYN-RFC-0078 PR-WG05)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from synapse.bench.wgp_roundtrip_staging import stage_wgp_roundtrip_dataset
from synapse.errors import ExitCode, SynapseError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage WGP-RoundTrip-Bench v1 3D GT meshes into PNG quartets + DecontamLock."
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Path to benchmarks/wgp_roundtrip_bench/manifest_v1.json",
    )
    parser.add_argument(
        "--staging-dir",
        default=None,
        help="Local directory holding downloaded Google Drive .glb/.obj/.npz meshes per slot_id",
    )
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        help="Output directory for quartet PNGs, quartet_manifest.v1.json, and decontam lock",
    )
    parser.add_argument(
        "--allow-catalog-fallback",
        action="store_true",
        default=False,
        help="Compile reference WGP-Geo catalog meshes when local GDrive files are absent",
    )
    parser.add_argument("--slices", type=int, default=16, help="Number of exact GT cross-sections")
    parser.add_argument("--grid-size", type=int, default=64, help="Pixel size per ortho/slice map")
    parser.add_argument("--slots", default="", help="Optional comma-separated subset of slot IDs")
    parser.add_argument("--json", action="store_true", default=False, help="Emit pure JSON stdout")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    manifest_path = (
        Path(args.manifest)
        if args.manifest
        else (repo_root / "benchmarks" / "wgp_roundtrip_bench" / "manifest_v1.json")
    )
    slot_filter = [s.strip() for s in args.slots.split(",") if s.strip()] or None

    try:
        payload = stage_wgp_roundtrip_dataset(
            manifest_path=manifest_path,
            output_dir=Path(args.output),
            staging_dir=Path(args.staging_dir) if args.staging_dir else None,
            allow_catalog_fallback=bool(args.allow_catalog_fallback),
            num_slices=int(args.slices),
            grid_size=int(args.grid_size),
            slot_ids=slot_filter,
        )
    except SynapseError as exc:
        if args.json:
            json.dump(exc.to_json_dict("stage-wgp-roundtrip-gdrive"), sys.stdout, default=str)
            print()
        else:
            print(f"[stage-wgp-roundtrip] {exc}. {exc.agent_fix_hint}", file=sys.stderr)
        return int(exc.exit_code)

    payload["status"] = "ok"
    if args.json:
        json.dump(payload, sys.stdout)
        print()
    else:
        print(
            f"[stage-wgp-roundtrip] staged {payload['staged_count']} slots -> "
            f"{payload['quartet_manifest_path']}"
        )
    return int(ExitCode.OK)


if __name__ == "__main__":
    raise SystemExit(main())
