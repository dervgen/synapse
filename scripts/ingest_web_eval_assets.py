#!/usr/bin/env python3
"""CLI for Nano Banana 3 / Web synthetic evaluation asset ingestion & audit (SYN-RFC-0076 / PR-EV06A)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.bench.web_data_ingest import ingest_web_eval_staging
from synapse.errors import ExitCode, SynapseError


def main(argv: list[str] | None = None) -> int:
    """Validate staged Web PNGs, enforce 2D SimHash64 decontamination, and emit eval manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--staging-dir",
        type=Path,
        required=True,
        help="Staging root containing sample_meta.json sidecars and paired PNGs.",
    )
    parser.add_argument(
        "--lock-path",
        type=Path,
        default=REPO_ROOT / "data" / "manifests" / "decontam_simhash.lock.json",
        help="Path to decontam_simhash.lock.json (default: repo lock).",
    )
    parser.add_argument(
        "--out-manifest",
        type=Path,
        default=None,
        help="Optional output path for the verified web_eval_manifest.v1 JSON.",
    )
    parser.add_argument(
        "--write-lock",
        action="store_true",
        default=False,
        help="Append verified 2D perceptual SimHash64 entries to lock-path under web-nb3-v1.",
    )
    parser.add_argument(
        "--no-min-resolution",
        action="store_true",
        default=False,
        help="Allow compact test PNGs below 1536/3072px (for CPU smoke tests only).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON only to stdout.",
    )
    args = parser.parse_args(argv)

    try:
        res = ingest_web_eval_staging(
            args.staging_dir,
            lock_path=args.lock_path,
            out_manifest=args.out_manifest,
            write_lock=bool(args.write_lock),
            enforce_min_resolution=not bool(args.no_min_resolution),
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(
                f"[WebEvalIngest] OK samples={res['sample_count']} files={res['file_count']} "
                f"training_allowed={res['training_allowed']} out={res['out_manifest']}"
            )
        return int(ExitCode.OK)
    except SynapseError as exc:
        if args.json:
            print(json.dumps(exc.to_json_dict(), indent=2))
        else:
            print(f"Error [{int(exc.exit_code)}]: {exc}", file=sys.stderr)
        return int(exc.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
