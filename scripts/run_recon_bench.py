#!/usr/bin/env python3
"""Unified ReconBench-v1 multi-model × multi-recipe CLI runner (PR-RB10).

Deterministic exit codes:
  0  : All Hard Gates & Baseline Delta Gates passed
  10 : Parameter, SPDX license, or camera-isolation contract violation
  20 : Manifest or required asset missing / SHA256 mismatch
  30 : GPU model serving backend unavailable (NEG-RB04)
  40 : Hard Gate violation or baseline regression detected
  60 : SimHash64 benchmark contamination detected (NEG-RB02)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.bench.recon_runner import ReconBenchRunConfig, run_recon_bench
from synapse.errors import SynapseError


def _parse_csv(raw: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in raw.split(",") if x.strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unified ReconBench-v1 multi-model & pre/post ablation runner."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "recon_bench" / "manifest_v1.json",
    )
    parser.add_argument(
        "--recipes-file",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "recon_bench" / "recipes_v1.yaml",
    )
    parser.add_argument(
        "--mode",
        choices=("fast", "cpu-replay", "gpu-nightly", "gpu-weekly-all"),
        default="fast",
    )
    parser.add_argument("--renderer", choices=("fulgur", "caelum", "both"), default="fulgur")
    parser.add_argument(
        "--shading-mode",
        choices=("clay_matte", "clay_normal", "textured_pbr"),
        default="clay_matte",
    )
    parser.add_argument("--models", type=str, default="replay")
    parser.add_argument("--recipes", type=str, default="raw_baseline,post_meshopt_game")
    parser.add_argument("--tiers", type=str, default="")
    parser.add_argument("--commercial-only", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument(
        "--baseline",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "recon_bench" / "baseline_v1.json",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--serving-url", type=str, default="")
    parser.add_argument("--eval-resolution", type=int, default=64)
    parser.add_argument("--allow-synthetic-replay", action="store_true")
    parser.add_argument("--export-traceboard", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    cfg = ReconBenchRunConfig(
        manifest_path=args.manifest,
        recipes_path=args.recipes_file,
        mode=args.mode,
        renderer=args.renderer,
        shading_mode=args.shading_mode,
        models=_parse_csv(args.models),
        recipes=_parse_csv(args.recipes),
        tiers=_parse_csv(args.tiers),
        commercial_only=args.commercial_only,
        data_dir=args.data_dir,
        baseline_path=args.baseline if args.baseline and args.baseline.is_file() else None,
        output_dir=args.output_dir,
        serving_url=args.serving_url,
        eval_resolution=args.eval_resolution,
        allow_synthetic_replay=args.allow_synthetic_replay,
        export_traceboard=args.export_traceboard,
    )

    try:
        res = run_recon_bench(cfg)
    except SynapseError as exc:
        if args.json:
            print(json.dumps(exc.to_json_dict(), indent=2))
        else:
            print(f"[ERROR exit={int(exc.exit_code)}] {exc}", file=sys.stderr)
        return int(exc.exit_code)

    if args.json:
        print(json.dumps(res, indent=2))
    else:
        for sc in res["scorecards"]:
            agg = sc["aggregate_metrics"]
            print(
                f"[{sc['model_id']} / {sc['recipe_id']}] "
                f"passed={sc['passed']} composite={agg.get('composite_score', 0.0):.2f} "
                f"chamfer={agg.get('sim3_chamfer_mm', float('nan')):.2f}mm"
            )
    return int(res["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
