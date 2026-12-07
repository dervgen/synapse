#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unified FaceTexBench-v1 runner (SYN-RFC-0072 / PR-FT12)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, cast

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PYTHON_DIR = _REPO_ROOT / "python"
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from synapse.bench.face_tex_bench import (
    FaceTexBenchManifest,
    FaceTexBenchScorecard,
    FaceTexBenchSuiteMode,
    aggregate_face_tex_scorecard,
    compare_face_tex_scorecard_to_baseline,
    evaluate_procedural_face_asset,
)
from synapse.bench.face_tex_report import (
    export_face_tex_scorecard_to_traceboard,
    render_face_tex_bench_html,
)
from synapse.errors import SynapseError
from synapse.recon.face_tex.schemas import FaceTexRecipe


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run FaceTexBench-v1 facial PBR texture benchmark.")
    p.add_argument(
        "--manifest",
        default=str(_REPO_ROOT / "benchmarks" / "face_tex_bench" / "manifest_v1.json"),
    )
    p.add_argument(
        "--mode",
        choices=["fast", "cpu-replay", "gpu-nightly", "gpu-weekly-all"],
        default="fast",
    )
    p.add_argument("--recipes", default="cpu_classical")
    p.add_argument("--tiers", default="")
    p.add_argument("--resolution", type=int, default=128)
    p.add_argument("--data-dir", default="")
    p.add_argument("--baseline", default="")
    p.add_argument("--output-dir", default="")
    p.add_argument(
        "--commercial-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument("--export-traceboard", action="store_true")
    p.add_argument("--json", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = FaceTexBenchManifest.load(args.manifest)
        suite_mode = cast(FaceTexBenchSuiteMode, args.mode)
        tiers = tuple(t.strip() for t in args.tiers.split(",") if t.strip())
        assets = manifest.select_assets(suite_mode, tiers=tiers)
        if args.data_dir:
            manifest.verify_local_assets(Path(args.data_dir), assets)

        recipes = [cast(FaceTexRecipe, r.strip()) for r in args.recipes.split(",") if r.strip()]
        scorecards: list[FaceTexBenchScorecard] = []
        for recipe in recipes:
            outcomes = [
                evaluate_procedural_face_asset(
                    a,
                    recipe=recipe,
                    resolution=args.resolution,
                    commercial_only=bool(args.commercial_only),
                )
                for a in assets
            ]
            scorecards.append(aggregate_face_tex_scorecard(suite_mode, recipe, outcomes))

        baseline_p = Path(args.baseline) if args.baseline else None
        primary_cmp, exit_code = compare_face_tex_scorecard_to_baseline(scorecards[0], baseline_p)
        for sc in scorecards[1:]:
            _, sc_rc = compare_face_tex_scorecard_to_baseline(sc, baseline_p)
            if sc_rc != 0:
                exit_code = sc_rc

        output_paths: dict[str, str] = {}
        if args.output_dir:
            out_dir = Path(args.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            for sc in scorecards:
                sc_p = out_dir / f"scorecard_{sc.recipe}.json"
                sc_p.write_text(json.dumps(sc.to_dict(), indent=2), encoding="utf-8")
                output_paths[f"scorecard_{sc.recipe}"] = str(sc_p)
            html_p = out_dir / "report.html"
            render_face_tex_bench_html(scorecards, primary_cmp, output_path=html_p)
            output_paths["report_html"] = str(html_p)
            if args.export_traceboard:
                tb_ok = export_face_tex_scorecard_to_traceboard(
                    scorecards[0], out_dir / "traceboard"
                )
                output_paths["traceboard_exported"] = str(tb_ok)

        payload: dict[str, Any] = {
            "status": "ok" if exit_code == 0 else "gate_failed",
            "exit_code": exit_code,
            "suite_mode": suite_mode,
            "asset_count": len(assets),
            "scorecards": [sc.to_dict() for sc in scorecards],
            "comparison": primary_cmp,
            "output_paths": output_paths,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"FaceTexBench-v1 [{suite_mode}] assets={len(assets)} "
                f"primary={scorecards[0].recipe} score={scorecards[0].composite_score:.2f} "
                f"exit_code={exit_code}"
            )
        return exit_code
    except SynapseError as exc:
        err = {
            "status": "error",
            "exit_code": int(exc.exit_code),
            "error_type": type(exc).__name__,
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
