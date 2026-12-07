"""Unified SSOT evaluator for external GPU/Colab 3D reconstruction predictions (PLAN-M87).

Eliminates Colab script drift by feeding pre-computed raw model predictions (``.npz`` or
``.obj``) directly into ``synapse.bench.recon_runner.run_recon_bench`` via a deterministic
transport adapter. Every recipe stage in ``benchmarks/recon_bench/recipes_v1.yaml``,
``Sim(3)`` registration, held-out Pillar-2 novel-view evaluation, dual-axis scoring,
preflight smoke gating, and HTML dashboard rendering run strictly through in-repo SSOT.

Expected layout under ``--predictions-dir``::

    <predictions_dir>/<model_id>/<asset_id>_<variant>.npz   # vertices (N,3), faces (M,3)
    or <predictions_dir>/<model_id>/<asset_id>.npz
    or <predictions_dir>/<model_id>/<asset_id>.obj

where ``<variant>`` is ``pre_classical`` when ``recipe.pre_stages`` is non-empty and
``raw`` otherwise (falling back to ``<asset_id>.npz`` / ``<asset_id>.obj``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from synapse.bench.recon_runner import (
    ReconBenchRunConfig,
    run_recon_bench,
    run_recon_preflight_smoke,
)
from synapse.errors import AssetNotFoundError
from synapse.recon.preprocess import ReconStageContext
from synapse.render_core.mesh import load_obj


def _load_mesh_file(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    meta: dict[str, Any] = {"source_path": str(path)}
    if path.suffix.lower() == ".npz":
        d = np.load(path)
        verts = np.asarray(d["vertices"], dtype=np.float32)
        faces = np.asarray(d["faces"], dtype=np.int32)
        if "peak_vram_gb" in d:
            meta["peak_vram_gb"] = float(np.asarray(d["peak_vram_gb"]).ravel()[0])
        if "recon_sec" in d:
            meta["recon_sec"] = float(np.asarray(d["recon_sec"]).ravel()[0])
        return verts, faces, meta
    md = load_obj(path)
    return md.vertices.astype(np.float32), md.faces.astype(np.int32), meta


def _resolve_prediction_file(
    pred_root: Path,
    model_id: str,
    asset_id: str,
    *,
    has_pre_stages: bool,
) -> Path:
    mdir = pred_root / model_id
    variant = "pre_classical" if has_pre_stages else "raw"
    candidates = [
        mdir / f"{asset_id}_{variant}.npz",
        mdir / f"{asset_id}_{variant}.obj",
        mdir / f"{asset_id}.npz",
        mdir / f"{asset_id}.obj",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise AssetNotFoundError(
        f"Prediction file not found for model='{model_id}', asset='{asset_id}' under {mdir}.",
        agent_fix_hint=(
            f"Save raw inference mesh as {mdir / f'{asset_id}_{variant}.npz'} "
            "with 'vertices' and 'faces' arrays before running SSOT evaluation."
        ),
    )


def make_disk_prediction_transport(
    pred_root: Path,
) -> Any:
    """Return a ``recon_transport`` callable that loads pre-computed GPU meshes from disk."""

    def _transport(
        model_id: str,
        ctx: ReconStageContext,
        _params: dict[str, Any],
    ) -> ReconStageContext:
        has_pre = any(k.startswith("pre:") for k in ctx.stage_timings_sec)
        p = _resolve_prediction_file(
            pred_root,
            model_id,
            ctx.asset_id,
            has_pre_stages=has_pre,
        )
        verts, faces, meta = _load_mesh_file(p)
        ctx.mesh_vertices = verts
        ctx.mesh_faces = faces
        ctx.stage_metadata["recon"] = {"model_id": model_id, **meta}
        return ctx

    return _transport


def run_preflight_on_predictions(
    pred_root: Path,
    models: tuple[str, ...],
    smoke_assets: tuple[str, ...] = ("R08", "R14", "R15"),
) -> dict[str, Any]:
    """Run 3-asset preflight smoke gate on saved raw predictions before full sweep."""
    results: dict[str, Any] = {}
    all_ok = True
    for mid in models:
        samples: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for aid in smoke_assets:
            try:
                p = _resolve_prediction_file(pred_root, mid, aid, has_pre_stages=False)
                v, f, _ = _load_mesh_file(p)
                samples[aid] = (v, f)
            except AssetNotFoundError:
                continue
        res = run_recon_preflight_smoke(mid, samples)
        results[mid] = res.to_dict()
        if not res.passed:
            all_ok = False
    return {"status": "ok" if all_ok else "preflight_failed", "passed": all_ok, "models": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate saved Colab/GPU 3D reconstruction predictions via Synapse SSOT."
    )
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("benchmarks/recon_bench/manifest_v1.json"),
    )
    parser.add_argument(
        "--recipes-file",
        type=Path,
        default=Path("benchmarks/recon_bench/recipes_v1.yaml"),
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("out/recon_bench_ssot"))
    parser.add_argument(
        "--models",
        type=str,
        default="hunyuan3d_2mv,hi3dgen,vggt_1b,trellis2",
    )
    parser.add_argument(
        "--recipes",
        type=str,
        default="raw_baseline,pre_classical,post_meshopt_game,full_classical",
    )
    parser.add_argument("--mode", type=str, default="gpu-weekly-all")
    parser.add_argument("--eval-resolution", type=int, default=128)
    parser.add_argument("--surface-samples", type=int, default=4096)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    models = tuple(m.strip() for m in args.models.split(",") if m.strip())
    recipes = tuple(r.strip() for r in args.recipes.split(",") if r.strip())

    if not args.skip_preflight:
        pre = run_preflight_on_predictions(args.predictions_dir, models)
        if args.preflight_only or not pre["passed"]:
            if args.as_json:
                print(json.dumps(pre, indent=2))
            else:
                print(f"Preflight status: {pre['status']}")
            return 0 if pre["passed"] else 40

    cfg = ReconBenchRunConfig(
        manifest_path=args.manifest,
        recipes_path=args.recipes_file,
        mode=args.mode,
        models=models,
        recipes=recipes,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        eval_resolution=args.eval_resolution,
        surface_samples=args.surface_samples,
    )
    verdict = run_recon_bench(
        cfg,
        recon_transport=make_disk_prediction_transport(args.predictions_dir),
    )
    if args.as_json:
        print(json.dumps(verdict, indent=2))
    else:
        print(
            f"ReconBench SSOT evaluation finished: status={verdict['status']} "
            f"exit_code={verdict['exit_code']} html={verdict['output_paths'].get('report_html')}"
        )
    return int(verdict["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
