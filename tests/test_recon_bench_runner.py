"""Unit & E2E tests for unified ReconBench-v1 runner and deterministic exit codes (PR-RB10)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from synapse.bench.recon_runner import ReconBenchRunConfig, run_recon_bench

from scripts.run_recon_bench import main as run_recon_bench_main

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_g_rb06_fast_mode_end_to_end_under_30s_and_emits_reports(tmp_path: Path) -> None:
    t0 = time.perf_counter()
    cfg = ReconBenchRunConfig(
        manifest_path=REPO_ROOT / "benchmarks" / "recon_bench" / "manifest_v1.json",
        recipes_path=REPO_ROOT / "benchmarks" / "recon_bench" / "recipes_v1.yaml",
        mode="fast",
        renderer="fulgur",
        shading_mode="clay_matte",
        models=("replay",),
        recipes=("raw_baseline", "post_meshopt_game"),
        output_dir=tmp_path,
        eval_resolution=48,
        surface_samples=512,
    )
    res = run_recon_bench(cfg)
    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0
    assert res["exit_code"] == 0
    assert res["asset_count"] == 4
    assert len(res["scorecards"]) == 2
    assert (tmp_path / "report.html").is_file()
    assert (tmp_path / "ablation_summary.json").is_file()


def test_runner_cli_deterministic_exit_codes_40_30_20(tmp_path: Path, capsys: object) -> None:
    # 1. Artificial strict baseline triggers exit code 40 (QualityGateError)
    strict_base = tmp_path / "strict_base.json"
    strict_base.write_text(
        json.dumps(
            {"fast": {"replay:raw_baseline": {"sim3_chamfer_mm": 0.01, "composite_score": 99.9}}}
        ),
        encoding="utf-8",
    )
    rc40 = run_recon_bench_main(
        [
            "--mode",
            "fast",
            "--models",
            "replay",
            "--recipes",
            "raw_baseline",
            "--baseline",
            str(strict_base),
            "--eval-resolution",
            "48",
            "--json",
        ]
    )
    assert rc40 == 40

    # 2. GPU mode with missing serving URL triggers exit code 30 (NEG-RB04)
    rc30 = run_recon_bench_main(
        [
            "--mode",
            "gpu-nightly",
            "--models",
            "trellis2",
            "--recipes",
            "raw_baseline",
            "--json",
        ]
    )
    assert rc30 == 30

    # 3. Missing manifest triggers exit code 20
    rc20 = run_recon_bench_main(
        [
            "--manifest",
            str(tmp_path / "does_not_exist.json"),
            "--json",
        ]
    )
    assert rc20 == 20
