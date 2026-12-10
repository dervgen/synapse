# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for PR-M95-04: 5 canonical bench CLIs, suite_ext wiring, gentex YAML & real asset hooks."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from synapse.bench.couture_e2e_bench import run_couture_e2e_bench
from synapse.bench.dynamic_4d_bench import run_dynamic_4d_bench
from synapse.bench.gen_tex_bench import parse_gentex_recipes_yaml, run_gentex_bench
from synapse.cli import main_synapse
from synapse.cli._bench_domains import resolve_domain_suite_paths

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_cli_json(argv: list[str]) -> tuple[int, dict[str, object]]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main_synapse(["--json", *argv])
    return rc, json.loads(buf.getvalue())


def test_resolve_domain_suite_paths_includes_all_four_ext_manifests() -> None:
    suites_dir = _REPO_ROOT / "benchmarks" / "recon_bench" / "domains"
    core = resolve_domain_suite_paths(suites_dir, "all", include_ext=False)
    ext = resolve_domain_suite_paths(suites_dir, "all", include_ext=True)
    assert len(core) == 4
    assert len(ext) == 8
    assert sum(1 for p in ext if p.name.endswith("_suite_ext_v1.json")) == 4


def test_gentex_bench_parses_yaml_recipes() -> None:
    yaml_p = _REPO_ROOT / "benchmarks" / "face_tex_bench" / "gentex_recipes_v1.yaml"
    parsed = parse_gentex_recipes_yaml(yaml_p)
    assert set(parsed.keys()) == {
        "R6a_full_repaint",
        "R6b_hard_mask_inpaint",
        "R6c_4k_hf_residual",
    }
    assert parsed["R6b_hard_mask_inpaint"]["max_visible_protect_delta_e00"] == 1.5
    assert parsed["R6c_4k_hf_residual"]["min_hf_snr_gain_db"] == 2.0

    rep = run_gentex_bench(mode="fast", recipes_yaml=yaml_p)
    assert rep.passed is True
    assert rep.provenance["recipes_yaml_loaded"] is True


def test_couture_e2e_and_dynamic_4d_accept_external_inputs(tmp_path: Path) -> None:
    # Dynamic4D external sequence NPZ injection
    t_count = 9
    seq_npz = tmp_path / "ext_seq.npz"
    np.savez_compressed(
        seq_npz,
        foot_positions=np.zeros((t_count, 2, 3), dtype=np.float64),
        foot_contacts=np.ones((t_count, 2), dtype=bool),
        cloth_verts=np.full((t_count, 16, 3), [0.22, 0.0, 0.0], dtype=np.float64),
        body_centers=np.zeros((t_count, 1, 3), dtype=np.float64),
        body_radii=np.array([0.20], dtype=np.float64),
    )
    d4 = run_dynamic_4d_bench(mode="fast", sequence_npz=seq_npz)
    assert d4.num_frames == 9
    assert d4.passed is True

    # Couture E2E external stage_inputs dict injection
    manifest = _REPO_ROOT / "benchmarks" / "couture_bench" / "manifest_v1.json"
    mask = np.zeros((32, 32), dtype=bool)
    mask[4:28, 4:28] = True
    yy, xx = np.mgrid[0:32, 0:32].astype(np.float64)
    base = 0.72 + 0.25 * np.exp(-(((xx - 16.0) ** 2 + (yy - 16.0) ** 2) / 50.0))
    render_rgb = np.stack(
        [base + 0.03 * np.sin(xx * 0.4), base, base - 0.02 * np.sin(xx * 0.4)], axis=-1
    )
    c_rep = run_couture_e2e_bench(
        manifest,
        mode="fast",
        stage_inputs={
            "mask": mask,
            "gt_alpha": mask.astype(np.float64),
            "pred_alpha": mask.astype(np.float64),
            "render_rgb": render_rgb,
            "tangent_theta": np.full((32, 32), 0.35, dtype=np.float64),
            "cloth_verts": np.full((3, 12, 3), [0.21, 0.0, 0.0], dtype=np.float64),
            "body_centers": np.zeros((3, 1, 3), dtype=np.float64),
            "body_radii": np.array([0.20], dtype=np.float64),
            "dual_renderer_delta_e00": 0.6,
        },
    )
    assert c_rep.passed is True


def test_five_canonical_bench_cli_domains_emit_pure_json() -> None:
    rc_v, j_v = _run_cli_json(["bench", "video", "--limit", "1", "--resolution", "32"])
    assert rc_v == 0 and j_v["domain"] == "video" and j_v["provenance_tier"] == "Tier-S"

    rc_f, j_f = _run_cli_json(["bench", "face", "--suite", "gentex", "--mode", "fast"])
    assert rc_f == 0 and j_f["domain"] == "face" and j_f["passed"] is True

    rc_m, j_m = _run_cli_json(["bench", "motion", "--suite", "dynamic_4d", "--mode", "fast"])
    assert rc_m == 0 and j_m["domain"] == "motion" and j_m["passed"] is True

    rc_q, j_q = _run_cli_json(
        ["bench", "quality", "--suite", "jev", "--mode", "fast", "--allow-non-production"]
    )
    assert rc_q == 0 and j_q["domain"] == "quality" and j_q["passed"] is True

    # R-GOV-03: unwired suites must fail closed with exit 50 (never fake-green)
    for unwired_argv in (
        ["bench", "face", "--suite", "v2"],
        ["bench", "motion", "--suite", "motion_v1"],
        ["bench", "quality", "--suite", "rsi"],
        ["bench", "quality", "--suite", "morph"],
    ):
        rc_u, j_u = _run_cli_json(unwired_argv)
        assert rc_u == 50
        assert "ERR_BENCH_RUNNER_NOT_WIRED" in str(j_u.get("message", ""))
