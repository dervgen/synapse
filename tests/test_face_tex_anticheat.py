# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Centralized FaceTexRecon-v1 anti-cheat negative test suite (PR-FT14, NEG-FT01 ~ NEG-FT07)."""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.bench.face_tex_bench import FaceTexBenchAsset, evaluate_procedural_face_asset
from synapse.errors import (
    AssetNotFoundError,
    BackendUnavailableError,
    ContractValidationError,
    ExitCode,
    QualityGateError,
)
from synapse.metrics.face_texture import compute_light_flip_invariance
from synapse.recon.face_tex.delight_pbr import complete_occluded_uv_classical
from synapse.recon.face_tex.ingest import ingest_facial_inputs
from synapse.recon.face_tex.packager import validate_facial_pbr_pack
from synapse.recon.face_tex.schemas import FaceTexConfig, FacialPBRPack
from synapse.recon.face_tex.topology import (
    build_canonical_head_template,
    build_uv_transfer_lut,
    transfer_tangent_normal_map,
)


def test_neg_ft01_commercial_license_isolation() -> None:
    cfg = FaceTexConfig(recipe="gpu_sota_research", commercial_only=True)
    with pytest.raises(ContractValidationError) as exc:
        cfg.validate_commercial_policy()
    assert exc.value.exit_code == ExitCode.CONTRACT_ERROR


def test_neg_ft02_gpu_fail_closed_no_silent_placeholder() -> None:
    asset = FaceTexBenchAsset("FT_NEG2", "Neg2", "tier_f1_procedural_gt", "single_image")
    with pytest.raises(BackendUnavailableError) as exc:
        evaluate_procedural_face_asset(
            asset, recipe="gpu_commercial", resolution=64, commercial_only=True, serving_client=None
        )
    assert exc.value.exit_code == ExitCode.BACKEND_UNAVAILABLE


def test_neg_ft03_visible_skin_hard_locked_during_uv_completion() -> None:
    res = 64
    alb = np.full((res, res, 3), [0.52, 0.36, 0.27], dtype=np.float32)
    alb[24:32, 24:32] = np.array([0.22, 0.14, 0.10], dtype=np.float32)  # unique mole
    vis = np.zeros((res, res), dtype=np.float32)
    vis[16:48, 16:48] = 0.95
    completed = complete_occluded_uv_classical(
        alb * (vis > 0.1)[..., None], vis, visible_protect_threshold=0.85
    )
    assert compute_light_flip_invariance(completed, alb, vis >= 0.85) <= 1.5


def test_neg_ft04_nan_or_non_unit_normal_blocked() -> None:
    res = 32
    flat = np.zeros((res, res, 3), dtype=np.float32)
    flat[..., 2] = 1.0
    alb = np.full((res, res, 3), 0.45, dtype=np.float32)
    alb[0, 0, 0] = np.nan
    pack = FacialPBRPack(
        uv_space="dervgen_head_v1",
        resolution=res,
        albedo=alb,
        normal=flat.copy(),
        micro_normal=flat.copy(),
        roughness=np.full((res, res), 0.45, dtype=np.float32),
        specular=np.full((res, res), 0.45, dtype=np.float32),
        ao_cavity=np.ones((res, res), dtype=np.float32),
        displacement=np.full((res, res), 0.5, dtype=np.float32),
        thickness=np.full((res, res), 0.35, dtype=np.float32),
        fuzz_mask=np.zeros((res, res), dtype=np.float32),
        visibility_mask=np.ones((res, res), dtype=np.float32),
    )
    with pytest.raises(QualityGateError) as exc:
        validate_facial_pbr_pack(pack, raise_on_failure=True)
    assert exc.value.exit_code == ExitCode.CIRCUIT_BREAKER


def test_neg_ft05_no_face_rejected_explicitly() -> None:
    empty = np.zeros((96, 96, 3), dtype=np.float32)
    with pytest.raises(ContractValidationError) as exc:
        ingest_facial_inputs(empty, FaceTexConfig(modality="single_image"))
    assert exc.value.exit_code == ExitCode.CONTRACT_ERROR


def test_neg_ft06_tangent_rotation_required_on_rotated_uv() -> None:
    src = build_canonical_head_template(
        "dervgen_head_v1", lat_steps=20, lon_steps=28, uv_rotation_deg=0.0
    )
    dst = build_canonical_head_template(
        "dervgen_head_v1", lat_steps=20, lon_steps=28, uv_rotation_deg=90.0
    )
    lut = build_uv_transfer_lut(src, dst, resolution=64)
    nrm = np.zeros((64, 64, 3), dtype=np.float32)
    nrm[..., 0] = 0.6
    nrm[..., 2] = 0.8
    rot_ok = transfer_tangent_normal_map(nrm, lut, apply_tangent_rotation=True)
    rot_bad = transfer_tangent_normal_map(nrm, lut, apply_tangent_rotation=False)
    m = np.zeros((64, 64), dtype=bool)
    m[16:-16, 16:-16] = True
    m &= lut.valid_mask
    dots = np.clip(np.sum(rot_ok[m] * rot_bad[m], axis=-1), -1.0, 1.0)
    assert float(np.mean(np.degrees(np.arccos(dots)))) > 30.0


def test_neg_ft07_colab_wrapper_always_cleans_rclone_and_stops_on_failure() -> None:
    scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    colab_mod: Any = importlib.import_module("run_face_tex_bench_nightly_gpu")

    plan = colab_mod.ColabFaceTexRunPlan(
        suite="nightly-4",
        mode="gpu-nightly",
        recipes="cpu_classical,gpu_commercial",
        max_wall_minutes=15,
        session_name="test-face-tex",
        drive_archive_dir="gdrive:dervgen/data/benchmarks/face_tex_bench_v1",
        git_sha="abc1234",
    )

    # 1. --skip-if-unchanged short-circuits without touching Colab
    skipped = colab_mod.execute_colab_face_tex_bench(
        plan, skip_if_unchanged=True, last_archived_sha="abc1234"
    )
    assert skipped["status"] == "skipped_unchanged"
    assert skipped["exit_code"] == 0

    # 2. Failure inside remote exec MUST STILL clean /content/.rclone_drive.conf & stop session
    recorded_cmds: list[list[str]] = []

    def _failing_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        if "exec" in cmd and "run_face_tex_bench.py" in cmd[-1]:
            return subprocess.CompletedProcess(cmd, returncode=40, stdout="", stderr="gate failed")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    res = colab_mod.execute_colab_face_tex_bench(plan, runner=_failing_runner)
    assert res["exit_code"] == 40
    assert res["cleaned_rclone"] is True
    assert res["stopped_session"] is True
    flat = [" ".join(c) for c in recorded_cmds]
    assert any("rm -f /content/.rclone_drive.conf" in c for c in flat)
    assert any("colab --auth=adc stop -s test-face-tex" in c for c in flat)
    assert any("colab --auth=adc usage" in c for c in flat)


def test_neg_ft10_gnm_weights_git_hygiene_no_pickle_and_fail_closed(tmp_path: Path) -> None:
    """NEG-FT10: no gnm_head.npz in git, no allow_pickle=True, SHA256/missing/serving fail closed."""
    repo_root = Path(__file__).resolve().parent.parent

    # 1) Never commit gnm_head.npz into Git repository tree
    tracked_npz = list(repo_root.glob("**/gnm_head.npz"))
    assert tracked_npz == [], f"gnm_head.npz must never be committed to repo: {tracked_npz}"

    # 2) Zero allow_pickle=True call arguments anywhere in gnm_model.py (S301 AST check)
    gnm_src = (repo_root / "python/synapse/recon/face_tex/gnm_model.py").read_text(encoding="utf-8")
    tree = ast.parse(gnm_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "allow_pickle":
                    assert not (isinstance(kw.value, ast.Constant) and kw.value.value is True)

    # 3) Missing weights must fail closed with RESOURCE_MISSING (ExitCode 20) — never silent fallback
    missing_path = tmp_path / "nonexistent_gnm_head.npz"
    with pytest.raises(AssetNotFoundError) as exc_miss:
        build_canonical_head_template("gnm_v3", gnm_weights_path=missing_path)
    assert exc_miss.value.exit_code == ExitCode.RESOURCE_MISSING

    # 4) Corrupted/wrong-SHA weights fail closed with RESOURCE_MISSING (ExitCode 20)
    corrupt_path = tmp_path / "corrupt_gnm_head.npz"
    np.savez(corrupt_path, template_vertex_positions=np.zeros((3, 3), dtype=np.float32))
    with pytest.raises(AssetNotFoundError) as exc_sha:
        build_canonical_head_template("gnm_v3", gnm_weights_path=corrupt_path)
    assert exc_sha.value.exit_code == ExitCode.RESOURCE_MISSING

    # 5) gpu_commercial_gnm without serving_client fails closed with BACKEND_UNAVAILABLE (ExitCode 30)
    asset = FaceTexBenchAsset("FT_NEG10", "Neg10", "tier_f1_procedural_gt", "single_image")
    with pytest.raises(BackendUnavailableError) as exc_gpu:
        evaluate_procedural_face_asset(
            asset,
            recipe="gpu_commercial_gnm",
            resolution=64,
            commercial_only=True,
            serving_client=None,
        )
    assert exc_gpu.value.exit_code == ExitCode.BACKEND_UNAVAILABLE
