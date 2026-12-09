"""Tests for SYN-RFC-0076 / PR-EV06A: NB3 Web ingest, pure-stdlib PNG, checkerboard, and ToS guard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.bench.web_data_ingest import (
    decode_png_strict,
    detect_fake_alpha_checkerboard,
    encode_png_stdlib,
    ingest_web_eval_staging,
)
from synapse.errors import ContractValidationError, ExitCode, RewardHackingError
from synapse.models.decontam import (
    DecontamLock,
    DecontamLockEntry,
    compute_image_simhash64,
    save_decontam_lock,
)
from synapse.training._license_guard import (
    assert_anti_distillation_policy,
    assert_commercial_training_license,
)

from scripts.ingest_web_eval_assets import main as ingest_cli_main

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_studio_portrait(h: int = 64, w: int = 64, *, bg_grey: int = 128) -> np.ndarray:
    """Create a realistic solid-backdrop studio portrait RGB array (#808080 or #181818)."""
    img = np.full((h, w, 3), bg_grey, dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    mask = ((xx - w / 2.0) ** 2 + (yy - h / 2.0) ** 2) <= (min(h, w) * 0.28) ** 2
    img[mask, 0] = 195
    img[mask, 1] = 148
    img[mask, 2] = 120
    return img


def _make_checkerboard_rgba(h: int = 96, w: int = 96, *, block: int = 8) -> np.ndarray:
    """Create a fake transparency PNG with baked grey/white checkerboard pixels."""
    yy, xx = np.mgrid[0:h, 0:w]
    pattern = ((xx // block) + (yy // block)) % 2
    grey = np.where(pattern == 0, 204, 250).astype(np.uint8)
    rgba = np.stack([grey, grey, grey, np.full((h, w), 255, dtype=np.uint8)], axis=-1)
    # Put a centered garment patch
    rgba[28:68, 28:68, :3] = [180, 40, 60]
    return rgba


def _make_native_rgba(h: int = 96, w: int = 96) -> np.ndarray:
    """Create a genuine native RGBA PNG with transparent background (alpha=0)."""
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[24:72, 24:72, :3] = [210, 175, 95]
    rgba[24:72, 24:72, 3] = 255
    return rgba


def test_gitignore_blocks_staging_and_outputs() -> None:
    """RV-469-06: .gitignore explicitly excludes data/benchmarks_staging/ and outputs/."""
    lines = [
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert "data/benchmarks_staging/" in lines
    assert "outputs/" in lines


def test_pure_stdlib_png_decode_and_fake_jpeg_rejection(tmp_path: Path) -> None:
    """RV-469-10: Pure-stdlib PNG decoder handles RGB/RGBA cleanly and rejects renamed JPEG (Exit 10)."""
    rgb = _make_studio_portrait(64, 64, bg_grey=128)
    png_path = tmp_path / "studio.png"
    png_path.write_bytes(encode_png_stdlib(rgb))

    decoded = decode_png_strict(png_path, force_stdlib=True)
    assert decoded.width == 64
    assert decoded.height == 64
    assert decoded.color_type == 2
    assert np.array_equal(decoded.pixels, rgb)

    # Resolution tier enforcement: 64x64 rejected under 2k (min 1536)
    with pytest.raises(ContractValidationError) as exc_res:
        decode_png_strict(png_path, resolution_tier="2k", enforce_min_resolution=True)
    assert exc_res.value.exit_code == ExitCode.CONTRACT_ERROR

    # Renamed JPEG rejected by magic check
    fake_jpg = tmp_path / "fake.png"
    fake_jpg.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 64)
    with pytest.raises(ContractValidationError) as exc_jpg:
        decode_png_strict(fake_jpg, force_stdlib=True)
    assert exc_jpg.value.exit_code == ExitCode.CONTRACT_ERROR


def test_checkerboard_zero_fp_on_solid_backdrops_and_catches_fake_alpha() -> None:
    """RV-469-10: Solid #808080/#181818 backdrops pass (0% FP); fake checkerboard & opaque RGBA fail (10)."""
    # Solid neutral #808080 and dark #181818 studio backdrops (has_alpha=False) -> 0% FP
    for grey in (128, 24):
        res = detect_fake_alpha_checkerboard(
            _make_studio_portrait(64, 64, bg_grey=grey),
            require_alpha=False,
        )
        assert res.passed is True

    # Native RGBA with transparent background -> passes
    res_ok = detect_fake_alpha_checkerboard(_make_native_rgba(), require_alpha=True)
    assert res_ok.passed is True
    assert res_ok.transparent_ratio >= 0.50

    # Fake baked checkerboard -> ExitCode 10
    with pytest.raises(ContractValidationError) as exc_cb:
        detect_fake_alpha_checkerboard(_make_checkerboard_rgba(), require_alpha=True)
    assert exc_cb.value.exit_code == ExitCode.CONTRACT_ERROR

    # Opaque RGBA (alpha == 255 everywhere) -> ExitCode 10
    opaque = np.full((64, 64, 4), 255, dtype=np.uint8)
    with pytest.raises(ContractValidationError) as exc_op:
        detect_fake_alpha_checkerboard(opaque, require_alpha=True)
    assert exc_op.value.exit_code == ExitCode.CONTRACT_ERROR


def test_web_ingest_blocks_track_b_spoof_training_true_and_simhash_collision(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """NEG-WEB01/04/05: CLI rejects Track-B spoof (10), training_allowed=True (10), and 2D SimHash collision (60)."""
    lock_file = tmp_path / "decontam.lock.json"
    portrait = _make_studio_portrait(64, 64, bg_grey=128)
    save_decontam_lock(
        DecontamLock(hamming_threshold=6, locked_benchmarks=["recon-bench-v1"], entries=[]),
        lock_file,
    )

    # 1. Valid staging batch succeeds (Exit 0) and writes 2D lock entry
    ok_dir = tmp_path / "staging_ok" / "WEB_FT01"
    ok_dir.mkdir(parents=True)
    (ok_dir / "even_diffuse.png").write_bytes(encode_png_stdlib(portrait))
    (ok_dir / "sample_meta.json").write_text(
        json.dumps(
            {
                "schema_version": "web_synth_sample.v1",
                "sample_id": "WEB_FT01",
                "target_benchmark": "gen_tex_bench",
                "category": "face_cross_light",
                "source_provenance": "ai_generated_web",
                "generator_model": "nano_banana_3_web",
                "generator_ui": "google_ai_studio_web",
                "is_synthetic_web": True,
                "eval_allowed": True,
                "training_allowed": False,
                "resolution_tier": "2k",
                "has_alpha": False,
                "paired_files": {"even_diffuse": "even_diffuse.png"},
            }
        ),
        encoding="utf-8",
    )
    out_manifest = tmp_path / "web_manifest.json"
    rc_ok = ingest_cli_main(
        [
            "--staging-dir",
            str(tmp_path / "staging_ok"),
            "--lock-path",
            str(lock_file),
            "--out-manifest",
            str(out_manifest),
            "--write-lock",
            "--no-min-resolution",
            "--json",
        ]
    )
    assert rc_ok == int(ExitCode.OK)
    out_json: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert out_json["sample_count"] == 1
    assert out_json["training_allowed"] is False

    # 2. Re-ingesting identical/near-identical image against updated lock -> ExitCode 60 (NEG-WEB04)
    with pytest.raises(RewardHackingError) as exc_col:
        ingest_web_eval_staging(
            tmp_path / "staging_ok",
            lock_path=lock_file,
            enforce_min_resolution=False,
        )
    assert exc_col.value.exit_code == ExitCode.REWARD_HACKING

    # Also test perceptual near-duplicate (different SHA-256, same 2D SimHash64 -> dist < 6 -> ExitCode 60)
    near_dir = tmp_path / "staging_near" / "WEB_FT02"
    near_dir.mkdir(parents=True)
    tinted = np.clip(portrait.astype(np.int16) + 2, 0, 255).astype(np.uint8)
    (near_dir / "even_diffuse.png").write_bytes(encode_png_stdlib(tinted))
    (near_dir / "sample_meta.json").write_text(
        (ok_dir / "sample_meta.json").read_text(encoding="utf-8").replace("WEB_FT01", "WEB_FT02"),
        encoding="utf-8",
    )
    rc_col = ingest_cli_main(
        [
            "--staging-dir",
            str(tmp_path / "staging_near"),
            "--lock-path",
            str(lock_file),
            "--no-min-resolution",
            "--json",
        ]
    )
    assert rc_col == int(ExitCode.REWARD_HACKING)
    col_err = json.loads(capsys.readouterr().out)
    assert col_err["exit_code"] == int(ExitCode.REWARD_HACKING)
    assert "agent_fix_hint" in col_err

    # 3. Track-B real capture spoofing -> ExitCode 10 (NEG-WEB01)
    spoof_dir = tmp_path / "staging_spoof" / "WEB_SPOOF"
    spoof_dir.mkdir(parents=True)
    (spoof_dir / "even_diffuse.png").write_bytes(encode_png_stdlib(portrait))
    (spoof_dir / "sample_meta.json").write_text(
        (ok_dir / "sample_meta.json")
        .read_text(encoding="utf-8")
        .replace("gen_tex_bench", "track_b_real_capture"),
        encoding="utf-8",
    )
    rc_spoof = ingest_cli_main(
        [
            "--staging-dir",
            str(tmp_path / "staging_spoof"),
            "--lock-path",
            str(lock_file),
            "--no-min-resolution",
            "--json",
        ]
    )
    assert rc_spoof == int(ExitCode.CONTRACT_ERROR)
    capsys.readouterr()

    # 4. training_allowed=True in sidecar -> ExitCode 10
    train_dir = tmp_path / "staging_train" / "WEB_TRAIN"
    train_dir.mkdir(parents=True)
    (train_dir / "even_diffuse.png").write_bytes(encode_png_stdlib(portrait))
    (train_dir / "sample_meta.json").write_text(
        (ok_dir / "sample_meta.json")
        .read_text(encoding="utf-8")
        .replace('"training_allowed": false', '"training_allowed": true'),
        encoding="utf-8",
    )
    rc_train = ingest_cli_main(
        [
            "--staging-dir",
            str(tmp_path / "staging_train"),
            "--lock-path",
            str(lock_file),
            "--no-min-resolution",
            "--json",
        ]
    )
    assert rc_train == int(ExitCode.CONTRACT_ERROR)
    capsys.readouterr()

    # Sanity check that 3D geometry lock entry with same hex never falsely collides with 2D web ingest
    sim_hex = compute_image_simhash64(portrait)
    lock_3d_only = tmp_path / "lock_3d.json"
    save_decontam_lock(
        DecontamLock(
            hamming_threshold=6,
            locked_benchmarks=["recon-bench-v1"],
            entries=[
                DecontamLockEntry(
                    benchmark="recon-bench-v1",
                    task_id="R01",
                    sha256="e" * 64,
                    geometry_simhash64=sim_hex,
                    hash_space="geometry_3d",
                )
            ],
        ),
        lock_3d_only,
    )
    ok_3d_res = ingest_web_eval_staging(
        tmp_path / "staging_ok",
        lock_path=lock_3d_only,
        enforce_min_resolution=False,
    )
    assert ok_3d_res["status"] == "ok"


def test_license_guard_unconditionally_blocks_web_ai_training_distillation() -> None:
    """RV-469-06 / NEG-EV03: _license_guard unconditionally blocks nano_banana_3_web & ai_generated_web."""
    for src in (
        "nano_banana_3_web",
        "ai_generated_web",
        "google_ai_studio_web",
        "gemini_web",
    ):
        for commercial_only in (True, False):
            with pytest.raises(ContractValidationError) as exc_info:
                assert_commercial_training_license(
                    license_spdx="Apache-2.0",
                    source_model_id=src,
                    commercial_only=commercial_only,
                    context="lora_trainer",
                )
            assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR

        with pytest.raises(ContractValidationError) as exc_anti:
            assert_anti_distillation_policy(
                license_spdx="CC0-1.0",
                source_model_id=src,
                target_model_family="hy_motion_derivative",
                context="dpo_builder",
            )
        assert exc_anti.value.exit_code == ExitCode.CONTRACT_ERROR


def test_web_data_ingest_and_png_stdlib_within_line_budget() -> None:
    """F-06: both web_data_ingest.py and _png_stdlib.py remain strictly <= 600 LOC."""
    repo_root = Path(__file__).resolve().parent.parent
    for rel in ("python/synapse/bench/web_data_ingest.py", "python/synapse/bench/_png_stdlib.py"):
        lines = len((repo_root / rel).read_text(encoding="utf-8").splitlines())
        assert lines <= 600, f"{rel} exceeded 600 LOC ({lines})"
