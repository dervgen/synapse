"""Tests for SYN-RFC-0076 / PR-EV03: Tier-1 dual-space DecontamLock and defect_synth factory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.bench.defect_synth import (
    DEFECT_SYNTH_LOCK_BENCHMARK,
    DefectDomain,
    synthesize_defect_sample,
    write_defect_records_jsonl,
)
from synapse.bench.model_loader import load_model
from synapse.errors import ExitCode, QualityGateError, RewardHackingError
from synapse.models.decontam import (
    DecontamLock,
    DecontamLockEntry,
    assert_no_decontam_collision,
    assert_no_same_family_judge,
    compute_image_simhash64,
    hamming_distance_hex64,
    resolve_model_family,
)
from synapse.training.quad_corpus_ingestor import (
    DecontamLock as TrainingReexportLock,
)
from synapse.training.quad_corpus_ingestor import (
    hamming_distance_hex64 as training_reexport_hamming,
)


def test_tier1_decontam_reexport_and_dual_hash_space_isolation() -> None:
    """RV-469-02 & RV-469-04: training re-exports Tier-1 DecontamLock; 3D/2D spaces never cross-collide."""
    assert TrainingReexportLock is DecontamLock
    assert training_reexport_hamming("0x0000000000000000", "0x000000000000003f") == 6

    lock = DecontamLock(
        hamming_threshold=6,
        locked_benchmarks=["recon-bench-v1", "web-nb3-v1"],
        entries=[
            DecontamLockEntry(
                benchmark="recon-bench-v1",
                task_id="R01_cube",
                sha256="a" * 64,
                geometry_simhash64="0x8f42a91c03d711be",
                hash_space="geometry_3d",
            ),
            DecontamLockEntry(
                benchmark="web-nb3-v1",
                task_id="WEB_FT01",
                sha256="b" * 64,
                geometry_simhash64="0x123456789abcdef0",
                hash_space="image_perceptual_2d",
            ),
        ],
    )

    # Exact dist == 5 (< 6) in matching hash_space triggers collision (ExitCode 60)
    near_3d = f"0x{(0x8F42A91C03D711BE ^ 0x1F):016x}"
    assert hamming_distance_hex64("0x8f42a91c03d711be", near_3d) == 5
    with pytest.raises(RewardHackingError) as exc_info:
        assert_no_decontam_collision(lock, simhash64=near_3d, hash_space="geometry_3d")
    assert exc_info.value.exit_code == ExitCode.REWARD_HACKING

    # Exact dist == 6 (>= 6) passes
    far_3d = f"0x{(0x8F42A91C03D711BE ^ 0x3F):016x}"
    assert hamming_distance_hex64("0x8f42a91c03d711be", far_3d) == 6
    assert_no_decontam_collision(lock, simhash64=far_3d, hash_space="geometry_3d")

    # Cross-space check: identical hex string in image_perceptual_2d does NOT collide with geometry_3d entry
    assert_no_decontam_collision(
        lock,
        simhash64="0x8f42a91c03d711be",
        hash_space="image_perceptual_2d",
    )


def test_pure_numpy_image_simhash64_sensitivity() -> None:
    """2D perceptual DCT SimHash64 is stable under small color shifts and separates distinct patterns."""
    h, w = 64, 64
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    img_a = np.stack(
        [
            0.5 + 0.3 * np.sin(xx * 0.15) * np.cos(yy * 0.10),
            0.4 + 0.25 * np.cos(xx * 0.12),
            0.3 + 0.2 * np.sin(yy * 0.14),
        ],
        axis=-1,
    )
    img_a_mild_tint = np.clip(img_a * 0.96 + 0.02, 0.0, 1.0)
    img_b = np.stack(
        [
            0.2 + 0.4 * ((xx > 32) ^ (yy > 32)).astype(np.float64),
            0.6 - 0.3 * (yy / h),
            0.5 * np.cos((xx - yy) * 0.28) + 0.5,
        ],
        axis=-1,
    )

    h_a = compute_image_simhash64(img_a)
    h_a_tint = compute_image_simhash64(img_a_mild_tint)
    h_b = compute_image_simhash64(img_b)

    assert h_a.startswith("0x") and len(h_a) == 18
    assert hamming_distance_hex64(h_a, h_a_tint) <= 3
    assert hamming_distance_hex64(h_a, h_b) >= 12


def test_model_family_firewall_neg_ev01() -> None:
    """NEG-EV01: same-family judge without physical anchor raises QualityGateError (ExitCode 40)."""
    assert resolve_model_family("nano_banana_3_web") == "google_gemini_family"
    assert resolve_model_family("gemini-4-pro") == "google_gemini_family"
    assert resolve_model_family("qwen2.5-vl") == "alibaba_qwen_wan_family"

    with pytest.raises(QualityGateError) as exc_info:
        assert_no_same_family_judge("nano_banana_3_web", "gemini-4-pro", has_physical_anchor=False)
    assert exc_info.value.exit_code == ExitCode.CIRCUIT_BREAKER

    # Physical anchor or cross-family judge is permitted
    assert_no_same_family_judge("nano_banana_3_web", "gemini-4-pro", has_physical_anchor=True)
    assert_no_same_family_judge("nano_banana_3_web", "qwen2.5-vl", has_physical_anchor=False)


def test_defect_synth_four_domains_monotonic_and_deterministic(tmp_path: Path) -> None:
    """All 4 defect_synth domains are bit-reproducible and strictly monotonic mild < medium < severe."""
    cube = load_model("cube", normalize=True)
    v, f = cube.get_topology_mesh()
    geom_input = {
        "vertices": np.asarray(v, dtype=np.float64),
        "faces": np.asarray(f, dtype=np.int64),
    }

    h, w = 48, 48
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    clean_albedo = np.stack(
        [
            0.55 + 0.15 * np.sin(xx * 0.4),
            0.40 + 0.12 * np.cos(yy * 0.4),
            0.30 + 0.10 * np.sin((xx + yy) * 0.3),
        ],
        axis=-1,
    )
    verts_seq = np.repeat(np.asarray(v, dtype=np.float64)[np.newaxis, :, :], 5, axis=0)

    cases: list[tuple[DefectDomain, str, dict[str, Any]]] = [
        ("geometry", "open_hole", geom_input),
        ("geometry", "non_manifold_fin", geom_input),
        ("pbr_delighting", "directional_shadow", {"albedo": clean_albedo}),
        ("face_texture", "plastic_wax_skin", {"albedo": clean_albedo}),
        ("dynamic_4d", "cloth_penetration", {"verts_seq": verts_seq}),
    ]

    all_records = []
    for domain, defect_type, clean_in in cases:
        r_mild = synthesize_defect_sample(
            clean_in, domain=domain, defect_type=defect_type, severity="mild", seed=42
        )
        r_mild_repeat = synthesize_defect_sample(
            clean_in, domain=domain, defect_type=defect_type, severity="mild", seed=42
        )
        r_med = synthesize_defect_sample(
            clean_in, domain=domain, defect_type=defect_type, severity="medium", seed=42
        )
        r_sev = synthesize_defect_sample(
            clean_in, domain=domain, defect_type=defect_type, severity="severe", seed=42
        )

        # Bit-level deterministic reproducibility
        assert r_mild.record.sha256 == r_mild_repeat.record.sha256
        assert r_mild.record.simhash64 == r_mild_repeat.record.simhash64
        # Strict monotonicity mild < medium < severe
        assert (
            r_mild.record.severity_score < r_med.record.severity_score < r_sev.record.severity_score
        )
        if domain == "geometry":
            assert r_sev.record.annotation_3d is not None
            assert len(r_sev.record.annotation_3d.defect_face_indices) > 0
        all_records.extend([r_mild.record, r_med.record, r_sev.record])

    jsonl_path = tmp_path / "defect_samples.jsonl"
    write_defect_records_jsonl(all_records, jsonl_path)
    lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == len(all_records)


def test_defect_synth_parent_task_id_exemption_and_training_collision_block() -> None:
    """RV-469-04: parent_task_id prevents self-collision on mild defect while blocking training leakage."""
    cube = load_model("cube", normalize=True)
    v, f = cube.get_topology_mesh()
    geom_input = {
        "vertices": np.asarray(v, dtype=np.float64),
        "faces": np.asarray(f, dtype=np.int64),
    }

    # Build a synthetic lock containing the parent GT cube
    base = synthesize_defect_sample(
        geom_input, domain="geometry", defect_type="surface_spike", severity="mild", seed=7
    )
    lock = DecontamLock(
        hamming_threshold=6,
        locked_benchmarks=["recon-bench-v1"],
        entries=[
            DecontamLockEntry(
                benchmark="recon-bench-v1",
                task_id="R01_cube",
                sha256="c" * 64,
                geometry_simhash64=base.record.simhash64,
                hash_space="geometry_3d",
            )
        ],
    )

    # With parent_task_id="R01_cube", mild defect registers cleanly into defect-synth-v1 without self-killing
    res = synthesize_defect_sample(
        geom_input,
        domain="geometry",
        defect_type="surface_spike",
        severity="mild",
        seed=7,
        sample_id="DEF_cube_mild",
        parent_task_id="R01_cube",
        decontam_lock=lock,
        register_in_lock=True,
    )
    assert DEFECT_SYNTH_LOCK_BENCHMARK in lock.locked_benchmarks
    assert any(
        e.task_id == "DEF_cube_mild" and e.parent_task_id == "R01_cube" for e in lock.entries
    )

    # Training corpus ingestion (ignore_task_ids=()) collides with DEF_cube_mild -> ExitCode 60
    with pytest.raises(RewardHackingError) as exc_info:
        assert_no_decontam_collision(
            lock,
            simhash64=res.record.simhash64,
            hash_space="geometry_3d",
            candidate_id="train_sample_leak",
        )
    assert exc_info.value.exit_code == ExitCode.REWARD_HACKING
