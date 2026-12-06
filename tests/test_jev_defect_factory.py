"""Unit & negative tests for RFC 0106 PR-160-09 8-Engine Jev-3D-Defect-Corpus Factory."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from synapse.errors import ContractValidationError
from synapse.training.jev_defect_factory import (
    COMMERCIAL_RECON_MODEL_IDS,
    ENGINE_TARGET_RATIOS,
    JevCorpusCompileConfig,
    JevDefectSample,
    apply_macro_visibility_gate,
    apply_single_view_backface_mask,
    assert_zero_numeric_shortcut_prompt,
    compile_jev_defect_corpus,
    generate_ladder_preference_pairs,
    is_commercial_recon_model,
    sample_from_ui_causal_group,
)
from synapse.training.quad_corpus_ingestor import iter_tar_zst_members
from synapse.training.ui_causal_distillation import (
    SCHEMA_VERSION_V3,
    CausalRationaleRecord,
    UiCausalGroupRecord,
)

_TINY_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


def _write_lock(path: Path) -> Path:
    lock = {
        "schema_version": "decontam_simhash_lock_v1",
        "hamming_threshold": 6,
        "locked_benchmarks": ["quadflow-bench", "e2e-recon-rig", "repair-bench", "agent-bench"],
        "entries": [
            {
                "benchmark": "repair-bench",
                "task_id": "R01_chair",
                "sha256": "11" * 32,
                "geometry_simhash64": "0x0000000000000000",
            }
        ],
    }
    path.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    return path


def test_engine_ratios_and_commercial_model_gate_neg_106_04() -> None:
    assert sum(ENGINE_TARGET_RATIOS.values()) == pytest.approx(1.0)
    assert (
        frozenset({"instantmesh", "triposg", "trellis", "trellis2"}) == COMMERCIAL_RECON_MODEL_IDS
    )
    for ok_model in ("instantmesh", "triposg", "trellis", "trellis2"):
        assert is_commercial_recon_model(ok_model)
    for nc_model in ("dust3r_sam2", "hunyuan3d", "composable_human", "unknown_model"):
        assert not is_commercial_recon_model(nc_model)


def test_single_view_backface_mask_and_macro_16px_gate_and_neg_106_05() -> None:
    masked = apply_single_view_backface_mask(
        {"anatomical_distortion": 0.92, "mesh_crumple": 0.78, "plastic_shading": 0.61},
        is_single_view=True,
        is_backface_region=True,
    )
    assert masked["anatomical_distortion"] == 0.0
    assert masked["mesh_crumple"] == 0.78
    assert masked["plastic_shading"] == 0.61

    tiny_global = JevDefectSample(
        sample_id="tiny_01",
        canonical_asset_id="asset_tiny",
        engine="E5",
        spdx_license="CC0-1.0",
        geometry_simhash64="0xffffffffffffffff",
        prompt_text="Does this 3D render show surface crumpling?",
        probe_severities={"mesh_crumple": 0.85},
        view_scope="global",
        projected_defect_px=11.5,
    )
    gated = apply_macro_visibility_gate(tiny_global)
    assert gated.probe_severities["mesh_crumple"] == 0.0

    # NEG-106-05: Oracle 3D numeric metrics must never leak into VLM prompts.
    with pytest.raises(ContractValidationError, match="NEG-106-05"):
        assert_zero_numeric_shortcut_prompt(
            "The mesh has hd95=0.042 and quad_score=0.51; is it bad?"
        )


def test_e2_five_level_ladder_generates_ten_strict_preference_pairs() -> None:
    samples = [
        JevDefectSample(
            sample_id=f"arm_lvl_{lvl}",
            canonical_asset_id="arm_01",
            engine="E2",
            spdx_license="MIT",
            geometry_simhash64="0xf0f0f0f0f0f0f0f0",
            prompt_text="Evaluate the quad topology flow on this render.",
            probe_severities={"quad_pinch_or_bowtie": 0.2 * lvl},
            ladder_level=lvl,
        )
        for lvl in range(5)
    ]
    pairs = generate_ladder_preference_pairs(samples)
    assert len(pairs) == 10  # C(5, 2) == 10
    for p in pairs:
        assert p.worse_level > p.better_level
        assert p.severity_margin > 0.0


def test_e8_ui_causal_group_enforces_fidelity_and_provenance_neg_106_06() -> None:
    good_group = UiCausalGroupRecord(
        group_id="grp_ok",
        schema_version=SCHEMA_VERSION_V3,
        mcp_calls=({"tool": "mesh_bevel", "args": {"offset": 0.02}},),
        causal_rationale=CausalRationaleRecord(
            causal_trigger="visual_defect_fix",
            purpose="Remove sharp corner pinch after bevel",
            provenance="user_explicit",
            confidence=1.0,
        ),
        capture_fidelity="gpu",
    )
    s = sample_from_ui_causal_group(
        good_group,
        canonical_asset_id="chair_01",
        spdx_license="CC0-1.0",
        geometry_simhash64="0xaaaa5555aaaa5555",
        probe_severities={"quad_pinch_or_bowtie": 0.72},
        view_payloads={"macro": _TINY_PNG},
    )
    assert s.engine == "E8"
    assert s.capture_fidelity == "gpu"

    preview_group = UiCausalGroupRecord(
        group_id="grp_preview",
        schema_version=SCHEMA_VERSION_V3,
        mcp_calls=(),
        causal_rationale=good_group.causal_rationale,
        capture_fidelity="preview",
    )
    with pytest.raises(ContractValidationError, match="NEG-106-06"):
        sample_from_ui_causal_group(
            preview_group,
            canonical_asset_id="chair_01",
            spdx_license="CC0-1.0",
            geometry_simhash64="0xaaaa5555aaaa5555",
            probe_severities={"plastic_shading": 0.9},
            view_payloads={"macro": _TINY_PNG},
        )


def test_compile_8_engine_corpus_gates_splits_and_tar_zst_roundtrip(tmp_path: Path) -> None:
    lock_path = _write_lock(tmp_path / "decontam_simhash.lock.json")

    samples: list[JevDefectSample] = [
        # Valid E1 commercial model (trellis2)
        JevDefectSample(
            sample_id="e1_ok",
            canonical_asset_id="asset_01",
            engine="E1",
            source_recon_model_id="trellis2",
            spdx_license="MIT",
            geometry_simhash64="0xffffffff0000ffff",
            prompt_text="Inspect this multi-view 3D reconstruction for floating debris.",
            probe_severities={"floating_debris": 0.8},
            view_payloads={"global_4view": _TINY_PNG},
        ),
        # NEG-106-04: Non-commercial recon model dust3r_sam2 quarantined from Tier-C
        JevDefectSample(
            sample_id="e1_nc_dust3r",
            canonical_asset_id="asset_nc",
            engine="E1",
            source_recon_model_id="dust3r_sam2",
            spdx_license="CC0-1.0",
            geometry_simhash64="0x123456789abcdef0",
            prompt_text="Inspect this render.",
            probe_severities={"mesh_crumple": 0.6},
            view_payloads={"global_4view": _TINY_PNG},
        ),
        # NEG-106-04: Non-commercial recon model hunyuan3d quarantined from Tier-C
        JevDefectSample(
            sample_id="e1_nc_hunyuan",
            canonical_asset_id="asset_hy",
            engine="E1",
            source_recon_model_id="hunyuan3d",
            spdx_license="CC0-1.0",
            geometry_simhash64="0xfedcba9876543210",
            prompt_text="Inspect this render.",
            probe_severities={"plastic_shading": 0.7},
            view_payloads={"global_4view": _TINY_PNG},
        ),
        # NEG-106-06: E8 with preview fidelity rejected
        JevDefectSample(
            sample_id="e8_preview_bad",
            canonical_asset_id="asset_02",
            engine="E8",
            spdx_license="Apache-2.0",
            geometry_simhash64="0x9999999999999999",
            prompt_text="Inspect this viewport capture.",
            probe_severities={"texture_stretch": 0.8},
            capture_fidelity="preview",
            provenance="user_explicit",
            purpose="Fix stretched UVs",
            view_payloads={"macro": _TINY_PNG},
        ),
        # INV-098-12: E7 unverified VLM back-translation rejected
        JevDefectSample(
            sample_id="e7_unverified",
            canonical_asset_id="asset_03",
            engine="E7",
            spdx_license="CC-BY-4.0",
            geometry_simhash64="0x7777777777777777",
            prompt_text="Inspect this render.",
            probe_severities={"seam_tearing": 0.5},
            provenance="vlm_backtranslated_unverified",
            purpose="Auto guessed",
            view_payloads={"global_4view": _TINY_PNG},
        ),
        # NEG-106-03: SimHash collision with lock (Hamming = 4 < 6) quarantined
        JevDefectSample(
            sample_id="e3_collide",
            canonical_asset_id="asset_leak",
            engine="E3",
            spdx_license="CC0-1.0",
            geometry_simhash64="0x000000000000000f",
            prompt_text="Inspect quad wireframe overlay.",
            probe_severities={"quad_spiral_loop": 0.9},
            view_payloads={"wireframe": _TINY_PNG},
        ),
    ]
    # Add 10 clean distinct assets across E2/E4/E8 to populate splits and verify mutual exclusion.
    for idx in range(10):
        samples.append(
            JevDefectSample(
                sample_id=f"e4_hdri_{idx}",
                canonical_asset_id=f"clean_asset_{idx}",
                engine="E4",
                spdx_license="CC0-1.0",
                geometry_simhash64=f"0x{(0xABCD123456780000 + idx * 0x1111):016x}",
                prompt_text="Check for plastic shading under studio HDRI lighting.",
                probe_severities={
                    "plastic_shading": 0.99
                },  # E4 must zero counterfactual negatives!
                hdri_preset=f"polyhaven_studio_{idx}",
                is_counterfactual_negative=True,
                view_payloads={"pbr": _TINY_PNG},
            )
        )

    res = compile_jev_defect_corpus(
        samples,
        JevCorpusCompileConfig(
            output_dir=tmp_path / "jev_out",
            decontam_lock_path=lock_path,
            target_tier="Tier-C",
            target_shard_bytes=2048,
            allow_small_test_shards=True,
        ),
    )

    assert res.quarantined_tier_r_count == 2  # dust3r_sam2 + hunyuan3d
    assert res.rejected_fidelity_count == 1  # e8_preview_bad
    assert res.rejected_provenance_count == 1  # e7_unverified
    assert res.quarantined_decontam_count == 1  # e3_collide
    assert sum(res.split_counts.values()) == 11  # e1_ok + 10 E4 samples

    # Zero asset overlap across train / val_calib / test_blind!
    assert res.split_asset_ids["train"].isdisjoint(res.split_asset_ids["val_calib"])
    assert res.split_asset_ids["train"].isdisjoint(res.split_asset_ids["test_blind"])
    assert res.split_asset_ids["val_calib"].isdisjoint(res.split_asset_ids["test_blind"])

    # Verify real .tar.zst shards and E4 counterfactual negative zeroing.
    total_json = 0
    for shards in res.shard_paths.values():
        for sp in shards:
            assert sp.read_bytes()[:4] == b"\x28\xb5\x2f\xfd"
            for name, payload in iter_tar_zst_members(sp):
                if name.endswith(".json"):
                    total_json += 1
                    rec = json.loads(payload.decode("utf-8"))
                    if rec["engine"] == "E4":
                        assert rec["probe_severities"]["plastic_shading"] == 0.0
    assert total_json == 11
