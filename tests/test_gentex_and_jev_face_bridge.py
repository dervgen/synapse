"""Tests for SYN-RFC-0076 / PR-EV08A: GenTex-Bench (R6a/R6b/R6c) & Jev NB3 face paired bridge."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from synapse.bench.gen_tex_bench import run_gentex_bench
from synapse.bench.jev_eval_bench import (
    audit_and_reanchor_masked_pair,
    build_face_jev_eval_bundle_from_web_samples,
    compute_binary_auroc,
)
from synapse.bench.web_data_ingest import encode_png_stdlib
from synapse.errors import ContractValidationError, ExitCode, QualityGateError

from scripts.run_gentex_bench import main as gentex_cli

REPO_ROOT = Path(__file__).resolve().parent.parent
GENTEX_RECIPES = REPO_ROOT / "benchmarks" / "face_tex_bench" / "gentex_recipes_v1.yaml"


def test_gentex_bench_r6_three_way_ablation_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """PR-EV08A Done Definition: R6a penalized, R6b protects visible core, R6c gains >= 2dB HF SNR."""
    out_dir = tmp_path / "gentex_out"
    rc = gentex_cli(
        [
            "--mode",
            "fast",
            "--recipes-yaml",
            str(GENTEX_RECIPES),
            "--output-dir",
            str(out_dir),
            "--write-baseline",
            "--json",
        ]
    )
    assert rc == int(ExitCode.OK)
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["failed_assertions"] == []
    assert payload["hf_snr_gain_r6c_vs_r6b_db"] >= 2.0
    assert (out_dir / "gentex_baseline_v1.json").is_file()

    outcomes = {o["recipe_id"]: o for o in payload["outcomes"]}
    assert outcomes["R6a_full_repaint"]["passed_production_gates"] is False
    assert outcomes["R6b_hard_mask_inpaint"]["visible_protect_delta_e00"] <= 1.5
    assert outcomes["R6c_4k_hf_residual"]["passed_production_gates"] is True
    assert (
        outcomes["R6c_4k_hf_residual"]["identity_drift_core_vs_blind"]
        < outcomes["R6a_full_repaint"]["identity_drift_core_vs_blind"]
    )

    # Re-run against written baseline passes non-regression check
    rep2 = run_gentex_bench(
        mode="fast",
        recipes_yaml=GENTEX_RECIPES,
        baseline_path=out_dir / "gentex_baseline_v1.json",
        raise_on_fail=True,
    )
    assert rep2.passed is True


def test_jev_face_nb3_paired_bridge_auroc_and_neg_ev01_firewall(tmp_path: Path) -> None:
    """RV-469-08 & NEG-EV01: paired clean/defect yields valid AUROC; unpaired fails (10); same-family fails (40)."""
    h, w = 48, 48
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    clean_img = np.clip(
        np.stack(
            [
                0.55 + 0.14 * np.sin(xx * 0.8) * np.cos(yy * 0.8),
                0.40 + 0.12 * np.cos(xx * 0.7),
                0.32 + 0.10 * np.sin(yy * 0.7),
            ],
            axis=-1,
        )
        * 255.0,
        0,
        255,
    ).astype(np.uint8)
    # Waxy smoothed defect image (loses high-frequency skin pores)
    defect_img = np.full((h, w, 3), [140, 102, 82], dtype=np.uint8)

    clean_png = tmp_path / "clean_ref.png"
    defect_png = tmp_path / "defect_wax.png"
    clean_png.write_bytes(encode_png_stdlib(clean_img))
    defect_png.write_bytes(encode_png_stdlib(defect_img))

    # 1. Cross-family judge (qwen2.5-vl judging nano_banana_3_web) builds paired bundle cleanly
    bundle = build_face_jev_eval_bundle_from_web_samples(
        [
            {
                "sample_id": "NB3_WAX_01",
                "probe_id": "plastic_wax_skin",
                "clean_ref": clean_png,
                "defect_sample": defect_png,
            }
        ],
        critic_model_id="qwen2.5-vl",
        generator_model="nano_banana_3_web",
        production_eligible=False,
    )
    assert len(bundle.samples) == 2
    assert bundle.production_eligible is False
    labels = [s.probe_labels["plastic_wax_skin"] for s in bundle.samples]
    probs = [s.probe_probs["plastic_wax_skin"] for s in bundle.samples]
    auroc = compute_binary_auroc(labels, probs)
    assert auroc == pytest.approx(1.0)

    # 2. Unpaired single-class input (missing clean_ref) -> ContractValidationError (ExitCode 10)
    with pytest.raises(ContractValidationError) as exc_unpaired:
        build_face_jev_eval_bundle_from_web_samples(
            [{"sample_id": "NB3_BAD", "probe_id": "plastic_wax_skin", "defect_sample": defect_png}],
            critic_model_id="qwen2.5-vl",
            generator_model="nano_banana_3_web",
        )
    assert exc_unpaired.value.exit_code == ExitCode.CONTRACT_ERROR

    # 3. Same-family VLM self-judging (gemini-4-pro judging nano_banana_3_web) -> QualityGateError (ExitCode 40)
    with pytest.raises(QualityGateError) as exc_same:
        build_face_jev_eval_bundle_from_web_samples(
            [
                {
                    "sample_id": "NB3_WAX_01",
                    "probe_id": "plastic_wax_skin",
                    "clean_ref": clean_png,
                    "defect_sample": defect_png,
                }
            ],
            critic_model_id="gemini-4-pro",
            generator_model="nano_banana_3_web",
            has_physical_anchor=False,
        )
    assert exc_same.value.exit_code == ExitCode.CIRCUIT_BREAKER


def test_jev_face_bridge_audits_unmasked_drift_and_reanchors_outside_mask(tmp_path: Path) -> None:
    """NB3-FIX-01: optional Hard-Mask audits unmasked LAB ΔE00 drift and re-anchors outside pixels."""
    h, w = 48, 48
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    clean_img = np.clip(
        np.stack(
            [
                0.55 + 0.12 * np.sin(xx * 0.8) * np.cos(yy * 0.8),
                0.42 + 0.10 * np.cos(xx * 0.7),
                0.34 + 0.08 * np.sin(yy * 0.7),
            ],
            axis=-1,
        )
        * 255.0,
        0,
        255,
    ).astype(np.uint8)

    # Binary mask editing only central 16x16 cheek patch
    mask = np.zeros((h, w, 3), dtype=np.uint8)
    mask[16:32, 16:32] = 255

    # Simulate NB3 global color shift (+18 red outside mask) + localized waxy smoothing inside mask
    defect_img = clean_img.copy().astype(np.int16)
    defect_img[..., 0] = np.clip(defect_img[..., 0] + 18, 0, 255)
    defect_img[16:32, 16:32] = [142, 106, 86]
    defect_u8 = defect_img.astype(np.uint8)

    anchored, drift_de00 = audit_and_reanchor_masked_pair(clean_img, defect_u8, mask, reanchor=True)
    assert drift_de00 > 2.0
    # Unmasked pixels are 100% anchored back to clean_img while masked pixels stay edited
    assert np.allclose(anchored[0, 0], clean_img[0, 0] / 255.0, atol=1e-6)
    assert np.allclose(anchored[20, 20], np.array([142, 106, 86]) / 255.0, atol=1e-6)

    clean_png = tmp_path / "clean.png"
    defect_png = tmp_path / "defect.png"
    mask_png = tmp_path / "mask.png"
    clean_png.write_bytes(encode_png_stdlib(clean_img))
    defect_png.write_bytes(encode_png_stdlib(defect_u8))
    mask_png.write_bytes(encode_png_stdlib(mask))

    bundle = build_face_jev_eval_bundle_from_web_samples(
        [
            {
                "sample_id": "NB3_MASKED_01",
                "probe_id": "plastic_wax_skin",
                "clean_ref": clean_png,
                "defect_sample": defect_png,
                "mask": mask_png,
            }
        ],
        critic_model_id="qwen2.5-vl",
        generator_model="nano_banana_3_web",
        reanchor_unmasked=True,
    )
    defect_sample = next(s for s in bundle.samples if s.sample_id.endswith("_defect"))
    assert defect_sample.unmasked_drift_delta_e00 is not None
    assert defect_sample.unmasked_drift_delta_e00 > 2.0
    assert defect_sample.probe_probs["plastic_wax_skin"] > 0.30


def test_jev_face_bridge_grayscale_2d_mask_prevents_global_color_shift_fp(tmp_path: Path) -> None:
    """P0 + P2 fix: 2D grayscale mask PNG loads cleanly & re-anchoring blocks outside-mask FP."""
    h, w = 48, 48
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    clean_img = np.clip(
        np.stack(
            [
                0.52 + 0.12 * np.sin(xx * 0.8) * np.cos(yy * 0.8),
                0.40 + 0.10 * np.cos(xx * 0.7),
                0.33 + 0.08 * np.sin(yy * 0.7),
            ],
            axis=-1,
        )
        * 255.0,
        0,
        255,
    ).astype(np.uint8)

    # Pure 2D grayscale binary mask (encoded as PNG color_type=0)
    mask_2d = np.zeros((h, w), dtype=np.uint8)
    mask_2d[16:32, 16:32] = 255

    # Simulate ONLY global color drift outside the mask; inside the mask is identical to clean_img!
    shifted_outside = clean_img.copy().astype(np.int16)
    shifted_outside[..., 0] = np.clip(shifted_outside[..., 0] + 24, 0, 255)
    shifted_outside[16:32, 16:32] = clean_img[16:32, 16:32]
    shifted_u8 = shifted_outside.astype(np.uint8)

    clean_png = tmp_path / "clean_2d.png"
    shifted_png = tmp_path / "shifted_only.png"
    mask_png = tmp_path / "mask_gray.png"
    clean_png.write_bytes(encode_png_stdlib(clean_img))
    shifted_png.write_bytes(encode_png_stdlib(shifted_u8))
    mask_png.write_bytes(encode_png_stdlib(mask_2d))

    # With reanchor_unmasked=True + grayscale 2D mask, outside drift is audited AND prob stays clean
    bundle = build_face_jev_eval_bundle_from_web_samples(
        [
            {
                "sample_id": "NB3_GRAY_MASK_01",
                "probe_id": "plastic_wax_skin",
                "clean_ref": clean_png,
                "defect_sample": shifted_png,
                "mask": mask_png,
            }
        ],
        critic_model_id="qwen2.5-vl",
        generator_model="nano_banana_3_web",
        reanchor_unmasked=True,
    )
    clean_s = next(s for s in bundle.samples if s.sample_id.endswith("_clean"))
    defect_s = next(s for s in bundle.samples if s.sample_id.endswith("_defect"))
    assert defect_s.unmasked_drift_delta_e00 is not None
    assert defect_s.unmasked_drift_delta_e00 > 2.5
    assert defect_s.probe_probs["plastic_wax_skin"] == pytest.approx(
        clean_s.probe_probs["plastic_wax_skin"], abs=1e-6
    )
