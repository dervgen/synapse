# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for SYN-RFC-0083 3-layer cosmetics vs. bare-skin decoupling (NEG-AV83-05)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from synapse.errors import ContractValidationError, ExitCode
from synapse.recon.gravity_dermal import (
    MAX_BARE_SKIN_FALSE_MAKEUP_PCT,
    MIN_MAKEUP_RECON_PSNR_DB,
    MakeupDecoupleConfig,
    decouple_makeup_layers,
    synthesize_face_makeup_probe,
)


@pytest.mark.parametrize("fitzpatrick", [1, 2, 3, 4, 5, 6])
def test_neg_av83_05_bare_skin_fairness_across_fitzpatrick_1_to_6(fitzpatrick: int) -> None:
    """NEG-AV83-05: bare skin across Fitzpatrick I-VI has < 3% false makeup & PSNR >= 34 dB."""
    img, lip_m, eye_m, fnd_m, ref_m = synthesize_face_makeup_probe(
        fitzpatrick, apply_makeup=False, size=64, seed=42
    )
    cfg = MakeupDecoupleConfig(character_id=f"bare_fp{fitzpatrick}", fitzpatrick_type=fitzpatrick)
    pack = decouple_makeup_layers(
        img,
        lip_mask=lip_m,
        eye_mask=eye_m,
        foundation_mask=fnd_m,
        bare_ref_mask=ref_m,
        config=cfg,
        expect_bare_skin=True,
        raise_on_quality_fail=True,
    )
    assert pack.passed is True
    assert pack.recon_psnr_db >= MIN_MAKEUP_RECON_PSNR_DB
    assert pack.total_makeup_coverage_pct < MAX_BARE_SKIN_FALSE_MAKEUP_PCT


@pytest.mark.parametrize("fitzpatrick", [1, 3, 6])
def test_neg_av83_05_makeup_separation_and_conservation(fitzpatrick: int, tmp_path: Path) -> None:
    """Makeup probe extracts all 3 layers cleanly and composites back at PSNR >= 34 dB."""
    img, lip_m, eye_m, fnd_m, ref_m = synthesize_face_makeup_probe(
        fitzpatrick, apply_makeup=True, size=64, seed=99
    )
    cfg = MakeupDecoupleConfig(character_id=f"makeup_fp{fitzpatrick}", fitzpatrick_type=fitzpatrick)
    pack = decouple_makeup_layers(
        img,
        lip_mask=lip_m,
        eye_mask=eye_m,
        foundation_mask=fnd_m,
        bare_ref_mask=ref_m,
        config=cfg,
        expect_bare_skin=False,
        raise_on_quality_fail=True,
    )
    assert pack.passed is True
    assert pack.recon_psnr_db >= MIN_MAKEUP_RECON_PSNR_DB
    by_name = {layer.layer_name: layer for layer in pack.layers}
    assert by_name["lipstick"].coverage_pct > 1.0
    assert by_name["eye_makeup"].coverage_pct > 0.5
    assert by_name["foundation"].coverage_pct > 5.0
    assert pack.bare_pore_normal.shape == (64, 64, 3)
    assert pack.bare_hemoglobin_map.shape == (64, 64)
    assert pack.dermal_imprint_seed_mask.shape == (64, 64)

    out_npz = pack.save_npz(tmp_path / f"makeup_fp{fitzpatrick}.npz")
    assert out_npz.is_file()


def test_empty_bare_ref_mask_raises_contract_error() -> None:
    """Empty bare_ref_mask fails closed with ContractValidationError (Exit 10)."""
    img, lip_m, eye_m, fnd_m, ref_m = synthesize_face_makeup_probe(3, apply_makeup=False, size=32)
    empty_ref = np.zeros_like(ref_m, dtype=np.bool_)
    with pytest.raises(ContractValidationError) as exc_info:
        decouple_makeup_layers(
            img,
            lip_mask=lip_m,
            eye_mask=eye_m,
            foundation_mask=fnd_m,
            bare_ref_mask=empty_ref,
        )
    assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR
