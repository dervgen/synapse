# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for SYN-RFC-0083 Tier 2 synapse.audio_physio (NEG-AV83-01 & NEG-AV83-02)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from synapse.audio_physio import (
    MAX_BREATH_ZERO_CROSSING_ERR_MS,
    MIN_VOICING_SEPARABILITY_AUC,
    STANDARD_AUDIO_SAMPLE_RATE_HZ,
    AudioPhysioExtractionConfig,
    AutonomicPhysioTrack,
    extract_audio_physio_track,
    load_wav_mono,
    resample_to_target_rate,
    save_wav_mono,
    synthesize_deterministic_dsp_probe,
    verify_audio_physio_track,
)
from synapse.errors import AssetNotFoundError, ContractValidationError, ExitCode, QualityGateError


def test_resample_rational_time_and_wav_roundtrip(tmp_path: Path) -> None:
    """Non-48kHz audio resamples cleanly with exact RationalTime ratio and WAV I/O works."""
    wav_24k, _, _ = synthesize_deterministic_dsp_probe(
        "breath_slow", duration_sec=2.0, breath_hz=0.5, sample_rate_hz=24000, seed=7
    )
    wav_path = save_wav_mono(tmp_path / "probe_24k.wav", wav_24k, sample_rate_hz=24000)
    loaded, sr = load_wav_mono(wav_path)
    assert sr == 24000
    assert loaded.shape == wav_24k.shape

    resamp, r_num, r_den = resample_to_target_rate(loaded, src_sr=sr, dst_sr=48000)
    assert (r_num, r_den) == (2, 1)
    assert resamp.size == loaded.size * 2
    assert np.all(np.isfinite(resamp))


def test_missing_wav_raises_exit_20(tmp_path: Path) -> None:
    """Missing WAV file fails closed with AssetNotFoundError (Exit 20)."""
    with pytest.raises(AssetNotFoundError) as exc_info:
        load_wav_mono(tmp_path / "does_not_exist.wav")
    assert exc_info.value.exit_code == ExitCode.RESOURCE_MISSING


def test_neg_av83_01_high_rate_panting_zero_crossing_and_clock_lock() -> None:
    """NEG-AV83-01: 0.25..2.5 Hz breath/pant phase error <= 12 ms; unlocked clock fails Exit 40."""
    for rate_hz in (0.4, 1.2, 2.2):
        wav, gt_zc, _ = synthesize_deterministic_dsp_probe(
            "pant_fast" if rate_hz >= 1.0 else "breath_slow",
            duration_sec=5.0,
            breath_hz=rate_hz,
            seed=101,
        )
        track = extract_audio_physio_track(wav, STANDARD_AUDIO_SAMPLE_RATE_HZ)
        assert track.clock.clock_locked is True
        assert track.clock.sync_drift_ms <= 0.1
        report = verify_audio_physio_track(track, gt_zero_crossings_sec=gt_zc, raise_on_fail=True)
        assert report.passed is True
        assert report.breath_zero_crossing_err_ms is not None
        assert report.breath_zero_crossing_err_ms <= MAX_BREATH_ZERO_CROSSING_ERR_MS

    # Negative test: unlocked AudioSampleClock must raise QualityGateError (Exit 40)
    wav, _, _ = synthesize_deterministic_dsp_probe("breath_slow", duration_sec=2.0, seed=5)
    with pytest.raises(QualityGateError) as exc_info:
        extract_audio_physio_track(
            wav,
            STANDARD_AUDIO_SAMPLE_RATE_HZ,
            AudioPhysioExtractionConfig(clock_locked=False, require_clock_lock=True),
        )
    assert exc_info.value.exit_code == ExitCode.CIRCUIT_BREAKER


def test_neg_av83_02_breathy_vs_voiced_separability_auc_and_constant_rejection() -> None:
    """NEG-AV83-02: breathy unvoiced vs voiced sigh/groan AUC >= 0.92; constant output rejected."""
    wav, gt_zc, gt_voiced = synthesize_deterministic_dsp_probe(
        "mixed_breath_vocal", duration_sec=6.0, breath_hz=0.5, f0_hz=175.0, seed=23
    )
    track = extract_audio_physio_track(wav, STANDARD_AUDIO_SAMPLE_RATE_HZ)
    report = verify_audio_physio_track(
        track,
        gt_zero_crossings_sec=gt_zc,
        gt_voiced_mask=gt_voiced,
        raise_on_fail=True,
    )
    assert report.passed is True
    assert report.voicing_separability_auc is not None
    assert report.voicing_separability_auc >= MIN_VOICING_SEPARABILITY_AUC

    # Negative test: degenerate constant vocal_effort must fail NEG-AV83-02 with Exit 40
    bad_frames = [f.model_copy(update={"vocal_effort": 0.5}) for f in track.frames]
    bad_track = track.model_copy(update={"frames": bad_frames})
    with pytest.raises(QualityGateError) as exc_info:
        verify_audio_physio_track(bad_track, gt_voiced_mask=gt_voiced, raise_on_fail=True)
    assert exc_info.value.exit_code == ExitCode.CIRCUIT_BREAKER


def test_track_json_and_pickle_free_npz_roundtrip(tmp_path: Path) -> None:
    """AutonomicPhysioTrack round-trips losslessly via JSON and pickle-free NPZ."""
    wav, _, _ = synthesize_deterministic_dsp_probe("voiced_sigh", duration_sec=2.0, seed=9)
    track = extract_audio_physio_track(
        wav, STANDARD_AUDIO_SAMPLE_RATE_HZ, AudioPhysioExtractionConfig(character_id="hero_01")
    )
    jpath = track.save_json(tmp_path / "track.json")
    loaded_j = AutonomicPhysioTrack.load_json(jpath)
    assert loaded_j.character_id == "hero_01"
    assert len(loaded_j.frames) == len(track.frames)

    npath = track.save_npz(tmp_path / "track.npz")
    loaded_n = AutonomicPhysioTrack.load_npz(npath)
    assert len(loaded_n.frames) == len(track.frames)
    assert loaded_n.clock.sample_rate_hz == STANDARD_AUDIO_SAMPLE_RATE_HZ


def test_invalid_nonfinite_waveform_raises_contract_error() -> None:
    """Non-finite waveform samples fail closed with ContractValidationError (Exit 10)."""
    bad = np.array([0.0, float("nan"), 0.1], dtype=np.float32)
    with pytest.raises(ContractValidationError) as exc_info:
        extract_audio_physio_track(bad, STANDARD_AUDIO_SAMPLE_RATE_HZ)
    assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR
