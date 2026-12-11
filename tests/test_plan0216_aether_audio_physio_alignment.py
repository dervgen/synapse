# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PLAN-0216 PR-216-05 wire alignment & fail-closed tests against aether@0.18.4 (RFC 0134)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from dervgen_serving._adapters.audio_physio import NonverbalAudioSynthAdapter
from dervgen_serving._adapters.base import ServiceWeightsUnavailableError
from dervgen_serving._adapters.embed_registry import get_adapter
from synapse.audio_physio import (
    AETHER_AUTONOMIC_PHYSIO_WIRE_VERSION,
    MAX_RESPIRATION_HZ,
    MAX_TRACK_B_FAIL_CLOSED_DRIFT_MS,
    MIN_RESPIRATION_HZ,
    STANDARD_AUDIO_SAMPLE_RATE_HZ,
    AudioPhysioExtractionConfig,
    extract_audio_physio_track,
    synthesize_deterministic_dsp_probe,
)
from synapse.cli._app import main_synapse
from synapse.errors import QualityGateError


def test_aether_0184_autonomic_physio_wire_alignment() -> None:
    """Extracted frames align with aether@0.18.4 AutonomicPhysioState channels & bounds."""
    assert AETHER_AUTONOMIC_PHYSIO_WIRE_VERSION == "0.18.4"
    assert STANDARD_AUDIO_SAMPLE_RATE_HZ == 48000
    assert MIN_RESPIRATION_HZ == 0.15
    assert MAX_RESPIRATION_HZ == 2.50
    assert MAX_TRACK_B_FAIL_CLOSED_DRIFT_MS == 25.0

    wav, _, _ = synthesize_deterministic_dsp_probe("pant_fast", duration_sec=2.0, breath_hz=1.8)
    track = extract_audio_physio_track(
        wav,
        sample_rate_hz=STANDARD_AUDIO_SAMPLE_RATE_HZ,
        config=AudioPhysioExtractionConfig(output_fps=60.0),
    )
    assert track.clock.clock_locked is True
    assert track.clock.sample_rate_hz == 48000
    assert len(track.frames) >= 100
    sample_frame = track.frames[0]
    assert 0.0 <= sample_frame.smooth_muscle_contraction <= 1.0
    assert 0.0 <= sample_frame.vascular_tumescence <= 1.0


def test_neg_216_03_clock_unlocked_fails_closed() -> None:
    """NEG-216-03: Unlocked AudioSampleClock must fail-closed with QualityGateError."""
    wav = np.zeros(48000, dtype=np.float32)
    with pytest.raises(QualityGateError):
        extract_audio_physio_track(
            wav,
            sample_rate_hz=48000,
            config=AudioPhysioExtractionConfig(clock_locked=False, require_clock_lock=True),
        )


def test_neg_216_05_nonverbal_audio_synth_missing_weights_exit_30(tmp_path: Path) -> None:
    """NEG-216-05: nonverbal_audio_synth must fail-closed with Exit 30 when weights missing."""
    adapter = get_adapter("nonverbal_audio_synth", cas_dir=tmp_path, allow_mock=False)
    assert isinstance(adapter, NonverbalAudioSynthAdapter)
    with pytest.raises(ServiceWeightsUnavailableError):
        adapter.infer({"tags": ["pant", "gasp"]}, {"commercial_only": True})

    rc = main_synapse(
        [
            "--json",
            "audio-physio",
            "synth",
            "--tags",
            "pant,gasp",
        ]
    )
    assert int(rc) == 30
