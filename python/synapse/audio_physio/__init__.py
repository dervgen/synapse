# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Tier 2 paralinguistic audio & Audio-to-Physio package (SYN-RFC-0083)."""

from __future__ import annotations

from synapse.audio_physio.contracts import (
    AETHER_AUTONOMIC_PHYSIO_WIRE_VERSION,
    MAX_BREATH_ZERO_CROSSING_ERR_MS,
    MAX_CLOCK_DRIFT_MS,
    MAX_RESPIRATION_HZ,
    MAX_TRACK_B_FAIL_CLOSED_DRIFT_MS,
    MIN_RESPIRATION_HZ,
    MIN_VOICING_SEPARABILITY_AUC,
    PARALINGUISTIC_TAGS,
    PHYSIO_TRACK_SCHEMA_VERSION,
    STANDARD_AUDIO_SAMPLE_RATE_HZ,
    AudioClockSpec,
    AudioPhysioExtractionConfig,
    AudioPhysioVerificationReport,
    AutonomicPhysioFrame,
    AutonomicPhysioTrack,
    NonverbalTagEvent,
    ParalinguisticTag,
)
from synapse.audio_physio.extractor import (
    compute_roc_auc,
    extract_audio_physio_track,
    load_wav_mono,
    resample_to_target_rate,
    save_wav_mono,
    synthesize_deterministic_dsp_probe,
    verify_audio_physio_track,
)

__all__ = [
    "AETHER_AUTONOMIC_PHYSIO_WIRE_VERSION",
    "MAX_BREATH_ZERO_CROSSING_ERR_MS",
    "MAX_CLOCK_DRIFT_MS",
    "MAX_RESPIRATION_HZ",
    "MAX_TRACK_B_FAIL_CLOSED_DRIFT_MS",
    "MIN_RESPIRATION_HZ",
    "MIN_VOICING_SEPARABILITY_AUC",
    "PARALINGUISTIC_TAGS",
    "PHYSIO_TRACK_SCHEMA_VERSION",
    "STANDARD_AUDIO_SAMPLE_RATE_HZ",
    "AudioClockSpec",
    "AudioPhysioExtractionConfig",
    "AudioPhysioVerificationReport",
    "AutonomicPhysioFrame",
    "AutonomicPhysioTrack",
    "NonverbalTagEvent",
    "ParalinguisticTag",
    "compute_roc_auc",
    "extract_audio_physio_track",
    "load_wav_mono",
    "resample_to_target_rate",
    "save_wav_mono",
    "synthesize_deterministic_dsp_probe",
    "verify_audio_physio_track",
]
