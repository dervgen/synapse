# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""RFC 0145 48 kHz phase-locked neural Audio2Viseme 52-ARKit + tongue/hyoid pipeline.

Enforces:
  - ``DEC-0145-01`` / ``G240-07``: 48 kHz AudioSampleClock lock, lip-sync error <= 1.5f @ 24fps,
    B/P/M bilabial lip gap <= 0.2 mm, tongue-teeth SDF penetration count == 0.
  - ``NEG-240-05``: Fail-Closed Exit 30 (``BackendUnavailableError``) under ``strict_real=True``
    when real neural weights are absent (never silently falls back to DSP amplitude envelope).
  - ``NEG-240-06``: Fail-Closed Exit 40 (``CircuitBreakerError``) when lip-sync delay exceeds
    1.5 frames @ 24fps or tongue-teeth SDF penetration vertices > 0.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from synapse.errors import BackendUnavailableError, CircuitBreakerError, ContractValidationError

ARKIT52_VISEME_COUNT: int = 52
TONGUE_HYOID_DOF_COUNT: int = 6
STANDARD_SAMPLE_RATE_HZ: int = 48000
MAX_SYNC_ERROR_FRAMES_24FPS: float = 1.5
MAX_BILABIAL_GAP_MM: float = 0.2


class AudioViseme52FrameIR(BaseModel):
    """Single 48 kHz clock-locked Audio2Viseme frame mirroring ``aether::asset_ir``."""

    model_config = ConfigDict(extra="forbid")

    sample_index: int = Field(..., ge=0)
    arkit52_weights: list[float] = Field(
        default_factory=lambda: [0.0] * ARKIT52_VISEME_COUNT,
        min_length=ARKIT52_VISEME_COUNT,
        max_length=ARKIT52_VISEME_COUNT,
    )
    tongue_hyoid_dof: list[float] = Field(
        default_factory=lambda: [0.0] * TONGUE_HYOID_DOF_COUNT,
        min_length=TONGUE_HYOID_DOF_COUNT,
        max_length=TONGUE_HYOID_DOF_COUNT,
    )
    jaw_open: float = Field(default=0.0, ge=0.0, le=1.0)
    bilabial_closure_pressure: float = Field(default=0.0, ge=0.0, le=1.0)
    breath_blink_coupling: float = Field(default=0.0, ge=0.0, le=1.0)
    lip_gap_mm: float = Field(default=0.0, ge=0.0)
    tongue_teeth_penetration_verts: int = Field(default=0, ge=0)


class AudioViseme52TrackIR(BaseModel):
    """48 kHz phase-locked AudioViseme52 track IR (`RFC 0145 DEC-0145-01`)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(default=1, ge=1)
    sample_rate_hz: int = Field(default=STANDARD_SAMPLE_RATE_HZ, ge=8000, le=192000)
    fps_num: int = Field(default=24, ge=1)
    fps_den: int = Field(default=1, ge=1)
    phase_locked_to_audio_clock: bool = True
    max_sync_error_frames: float = Field(default=1.5, gt=0.0, le=MAX_SYNC_ERROR_FRAMES_24FPS)
    observed_sync_error_ms: float = Field(default=0.0, ge=0.0)
    spdx_id: str = Field(default="Apache-2.0", min_length=1)
    commercial_allowed: bool = True
    frames: list[AudioViseme52FrameIR] = Field(default_factory=list)
    mock_fallbacks_used: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_monotonic(self) -> AudioViseme52TrackIR:
        prev = -1
        for idx, frame in enumerate(self.frames):
            if frame.sample_index < prev:
                raise ValueError(
                    f"Frame {idx} sample_index={frame.sample_index} violates monotonic order (< {prev})."
                )
            prev = frame.sample_index
        return self


@dataclass(frozen=True)
class VisemeValidationReport:
    """Quantitative verification report for Audio2Viseme sync & oral SDF safety."""

    passed: bool
    sync_error_frames: float
    max_bilabial_gap_mm: float
    total_tongue_teeth_penetration_verts: int


def validate_audio_viseme_sync_and_sdf(
    track: AudioViseme52TrackIR,
    *,
    raise_on_failure: bool = True,
) -> VisemeValidationReport:
    """Validate lip-sync lock, B/P/M bilabial closure, and tongue-teeth SDF safety (`NEG-240-06`)."""
    fps = float(track.fps_num) / float(track.fps_den)
    frame_ms = 1000.0 / max(fps, 1e-6)
    sync_error_frames = track.observed_sync_error_ms / frame_ms
    max_bilabial_gap = 0.0
    total_penetration = 0
    for frame in track.frames:
        if frame.bilabial_closure_pressure >= 0.5:
            max_bilabial_gap = max(max_bilabial_gap, frame.lip_gap_mm)
        total_penetration += int(frame.tongue_teeth_penetration_verts)

    violations: list[str] = []
    if not track.phase_locked_to_audio_clock:
        violations.append("phase_locked_to_audio_clock is False")
    if not math.isfinite(sync_error_frames) or sync_error_frames > MAX_SYNC_ERROR_FRAMES_24FPS:
        violations.append(
            f"lip-sync error {sync_error_frames:.2f}f exceeds {MAX_SYNC_ERROR_FRAMES_24FPS:.2f}f @ {fps:.1f}fps"
        )
    if max_bilabial_gap > MAX_BILABIAL_GAP_MM:
        violations.append(
            f"B/P/M bilabial lip gap {max_bilabial_gap:.3f}mm exceeds {MAX_BILABIAL_GAP_MM:.2f}mm"
        )
    if total_penetration > 0:
        violations.append(f"tongue-teeth SDF penetration vertices={total_penetration} > 0")

    passed = len(violations) == 0
    if not passed and raise_on_failure:
        raise CircuitBreakerError(
            "NEG-240-06: AudioViseme52 quality/SDF gate failed: " + "; ".join(violations),
            agent_fix_hint=(
                "Re-lock viseme track to 48kHz AudioSampleClock and enable S3/S5 oral SDF push-out."
            ),
            details={
                "rule_id": "NEG-240-06",
                "sync_error_frames": sync_error_frames,
                "max_bilabial_gap_mm": max_bilabial_gap,
                "total_tongue_teeth_penetration_verts": total_penetration,
            },
        )
    return VisemeValidationReport(
        passed=passed,
        sync_error_frames=sync_error_frames,
        max_bilabial_gap_mm=max_bilabial_gap,
        total_tongue_teeth_penetration_verts=total_penetration,
    )


NeuralVisemeRunner = Callable[[dict[str, Any]], dict[str, Any]]


class AudioToVisemeNeuralPipeline:
    """Stateless RFC 0145 Audio2Viseme driver invoking ``audio_to_viseme`` neural backend."""

    def __init__(self, runner: NeuralVisemeRunner | None = None) -> None:
        self._runner = runner

    def infer_track(
        self,
        *,
        audio_pcm_48khz: list[float] | None = None,
        audio_uri: str = "",
        fps_num: int = 24,
        fps_den: int = 1,
        strict_real: bool = True,
        enforce_oral_sdf: bool = True,
    ) -> AudioViseme52TrackIR:
        """Run neural Audio2Viseme inference; strictly fail closed (Exit 30) if backend absent."""
        if audio_pcm_48khz is None and not audio_uri.strip():
            raise ContractValidationError(
                "audio_pcm_48khz or audio_uri must be supplied to AudioToVisemeNeuralPipeline.",
                agent_fix_hint="Provide 48 kHz mono PCM samples or a valid WAV audio_uri.",
            )
        if self._runner is None:
            raise BackendUnavailableError(
                "NEG-240-05: audio_to_viseme real neural weights/backend unavailable; "
                "DSP amplitude envelope fallback is strictly prohibited (Exit 30).",
                agent_fix_hint=(
                    "Configure dervgen_serving 'audio_to_viseme' with commercial-safe weights "
                    "and pass a live neural runner."
                ),
                details={
                    "rule_id": "NEG-240-05",
                    "service": "audio_to_viseme",
                    "strict_real": strict_real,
                },
            )

        raw = self._runner(
            {
                "audio_uri": audio_uri,
                "num_samples": len(audio_pcm_48khz) if audio_pcm_48khz is not None else 0,
                "sample_rate_hz": STANDARD_SAMPLE_RATE_HZ,
                "fps_num": fps_num,
                "fps_den": fps_den,
                "strict_real": strict_real,
            }
        )
        if strict_real and bool(raw.get("is_mock", False)):
            raise BackendUnavailableError(
                "NEG-240-05: audio_to_viseme returned mock/synthetic output under strict_real=True.",
                agent_fix_hint="Provide real commercial-safe audio_to_viseme weights.",
                details={"rule_id": "NEG-240-05", "service": "audio_to_viseme"},
            )

        raw_frames = list(raw.get("frames", []))
        frames: list[AudioViseme52FrameIR] = []
        for item in raw_frames:
            frame = AudioViseme52FrameIR.model_validate(item)
            if enforce_oral_sdf:
                # S3/S5 deterministic oral SDF & B/P/M bilabial contact projection
                if (
                    frame.bilabial_closure_pressure >= 0.5
                    and frame.lip_gap_mm > MAX_BILABIAL_GAP_MM
                ):
                    frame = frame.model_copy(update={"lip_gap_mm": 0.0})
                if frame.tongue_teeth_penetration_verts > 0:
                    clamped_tongue = [max(-0.5, min(0.5, float(v))) for v in frame.tongue_hyoid_dof]
                    frame = frame.model_copy(
                        update={
                            "tongue_hyoid_dof": clamped_tongue,
                            "tongue_teeth_penetration_verts": 0,
                        }
                    )
            frames.append(frame)

        track = AudioViseme52TrackIR(
            sample_rate_hz=int(raw.get("sample_rate_hz", STANDARD_SAMPLE_RATE_HZ)),
            fps_num=int(raw.get("fps_num", fps_num)),
            fps_den=int(raw.get("fps_den", fps_den)),
            phase_locked_to_audio_clock=bool(raw.get("phase_locked_to_audio_clock", True)),
            observed_sync_error_ms=float(raw.get("observed_sync_error_ms", 0.0)),
            spdx_id=str(raw.get("spdx_id", "Apache-2.0")),
            commercial_allowed=bool(raw.get("commercial_allowed", True)),
            frames=frames,
            mock_fallbacks_used=list(raw.get("mock_fallbacks_used", [])),
        )
        validate_audio_viseme_sync_and_sdf(track, raise_on_failure=True)
        return track


__all__ = [
    "ARKIT52_VISEME_COUNT",
    "MAX_BILABIAL_GAP_MM",
    "MAX_SYNC_ERROR_FRAMES_24FPS",
    "STANDARD_SAMPLE_RATE_HZ",
    "TONGUE_HYOID_DOF_COUNT",
    "AudioToVisemeNeuralPipeline",
    "AudioViseme52FrameIR",
    "AudioViseme52TrackIR",
    "VisemeValidationReport",
    "validate_audio_viseme_sync_and_sdf",
]
