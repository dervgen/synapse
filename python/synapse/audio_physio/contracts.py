# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Contracts for SYN-RFC-0083 paralinguistic audio & Audio-to-Physio curves (Tier 2)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from synapse.errors import AssetNotFoundError, ContractValidationError

PHYSIO_TRACK_SCHEMA_VERSION: str = "synapse.audio_physio_track.v1"
AETHER_AUTONOMIC_PHYSIO_WIRE_VERSION: str = "0.18.4"
STANDARD_AUDIO_SAMPLE_RATE_HZ: int = 48000
MAX_BREATH_ZERO_CROSSING_ERR_MS: float = 12.0
MIN_VOICING_SEPARABILITY_AUC: float = 0.92
MAX_CLOCK_DRIFT_MS: float = 1.0
MAX_TRACK_B_FAIL_CLOSED_DRIFT_MS: float = 25.0
MIN_RESPIRATION_HZ: float = 0.15
MAX_RESPIRATION_HZ: float = 2.50

ParalinguisticTag = Literal[
    "breath_in",
    "breath_out",
    "pant",
    "gasp",
    "sigh",
    "groan",
    "swallow",
]

PARALINGUISTIC_TAGS: tuple[ParalinguisticTag, ...] = (
    "breath_in",
    "breath_out",
    "pant",
    "gasp",
    "sigh",
    "groan",
    "swallow",
)


class AudioClockSpec(BaseModel):
    """48 kHz AudioSampleClock lock metadata aligned with RFC 0134."""

    model_config = ConfigDict(extra="forbid")

    sample_rate_hz: int = Field(default=STANDARD_AUDIO_SAMPLE_RATE_HZ, ge=8000, le=192000)
    source_sample_rate_hz: int = Field(default=STANDARD_AUDIO_SAMPLE_RATE_HZ, ge=8000, le=192000)
    num_samples: int = Field(..., ge=1)
    fps: float = Field(default=60.0, gt=0.0, le=240.0)
    clock_locked: bool = True
    sync_drift_ms: float = Field(default=0.0, ge=0.0)
    rational_num: int = Field(default=1, ge=1)
    rational_den: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _validate_finite(self) -> Self:
        if not math.isfinite(self.fps) or not math.isfinite(self.sync_drift_ms):
            raise ValueError("fps and sync_drift_ms must be finite.")
        return self


class NonverbalTagEvent(BaseModel):
    """Timed paralinguistic control tag event."""

    model_config = ConfigDict(extra="forbid")

    tag: ParalinguisticTag
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    intensity: float = Field(default=0.7, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_span(self) -> Self:
        if self.end_sec <= self.start_sec:
            raise ValueError("end_sec must be strictly greater than start_sec.")
        return self


class AutonomicPhysioFrame(BaseModel):
    """Single video-rate frame of clock-locked physiological curves (RFC 0134 mirror)."""

    model_config = ConfigDict(extra="forbid")

    frame_index: int = Field(..., ge=0)
    sample_index: int = Field(..., ge=0)
    time_sec: float = Field(..., ge=0.0)
    respiration_rate_hz: float = Field(..., ge=0.0, le=4.0)
    inhale_duty_ratio: float = Field(..., ge=0.0, le=1.0)
    breath_depth: float = Field(..., ge=0.0, le=1.0)
    thoracic_sternum_lift_m: float = Field(..., ge=0.0, le=0.05)
    abdominal_diaphragm_expand: float = Field(..., ge=0.0, le=1.0)
    f0_hz: float = Field(..., ge=0.0, le=1000.0)
    hnr_db: float = Field(..., ge=-30.0, le=60.0)
    vocal_effort: float = Field(..., ge=0.0, le=1.0)
    larynx_vertical_shift_mm: float = Field(..., ge=-15.0, le=20.0)
    scm_neck_tension: float = Field(..., ge=0.0, le=1.0)
    jaw_breath_aperture: float = Field(..., ge=0.0, le=1.0)
    tremor_intensity: float = Field(..., ge=0.0, le=1.0)
    airflow_envelope: float = Field(..., ge=0.0, le=1.0)
    is_inhale: bool = False
    smooth_muscle_contraction: float = Field(default=0.0, ge=0.0, le=1.0)
    vascular_tumescence: float = Field(default=0.0, ge=0.0, le=1.0)


class AudioPhysioExtractionConfig(BaseModel):
    """Configuration for deterministic Audio-to-Physio DSP extraction."""

    model_config = ConfigDict(extra="forbid")

    target_sample_rate_hz: int = Field(default=STANDARD_AUDIO_SAMPLE_RATE_HZ, ge=16000, le=96000)
    output_fps: float = Field(default=60.0, gt=0.0, le=240.0)
    window_ms: float = Field(default=40.0, ge=15.0, le=120.0)
    require_clock_lock: bool = True
    clock_locked: bool = True
    assumed_sync_drift_ms: float = Field(default=0.0, ge=0.0)
    f0_min_hz: float = Field(default=75.0, ge=40.0, le=300.0)
    f0_max_hz: float = Field(default=450.0, ge=150.0, le=900.0)
    character_id: str = Field(default="actor_01", min_length=1)

    @model_validator(mode="after")
    def _validate_f0_bounds(self) -> Self:
        if self.f0_max_hz <= self.f0_min_hz:
            raise ValueError("f0_max_hz must exceed f0_min_hz.")
        return self


class AutonomicPhysioTrack(BaseModel):
    """Complete clock-locked physiological drive sequence exported by Audio-to-Physio."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = PHYSIO_TRACK_SCHEMA_VERSION
    character_id: str = Field(default="actor_01", min_length=1)
    clock: AudioClockSpec
    frames: list[AutonomicPhysioFrame] = Field(default_factory=list)
    detected_zero_crossings_sec: list[float] = Field(default_factory=list)
    tags: list[NonverbalTagEvent] = Field(default_factory=list)

    def to_wire_dict(self) -> dict[str, Any]:
        """Serialize into RFC 0134 compatible JSON wire dictionary."""
        return self.model_dump(mode="json")

    def save_json(self, path: str | Path) -> Path:
        """Persist track to UTF-8 JSON."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_wire_dict(), indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> AutonomicPhysioTrack:
        """Load and validate an AutonomicPhysioTrack JSON file."""
        src = Path(path)
        if not src.is_file():
            raise AssetNotFoundError(
                f"AutonomicPhysioTrack JSON not found: {src}",
                agent_fix_hint="Provide an existing track JSON generated by synapse audio-physio extract.",
            )
        try:
            payload = json.loads(src.read_text(encoding="utf-8"))
            return cls.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ContractValidationError(
                f"Invalid AutonomicPhysioTrack JSON at {src}: {exc}",
                agent_fix_hint="Ensure the track matches synapse.audio_physio_track.v1 schema.",
            ) from exc

    def save_npz(self, path: str | Path) -> Path:
        """Persist numeric frame channels and metadata into pickle-free NPZ."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        n = len(self.frames)
        sample_index = np.array([f.sample_index for f in self.frames], dtype=np.int64)
        time_sec = np.array([f.time_sec for f in self.frames], dtype=np.float64)
        channels = np.zeros((n, 13), dtype=np.float32)
        for idx, f in enumerate(self.frames):
            channels[idx] = [
                f.respiration_rate_hz,
                f.inhale_duty_ratio,
                f.breath_depth,
                f.thoracic_sternum_lift_m,
                f.abdominal_diaphragm_expand,
                f.f0_hz,
                f.hnr_db,
                f.vocal_effort,
                f.larynx_vertical_shift_mm,
                f.scm_neck_tension,
                f.jaw_breath_aperture,
                f.tremor_intensity,
                f.airflow_envelope,
            ]
        is_inhale = np.array([f.is_inhale for f in self.frames], dtype=np.bool_)
        zc = np.array(self.detected_zero_crossings_sec, dtype=np.float64)
        meta_json = json.dumps(
            {
                "schema_version": self.schema_version,
                "character_id": self.character_id,
                "clock": self.clock.model_dump(mode="json"),
                "tags": [t.model_dump(mode="json") for t in self.tags],
            }
        )
        np.savez(
            out,
            sample_index=sample_index,
            time_sec=time_sec,
            channels=channels,
            is_inhale=is_inhale,
            detected_zero_crossings_sec=zc,
            metadata_json=np.array(meta_json.encode("utf-8"), dtype=np.bytes_),
        )
        return out

    @classmethod
    def load_npz(cls, path: str | Path) -> AutonomicPhysioTrack:
        """Load pickle-free NPZ back into an AutonomicPhysioTrack."""
        src = Path(path)
        if not src.is_file():
            raise AssetNotFoundError(
                f"AutonomicPhysioTrack NPZ not found: {src}",
                agent_fix_hint="Provide an existing NPZ written by AutonomicPhysioTrack.save_npz().",
            )
        with np.load(src, allow_pickle=False) as data:
            meta_raw = bytes(data["metadata_json"].item()).decode("utf-8")
            meta = json.loads(meta_raw)
            sample_idx: NDArray[np.int64] = np.asarray(data["sample_index"], dtype=np.int64)
            time_sec: NDArray[np.float64] = np.asarray(data["time_sec"], dtype=np.float64)
            ch: NDArray[np.float32] = np.asarray(data["channels"], dtype=np.float32)
            inh: NDArray[np.bool_] = np.asarray(data["is_inhale"], dtype=np.bool_)
            zc: NDArray[np.float64] = np.asarray(
                data["detected_zero_crossings_sec"], dtype=np.float64
            )
        frames: list[AutonomicPhysioFrame] = []
        for i in range(int(ch.shape[0])):
            row = ch[i]
            frames.append(
                AutonomicPhysioFrame(
                    frame_index=i,
                    sample_index=int(sample_idx[i]),
                    time_sec=float(time_sec[i]),
                    respiration_rate_hz=float(row[0]),
                    inhale_duty_ratio=float(row[1]),
                    breath_depth=float(row[2]),
                    thoracic_sternum_lift_m=float(row[3]),
                    abdominal_diaphragm_expand=float(row[4]),
                    f0_hz=float(row[5]),
                    hnr_db=float(row[6]),
                    vocal_effort=float(row[7]),
                    larynx_vertical_shift_mm=float(row[8]),
                    scm_neck_tension=float(row[9]),
                    jaw_breath_aperture=float(row[10]),
                    tremor_intensity=float(row[11]),
                    airflow_envelope=float(row[12]),
                    is_inhale=bool(inh[i]),
                )
            )
        return cls(
            schema_version=str(meta.get("schema_version", PHYSIO_TRACK_SCHEMA_VERSION)),
            character_id=str(meta.get("character_id", "actor_01")),
            clock=AudioClockSpec.model_validate(meta["clock"]),
            frames=frames,
            detected_zero_crossings_sec=[float(v) for v in zc.tolist()],
            tags=[NonverbalTagEvent.model_validate(t) for t in meta.get("tags", [])],
        )


class AudioPhysioVerificationReport(BaseModel):
    """Verification outcome for NEG-AV83-01 and NEG-AV83-02."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    clock_locked: bool
    sync_drift_ms: float
    breath_zero_crossing_err_ms: float | None = None
    voicing_separability_auc: float | None = None
    mean_respiration_rate_hz: float
    vocal_effort_std: float
    violations: list[str] = Field(default_factory=list)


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
]
