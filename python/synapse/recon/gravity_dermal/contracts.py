# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Contracts for SYN-RFC-0083 gravity-free rest pose inversion & makeup decoupling (Tier 2)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from synapse.errors import AssetNotFoundError, ContractValidationError

GRAVITY_REST_POSE_SCHEMA_VERSION: str = "synapse.gravity_free_rest_pose.v1"
MAKEUP_DECOUPLE_SCHEMA_VERSION: str = "synapse.makeup_decouple.v1"
AETHER_CONTINUUM_DERMAL_WIRE_VERSION: str = "0.18.5"
MAX_GRAVITY_REPLAY_RMSE_MM: float = 0.6
MAX_GRAVITY_VOLUME_DRIFT_PCT: float = 3.0
MIN_MAKEUP_RECON_PSNR_DB: float = 34.0
MAX_BARE_SKIN_FALSE_MAKEUP_PCT: float = 3.0

GRAVITY_STANDING_MPS2: tuple[float, float, float] = (0.0, -9.81, 0.0)
GRAVITY_SUPINE_MPS2: tuple[float, float, float] = (0.0, 0.0, -9.81)
GRAVITY_LATERAL_MPS2: tuple[float, float, float] = (9.81, 0.0, 0.0)


class GravityInversionConfig(BaseModel):
    """Configuration for fixed-point inverse equilibrium gravity-free rest pose solver."""

    model_config = ConfigDict(extra="forbid")

    character_id: str = Field(default="actor_01", min_length=1)
    omega: float = Field(default=0.70, gt=0.0, le=1.0)
    max_iterations: int = Field(default=20, ge=1, le=200)
    tol_mm: float = Field(default=0.08, gt=0.0, le=5.0)
    max_replay_rmse_mm: float = Field(default=MAX_GRAVITY_REPLAY_RMSE_MM, gt=0.0)
    max_volume_drift_pct: float = Field(default=MAX_GRAVITY_VOLUME_DRIFT_PCT, gt=0.0)
    density_kg_m3: float = Field(default=1020.0, gt=100.0, le=5000.0)
    young_modulus_scale: float = Field(default=1.0, gt=0.05, le=100.0)
    newton_max_steps: int = Field(default=12, ge=1, le=60)
    newton_tol_m: float = Field(default=1e-6, gt=0.0)
    standing_gravity_mps2: tuple[float, float, float] = GRAVITY_STANDING_MPS2

    @model_validator(mode="after")
    def _check_finite(self) -> Self:
        if any(not math.isfinite(v) for v in self.standing_gravity_mps2):
            raise ValueError("standing_gravity_mps2 must be finite.")
        return self


class PostureForwardCheck(BaseModel):
    """Forward equilibrium verification result for one body posture."""

    model_config = ConfigDict(extra="forbid")

    posture: Literal["standing", "supine", "lateral"]
    gravity_vec_mps2: tuple[float, float, float]
    centroid_shift_mm: tuple[float, float, float]
    gravity_alignment_dot: float
    volume_drift_pct: float
    min_jacobian_det: float
    replay_rmse_mm: float | None = None
    passed: bool


@dataclass
class GravityFreeRestPosePack:
    """Output pack for SYN-RFC-0083 §2.2 gravity-free rest pose inversion."""

    character_id: str
    rest_positions: NDArray[np.float64]
    scan_positions: NDArray[np.float64]
    tets: NDArray[np.int32]
    fixed_mask: NDArray[np.bool_]
    zone_ids: NDArray[np.int32]
    iterations: int
    converged: bool
    standing_replay_rmse_mm: float
    min_jacobian_det: float
    posture_checks: list[PostureForwardCheck]
    violations: list[str] = field(default_factory=list)
    passed: bool = True
    schema_version: str = GRAVITY_REST_POSE_SCHEMA_VERSION

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize scalar metrics and posture checks to JSON-safe dict."""
        return {
            "schema_version": self.schema_version,
            "character_id": self.character_id,
            "num_vertices": int(self.rest_positions.shape[0]),
            "num_tets": int(self.tets.shape[0]),
            "iterations": int(self.iterations),
            "converged": bool(self.converged),
            "standing_replay_rmse_mm": round(float(self.standing_replay_rmse_mm), 4),
            "min_jacobian_det": float(self.min_jacobian_det),
            "posture_checks": [p.model_dump(mode="json") for p in self.posture_checks],
            "violations": list(self.violations),
            "passed": bool(self.passed),
        }

    def save_npz(self, path: str | Path) -> Path:
        """Save arrays and metadata into a pickle-free NPZ bundle."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta_bytes = json.dumps(self.to_summary_dict()).encode("utf-8")
        np.savez(
            out,
            rest_positions=np.asarray(self.rest_positions, dtype=np.float64),
            scan_positions=np.asarray(self.scan_positions, dtype=np.float64),
            tets=np.asarray(self.tets, dtype=np.int32),
            fixed_mask=np.asarray(self.fixed_mask, dtype=np.bool_),
            zone_ids=np.asarray(self.zone_ids, dtype=np.int32),
            metadata_json=np.array(meta_bytes, dtype=np.bytes_),
        )
        return out

    @classmethod
    def load_npz(cls, path: str | Path) -> GravityFreeRestPosePack:
        """Load a pickle-free NPZ back into a GravityFreeRestPosePack."""
        src = Path(path)
        if not src.is_file():
            raise AssetNotFoundError(
                f"GravityFreeRestPosePack NPZ not found: {src}",
                agent_fix_hint="Provide an existing NPZ created by invert_gravity_rest_pose.",
            )
        try:
            with np.load(src, allow_pickle=False) as data:
                meta = json.loads(bytes(data["metadata_json"].item()).decode("utf-8"))
                return cls(
                    character_id=str(meta["character_id"]),
                    rest_positions=np.asarray(data["rest_positions"], dtype=np.float64),
                    scan_positions=np.asarray(data["scan_positions"], dtype=np.float64),
                    tets=np.asarray(data["tets"], dtype=np.int32),
                    fixed_mask=np.asarray(data["fixed_mask"], dtype=np.bool_),
                    zone_ids=np.asarray(data["zone_ids"], dtype=np.int32),
                    iterations=int(meta["iterations"]),
                    converged=bool(meta["converged"]),
                    standing_replay_rmse_mm=float(meta["standing_replay_rmse_mm"]),
                    min_jacobian_det=float(meta["min_jacobian_det"]),
                    posture_checks=[
                        PostureForwardCheck.model_validate(p) for p in meta["posture_checks"]
                    ],
                    violations=[str(v) for v in meta.get("violations", [])],
                    passed=bool(meta["passed"]),
                    schema_version=str(
                        meta.get("schema_version", GRAVITY_REST_POSE_SCHEMA_VERSION)
                    ),
                )
        except Exception as exc:
            raise ContractValidationError(
                f"Failed to load GravityFreeRestPosePack from {src}: {exc}",
                agent_fix_hint="Ensure the NPZ contains valid SYN-RFC-0083 gravity-free arrays.",
            ) from exc


class MakeupDecoupleConfig(BaseModel):
    """Configuration for 3-layer cosmetics vs. bare-skin spectral/chroma decoupling."""

    model_config = ConfigDict(extra="forbid")

    character_id: str = Field(default="actor_01", min_length=1)
    fitzpatrick_type: int = Field(default=3, ge=1, le=6)
    lipstick_transfer_coeff: float = Field(default=0.65, ge=0.0, le=1.0)
    eye_water_solubility: float = Field(default=0.55, ge=0.0, le=1.0)
    eye_oil_solubility: float = Field(default=0.40, ge=0.0, le=1.0)
    foundation_sweat_erosion: float = Field(default=0.35, ge=0.0, le=1.0)
    min_recon_psnr_db: float = Field(default=MIN_MAKEUP_RECON_PSNR_DB, gt=0.0)
    max_bare_false_positive_pct: float = Field(default=MAX_BARE_SKIN_FALSE_MAKEUP_PCT, gt=0.0)


class MakeupLayerMeta(BaseModel):
    """Per-layer cosmetics decoupling metadata mirroring RFC 0135 MakeupTransferLayerIR."""

    model_config = ConfigDict(extra="forbid")

    layer_name: Literal["lipstick", "eye_makeup", "foundation"]
    coverage_pct: float = Field(..., ge=0.0, le=100.0)
    mean_alpha: float = Field(..., ge=0.0, le=1.0)
    transfer_coeff: float = Field(..., ge=0.0, le=1.0)
    water_solubility: float = Field(..., ge=0.0, le=1.0)
    oil_solubility: float = Field(..., ge=0.0, le=1.0)


@dataclass
class MakeupDecouplePack:
    """Output pack for SYN-RFC-0083 §2.3 bare-skin vs. 3-layer cosmetics decoupling."""

    character_id: str
    fitzpatrick_type: int
    bare_skin_rgb: NDArray[np.float32]
    bare_pore_normal: NDArray[np.float32]
    bare_hemoglobin_map: NDArray[np.float32]
    lipstick_rgba: NDArray[np.float32]
    eye_makeup_rgba: NDArray[np.float32]
    foundation_rgba: NDArray[np.float32]
    dermal_imprint_seed_mask: NDArray[np.float32]
    reconstructed_rgb: NDArray[np.float32]
    recon_psnr_db: float
    total_makeup_coverage_pct: float
    layers: list[MakeupLayerMeta]
    violations: list[str] = field(default_factory=list)
    passed: bool = True
    schema_version: str = MAKEUP_DECOUPLE_SCHEMA_VERSION

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize scalar metrics and layer metadata to JSON-safe dict."""
        h, w = int(self.bare_skin_rgb.shape[0]), int(self.bare_skin_rgb.shape[1])
        return {
            "schema_version": self.schema_version,
            "character_id": self.character_id,
            "fitzpatrick_type": int(self.fitzpatrick_type),
            "resolution": [h, w],
            "recon_psnr_db": round(float(self.recon_psnr_db), 3),
            "total_makeup_coverage_pct": round(float(self.total_makeup_coverage_pct), 4),
            "layers": [layer.model_dump(mode="json") for layer in self.layers],
            "violations": list(self.violations),
            "passed": bool(self.passed),
        }

    def save_npz(self, path: str | Path) -> Path:
        """Persist separated bare-skin & cosmetics maps into pickle-free NPZ."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta_bytes = json.dumps(self.to_summary_dict()).encode("utf-8")
        np.savez(
            out,
            bare_skin_rgb=np.asarray(self.bare_skin_rgb, dtype=np.float32),
            bare_pore_normal=np.asarray(self.bare_pore_normal, dtype=np.float32),
            bare_hemoglobin_map=np.asarray(self.bare_hemoglobin_map, dtype=np.float32),
            lipstick_rgba=np.asarray(self.lipstick_rgba, dtype=np.float32),
            eye_makeup_rgba=np.asarray(self.eye_makeup_rgba, dtype=np.float32),
            foundation_rgba=np.asarray(self.foundation_rgba, dtype=np.float32),
            dermal_imprint_seed_mask=np.asarray(self.dermal_imprint_seed_mask, dtype=np.float32),
            reconstructed_rgb=np.asarray(self.reconstructed_rgb, dtype=np.float32),
            metadata_json=np.array(meta_bytes, dtype=np.bytes_),
        )
        return out


__all__ = [
    "GRAVITY_LATERAL_MPS2",
    "GRAVITY_REST_POSE_SCHEMA_VERSION",
    "GRAVITY_STANDING_MPS2",
    "GRAVITY_SUPINE_MPS2",
    "MAKEUP_DECOUPLE_SCHEMA_VERSION",
    "MAX_BARE_SKIN_FALSE_MAKEUP_PCT",
    "MAX_GRAVITY_REPLAY_RMSE_MM",
    "MAX_GRAVITY_VOLUME_DRIFT_PCT",
    "MIN_MAKEUP_RECON_PSNR_DB",
    "GravityFreeRestPosePack",
    "GravityInversionConfig",
    "MakeupDecoupleConfig",
    "MakeupDecouplePack",
    "MakeupLayerMeta",
    "PostureForwardCheck",
]
