"""First-class ``AssetSpatialMeta`` & Relightable ``GaussianSplatIR`` exporter (RFC 0166 / PLAN-0344).

Implements ``PR-344-06`` (``F344-6``) in pure Python 3.12 + NumPy + Pydantic v2 with
zero hard ``aether-py`` wheel requirement and zero silent ``except ImportError``
fallbacks:

- ``AssetSpatialMeta``: 1:1 wire-compatible with ``aether::asset_ir::AssetSpatialMeta``
  and ``all-overview/schemas/asset_spatial_meta.v1.json`` (full 19-unit physical length
  registry, orthogonal ``front_face`` / ``uv_origin`` / ``normal_map_y`` overrides,
  explicit ``conformance_state``, ``canonical()`` factory, DCC presets, and fail-closed
  ``validate()``).
- ``GaussianRelightMode``: explicit ``kBakedSH`` vs ``kRelightablePBR`` enum per
  ``OQ-0166-02`` (``schemas/neural_hybrid_asset.v1.json``).
- ``RelightableGaussianSplatIR``: first-class 3DGS intermediate representation carrying
  mandatory ``AssetSpatialMeta``, symmetric PSD 3D covariance, SH bands ``l=0..3``,
  ``ACEScg`` + ``StyleProfile`` color domain, ``cryptomatte_ids``, and optional PBR
  decomposition (``albedo``, ``normal``, ``roughness``, ``metallic``).
- Exact ``O(3)`` polar reflection + SH inversion parity ``(-1)^l`` coordinate transform
  (``transform_gaussian_splat_ir``): ``p' = (B p + t) / S``,
  ``Sigma' = (1 / S^2) B Sigma B^T``, SVD polar decomposition ``B = s * R_proper`` with
  exact Wigner-D rotation for bands ``l=0..3`` multiplied by ``(-1)^l`` when
  ``det(B) < 0``, and covariant normal transform ``(B^{-1})^T`` (renormalized).
- Fail-closed validation (``NEG-344-08``) forbidding missing/invalid
  ``AssetSpatialMeta``, silent SH-as-PBR relight promotion, non-PSD covariance, or
  invalid SH degree / colorspace.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from synapse.errors import ContractValidationError
from synapse.recon.gs_quantizer import GaussianSplatCloud

GAUSSIAN_SPLAT_IR_SCHEMA_VERSION: Final[str] = "1.0.0"
GAUSSIAN_SPLAT_IR_CONTRACT_ID: Final[str] = "DERVGEN-NEURAL-HYBRID-ASSET-V1"
GAUSSIAN_SPLAT_IR_FORMAT: Final[str] = "gaussian_splat_ir.v1"

AxisDirectionLiteral = Literal["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
HandednessLiteral = Literal["RightHanded", "LeftHanded"]
FrontFaceLiteral = Literal["CCW", "CW"]
UvOriginLiteral = Literal["TopLeft", "BottomLeft"]
NormalMapYLiteral = Literal["OpenGLPlusY", "DirectXMinusY"]
PivotModeLiteral = Literal["origin", "bottom_center", "center", "custom"]
ConformanceStateLiteral = Literal["external_raw", "canonical"]

_AXIS_VECTORS: Final[dict[str, tuple[float, float, float]]] = {
    "+X": (1.0, 0.0, 0.0),
    "-X": (-1.0, 0.0, 0.0),
    "+Y": (0.0, 1.0, 0.0),
    "-Y": (0.0, -1.0, 0.0),
    "+Z": (0.0, 0.0, 1.0),
    "-Z": (0.0, 0.0, -1.0),
}

# Complete 19-unit physical length scale registry from schemas/asset_spatial_meta.v1.json
LENGTH_UNIT_METERS: Final[dict[str, float]] = {
    "pm": 1e-12,
    "nm": 1e-9,
    "um": 1e-6,
    "mm": 1e-3,
    "cm": 1e-2,
    "dm": 1e-1,
    "m": 1.0,
    "km": 1e3,
    "inch": 0.0254,
    "foot": 0.3048,
    "yard": 0.9144,
    "mile": 1609.344,
    "nmi": 1852.0,
    "earth_radius": 6371000.0,
    "au": 149597870700.0,
    "ly": 9460730472580800.0,
    "pc": 30856775814913673.0,
    "kpc": 3.0856775814913673e19,
    "mpc": 3.0856775814913673e22,
}

LENGTH_UNIT_ALIASES: Final[dict[str, str]] = {
    "picometer": "pm",
    "nanometer": "nm",
    "micrometer": "um",
    "millimeter": "mm",
    "centimeter": "cm",
    "decimeter": "dm",
    "meter": "m",
    "kilometer": "km",
    "statute_mile": "mile",
    "nautical_mile": "nmi",
    "earth_mean_radius": "earth_radius",
    "astronomical_unit": "au",
    "light_year": "ly",
    "parsec": "pc",
    "kiloparsec": "kpc",
    "megaparsec": "mpc",
}

FORBIDDEN_UNIT_ALIASES: Final[frozenset[str]] = frozenset({"metric"})

_SH_COUNT_FOR_DEGREE: Final[dict[int, int]] = {0: 1, 1: 4, 2: 9, 3: 16}
_COV_MIN_EIGENVALUE_TOL: Final[float] = -1e-6
_COV_MIN_DET_TOL: Final[float] = -1e-12
_QUAT_NORM_TOL: Final[float] = 1e-4


# ---------------------------------------------------------------------------
# AssetSpatialMeta (1:1 wire match with aether::asset_ir::AssetSpatialMeta)
# ---------------------------------------------------------------------------


def basis_matrix_from_axes(
    up: AxisDirectionLiteral,
    forward: AxisDirectionLiteral,
    handedness: HandednessLiteral,
) -> np.ndarray:
    """Construct the exact 3x3 orthogonal basis ``B`` mapping source -> Canonical.

    Matches ``aether::coord::basis_from_axes`` 1:1:
    - ``r = cross(u, f)`` if ``LeftHanded`` else ``cross(f, u)``
    - ``B = [r; u; -f]`` (row 0 = canonical +X, row 1 = canonical +Y, row 2 = canonical +Z)
    - ``det(B) = -1`` for ``LeftHanded`` and ``+1`` for ``RightHanded``.
    """
    if up not in _AXIS_VECTORS or forward not in _AXIS_VECTORS:
        raise ContractValidationError(
            f"Invalid coordinate axes: up={up!r}, forward={forward!r}.",
            agent_fix_hint="Use signed principal axes in {'+X','-X','+Y','-Y','+Z','-Z'}.",
        )
    if handedness not in ("RightHanded", "LeftHanded"):
        raise ContractValidationError(
            f"Invalid handedness {handedness!r}; expected 'RightHanded' or 'LeftHanded'.",
            agent_fix_hint="Set handedness to 'RightHanded' or 'LeftHanded'.",
        )
    u = np.asarray(_AXIS_VECTORS[up], dtype=np.float64)
    f = np.asarray(_AXIS_VECTORS[forward], dtype=np.float64)
    if abs(float(np.dot(u, f))) > 0.5:
        raise ContractValidationError(
            f"Collinear coordinate axes: up={up!r} and forward={forward!r} must be orthogonal.",
            agent_fix_hint="Choose orthogonal up and forward principal axes.",
        )
    r = np.cross(u, f) if handedness == "LeftHanded" else np.cross(f, u)
    return np.stack([r, u, -f], axis=0).astype(np.float64)


class SpatialConvention(BaseModel):
    """Wire-aligned coordinate convention sub-object inside ``AssetSpatialMeta``."""

    model_config = ConfigDict(extra="ignore")

    handedness: HandednessLiteral = "RightHanded"
    up: AxisDirectionLiteral = "+Y"
    forward: AxisDirectionLiteral = "-Z"
    asset_front: AxisDirectionLiteral = "+Z"
    wire_quat_order: Literal["xyzw"] = "xyzw"

    @model_validator(mode="after")
    def _validate_orthogonality(self) -> SpatialConvention:
        # Fail-closed if up and forward are collinear.
        basis_matrix_from_axes(self.up, self.forward, self.handedness)
        return self

    def basis_matrix_to_canonical(self) -> np.ndarray:
        """Return the 3x3 orthogonal basis ``B`` mapping source axes into Canonical space."""
        return basis_matrix_from_axes(self.up, self.forward, self.handedness)

    @property
    def det_sign(self) -> float:
        """Return ``-1.0`` for ``LeftHanded`` reflection or ``+1.0`` for ``RightHanded``."""
        return -1.0 if self.handedness == "LeftHanded" else 1.0

    def is_canonical(self) -> bool:
        """Return True iff this convention matches DervGen Canonical (RH, +Y up, -Z forward)."""
        return self.handedness == "RightHanded" and self.up == "+Y" and self.forward == "-Z"


def resolve_length_unit(unit_system: str) -> tuple[str, float]:
    """Validate and normalize a physical length unit name against ``asset_spatial_meta.v1.json``."""
    if not isinstance(unit_system, str) or not unit_system.strip():
        raise ContractValidationError(
            f"unit_system must be a non-empty string, got {unit_system!r}.",
            agent_fix_hint="Provide a valid unit code such as 'm', 'cm', or 'mm'.",
        )
    key = unit_system.strip()
    if key in FORBIDDEN_UNIT_ALIASES:
        raise ContractValidationError(
            "unit_system='metric' is explicitly forbidden (asset_spatial_meta.v1.json).",
            agent_fix_hint="Use an explicit unit such as 'm', 'cm', or 'mm' instead of 'metric'.",
        )
    if key in LENGTH_UNIT_METERS:
        return key, LENGTH_UNIT_METERS[key]
    if key in LENGTH_UNIT_ALIASES:
        canon = LENGTH_UNIT_ALIASES[key]
        return canon, LENGTH_UNIT_METERS[canon]
    raise ContractValidationError(
        f"Unsupported length unit_system {unit_system!r}.",
        agent_fix_hint=f"Use one of {sorted(LENGTH_UNIT_METERS.keys())}.",
    )


class AssetSpatialMeta(BaseModel):
    """Self-describing spatial metadata matching ``aether::asset_ir::AssetSpatialMeta`` 1:1."""

    model_config = ConfigDict(extra="forbid")

    convention: SpatialConvention = Field(default_factory=SpatialConvention)
    unit_system: str = "m"
    meters_per_unit: float = 1.0
    scale_exponent_10: int = 0
    front_face: FrontFaceLiteral = "CCW"
    uv_origin: UvOriginLiteral = "TopLeft"
    normal_map_y: NormalMapYLiteral = "OpenGLPlusY"
    pivot_mode: PivotModeLiteral = "origin"
    pivot_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pivot_rotation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    conformance_state: ConformanceStateLiteral = "canonical"

    @model_validator(mode="after")
    def _check_fields(self) -> AssetSpatialMeta:
        self.validate()
        return self

    @classmethod
    def canonical(cls) -> AssetSpatialMeta:
        """Return canonical DervGen spatial metadata defaults."""
        return cls()

    @classmethod
    def from_preset(
        cls,
        preset: Literal["canonical", "unreal", "blender", "houdini", "maya"],
    ) -> AssetSpatialMeta:
        """Construct ``AssetSpatialMeta`` for canonical or a standard RFC 0166 target DCC."""
        key = preset.strip().lower()
        if key == "canonical":
            return cls.canonical()
        if key == "unreal":
            return cls(
                convention=SpatialConvention(
                    handedness="LeftHanded",
                    up="+Z",
                    forward="+X",
                    asset_front="+X",
                ),
                unit_system="cm",
                meters_per_unit=0.01,
                scale_exponent_10=-2,
                front_face="CW",
                uv_origin="TopLeft",
                normal_map_y="DirectXMinusY",
                pivot_mode="origin",
                conformance_state="external_raw",
            )
        if key == "blender":
            return cls(
                convention=SpatialConvention(
                    handedness="RightHanded",
                    up="+Z",
                    forward="+Y",
                    asset_front="-Y",
                ),
                unit_system="m",
                meters_per_unit=1.0,
                scale_exponent_10=0,
                front_face="CCW",
                uv_origin="BottomLeft",
                normal_map_y="OpenGLPlusY",
                pivot_mode="origin",
                conformance_state="external_raw",
            )
        if key == "houdini":
            return cls(
                convention=SpatialConvention(
                    handedness="RightHanded",
                    up="+Y",
                    forward="-Z",
                    asset_front="+Z",
                ),
                unit_system="m",
                meters_per_unit=1.0,
                scale_exponent_10=0,
                front_face="CCW",
                uv_origin="BottomLeft",
                normal_map_y="OpenGLPlusY",
                pivot_mode="origin",
                conformance_state="external_raw",
            )
        if key == "maya":
            return cls(
                convention=SpatialConvention(
                    handedness="RightHanded",
                    up="+Y",
                    forward="-Z",
                    asset_front="+Z",
                ),
                unit_system="cm",
                meters_per_unit=0.01,
                scale_exponent_10=-2,
                front_face="CCW",
                uv_origin="BottomLeft",
                normal_map_y="OpenGLPlusY",
                pivot_mode="origin",
                conformance_state="external_raw",
            )
        raise ContractValidationError(
            f"Unsupported AssetSpatialMeta preset {preset!r}.",
            agent_fix_hint="Use one of 'canonical', 'unreal', 'blender', 'houdini', or 'maya'.",
        )

    def validate(self) -> bool:
        """Fail-closed structural & physical validity check per ``asset_spatial_meta.v1.json``."""
        if not isinstance(self.convention, SpatialConvention):
            raise ContractValidationError(
                "AssetSpatialMeta.convention must be a valid SpatialConvention.",
                agent_fix_hint="Provide a SpatialConvention with orthogonal up/forward axes.",
            )
        basis_matrix_from_axes(
            self.convention.up, self.convention.forward, self.convention.handedness
        )
        resolve_length_unit(self.unit_system)

        if not isinstance(self.meters_per_unit, (int, float)) or isinstance(
            self.meters_per_unit, bool
        ):
            raise ContractValidationError("meters_per_unit must be a finite positive float.")
        mpu = float(self.meters_per_unit)
        if not math.isfinite(mpu) or mpu <= 0.0:
            raise ContractValidationError(
                f"meters_per_unit must be finite and > 0, got {self.meters_per_unit!r}."
            )

        if isinstance(self.scale_exponent_10, bool) or not isinstance(self.scale_exponent_10, int):
            raise ContractValidationError("scale_exponent_10 must be an integer in [-30, 30].")
        if not (-30 <= self.scale_exponent_10 <= 30):
            raise ContractValidationError(
                f"scale_exponent_10={self.scale_exponent_10} out of range [-30, 30]."
            )

        if self.front_face not in ("CCW", "CW"):
            raise ContractValidationError(f"Invalid front_face={self.front_face!r}.")
        if self.uv_origin not in ("TopLeft", "BottomLeft"):
            raise ContractValidationError(f"Invalid uv_origin={self.uv_origin!r}.")
        if self.normal_map_y not in ("OpenGLPlusY", "DirectXMinusY"):
            raise ContractValidationError(f"Invalid normal_map_y={self.normal_map_y!r}.")
        if self.pivot_mode not in ("origin", "bottom_center", "center", "custom"):
            raise ContractValidationError(f"Invalid pivot_mode={self.pivot_mode!r}.")
        if self.conformance_state not in ("external_raw", "canonical"):
            raise ContractValidationError(f"Invalid conformance_state={self.conformance_state!r}.")

        if len(self.pivot_offset_m) != 3 or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            for v in self.pivot_offset_m
        ):
            raise ContractValidationError(
                f"pivot_offset_m must contain 3 finite numbers, got {self.pivot_offset_m!r}."
            )

        if len(self.pivot_rotation_xyzw) != 4 or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            for v in self.pivot_rotation_xyzw
        ):
            raise ContractValidationError(
                f"pivot_rotation_xyzw must contain 4 finite numbers, got {self.pivot_rotation_xyzw!r}."
            )
        q_norm = math.sqrt(sum(float(q) * float(q) for q in self.pivot_rotation_xyzw))
        if abs(q_norm - 1.0) > _QUAT_NORM_TOL:
            raise ContractValidationError(
                f"pivot_rotation_xyzw must be unit-norm (tol={_QUAT_NORM_TOL}), got norm={q_norm:.6f}."
            )
        return True

    def is_canonical(self) -> bool:
        """Return True iff metadata is valid and strictly canonical DervGen space."""
        try:
            self.validate()
        except ValueError:
            return False
        qx, qy, qz, qw = (float(v) for v in self.pivot_rotation_xyzw)
        ox, oy, oz = (float(v) for v in self.pivot_offset_m)
        return (
            self.convention.is_canonical()
            and abs(float(self.meters_per_unit) - 1.0) <= 1e-6
            and self.scale_exponent_10 == 0
            and self.front_face == "CCW"
            and self.uv_origin == "TopLeft"
            and self.normal_map_y == "OpenGLPlusY"
            and self.conformance_state == "canonical"
            and abs(ox) <= 1e-6
            and abs(oy) <= 1e-6
            and abs(oz) <= 1e-6
            and abs(qx) <= 1e-5
            and abs(qy) <= 1e-5
            and abs(qz) <= 1e-5
            and abs(abs(qw) - 1.0) <= 1e-5
        )

    def basis_matrix_to_canonical(self) -> np.ndarray:
        """Return the 3x3 orthogonal basis ``B`` mapping this asset's axes into Canonical space."""
        return self.convention.basis_matrix_to_canonical()

    def to_wire_dict(self) -> dict[str, Any]:
        """Serialize to canonical wire JSON dict matching ``aether::asset_ir::write_asset_spatial_meta``."""
        self.validate()
        return {
            "convention": {
                "handedness": self.convention.handedness,
                "up": self.convention.up,
                "forward": self.convention.forward,
                "asset_front": self.convention.asset_front,
                "meters_per_unit": float(self.meters_per_unit),
                "front_face": self.front_face,
                "uv_origin": self.uv_origin,
                "normal_map_y": self.normal_map_y,
                "wire_quat_order": self.convention.wire_quat_order,
            },
            "unit_system": self.unit_system,
            "meters_per_unit": float(self.meters_per_unit),
            "scale_exponent_10": int(self.scale_exponent_10),
            "front_face": self.front_face,
            "uv_origin": self.uv_origin,
            "normal_map_y": self.normal_map_y,
            "pivot_mode": self.pivot_mode,
            "pivot_offset_m": [float(v) for v in self.pivot_offset_m],
            "pivot_rotation_xyzw": [float(v) for v in self.pivot_rotation_xyzw],
            "conformance_state": self.conformance_state,
        }

    @classmethod
    def from_wire_dict(cls, data: Mapping[str, Any]) -> AssetSpatialMeta:
        """Parse and validate wire JSON dict into ``AssetSpatialMeta``."""
        if not isinstance(data, Mapping):
            raise ContractValidationError("spatial_meta wire payload must be a JSON object.")
        required_keys = (
            "convention",
            "unit_system",
            "meters_per_unit",
            "scale_exponent_10",
            "front_face",
            "uv_origin",
            "normal_map_y",
            "pivot_mode",
            "pivot_offset_m",
            "pivot_rotation_xyzw",
            "conformance_state",
        )
        missing = [k for k in required_keys if k not in data]
        if missing:
            raise ContractValidationError(
                f"spatial_meta wire payload missing required fields: {missing} (NEG-344-08).",
                agent_fix_hint="Include all 11 required AssetSpatialMeta wire fields.",
            )
        return cls.model_validate(dict(data))


# ---------------------------------------------------------------------------
# GaussianRelightMode & Real Spherical Harmonics l=0..3 / O(3) Math Kernel
# ---------------------------------------------------------------------------


class GaussianRelightMode(StrEnum):
    """Explicit 3DGS relighting capability discriminator (RFC 0166 ``OQ-0166-02``)."""

    kBakedSH = "kBakedSH"  # noqa: N815
    kRelightablePBR = "kRelightablePBR"  # noqa: N815


def evaluate_real_sh_basis_l3(directions: np.ndarray) -> np.ndarray:
    """Evaluate all 16 orthonormal real Spherical Harmonics basis functions ``Y_{l,m}(d)`` for ``l=0..3``.

    Follows standard DervGen / Sloan / Inria 3DGS band-major ordering (``m`` ascending
    from ``-l`` to ``+l`` within each band):
    - ``l=0``: ``[0]`` -> ``Y_{0,0}``
    - ``l=1``: ``[1..3]`` -> ``Y_{1,-1} (y), Y_{1,0} (z), Y_{1,+1} (x)``
    - ``l=2``: ``[4..8]`` -> ``Y_{2,-2} (xy), Y_{2,-1} (yz), Y_{2,0} (3z^2-1), Y_{2,+1} (xz), Y_{2,+2} (x^2-y^2)``
    - ``l=3``: ``[9..15]`` -> ``Y_{3,-3}..Y_{3,+3}``

    Each band ``l`` satisfies exact spatial inversion parity ``Y_{l,m}(-d) = (-1)^l Y_{l,m}(d)``.
    """
    d = np.asarray(directions, dtype=np.float64)
    if d.ndim < 1 or d.shape[-1] != 3:
        raise ContractValidationError(
            f"directions must have trailing dimension 3, got shape {d.shape}."
        )
    norms = np.linalg.norm(d, axis=-1, keepdims=True)
    if not bool(np.all(np.isfinite(norms))) or bool(np.any(norms <= 1e-12)):
        raise ContractValidationError("directions must contain finite non-zero 3D vectors.")
    u = d / norms
    x = u[..., 0]
    y = u[..., 1]
    z = u[..., 2]
    xx = x * x
    yy = y * y
    zz = z * z

    c0 = 0.5 * math.sqrt(1.0 / math.pi)
    c1 = 0.5 * math.sqrt(3.0 / math.pi)
    c2_0 = 0.5 * math.sqrt(15.0 / math.pi)
    c2_2 = 0.25 * math.sqrt(5.0 / math.pi)
    c2_4 = 0.25 * math.sqrt(15.0 / math.pi)
    c3_0 = 0.25 * math.sqrt(35.0 / (2.0 * math.pi))
    c3_1 = 0.5 * math.sqrt(105.0 / math.pi)
    c3_2 = 0.25 * math.sqrt(21.0 / (2.0 * math.pi))
    c3_3 = 0.25 * math.sqrt(7.0 / math.pi)
    c3_5 = 0.25 * math.sqrt(105.0 / math.pi)

    out = np.empty((*u.shape[:-1], 16), dtype=np.float64)
    # Band l = 0
    out[..., 0] = c0
    # Band l = 1
    out[..., 1] = c1 * y
    out[..., 2] = c1 * z
    out[..., 3] = c1 * x
    # Band l = 2
    out[..., 4] = c2_0 * x * y
    out[..., 5] = c2_0 * y * z
    out[..., 6] = c2_2 * (3.0 * zz - 1.0)
    out[..., 7] = c2_0 * x * z
    out[..., 8] = c2_4 * (xx - yy)
    # Band l = 3
    out[..., 9] = c3_0 * y * (3.0 * xx - yy)
    out[..., 10] = c3_1 * x * y * z
    out[..., 11] = c3_2 * y * (5.0 * zz - 1.0)
    out[..., 12] = c3_3 * z * (5.0 * zz - 3.0)
    out[..., 13] = c3_2 * x * (5.0 * zz - 1.0)
    out[..., 14] = c3_5 * z * (xx - yy)
    out[..., 15] = c3_0 * x * (xx - 3.0 * yy)
    return out


def _build_sh_probe_pinvs(num_probes: int = 32) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Precompute well-conditioned Fibonacci sphere probe directions and band pseudoinverses."""
    idx = np.arange(num_probes, dtype=np.float64) + 0.5
    phi = math.pi * (1.0 + math.sqrt(5.0)) * idx
    z = 1.0 - 2.0 * idx / float(num_probes)
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    probes = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1)
    y_probes = evaluate_real_sh_basis_l3(probes)
    pinvs = tuple(np.linalg.pinv(y_probes[:, ell * ell : (ell + 1) ** 2]) for ell in range(4))
    return probes, pinvs


_SH_PROBE_DIRS, _SH_BAND_PINVS = _build_sh_probe_pinvs(32)


def polar_decompose_o3(matrix_b: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute SVD polar decomposition of invertible 3x3 ``B`` into ``s * R_proper * P``.

    Returns:
        ``(det_sign, r_proper, singular_values)`` where:
        - ``det_sign`` is ``-1.0`` if ``det(B) < 0`` else ``+1.0``
        - ``r_proper`` lies strictly in ``SO(3)`` (``R^T R = I`` and ``det(R_proper) = +1``)
        - For orthogonal ``B`` in ``O(3)``, ``B == det_sign * r_proper`` to machine precision.
    """
    b = np.asarray(matrix_b, dtype=np.float64)
    if b.shape != (3, 3) or not bool(np.all(np.isfinite(b))):
        raise ContractValidationError(
            f"matrix_b must be a finite (3, 3) matrix, got shape={b.shape}."
        )
    u, s_vals, vt = np.linalg.svd(b)
    if float(np.min(s_vals)) <= 1e-9:
        raise ContractValidationError(
            f"matrix_b is singular or near-singular (min singular value={float(np.min(s_vals)):.3e})."
        )
    q = u @ vt
    det_sign = -1.0 if float(np.linalg.det(b)) < 0.0 else 1.0
    # Because det(det_sign * Q) = (det_sign)^3 * det(Q) = det_sign^2 = +1,
    # r_proper is guaranteed to be a proper rotation in SO(3).
    r_proper = det_sign * q
    if float(np.linalg.det(r_proper)) < 0.0:
        # Guard against floating-point edge cases if det(Q) disagreed with det(B).
        u_fix = u.copy()
        u_fix[:, -1] *= -1.0
        r_proper = u_fix @ vt
    return det_sign, r_proper, s_vals


def compute_sh_o3_transform_matrix(r_proper: np.ndarray, *, det_sign: float = 1.0) -> np.ndarray:
    """Compute exact 16x16 block-diagonal real SH transformation matrix for ``B = s * R_proper``.

    For each band ``l in {0, 1, 2, 3}``:
    - Computes the exact real Wigner-D rotation matrix ``D_l(R_proper)`` in ``O(2l+1)``
      satisfying ``Y_l(R_proper d) = D_l(R_proper) Y_l(d)``.
    - Multiplies by spatial inversion parity ``(-1)^l`` when ``det_sign < 0``,
      so ``c'_l = s^l D_l(R_proper) c_l`` guarantees ``sum c'_{lm} Y_{lm}(B d) == sum c_{lm} Y_{lm}(d)``.
    """
    r = np.asarray(r_proper, dtype=np.float64)
    if r.shape != (3, 3) or not bool(np.all(np.isfinite(r))):
        raise ContractValidationError("r_proper must be a finite (3, 3) SO(3) rotation matrix.")
    if abs(float(np.linalg.det(r)) - 1.0) > 1e-4:
        raise ContractValidationError(
            f"r_proper must have det == +1 (SO(3)), got det={float(np.linalg.det(r)):.6f}."
        )
    rotated_probes = _SH_PROBE_DIRS @ r.T
    y_rot = evaluate_real_sh_basis_l3(rotated_probes)

    mat = np.zeros((16, 16), dtype=np.float64)
    for ell in range(4):
        sl = slice(ell * ell, (ell + 1) ** 2)
        d_l_t = _SH_BAND_PINVS[ell] @ y_rot[:, sl]
        d_l = d_l_t.T
        parity = (-1.0) ** ell if det_sign < 0.0 else 1.0
        mat[sl, sl] = parity * d_l
    return mat


def quat_xyzw_to_rotmat(rotations_xyzw: np.ndarray) -> np.ndarray:
    """Convert ``(N, 4)`` unit quaternions in wire ``(x, y, z, w)`` order to ``(N, 3, 3)`` SO(3) matrices."""
    q = np.asarray(rotations_xyzw, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 4:
        raise ContractValidationError(f"rotations_xyzw must have shape (N, 4), got {q.shape}.")
    if not bool(np.all(np.isfinite(q))):
        raise ContractValidationError("rotations_xyzw contains NaN or Inf values.")
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    if bool(np.any(norms <= 1e-8)):
        raise ContractValidationError("rotations_xyzw contains zero-norm quaternion(s).")
    q = q / norms
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    rot = np.empty((q.shape[0], 3, 3), dtype=np.float64)
    rot[:, 0, 0] = 1.0 - 2.0 * (yy + zz)
    rot[:, 0, 1] = 2.0 * (xy - wz)
    rot[:, 0, 2] = 2.0 * (xz + wy)
    rot[:, 1, 0] = 2.0 * (xy + wz)
    rot[:, 1, 1] = 1.0 - 2.0 * (xx + zz)
    rot[:, 1, 2] = 2.0 * (yz - wx)
    rot[:, 2, 0] = 2.0 * (xz - wy)
    rot[:, 2, 1] = 2.0 * (yz + wx)
    rot[:, 2, 2] = 1.0 - 2.0 * (xx + yy)
    return rot


def unpack_cov3d_symmetric(cov3d: np.ndarray) -> np.ndarray:
    """Unpack ``(N, 6)`` symmetric covariance ``[xx, xy, xz, yy, yz, zz]`` to ``(N, 3, 3)``."""
    c = np.asarray(cov3d, dtype=np.float64)
    if c.ndim != 2 or c.shape[1] != 6:
        raise ContractValidationError(f"cov3d must have shape (N, 6), got {c.shape}.")
    n = c.shape[0]
    mat = np.empty((n, 3, 3), dtype=np.float64)
    mat[:, 0, 0] = c[:, 0]
    mat[:, 0, 1] = c[:, 1]
    mat[:, 0, 2] = c[:, 2]
    mat[:, 1, 0] = c[:, 1]
    mat[:, 1, 1] = c[:, 3]
    mat[:, 1, 2] = c[:, 4]
    mat[:, 2, 0] = c[:, 2]
    mat[:, 2, 1] = c[:, 4]
    mat[:, 2, 2] = c[:, 5]
    return mat


def pack_cov3d_symmetric(cov_matrices: np.ndarray) -> np.ndarray:
    """Pack ``(N, 3, 3)`` symmetric covariance matrices to ``(N, 6)`` ``[xx, xy, xz, yy, yz, zz]``."""
    m = np.asarray(cov_matrices, dtype=np.float64)
    if m.ndim != 3 or m.shape[1:] != (3, 3):
        raise ContractValidationError(f"cov_matrices must have shape (N, 3, 3), got {m.shape}.")
    sym = 0.5 * (m + np.swapaxes(m, -1, -2))
    return np.stack(
        [
            sym[:, 0, 0],
            sym[:, 0, 1],
            sym[:, 0, 2],
            sym[:, 1, 1],
            sym[:, 1, 2],
            sym[:, 2, 2],
        ],
        axis=-1,
    ).astype(np.float64)


def covariance_from_scales_rotations(
    scales: np.ndarray,
    rotations_xyzw: np.ndarray,
) -> np.ndarray:
    """Build ``(N, 6)`` symmetric PSD covariance ``Sigma = R diag(s^2) R^T`` from scales & XYZW quaternions."""
    s = np.asarray(scales, dtype=np.float64)
    if s.ndim != 2 or s.shape[1] != 3:
        raise ContractValidationError(f"scales must have shape (N, 3), got {s.shape}.")
    if not bool(np.all(np.isfinite(s))) or bool(np.any(s < 0.0)):
        raise ContractValidationError("scales must be finite and non-negative.")
    rot = quat_xyzw_to_rotmat(rotations_xyzw)
    if rot.shape[0] != s.shape[0]:
        raise ContractValidationError(
            f"scales count ({s.shape[0]}) != rotations_xyzw count ({rot.shape[0]})."
        )
    scaled = rot * s[:, np.newaxis, :]
    cov_mat = np.matmul(scaled, np.swapaxes(scaled, -1, -2))
    return pack_cov3d_symmetric(cov_mat)


# ---------------------------------------------------------------------------
# RelightableGaussianSplatIR Container & Fail-Closed Validator (NEG-344-08)
# ---------------------------------------------------------------------------


def _coerce_float64_array(value: Any, name: str) -> np.ndarray:
    if value is None:
        raise ContractValidationError(f"{name} is required and cannot be None.")
    arr = np.asarray(value, dtype=np.float64)
    return arr


def _coerce_optional_float64_array(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    return np.asarray(value, dtype=np.float64)


def _coerce_uint32_array(value: Any, name: str) -> np.ndarray:
    if value is None:
        raise ContractValidationError(f"{name} is required and cannot be None.")
    raw = np.asarray(value)
    if raw.ndim != 1:
        raise ContractValidationError(f"{name} must be a 1D array of shape (N,), got {raw.shape}.")
    if np.issubdtype(raw.dtype, np.floating):
        if not bool(np.all(np.isfinite(raw))) or bool(np.any(raw < 0)):
            raise ContractValidationError(f"{name} must contain finite non-negative integers.")
        if not bool(np.all(np.floor(raw) == raw)):
            raise ContractValidationError(f"{name} must contain integer IDs.")
    elif np.issubdtype(raw.dtype, np.signedinteger):
        if bool(np.any(raw < 0)):
            raise ContractValidationError(f"{name} must be non-negative uint32 IDs.")
    elif not np.issubdtype(raw.dtype, np.unsignedinteger):
        raise ContractValidationError(f"{name} must be integer array, got dtype={raw.dtype}.")
    return raw.astype(np.uint32)


def _normalize_sh_coeffs_16(
    sh_coeffs: np.ndarray, sh_degree: int, num_gaussians: int
) -> np.ndarray:
    arr = np.asarray(sh_coeffs, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] != num_gaussians or arr.shape[2] != 3:
        raise ContractValidationError(
            f"sh_coeffs must have shape (N, 16, 3) (or (N, (sh_degree+1)^2, 3)), got {arr.shape}."
        )
    expected_k = _SH_COUNT_FOR_DEGREE.get(sh_degree)
    if expected_k is None:
        raise ContractValidationError(f"sh_degree must be an integer in 0..3, got {sh_degree!r}.")
    if arr.shape[1] == 16:
        return arr
    if arr.shape[1] == expected_k:
        padded = np.zeros((num_gaussians, 16, 3), dtype=np.float64)
        padded[:, :expected_k, :] = arr
        return padded
    raise ContractValidationError(
        f"sh_coeffs band dimension {arr.shape[1]} invalid for sh_degree={sh_degree} "
        f"(expected 16 or {expected_k})."
    )


class RelightableGaussianSplatIR(BaseModel):
    """First-class 3DGS Intermediate Representation (RFC 0166 / ``PLAN-0344`` ``PR-344-06``)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    spatial_meta: AssetSpatialMeta
    relight_mode: GaussianRelightMode
    working_colorspace: str = "ACEScg"
    style_profile_id: str = "canonical_acescg"
    sh_degree: int = 3
    positions: np.ndarray
    cov3d: np.ndarray
    opacities: np.ndarray
    sh_coeffs: np.ndarray
    cryptomatte_ids: np.ndarray
    albedo: np.ndarray | None = None
    normal: np.ndarray | None = None
    roughness: np.ndarray | None = None
    metallic: np.ndarray | None = None

    @model_validator(mode="before")
    @classmethod
    def _preprocess_inputs(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        out = dict(data)
        if out.get("spatial_meta") is None:
            raise ContractValidationError(
                "RelightableGaussianSplatIR requires non-null AssetSpatialMeta (NEG-344-08).",
                agent_fix_hint="Provide spatial_meta=AssetSpatialMeta.canonical() or an explicit DCC preset.",
            )
        # Allow building cov3d directly from scales + rotations_xyzw if cov3d is omitted.
        if out.get("cov3d") is None and "scales" in out and "rotations_xyzw" in out:
            scales = out.pop("scales")
            rotations_xyzw = out.pop("rotations_xyzw")
            out["cov3d"] = covariance_from_scales_rotations(scales, rotations_xyzw)
        else:
            out.pop("scales", None)
            out.pop("rotations_xyzw", None)

        if "positions" in out and out["positions"] is not None:
            out["positions"] = _coerce_float64_array(out["positions"], "positions")
        if "cov3d" in out and out["cov3d"] is not None:
            out["cov3d"] = _coerce_float64_array(out["cov3d"], "cov3d")
        if "opacities" in out and out["opacities"] is not None:
            out["opacities"] = _coerce_float64_array(out["opacities"], "opacities")
        if "sh_coeffs" in out and out["sh_coeffs"] is not None:
            sh_deg_raw = out.get("sh_degree", 3)
            pos_arr = out.get("positions")
            if (
                isinstance(sh_deg_raw, int)
                and not isinstance(sh_deg_raw, bool)
                and sh_deg_raw in _SH_COUNT_FOR_DEGREE
                and isinstance(pos_arr, np.ndarray)
                and pos_arr.ndim == 2
            ):
                out["sh_coeffs"] = _normalize_sh_coeffs_16(
                    out["sh_coeffs"], sh_deg_raw, int(pos_arr.shape[0])
                )
            else:
                out["sh_coeffs"] = _coerce_float64_array(out["sh_coeffs"], "sh_coeffs")
        if "cryptomatte_ids" in out and out["cryptomatte_ids"] is not None:
            out["cryptomatte_ids"] = _coerce_uint32_array(out["cryptomatte_ids"], "cryptomatte_ids")
        for pbr_key in ("albedo", "normal", "roughness", "metallic"):
            if pbr_key in out:
                out[pbr_key] = _coerce_optional_float64_array(out[pbr_key])
        return out

    @model_validator(mode="after")
    def _validate_ir(self) -> RelightableGaussianSplatIR:
        validate_relightable_gaussian_splat_ir(self)
        return self

    @property
    def num_gaussians(self) -> int:
        return int(self.positions.shape[0])

    @classmethod
    def from_scales_rotations(
        cls,
        *,
        spatial_meta: AssetSpatialMeta,
        relight_mode: GaussianRelightMode | str,
        positions: np.ndarray,
        scales: np.ndarray,
        rotations_xyzw: np.ndarray,
        opacities: np.ndarray,
        sh_coeffs: np.ndarray,
        cryptomatte_ids: np.ndarray | None = None,
        sh_degree: int = 3,
        working_colorspace: str = "ACEScg",
        style_profile_id: str = "canonical_acescg",
        albedo: np.ndarray | None = None,
        normal: np.ndarray | None = None,
        roughness: np.ndarray | None = None,
        metallic: np.ndarray | None = None,
    ) -> RelightableGaussianSplatIR:
        """Construct a ``RelightableGaussianSplatIR`` directly from scales and XYZW quaternions."""
        pos = np.asarray(positions, dtype=np.float64)
        n = int(pos.shape[0]) if pos.ndim >= 1 else 0
        cov3d = covariance_from_scales_rotations(scales, rotations_xyzw)
        ids = (
            np.arange(1, n + 1, dtype=np.uint32)
            if cryptomatte_ids is None
            else _coerce_uint32_array(cryptomatte_ids, "cryptomatte_ids")
        )
        mode = (
            relight_mode
            if isinstance(relight_mode, GaussianRelightMode)
            else GaussianRelightMode(relight_mode)
        )
        return cls(
            spatial_meta=spatial_meta,
            relight_mode=mode,
            working_colorspace=working_colorspace,
            style_profile_id=style_profile_id,
            sh_degree=sh_degree,
            positions=pos,
            cov3d=cov3d,
            opacities=np.asarray(opacities, dtype=np.float64),
            sh_coeffs=np.asarray(sh_coeffs, dtype=np.float64),
            cryptomatte_ids=ids,
            albedo=albedo,
            normal=normal,
            roughness=roughness,
            metallic=metallic,
        )

    def to_wire_dict(self) -> dict[str, Any]:
        """Serialize to ``gaussian_splat_ir.v1.json`` wire dict aligned with ``aether``."""
        validate_relightable_gaussian_splat_ir(self)
        payload: dict[str, Any] = {
            "schema_version": GAUSSIAN_SPLAT_IR_SCHEMA_VERSION,
            "contract_id": GAUSSIAN_SPLAT_IR_CONTRACT_ID,
            "format": GAUSSIAN_SPLAT_IR_FORMAT,
            "num_gaussians": self.num_gaussians,
            "spatial_meta": self.spatial_meta.to_wire_dict(),
            "relight_mode": self.relight_mode.value,
            "working_colorspace": self.working_colorspace,
            "style_profile_id": self.style_profile_id,
            "sh_degree": int(self.sh_degree),
            "positions": self.positions.tolist(),
            "cov3d": self.cov3d.tolist(),
            "opacities": self.opacities.tolist(),
            "sh_coeffs": self.sh_coeffs.tolist(),
            "cryptomatte_ids": [int(v) for v in self.cryptomatte_ids.tolist()],
        }
        if self.albedo is not None:
            payload["albedo"] = self.albedo.tolist()
        if self.normal is not None:
            payload["normal"] = self.normal.tolist()
        if self.roughness is not None:
            payload["roughness"] = self.roughness.tolist()
        if self.metallic is not None:
            payload["metallic"] = self.metallic.tolist()
        return payload

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize to strict JSON (forbids NaN/Inf) matching ``gaussian_splat_ir.v1.json``."""
        return json.dumps(self.to_wire_dict(), indent=indent, allow_nan=False)


def _validate_pbr_channel(
    arr: np.ndarray | None,
    name: str,
    expected_shape: tuple[int, ...],
    *,
    required: bool,
    value_range: tuple[float, float] | None = None,
    non_zero_vectors: bool = False,
) -> None:
    if arr is None:
        if required:
            raise ContractValidationError(
                f"kRelightablePBR requires non-null PBR channel '{name}' "
                "(forbid_silent_sh_as_pbr_relight / NEG-344-08).",
                agent_fix_hint=(
                    "Supply complete PBR channels (albedo, normal, roughness, metallic) "
                    "or set relight_mode=GaussianRelightMode.kBakedSH."
                ),
            )
        return
    if not isinstance(arr, np.ndarray):
        raise ContractValidationError(
            f"PBR channel '{name}' must be a NumPy ndarray, got {type(arr).__name__}."
        )
    if arr.shape != expected_shape:
        raise ContractValidationError(
            f"PBR channel '{name}' shape mismatch: expected {expected_shape}, got {arr.shape} (NEG-344-08)."
        )
    if not bool(np.all(np.isfinite(arr))):
        raise ContractValidationError(
            f"PBR channel '{name}' contains NaN or Inf values (NEG-344-08)."
        )
    if value_range is not None and arr.size > 0:
        lo, hi = value_range
        if bool(np.any(arr < lo - 1e-6)) or bool(np.any(arr > hi + 1e-6)):
            raise ContractValidationError(f"PBR channel '{name}' has values outside [{lo}, {hi}].")
    if non_zero_vectors and arr.size > 0:
        norms = np.linalg.norm(arr, axis=-1)
        if bool(np.any(norms <= 1e-6)):
            raise ContractValidationError(
                f"PBR channel '{name}' contains near-zero normal vector(s) (NEG-344-08)."
            )


def validate_relightable_gaussian_splat_ir(ir: RelightableGaussianSplatIR) -> bool:
    """Fail-closed contract validator for ``RelightableGaussianSplatIR`` (``NEG-344-08``).

    Raises ``ContractValidationError`` (subclass of ``ValueError``) if:
    1. ``spatial_meta`` is missing or invalid;
    2. ``relight_mode == kRelightablePBR`` while any PBR channel (``albedo``, ``normal``,
       ``roughness``, ``metallic``) is missing, misshaped, or contains NaN/Inf;
    3. Any 3D covariance matrix is non-PSD (min eigenvalue ``< -1e-6`` or negative
       determinant ``< -1e-12``) or contains NaN/Inf;
    4. ``sh_degree`` is outside ``0..3``, ``working_colorspace`` or ``style_profile_id``
       is empty, or any core array has mismatched shape / non-finite entries.
    """
    if not isinstance(ir, RelightableGaussianSplatIR):
        raise ContractValidationError(
            f"Expected RelightableGaussianSplatIR, got {type(ir).__name__}."
        )

    # 1. Mandatory valid AssetSpatialMeta (NEG-344-08)
    if ir.spatial_meta is None or not isinstance(ir.spatial_meta, AssetSpatialMeta):
        raise ContractValidationError(
            "RelightableGaussianSplatIR.spatial_meta is missing or invalid (NEG-344-08).",
            agent_fix_hint="Attach a valid AssetSpatialMeta before validation or export.",
        )
    ir.spatial_meta.validate()

    # 2. Relight mode, SH degree, and color/style metadata
    if not isinstance(ir.relight_mode, GaussianRelightMode):
        raise ContractValidationError(
            f"Invalid relight_mode {ir.relight_mode!r}; expected kBakedSH or kRelightablePBR."
        )
    if (
        isinstance(ir.sh_degree, bool)
        or not isinstance(ir.sh_degree, int)
        or not (0 <= ir.sh_degree <= 3)
    ):
        raise ContractValidationError(
            f"sh_degree must be an integer in 0..3, got {ir.sh_degree!r} (NEG-344-08)."
        )
    if not isinstance(ir.working_colorspace, str) or not ir.working_colorspace.strip():
        raise ContractValidationError(
            "working_colorspace must be a non-empty string (e.g. 'ACEScg')."
        )
    if not isinstance(ir.style_profile_id, str) or not ir.style_profile_id.strip():
        raise ContractValidationError(
            "style_profile_id must be a non-empty string (e.g. 'canonical_acescg')."
        )

    # 3. Core geometry / appearance arrays
    if (
        not isinstance(ir.positions, np.ndarray)
        or ir.positions.ndim != 2
        or ir.positions.shape[1] != 3
    ):
        raise ContractValidationError(
            f"positions must be an ndarray of shape (N, 3), got {getattr(ir.positions, 'shape', None)}."
        )
    if not bool(np.all(np.isfinite(ir.positions))):
        raise ContractValidationError("positions contains NaN or Inf values.")
    n = int(ir.positions.shape[0])

    if not isinstance(ir.cov3d, np.ndarray) or ir.cov3d.shape != (n, 6):
        raise ContractValidationError(
            f"cov3d must have shape ({n}, 6), got {getattr(ir.cov3d, 'shape', None)}."
        )
    if not bool(np.all(np.isfinite(ir.cov3d))):
        raise ContractValidationError("cov3d contains NaN or Inf values (NEG-344-08).")

    if not isinstance(ir.opacities, np.ndarray) or ir.opacities.shape != (n,):
        raise ContractValidationError(
            f"opacities must have shape ({n},), got {getattr(ir.opacities, 'shape', None)}."
        )
    if not bool(np.all(np.isfinite(ir.opacities))):
        raise ContractValidationError("opacities contains NaN or Inf values.")
    if n > 0 and (bool(np.any(ir.opacities < -1e-6)) or bool(np.any(ir.opacities > 1.0 + 1e-6))):
        raise ContractValidationError("opacities must lie within [0, 1].")

    if not isinstance(ir.sh_coeffs, np.ndarray) or ir.sh_coeffs.shape != (n, 16, 3):
        raise ContractValidationError(
            f"sh_coeffs must have shape ({n}, 16, 3), got {getattr(ir.sh_coeffs, 'shape', None)}."
        )
    if not bool(np.all(np.isfinite(ir.sh_coeffs))):
        raise ContractValidationError("sh_coeffs contains NaN or Inf values.")

    if not isinstance(ir.cryptomatte_ids, np.ndarray) or ir.cryptomatte_ids.shape != (n,):
        raise ContractValidationError(
            f"cryptomatte_ids must have shape ({n},), got {getattr(ir.cryptomatte_ids, 'shape', None)}."
        )

    # 4. Covariance PSD check (fail-closed on negative eigenvalues or negative determinant)
    if n > 0:
        cov_mat = unpack_cov3d_symmetric(ir.cov3d)
        eigvals = np.linalg.eigvalsh(cov_mat)
        min_eig = float(np.min(eigvals))
        dets = np.linalg.det(cov_mat)
        min_det = float(np.min(dets))
        if min_eig < _COV_MIN_EIGENVALUE_TOL or min_det < _COV_MIN_DET_TOL:
            raise ContractValidationError(
                f"Non-PSD covariance detected (min_eigenvalue={min_eig:.3e}, min_det={min_det:.3e}); "
                "all Gaussian covariances must be positive semidefinite (NEG-344-08).",
                agent_fix_hint="Construct cov3d via Sigma = R diag(s^2) R^T or B Sigma B^T / S^2.",
            )

    # 5. PBR channels check (fail-closed for kRelightablePBR; shape/finite checked if present)
    require_pbr = ir.relight_mode == GaussianRelightMode.kRelightablePBR
    _validate_pbr_channel(ir.albedo, "albedo", (n, 3), required=require_pbr, value_range=(0.0, 1e6))
    _validate_pbr_channel(ir.normal, "normal", (n, 3), required=require_pbr, non_zero_vectors=True)
    _validate_pbr_channel(
        ir.roughness, "roughness", (n,), required=require_pbr, value_range=(0.0, 1.0)
    )
    _validate_pbr_channel(
        ir.metallic, "metallic", (n,), required=require_pbr, value_range=(0.0, 1.0)
    )
    return True


# ---------------------------------------------------------------------------
# Exact O(3) Polar Reflection + SH Inversion Parity (-1)^l Transform
# ---------------------------------------------------------------------------


def transform_gaussian_splat_ir(
    ir: RelightableGaussianSplatIR,
    matrix_b: np.ndarray | Sequence[Sequence[float]],
    translation_m: np.ndarray | Sequence[float] = (0.0, 0.0, 0.0),
    render_space_scale_s: float = 1.0,
    *,
    target_spatial_meta: AssetSpatialMeta | None = None,
) -> RelightableGaussianSplatIR:
    """Transform a ``RelightableGaussianSplatIR`` under ``(B, t, S)`` with exact ``O(3)`` + SH parity.

    Applies:
    - Positions: ``p' = (B p + t) / S``
    - Covariances: ``Sigma' = (1 / S^2) B Sigma B^T`` (verified symmetric & PSD ``eig >= -1e-6``)
    - Real SH bands ``l=0..3``: SVD polar decomposition ``B = s * R_proper`` (``det(R_proper) == +1``,
      ``s = -1`` if ``det(B) < 0`` else ``+1``), rotating each band by ``D_l(R_proper)`` and
      multiplying odd bands (``l=1, 3``) by ``(-1)^l`` when ``det(B) < 0``!
    - PBR normals (when present): covariant transform ``(B^{-1})^T n`` renormalized to unit length.
    """
    validate_relightable_gaussian_splat_ir(ir)

    b = np.asarray(matrix_b, dtype=np.float64)
    det_sign, r_proper, _s_vals = polar_decompose_o3(b)

    t = np.asarray(translation_m, dtype=np.float64)
    if t.shape != (3,) or not bool(np.all(np.isfinite(t))):
        raise ContractValidationError(
            f"translation_m must be a finite (3,) vector, got shape={t.shape}."
        )
    if (
        isinstance(render_space_scale_s, bool)
        or not isinstance(render_space_scale_s, (int, float))
        or not math.isfinite(float(render_space_scale_s))
        or float(render_space_scale_s) <= 0.0
    ):
        raise ContractValidationError(
            f"render_space_scale_s must be finite and > 0, got {render_space_scale_s!r}."
        )
    s_scale = float(render_space_scale_s)
    inv_s = 1.0 / s_scale
    inv_s2 = inv_s * inv_s

    # 1. Positions: p' = (B p + t) / S
    pos_new = ((ir.positions @ b.T) + t[np.newaxis, :]) * inv_s

    # 2. Covariances: Sigma' = (1 / S^2) B Sigma B^T
    if ir.num_gaussians > 0:
        cov_mat = unpack_cov3d_symmetric(ir.cov3d)
        cov_new_mat = np.einsum("ij,njk,lk->nil", b, cov_mat, b) * inv_s2
        cov_new_mat = 0.5 * (cov_new_mat + np.swapaxes(cov_new_mat, -1, -2))
        eigvals = np.linalg.eigvalsh(cov_new_mat)
        if (
            not bool(np.all(np.isfinite(cov_new_mat)))
            or float(np.min(eigvals)) < _COV_MIN_EIGENVALUE_TOL
        ):
            raise ContractValidationError(
                f"Transformed covariance failed PSD check (min_eig={float(np.min(eigvals)):.3e})."
            )
        cov_new = pack_cov3d_symmetric(cov_new_mat)
    else:
        cov_new = ir.cov3d.copy()

    # 3. Spherical Harmonics: exact Wigner-D(R_proper) * (-1)^l on reflection
    sh_xform = compute_sh_o3_transform_matrix(r_proper, det_sign=det_sign)
    sh_new = np.einsum("ij,njc->nic", sh_xform, ir.sh_coeffs)

    # 4. PBR normals: covariant transform (B^{-1})^T n, renormalized
    normal_new: np.ndarray | None = None
    if ir.normal is not None:
        if ir.num_gaussians > 0:
            b_inv_t = np.linalg.inv(b).T
            n_raw = ir.normal @ b_inv_t.T
            n_norms = np.linalg.norm(n_raw, axis=-1, keepdims=True)
            if not bool(np.all(np.isfinite(n_norms))) or bool(np.any(n_norms <= 1e-12)):
                raise ContractValidationError("Transformed PBR normal degenerated to zero norm.")
            normal_new = n_raw / n_norms
        else:
            normal_new = ir.normal.copy()

    next_meta = (
        target_spatial_meta
        if target_spatial_meta is not None
        else ir.spatial_meta.model_copy(deep=True)
    )
    return RelightableGaussianSplatIR(
        spatial_meta=next_meta,
        relight_mode=ir.relight_mode,
        working_colorspace=ir.working_colorspace,
        style_profile_id=ir.style_profile_id,
        sh_degree=ir.sh_degree,
        positions=pos_new,
        cov3d=cov_new,
        opacities=ir.opacities.copy(),
        sh_coeffs=sh_new,
        cryptomatte_ids=ir.cryptomatte_ids.copy(),
        albedo=ir.albedo.copy() if ir.albedo is not None else None,
        normal=normal_new,
        roughness=ir.roughness.copy() if ir.roughness is not None else None,
        metallic=ir.metallic.copy() if ir.metallic is not None else None,
    )


def normalize_gaussian_splat_ir_to_canonical(
    ir: RelightableGaussianSplatIR,
    *,
    render_space_scale_s: float = 1.0,
) -> RelightableGaussianSplatIR:
    """Normalize an external-convention ``RelightableGaussianSplatIR`` into Canonical DervGen space."""
    validate_relightable_gaussian_splat_ir(ir)
    meta = ir.spatial_meta
    b_axes = meta.basis_matrix_to_canonical()
    mpu = float(meta.meters_per_unit)

    # Apply normalization order from asset_spatial_meta.v1.json (matching aether coordinate_converter.cc):
    # p_can = B * (mpu * R_piv^T * (p - pivot_offset_m / mpu))
    #       = (mpu * B * R_piv^T) * p - (B * R_piv^T * pivot_offset_m)
    rot_pivot = quat_xyzw_to_rotmat(np.asarray([meta.pivot_rotation_xyzw], dtype=np.float64))[0]
    b_rot = b_axes @ rot_pivot.T
    b_total = mpu * b_rot
    pivot_offset = np.asarray(meta.pivot_offset_m, dtype=np.float64)
    translation_m = -(b_rot @ pivot_offset)

    return transform_gaussian_splat_ir(
        ir,
        b_total,
        translation_m,
        render_space_scale_s=render_space_scale_s,
        target_spatial_meta=AssetSpatialMeta.canonical(),
    )


# ---------------------------------------------------------------------------
# Exporter & Lossless JSON Wire Roundtrip
# ---------------------------------------------------------------------------


def _infer_sh_degree_from_band_count(sh_band_count: int) -> int:
    if sh_band_count <= 0:
        return 0
    if sh_band_count <= 3:
        return 1
    if sh_band_count <= 8:
        return 2
    return 3


def export_gaussian_splat_ir_from_cloud(
    cloud: GaussianSplatCloud,
    *,
    spatial_meta: AssetSpatialMeta,
    relight_mode: GaussianRelightMode | str = GaussianRelightMode.kBakedSH,
    pbr_channels: Mapping[str, Any] | None = None,
    style_profile_id: str = "canonical_acescg",
    working_colorspace: str = "ACEScg",
    cryptomatte_ids: np.ndarray | Sequence[int] | None = None,
    output_path: str | Path | None = None,
) -> RelightableGaussianSplatIR:
    """Export a :class:`GaussianSplatCloud` into a wire-compatible ``RelightableGaussianSplatIR``.

    Converts ``GaussianSplatCloud`` WXYZ rotations + linear positive scales into symmetric
    ``(N, 6)`` PSD covariance matrices, assembles ``(N, 16, 3)`` SH coefficients, validates
    all ``NEG-344-08`` invariants fail-closed, and writes ``gaussian_splat_ir.v1.json`` when
    ``output_path`` is provided.
    """
    if not isinstance(cloud, GaussianSplatCloud):
        raise ContractValidationError(
            f"cloud must be a GaussianSplatCloud, got {type(cloud).__name__}."
        )
    if spatial_meta is None or not isinstance(spatial_meta, AssetSpatialMeta):
        raise ContractValidationError(
            "export_gaussian_splat_ir_from_cloud requires a valid AssetSpatialMeta (NEG-344-08)."
        )
    spatial_meta.validate()

    mode = (
        relight_mode
        if isinstance(relight_mode, GaussianRelightMode)
        else GaussianRelightMode(relight_mode)
    )
    n = cloud.num_gaussians
    positions = np.asarray(cloud.xyz, dtype=np.float64)
    scales = np.asarray(cloud.scales, dtype=np.float64)
    rots_wxyz = np.asarray(cloud.rotations, dtype=np.float64)
    if rots_wxyz.ndim != 2 or rots_wxyz.shape != (n, 4):
        raise ContractValidationError(
            f"cloud.rotations must have shape ({n}, 4), got {rots_wxyz.shape}."
        )
    # GaussianSplatCloud stores WXYZ; wire & AssetSpatialMeta use XYZW.
    rots_xyzw = np.concatenate([rots_wxyz[:, 1:4], rots_wxyz[:, 0:1]], axis=-1)
    cov3d = covariance_from_scales_rotations(scales, rots_xyzw)
    opacities = np.asarray(cloud.opacities, dtype=np.float64).reshape(n)

    sh_dc = np.asarray(cloud.sh_dc, dtype=np.float64)
    if sh_dc.shape != (n, 3):
        raise ContractValidationError(f"cloud.sh_dc must have shape ({n}, 3), got {sh_dc.shape}.")
    sh_coeffs = np.zeros((n, 16, 3), dtype=np.float64)
    sh_coeffs[:, 0, :] = sh_dc
    k_rest = cloud.sh_band_count
    if cloud.sh_rest is not None and k_rest > 0:
        sh_rest = np.asarray(cloud.sh_rest, dtype=np.float64)
        k_copy = min(k_rest, 15)
        sh_coeffs[:, 1 : 1 + k_copy, :] = sh_rest[:, :k_copy, :]
    sh_degree = _infer_sh_degree_from_band_count(k_rest)

    ids = (
        np.arange(1, n + 1, dtype=np.uint32)
        if cryptomatte_ids is None
        else _coerce_uint32_array(cryptomatte_ids, "cryptomatte_ids")
    )

    albedo: np.ndarray | None = None
    normal: np.ndarray | None = None
    roughness: np.ndarray | None = None
    metallic: np.ndarray | None = None
    if pbr_channels is not None:
        if not isinstance(pbr_channels, Mapping):
            raise ContractValidationError(
                f"pbr_channels must be a mapping, got {type(pbr_channels).__name__}."
            )
        albedo = _coerce_optional_float64_array(pbr_channels.get("albedo"))
        normal = _coerce_optional_float64_array(pbr_channels.get("normal"))
        roughness = _coerce_optional_float64_array(pbr_channels.get("roughness"))
        metallic = _coerce_optional_float64_array(pbr_channels.get("metallic"))

    ir = RelightableGaussianSplatIR(
        spatial_meta=spatial_meta,
        relight_mode=mode,
        working_colorspace=working_colorspace,
        style_profile_id=style_profile_id,
        sh_degree=sh_degree,
        positions=positions,
        cov3d=cov3d,
        opacities=opacities,
        sh_coeffs=sh_coeffs,
        cryptomatte_ids=ids,
        albedo=albedo,
        normal=normal,
        roughness=roughness,
        metallic=metallic,
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(ir.to_json(indent=2), encoding="utf-8")

    return ir


def load_gaussian_splat_ir_json(path_or_text: str | Path) -> RelightableGaussianSplatIR:
    """Load and validate a ``gaussian_splat_ir.v1.json`` file path or JSON text losslessly."""
    if isinstance(path_or_text, Path):
        raw_text = path_or_text.read_text(encoding="utf-8")
    elif isinstance(path_or_text, str):
        stripped = path_or_text.lstrip()
        if stripped.startswith("{"):
            raw_text = path_or_text
        else:
            raw_text = Path(path_or_text).read_text(encoding="utf-8")
    else:
        raise ContractValidationError(
            f"path_or_text must be str or Path, got {type(path_or_text).__name__}."
        )

    try:
        doc = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ContractValidationError(f"Invalid GaussianSplatIR JSON payload: {exc}") from exc

    if not isinstance(doc, Mapping):
        raise ContractValidationError("GaussianSplatIR JSON root must be an object.")

    spatial_raw = doc.get("spatial_meta")
    if spatial_raw is None:
        raise ContractValidationError(
            "GaussianSplatIR JSON missing required 'spatial_meta' object (NEG-344-08)."
        )
    spatial_meta = AssetSpatialMeta.from_wire_dict(spatial_raw)

    relight_raw = doc.get("relight_mode")
    try:
        relight_mode = GaussianRelightMode(relight_raw)
    except ValueError as exc:
        raise ContractValidationError(
            f"Invalid relight_mode {relight_raw!r} in GaussianSplatIR JSON (NEG-344-08)."
        ) from exc

    pbr_block = doc.get("pbr") if isinstance(doc.get("pbr"), Mapping) else {}
    albedo = doc.get("albedo", pbr_block.get("albedo"))
    normal = doc.get("normal", pbr_block.get("normal"))
    roughness = doc.get("roughness", pbr_block.get("roughness"))
    metallic = doc.get("metallic", pbr_block.get("metallic"))

    ir = RelightableGaussianSplatIR(
        spatial_meta=spatial_meta,
        relight_mode=relight_mode,
        working_colorspace=doc.get("working_colorspace", ""),
        style_profile_id=doc.get("style_profile_id", ""),
        sh_degree=doc.get("sh_degree", -1),
        positions=doc.get("positions"),
        cov3d=doc.get("cov3d"),
        opacities=doc.get("opacities"),
        sh_coeffs=doc.get("sh_coeffs"),
        cryptomatte_ids=doc.get("cryptomatte_ids"),
        albedo=albedo,
        normal=normal,
        roughness=roughness,
        metallic=metallic,
    )
    validate_relightable_gaussian_splat_ir(ir)
    return ir


__all__ = [
    "FORBIDDEN_UNIT_ALIASES",
    "GAUSSIAN_SPLAT_IR_CONTRACT_ID",
    "GAUSSIAN_SPLAT_IR_FORMAT",
    "GAUSSIAN_SPLAT_IR_SCHEMA_VERSION",
    "LENGTH_UNIT_ALIASES",
    "LENGTH_UNIT_METERS",
    "AssetSpatialMeta",
    "GaussianRelightMode",
    "RelightableGaussianSplatIR",
    "SpatialConvention",
    "basis_matrix_from_axes",
    "compute_sh_o3_transform_matrix",
    "covariance_from_scales_rotations",
    "evaluate_real_sh_basis_l3",
    "export_gaussian_splat_ir_from_cloud",
    "load_gaussian_splat_ir_json",
    "normalize_gaussian_splat_ir_to_canonical",
    "pack_cov3d_symmetric",
    "polar_decompose_o3",
    "quat_xyzw_to_rotmat",
    "resolve_length_unit",
    "transform_gaussian_splat_ir",
    "unpack_cov3d_symmetric",
    "validate_relightable_gaussian_splat_ir",
]
