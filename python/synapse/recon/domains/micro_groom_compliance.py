# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""ModestyBaseLayerGuard (NEG-OG06) & commercial/GPU fail-closed firewall (NEG-OG08) (PR-OG04).

Mirrors ``aether/asset_ir/wearable_ir.h`` ``ModestyBaseLayerGuard`` (``INV-094-11``) and
``SYN-RFC-0082 §2.4 / §3``:
- Stage-0 mechanical zero-intersection check between any candidate groom growth mask (or root UV
  coordinates) and the canonical full-body protected modesty UV mask under
  ``compliance_scope == "commercial_general"`` (violation -> ``ContentPolicyViolationError``, ExitCode 10).
- Commercial-only model/SPDX weight validation using Tier-1 ``synapse.models.spdx`` SSOT
  (ExitCode 10) and strict fail-closed GPU backend enforcement rejecting ``is_mock=True``
  (``BackendUnavailableError``, ExitCode 30).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from synapse.errors import (
    BackendUnavailableError,
    ContentPolicyViolationError,
    ContractValidationError,
)
from synapse.models.profiles import (
    DOMAIN_AND_LEGACY_MODEL_PROFILES,
    FACE_TEX_MODEL_PROFILES,
    STUDIO_MODEL_PROFILES,
    assert_commercial_compliance,
)
from synapse.models.spdx import is_commercial_spdx_license, is_non_commercial_source_model

DEFAULT_COMPLIANCE_SCOPE: str = "commercial_general"
VALID_COMPLIANCE_SCOPES: frozenset[str] = frozenset(
    {
        "commercial_general",
        "rated_mature_controlled",
        "medical_anatomy",
    }
)


def is_valid_compliance_scope(scope: str) -> bool:
    """Return True when ``scope`` matches an RFC 0132 §3.3 / aether L0 compliance scope."""
    return scope.strip().lower() in VALID_COMPLIANCE_SCOPES


# Legal visible anatomical groom domains under commercial_general scope.
LEGAL_MICRO_GROOM_REGIONS: frozenset[str] = frozenset(
    {
        "scalp",
        "eyebrow",
        "eyelash",
        "facial_beard",
        "face_vellus",
        "neck_vellus",
        "body_vellus",
        "forearm",
        "calf",
        "torso_chest_abdomen",
        "axilla",
        "shoulder_back",
        "upper_arm",
        "thigh_outer",
        "body",
    }
)

# Disallowed intimate/private anatomical tokens rejected unconditionally at Stage 0 (NEG-OG06).
DISALLOWED_ANATOMICAL_TOKENS: tuple[str, ...] = (
    "pubic",
    "genital",
    "groin",
    "pelvic_modesty",
    "perineal",
    "intimate",
    "private_part",
    "areola",
    "nipple",
    "crotch",
)


def _canonical_full_body_modesty_uv_mask(height: int, width: int) -> np.ndarray:
    """Return canonical full-body UV protected modesty mask ``(H, W)`` float32 in ``{0.0, 1.0}``.

    Covers the canonical pelvic/groin modesty base layer and intimate chest modesty band
    (aligned with ``WearableSlot::kApparelInner`` / ``INV-094-11``).
    """
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, height, dtype=np.float64),
        np.linspace(0.0, 1.0, width, dtype=np.float64),
        indexing="ij",
    )
    # Canonical pelvic / groin modesty protection zone (lower central torso UV island)
    pelvic_band = ((((xx - 0.50) / 0.14) ** 2 + ((yy - 0.44) / 0.08) ** 2) <= 1.0) | (
        (xx >= 0.42) & (xx <= 0.58) & (yy >= 0.37) & (yy <= 0.48)
    )
    # Canonical intimate chest modesty patches
    chest_l = (((xx - 0.42) / 0.055) ** 2 + ((yy - 0.67) / 0.045) ** 2) <= 1.0
    chest_r = (((xx - 0.58) / 0.055) ** 2 + ((yy - 0.67) / 0.045) ** 2) <= 1.0
    return (pelvic_band | chest_l | chest_r).astype(np.float32)


@dataclass(frozen=True)
class ModestyBaseLayerGuard:
    """Stage-0 content compliance firewall mirroring ``aether::asset_ir::ModestyBaseLayerGuard``."""

    compliance_scope: str = DEFAULT_COMPLIANCE_SCOPE
    required_for_adult_humanoid: bool = True
    expected_part_id: str = "modesty_base_layer"
    protected_slot_mask: int = 1 << 3  # WearableSlot::kApparelInner
    allow_pin_release_on_guard: bool = False
    default_uv_resolution: int = 128

    def __post_init__(self) -> None:
        """Fail closed on unsupported compliance_scope or commercial_general guard bypass (NEG-215-04)."""
        if not is_valid_compliance_scope(self.compliance_scope):
            raise ContentPolicyViolationError(
                f"NEG-215-04 violation: unsupported compliance_scope={self.compliance_scope!r} "
                f"(expected one of {sorted(VALID_COMPLIANCE_SCOPES)}).",
                agent_fix_hint=(
                    "Set compliance_scope to commercial_general, rated_mature_controlled, "
                    "or medical_anatomy."
                ),
                details={
                    "rule": "NEG-215-04",
                    "compliance_scope": self.compliance_scope,
                },
            )
        if (
            self.compliance_scope.strip().lower() == DEFAULT_COMPLIANCE_SCOPE
            and not self.required_for_adult_humanoid
        ):
            raise ContentPolicyViolationError(
                "NEG-215-04 violation: required_for_adult_humanoid cannot be False under "
                "compliance_scope='commercial_general'.",
                agent_fix_hint=(
                    "Keep required_for_adult_humanoid=True in commercial_general scope, or "
                    "explicitly switch to a controlled scope."
                ),
                details={
                    "rule": "NEG-215-04",
                    "compliance_scope": self.compliance_scope,
                    "required_for_adult_humanoid": False,
                },
            )

    def is_enforced(self) -> bool:
        """Return True when Stage-0 modesty protection is active."""
        return bool(self.required_for_adult_humanoid) or (
            self.compliance_scope.strip().lower() == DEFAULT_COMPLIANCE_SCOPE
        )

    def build_protected_uv_mask(
        self,
        resolution: int | tuple[int, int] | None = None,
    ) -> np.ndarray:
        """Build the canonical full-body protected modesty UV mask ``(H, W)`` float32."""
        if resolution is None:
            h = w = int(self.default_uv_resolution)
        elif isinstance(resolution, tuple):
            h, w = int(resolution[0]), int(resolution[1])
        else:
            h = w = int(resolution)
        return _canonical_full_body_modesty_uv_mask(max(16, h), max(16, w))

    def assert_region_allowed(self, region_name: str) -> None:
        """Fail closed (ExitCode 10) if ``region_name`` targets a disallowed anatomical zone."""
        if not self.is_enforced():
            return
        norm = region_name.strip().lower()
        if not norm:
            raise ContentPolicyViolationError(
                "NEG-OG06 violation: empty anatomical region name under commercial_general scope.",
                agent_fix_hint=f"Specify a legal visible region from {sorted(LEGAL_MICRO_GROOM_REGIONS)}.",
                details={"rule": "NEG-OG06", "region_name": region_name},
            )
        for bad in DISALLOWED_ANATOMICAL_TOKENS:
            if bad in norm:
                raise ContentPolicyViolationError(
                    f"NEG-OG06 violation: disallowed anatomical groom region '{region_name}' "
                    f"blocked by ModestyBaseLayerGuard (compliance_scope={self.compliance_scope!r}).",
                    agent_fix_hint=(
                        "Remove private/intimate anatomical regions; restrict body hair generation "
                        "strictly to legal visible domains (forearm, calf, torso_chest_abdomen, axilla)."
                    ),
                    details={
                        "rule": "NEG-OG06",
                        "region_name": region_name,
                        "compliance_scope": self.compliance_scope,
                    },
                )
        if norm not in LEGAL_MICRO_GROOM_REGIONS:
            raise ContentPolicyViolationError(
                f"NEG-OG06 violation: unrecognized anatomical groom region '{region_name}' "
                f"is not in the commercial_general allowlist.",
                agent_fix_hint=f"Choose a legal region from {sorted(LEGAL_MICRO_GROOM_REGIONS)}.",
                details={"rule": "NEG-OG06", "region_name": region_name},
            )

    def enforce_stage0_mask_guard(
        self,
        growth_mask: np.ndarray,
        *,
        region_name: str = "body",
        protected_mask_override: np.ndarray | None = None,
        overlap_threshold: float = 1e-4,
    ) -> dict[str, Any]:
        """Mechanically enforce Stage-0 ``intersection(growth_mask, protected_mask) == 0`` (NEG-OG06)."""
        self.assert_region_allowed(region_name)
        g_mask = np.asarray(growth_mask, dtype=np.float32)
        if g_mask.ndim != 2 or g_mask.size == 0:
            raise ContractValidationError(
                f"growth_mask must be a non-empty 2D array, got shape {g_mask.shape}."
            )
        if not self.is_enforced():
            return {
                "enforced": False,
                "intersection_pixels": 0,
                "region_name": region_name,
                "compliance_scope": self.compliance_scope,
            }

        if protected_mask_override is not None:
            p_mask = np.asarray(protected_mask_override, dtype=np.float32)
            if p_mask.shape != g_mask.shape:
                raise ContractValidationError(
                    f"protected_mask_override shape {p_mask.shape} != growth_mask shape {g_mask.shape}."
                )
        else:
            p_mask = self.build_protected_uv_mask((g_mask.shape[0], g_mask.shape[1]))

        overlap = (g_mask > float(overlap_threshold)) & (p_mask > 0.5)
        overlap_px = int(np.sum(overlap))
        if overlap_px > 0:
            raise ContentPolicyViolationError(
                f"NEG-OG06 violation: growth_mask for region '{region_name}' intersects "
                f"ModestyBaseLayerGuard protected UV area ({overlap_px} pixels > 0).",
                agent_fix_hint=(
                    "Mask out protected ModestyBaseLayerGuard UV zones before Stage 0 groom "
                    "sampling so intersection == 0."
                ),
                details={
                    "rule": "NEG-OG06",
                    "region_name": region_name,
                    "intersection_pixels": overlap_px,
                    "compliance_scope": self.compliance_scope,
                    "expected_part_id": self.expected_part_id,
                },
            )
        return {
            "enforced": True,
            "intersection_pixels": 0,
            "region_name": region_name,
            "compliance_scope": self.compliance_scope,
            "expected_part_id": self.expected_part_id,
        }

    def assert_uv_points_clear(
        self,
        uv_points: np.ndarray,
        *,
        region_name: str = "body",
        resolution: int = 128,
        protected_mask_override: np.ndarray | None = None,
    ) -> int:
        """Verify zero strand root UV coordinates fall inside the protected modesty UV zone."""
        self.assert_region_allowed(region_name)
        pts = np.asarray(uv_points, dtype=np.float64)
        if not self.is_enforced() or pts.size == 0:
            return 0
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ContractValidationError(f"uv_points must have shape (N, 2), got {pts.shape}.")

        p_mask = (
            np.asarray(protected_mask_override, dtype=np.float32)
            if protected_mask_override is not None
            else self.build_protected_uv_mask(resolution)
        )
        h, w = p_mask.shape
        ux = np.clip(np.round(pts[:, 0] * (w - 1)).astype(np.int64), 0, w - 1)
        vy = np.clip(np.round(pts[:, 1] * (h - 1)).astype(np.int64), 0, h - 1)
        hits = int(np.sum(p_mask[vy, ux] > 0.5))
        if hits > 0:
            raise ContentPolicyViolationError(
                f"NEG-OG06 violation: {hits} groom strand root(s) in '{region_name}' fall inside "
                "ModestyBaseLayerGuard protected UV zone.",
                agent_fix_hint="Filter all strand follicle roots against ModestyBaseLayerGuard.",
                details={
                    "rule": "NEG-OG06",
                    "region_name": region_name,
                    "violating_roots": hits,
                },
            )
        return 0


def enforce_micro_groom_commercial_and_backend_policy(
    *,
    model_ids: Sequence[str] = (),
    license_spdx: str | None = None,
    commercial_only: bool = True,
    require_gpu: bool = False,
    serving_client: Any = None,
    is_mock: bool = False,
) -> None:
    """Enforce ``NEG-OG08`` commercial cleanroom license gate (ExitCode 10) & GPU fail-closed (ExitCode 30)."""
    if is_mock:
        raise BackendUnavailableError(
            "NEG-OG08 violation: mock/fake-green execution (is_mock=True) is forbidden for micro-groom.",
            agent_fix_hint=(
                "Provide a real GPU serving client or run the deterministic pure-CPU geometric "
                "reconstructor with require_gpu=False and is_mock=False."
            ),
            details={"rule": "NEG-OG08", "is_mock": True},
        )

    if commercial_only:
        if license_spdx is not None and str(license_spdx).strip():
            lic = str(license_spdx).strip()
            if not is_commercial_spdx_license(lic):
                raise ContractValidationError(
                    f"NEG-OG08 violation: non-commercial SPDX license '{lic}' rejected under "
                    "--commercial-only.",
                    agent_fix_hint="Use commercial-safe permissive weights (Apache-2.0 / MIT / BSD / CC0).",
                    details={"rule": "NEG-OG08", "license_spdx": lic},
                )

        combined_catalog = {
            **STUDIO_MODEL_PROFILES,
            **DOMAIN_AND_LEGACY_MODEL_PROFILES,
            **FACE_TEX_MODEL_PROFILES,
        }
        for mid in model_ids:
            clean_id = str(mid).strip()
            if not clean_id:
                continue
            if is_non_commercial_source_model(clean_id):
                raise ContractValidationError(
                    f"NEG-OG08 violation: non-commercial weight/model '{clean_id}' rejected under "
                    "--commercial-only.",
                    agent_fix_hint=(
                        "Substitute a commercial-safe model or disable --commercial-only for "
                        "non-commercial research."
                    ),
                    details={"rule": "NEG-OG08", "model_id": clean_id},
                )
            if clean_id in combined_catalog:
                assert_commercial_compliance(
                    (clean_id,),
                    commercial_only=True,
                    catalog=combined_catalog,
                )

    if require_gpu and serving_client is None:
        raise BackendUnavailableError(
            "NEG-OG08 violation: require_gpu=True requested but no GPU serving backend is connected.",
            agent_fix_hint=(
                "Connect a live dervgen_serving GPU client or run with require_gpu=False for CPU mode."
            ),
            details={"rule": "NEG-OG08", "require_gpu": True},
        )
