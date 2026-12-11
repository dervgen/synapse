# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Single Source of Truth (SSOT) for commercial SPDX allowlists & anti-distillation policy.

Consolidates all commercial license allowlists, forbidden non-commercial/copyleft
tokens, non-commercial upstream model IDs, and unconditional anti-distillation rules
(``NEG-HM01``, ``NEG-EV03``, ``NEG-M88-07``, ``NEG-V8-02``) into one Tier-1 module.

Every training, RL, dataset-ingestion, benchmark, and reconstruction module in
``synapse`` MUST import SPDX constants and policy validators from this module rather
than defining local allowlist copies.
"""

from __future__ import annotations

import re

from synapse.errors import ContractValidationError
from synapse.models.decontam import WEB_ANTI_DISTILLATION_PROVENANCE

__all__ = [
    "COMMERCIAL_SPDX_ALLOWLIST",
    "EXTERNAL_DATASET_SPDX_ALLOWLIST",
    "FORBIDDEN_LICENSE_PREFIXES",
    "INTERNAL_COMMERCIAL_LICENSES",
    "NON_COMMERCIAL_SOURCE_MODELS",
    "NO_CROSS_MODEL_TRAINING_LICENSES",
    "NO_CROSS_MODEL_TRAINING_MODELS",
    "WEB_ANTI_DISTILLATION_PROVENANCE",
    "assert_anti_distillation_policy",
    "assert_commercial_training_license",
    "is_anti_distillation_restricted_source",
    "is_commercial_spdx_license",
    "is_non_commercial_source_model",
]

# Canonical permissive open-source SPDX identifiers cleared for commercial training & assets.
COMMERCIAL_SPDX_ALLOWLIST: frozenset[str] = frozenset(
    {
        "CC0-1.0",
        "MIT",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "CC-BY-4.0",
        "ISC",
        "ODC-By-1.0",
        "Unlicense",
        "MPL-2.0",
    }
)

# Permissive aliases encountered in external dataset manifests (e.g. Objaverse/GSO/Thingi10K).
EXTERNAL_DATASET_SPDX_ALLOWLIST: frozenset[str] = COMMERCIAL_SPDX_ALLOWLIST | frozenset({"CC0"})

# First-party / studio-owned commercial license tokens (valid only for internal/licensed assets).
INTERNAL_COMMERCIAL_LICENSES: frozenset[str] = frozenset(
    {
        "DERVGEN-INTERNAL",
        "Proprietary-DervGen",
        "Commercial-Licensed",
    }
)

_COMMERCIAL_SPDX_LOWER: frozenset[str] = frozenset(
    item.lower() for item in COMMERCIAL_SPDX_ALLOWLIST
)
_INTERNAL_LICENSES_LOWER: frozenset[str] = frozenset(
    item.lower() for item in INTERNAL_COMMERCIAL_LICENSES
)

FORBIDDEN_LICENSE_PREFIXES: tuple[str, ...] = (
    "cc-by-nc",
    "sfu-academic",
    "adobe-mixamo",
    "research-nc",
    "gpl",
    "agpl",
    "lgpl",
    "proprietary",
)

_FORBIDDEN_LICENSE_RE = re.compile(
    r"(?:^|[\s\-_/])(?:nc|gpl|agpl|lgpl|non[-_ ]?commercial|academic|proprietary)(?:$|[\s\-_/0-9.])",
    re.IGNORECASE,
)

NON_COMMERCIAL_SOURCE_MODELS: frozenset[str] = frozenset(
    {
        "gvhmr_motion",
        "gvhmr",
        "motion_extract",
        "diffusion_renderer",
        "diffusion_renderer_cosmos_7b",
        "hunyuan3d",
        "hunyuan3d_part",
        "hairstep_strand_v1",
        "arcface_r100",
        "smirk",
        "smirk_flame_fit",
        "vhap_flame_fit",
        "ffhq_uv_inpaint",
        "hifi3d_pbr_skin",
        "hamer",
        "decloth",
        "dust3r_sam2",
        "composable_human",
        "meshanything_v2",
        "meshanything-v2",
        "meshanythingv2",
        "hy_motion_1_0",
        "hy_motion_1_0_lite",
        "hy_motion",
        "hymotion",
    }
)

# Models whose upstream community license unconditionally forbids cross-model training
# or distillation even in non-commercial internal research (Tencent HY-Motion 1.0 §5(b)).
NO_CROSS_MODEL_TRAINING_MODELS: frozenset[str] = frozenset(
    {
        "hy_motion_1_0",
        "hy_motion_1_0_lite",
        "hy_motion",
        "hymotion",
        "tencent_hy_motion",
        "hy_motion_1.0",
        "hy_motion_1.0_lite",
    }
)

NO_CROSS_MODEL_TRAINING_LICENSES: tuple[str, ...] = ("tencent-hy-motion",)


def is_commercial_spdx_license(
    license_spdx: str,
    *,
    allow_internal: bool = False,
) -> bool:
    """Return ``True`` iff *license_spdx* is an approved commercial SPDX identifier."""
    raw = license_spdx.strip()
    if not raw:
        return False
    lower = raw.lower()
    if allow_internal and lower in _INTERNAL_LICENSES_LOWER:
        return True
    if any(lower.startswith(prefix) for prefix in FORBIDDEN_LICENSE_PREFIXES):
        return False
    if _FORBIDDEN_LICENSE_RE.search(raw):
        return False
    return lower in _COMMERCIAL_SPDX_LOWER


def _normalize_model_id_candidates(source_model_id: str) -> tuple[str, ...]:
    raw = source_model_id.strip().lower()
    if not raw:
        return ()
    norm_us = raw.replace("-", "_")
    tail = norm_us.rsplit("/", 1)[-1]
    return (raw, norm_us, tail)


def is_non_commercial_source_model(source_model_id: str) -> bool:
    """Return ``True`` if *source_model_id* matches a known non-commercial upstream model."""
    for cand in _normalize_model_id_candidates(source_model_id):
        if cand in NON_COMMERCIAL_SOURCE_MODELS:
            return True
    return False


def is_anti_distillation_restricted_source(
    *,
    license_spdx: str | None = None,
    source_model_id: str | None = None,
) -> bool:
    """Return ``True`` if source metadata triggers unconditional anti-distillation (NEG-HM01 / NEG-EV03)."""
    if source_model_id is not None and str(source_model_id).strip():
        for cand in _normalize_model_id_candidates(str(source_model_id)):
            if (
                cand in NO_CROSS_MODEL_TRAINING_MODELS
                or cand in WEB_ANTI_DISTILLATION_PROVENANCE
                or cand.startswith("hy_motion")
                or "nano_banana" in cand
            ):
                return True
    if license_spdx is not None and str(license_spdx).strip():
        lic_low = str(license_spdx).strip().lower()
        if any(tok in lic_low for tok in NO_CROSS_MODEL_TRAINING_LICENSES):
            return True
        if lic_low.replace("-", "_") in WEB_ANTI_DISTILLATION_PROVENANCE:
            return True
    return False


def _is_web_anti_distillation_source(
    *,
    license_spdx: str | None = None,
    source_model_id: str | None = None,
) -> bool:
    if source_model_id is not None and str(source_model_id).strip():
        for cand in _normalize_model_id_candidates(str(source_model_id)):
            if cand in WEB_ANTI_DISTILLATION_PROVENANCE or "nano_banana" in cand:
                return True
    if license_spdx is not None and str(license_spdx).strip():
        lic_norm = str(license_spdx).strip().lower().replace("-", "_")
        if lic_norm in WEB_ANTI_DISTILLATION_PROVENANCE:
            return True
    return False


def assert_anti_distillation_policy(
    license_spdx: str | None = None,
    source_model_id: str | None = None,
    *,
    target_model_family: str | None = None,
    context: str = "training",
) -> None:
    """Unconditionally block cross-model training/distillation (NEG-HM01 & NEG-EV03 Web ToS)."""
    if _is_web_anti_distillation_source(
        license_spdx=license_spdx,
        source_model_id=source_model_id,
    ):
        raise ContractValidationError(
            f"[{context}] Blocked web-generated evaluation asset (source_model_id={source_model_id!r}, "
            f"license={license_spdx!r}) from training/distillation (training_allowed=False / NEG-EV03).",
            agent_fix_hint=(
                "Nano Banana / web-generated assets (e.g. nano_banana_3_web, gemini-nano-banana-3, "
                "ai_generated_web) are strictly eval/inference-only and must never enter "
                "LoRA/DPO/GRPO/RSI training datasets."
            ),
            details={
                "source_model_id": source_model_id,
                "license_spdx": license_spdx,
                "target_model_family": target_model_family,
                "rule": "NEG-EV03",
            },
        )
    if not is_anti_distillation_restricted_source(
        license_spdx=license_spdx,
        source_model_id=source_model_id,
    ):
        return
    norm_target = (target_model_family or "").strip().lower()
    if norm_target == "hy_motion_derivative":
        return
    raise ContractValidationError(
        f"[{context}] Blocked HY-Motion source/output (source_model_id={source_model_id!r}, "
        f"license={license_spdx!r}) from training/distilling non-HY-Motion model family "
        f"{target_model_family!r} (Tencent HY-Motion 1.0 License §5(b) / NEG-HM01).",
        agent_fix_hint=(
            "Remove HY-Motion provenance samples from Wan2.1/LocalDPO/FlowGRPO/JevCritic/LoRA "
            "training datasets, or target 'hy_motion_derivative' exclusively."
        ),
        details={
            "source_model_id": source_model_id,
            "license_spdx": license_spdx,
            "target_model_family": target_model_family,
            "rule": "NEG-HM01",
        },
    )


def assert_commercial_training_license(
    license_spdx: str | None = None,
    source_model_id: str | None = None,
    *,
    commercial_only: bool = True,
    require_license_metadata: bool | None = None,
    target_model_family: str | None = None,
    context: str = "training",
) -> None:
    """Fail closed (ExitCode 10) on anti-distillation violations or non-commercial training data.

    Under ``commercial_only=True``, ``require_license_metadata`` defaults to ``True``
    so unlabeled samples cannot silently bypass the commercial firewall (``NEG-V8-02``).
    """
    assert_anti_distillation_policy(
        license_spdx=license_spdx,
        source_model_id=source_model_id,
        target_model_family=target_model_family,
        context=context,
    )
    if not commercial_only:
        return

    eff_require_meta = (
        bool(commercial_only)
        if require_license_metadata is None
        else bool(require_license_metadata)
    )

    if license_spdx is None or not str(license_spdx).strip():
        if eff_require_meta:
            raise ContractValidationError(
                f"[{context}] Missing required SPDX license metadata under commercial_only=True (NEG-V8-02).",
                agent_fix_hint=(
                    f"Provide license_spdx from commercial allowlist: "
                    f"{sorted(COMMERCIAL_SPDX_ALLOWLIST)}."
                ),
            )
    else:
        spdx_str = str(license_spdx).strip()
        if not is_commercial_spdx_license(spdx_str):
            raise ContractValidationError(
                f"[{context}] Disallowed non-commercial or unapproved SPDX license "
                f"'{spdx_str}' under commercial_only=True (NEG-M88-07).",
                agent_fix_hint=(
                    f"Replace non-commercial sample with an approved commercial SPDX license "
                    f"({sorted(COMMERCIAL_SPDX_ALLOWLIST)}) or explicitly opt into research mode "
                    "with commercial_only=False."
                ),
            )

    if source_model_id is not None and str(source_model_id).strip():
        model_str = str(source_model_id).strip()
        if is_non_commercial_source_model(model_str):
            raise ContractValidationError(
                f"[{context}] Disallowed non-commercial source model '{model_str}' "
                "under commercial_only=True (NEG-M88-07).",
                agent_fix_hint=(
                    f"Remove data/outputs derived from non-commercial model '{model_str}' "
                    "and substitute a commercial-safe alternative (e.g. wham_comm, open_delight, "
                    "trellis2, wan4_open) or set commercial_only=False for research-only runs."
                ),
            )
