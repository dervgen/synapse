"""Shared SPDX commercial license & non-commercial model guard for training pipelines.

Enforces ``PR-M88-07`` / ``NEG-M88-07`` commercial isolation across:
- ``FeatureStoreBuilder`` (``feature_store.py``)
- ``LocalDPOPairConstructor`` (``local_dpo.py``)
- ``UiDistillationPackager`` (``ui_causal_distillation.py``)
- ``StatelessLoRATrainer`` (``trainer.py``)

All violations fail closed with :class:`~synapse.errors.ContractValidationError`
(ExitCode 10).
"""

from __future__ import annotations

import re

from synapse.errors import ContractValidationError

__all__ = [
    "COMMERCIAL_SPDX_ALLOWLIST",
    "FORBIDDEN_LICENSE_PREFIXES",
    "NON_COMMERCIAL_SOURCE_MODELS",
    "assert_commercial_training_license",
    "is_commercial_spdx_license",
    "is_non_commercial_source_model",
]

COMMERCIAL_SPDX_ALLOWLIST: frozenset[str] = frozenset(
    {
        "CC0-1.0",
        "MIT",
        "Apache-2.0",
        "BSD-3-Clause",
        "BSD-2-Clause",
        "CC-BY-4.0",
        "ISC",
    }
)

_COMMERCIAL_SPDX_LOWER: frozenset[str] = frozenset(
    item.lower() for item in COMMERCIAL_SPDX_ALLOWLIST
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
        "diffusion_renderer",
        "hunyuan3d",
        "hunyuan3d_part",
        "hairstep_strand_v1",
        "arcface_r100",
        "smirk",
        "hamer",
        "decloth",
        "dust3r_sam2",
        "composable_human",
        "meshanything_v2",
        "meshanythingv2",
    }
)


def is_commercial_spdx_license(license_spdx: str) -> bool:
    """Return ``True`` iff *license_spdx* is in :data:`COMMERCIAL_SPDX_ALLOWLIST`."""
    raw = license_spdx.strip()
    if not raw:
        return False
    lower = raw.lower()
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


def assert_commercial_training_license(
    license_spdx: str | None = None,
    source_model_id: str | None = None,
    *,
    commercial_only: bool = True,
    require_license_metadata: bool = False,
    context: str = "training",
) -> None:
    """Fail closed (ExitCode 10) when non-commercial data or model enters commercial training.

    Args:
        license_spdx: Optional SPDX license identifier (e.g. ``"CC0-1.0"``, ``"Apache-2.0"``).
        source_model_id: Optional upstream source/teacher model ID (e.g. ``"gvhmr_motion"``).
        commercial_only: When ``True`` (default), enforces strict commercial allowlist & model
            denylist. When ``False``, bypasses commercial restriction for research-only runs.
        require_license_metadata: When ``True`` and ``commercial_only=True``, missing/empty
            *license_spdx* is also rejected with :class:`ContractValidationError`.
        context: Human-readable pipeline stage/caller label included in error messages.

    Raises:
        ContractValidationError: ExitCode 10 on disallowed SPDX license, forbidden
            non-commercial source model, or missing required license metadata.
    """
    if not commercial_only:
        return

    if license_spdx is None or not str(license_spdx).strip():
        if require_license_metadata:
            raise ContractValidationError(
                f"[{context}] Missing required SPDX license metadata under commercial_only=True.",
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
