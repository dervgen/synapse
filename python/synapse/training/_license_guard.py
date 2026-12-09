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
from synapse.models.decontam import WEB_ANTI_DISTILLATION_PROVENANCE

__all__ = [
    "COMMERCIAL_SPDX_ALLOWLIST",
    "FORBIDDEN_LICENSE_PREFIXES",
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
                or cand.startswith("nano_banana")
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
            if cand in WEB_ANTI_DISTILLATION_PROVENANCE or cand.startswith("nano_banana"):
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
    """Unconditionally block cross-model training/distillation (NEG-HM01 & NEG-EV03 Web ToS).

    - Web synthetic outputs (``nano_banana_3_web``, ``ai_generated_web``,
      ``google_ai_studio_web``, ``gemini_web``) are unconditionally blocked for ALL
      training targets (``training_allowed=False``, NEG-EV03 / RV-469-06).
    - HY-Motion outputs are blocked for all targets except ``hy_motion_derivative`` (NEG-HM01).
    """
    if _is_web_anti_distillation_source(
        license_spdx=license_spdx,
        source_model_id=source_model_id,
    ):
        raise ContractValidationError(
            f"[{context}] Blocked web-generated evaluation asset (source_model_id={source_model_id!r}, "
            f"license={license_spdx!r}) from training/distillation (training_allowed=False / NEG-EV03).",
            agent_fix_hint=(
                "Web-generated evaluation assets (e.g. nano_banana_3_web / ai_generated_web) are "
                "strictly eval-only and must never enter LoRA/DPO/GRPO training datasets."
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
    require_license_metadata: bool = False,
    target_model_family: str | None = None,
    context: str = "training",
) -> None:
    """Fail closed (ExitCode 10) on anti-distillation violations or non-commercial training data.

    Args:
        license_spdx: Optional SPDX license identifier (e.g. ``"CC0-1.0"``, ``"Apache-2.0"``).
        source_model_id: Optional upstream source/teacher model ID (e.g. ``"gvhmr_motion"``).
        commercial_only: When ``True`` (default), enforces strict commercial allowlist & model
            denylist. When ``False``, bypasses commercial restriction for research-only runs
            while STILL enforcing unconditional anti-distillation rules (``NEG-HM01``).
        require_license_metadata: When ``True`` and ``commercial_only=True``, missing/empty
            *license_spdx* is also rejected with :class:`ContractValidationError`.
        target_model_family: Optional destination model family being trained (only
            ``"hy_motion_derivative"`` may consume HY-Motion outputs).
        context: Human-readable pipeline stage/caller label included in error messages.

    Raises:
        ContractValidationError: ExitCode 10 on anti-distillation violation, disallowed SPDX
            license, forbidden non-commercial source model, or missing required license metadata.
    """
    assert_anti_distillation_policy(
        license_spdx=license_spdx,
        source_model_id=source_model_id,
        target_model_family=target_model_family,
        context=context,
    )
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
