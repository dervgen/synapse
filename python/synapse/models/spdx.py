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

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from synapse.errors import AntiDistillationViolationError, ContractValidationError
from synapse.models.decontam import WEB_ANTI_DISTILLATION_PROVENANCE

__all__ = [
    "CLOSED_CLOUD_ANTI_DISTILLATION_PROVIDERS",
    "COMMERCIAL_SPDX_ALLOWLIST",
    "EXTERNAL_DATASET_SPDX_ALLOWLIST",
    "FORBIDDEN_LICENSE_PREFIXES",
    "INTERNAL_COMMERCIAL_LICENSES",
    "NON_COMMERCIAL_SOURCE_MODELS",
    "NO_CROSS_MODEL_TRAINING_LICENSES",
    "NO_CROSS_MODEL_TRAINING_MODELS",
    "WEB_ANTI_DISTILLATION_PROVENANCE",
    "assert_anti_distillation_policy",
    "assert_asset_sidecar_training_allowed",
    "assert_commercial_training_license",
    "assert_sidecar_training_allowed",
    "discover_sidecar_meta_paths",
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
    "minimax-community",
    "minimax-h3-community",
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
        "wham",
        "multi_hmr",
        "buddi",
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
        "minimax_m3",
        "minimax_m3_mxfp8",
        "minimax_m3_1_flash",
        "minimax_m3.1_flash",
        "minimax_h3",
        "minimax_h3_image",
        "minimax_h3_image_pe",
        "minimax_music3",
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

# Closed-source cloud-HTTP providers whose ToS forbid training/distillation (ExitCode 42).
CLOSED_CLOUD_ANTI_DISTILLATION_PROVIDERS: frozenset[str] = frozenset(
    {
        "gemini-nano-banana-3",
        "gemini_nano_banana_3",
        "qwen4-max",
        "qwen4_max",
        "minimax-m4",
        "minimax_m4",
    }
)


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


def _is_closed_api_nb3_source(
    *,
    license_spdx: str | None = None,
    source_model_id: str | None = None,
) -> bool:
    """Return ``True`` if source metadata matches a closed-API anti-distillation provider."""
    if source_model_id is not None and str(source_model_id).strip():
        for cand in _normalize_model_id_candidates(str(source_model_id)):
            if (
                cand in CLOSED_CLOUD_ANTI_DISTILLATION_PROVIDERS
                or cand.startswith("gemini_nano_banana")
                or cand.startswith("gemini-nano-banana")
            ):
                return True
    if license_spdx is not None and str(license_spdx).strip():
        lic_norm = str(license_spdx).strip().lower().replace("-", "_")
        if (
            lic_norm.startswith("gemini_nano_banana")
            or lic_norm in CLOSED_CLOUD_ANTI_DISTILLATION_PROVIDERS
            or lic_norm == "proprietary_cloud_api"
        ):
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


def discover_sidecar_meta_paths(asset_path: Path | str) -> tuple[Path, ...]:
    """Return existing sibling ``.meta.json`` sidecar paths for *asset_path* in deterministic order."""
    path = Path(asset_path)
    candidates: list[Path] = []
    if path.name.lower().endswith(".meta.json") and path.is_file():
        candidates.append(path)
        return tuple(candidates)

    exact = Path(f"{path}.meta.json")
    if exact.is_file():
        candidates.append(exact)

    if path.suffix:
        stem_sidecar = path.with_suffix(".meta.json")
        if stem_sidecar not in candidates and stem_sidecar.is_file():
            candidates.append(stem_sidecar)
        low_name = path.name.lower()
        for compound_suffix in (".fmesh.bin", ".tar.zst", ".tar.gz"):
            if low_name.endswith(compound_suffix):
                base_stem = path.name[: -len(compound_suffix)]
                compound_sidecar = path.with_name(f"{base_stem}.meta.json")
                if compound_sidecar not in candidates and compound_sidecar.is_file():
                    candidates.append(compound_sidecar)

    if path.is_dir():
        for child in sorted(path.glob("*.meta.json")):
            if child.is_file() and child not in candidates:
                candidates.append(child)

    return tuple(candidates)


def assert_sidecar_training_allowed(
    meta: Mapping[str, Any],
    *,
    context: str = "",
) -> None:
    """Mechanically reject sidecar metadata marked non-trainable or sourced from Nano Banana 3.

    Raises :class:`AntiDistillationViolationError` (``ExitCode 42`` / ``NEG-241-07a``)
    whenever ``meta`` (or a nested ``provenance`` mapping) declares
    ``training_allowed is False`` or ``source_provider == "gemini-nano-banana-3"``.
    """
    prefix = f"[{context}] " if context else ""
    provenance = meta.get("provenance")
    prov_map: Mapping[str, Any] | None = provenance if isinstance(provenance, Mapping) else None

    training_flag = meta.get("training_allowed")
    if training_flag is False or (
        prov_map is not None and prov_map.get("training_allowed") is False
    ):
        raise AntiDistillationViolationError(
            f"{prefix}Sidecar metadata forbids model training/distillation (training_allowed=False / NEG-241-07a).",
            agent_fix_hint=(
                "Exclude all artifacts with sidecar training_allowed=False from training, "
                "fine-tuning, LoRA, DPO, GRPO, or distillation corpora."
            ),
            details={
                "context": context,
                "training_allowed": False,
                "source_provider": meta.get("source_provider"),
                "rule": "NEG-241-07a",
            },
        )

    provider_candidates: list[str] = []
    if isinstance(provenance, str) and provenance.strip():
        provider_candidates.append(provenance.strip())
    for key in ("source_provider", "source", "source_model_id"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            provider_candidates.append(val.strip())
        if prov_map is not None:
            pval = prov_map.get(key)
            if isinstance(pval, str) and pval.strip():
                provider_candidates.append(pval.strip())

    for provider in provider_candidates:
        norm = provider.lower()
        if (
            norm == "gemini-nano-banana-3"
            or _is_closed_api_nb3_source(source_model_id=provider)
            or _is_web_anti_distillation_source(source_model_id=provider)
        ):
            raise AntiDistillationViolationError(
                f"{prefix}Sidecar metadata carries closed-API anti-distillation provider "
                f"{provider!r} (NEG-241-07a / NEG-EV03).",
                agent_fix_hint=(
                    "Remove all gemini-nano-banana-3 / closed-API derived artifacts from "
                    "training or distillation datasets."
                ),
                details={
                    "context": context,
                    "source_provider": provider,
                    "training_allowed": False,
                    "rule": "NEG-241-07a",
                },
            )


def assert_asset_sidecar_training_allowed(
    asset_path: Path | str,
    *,
    context: str = "",
) -> None:
    """Auto-discover sibling ``.meta.json`` sidecar(s) for *asset_path* and enforce ExitCode 42 guard."""
    for sidecar_path in discover_sidecar_meta_paths(asset_path):
        try:
            raw_obj = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ContractValidationError(
                f"[{context or 'training'}] Failed to read/parse sidecar metadata '{sidecar_path}': {exc}",
                agent_fix_hint="Ensure sibling .meta.json sidecar contains valid UTF-8 JSON.",
                details={"sidecar_path": str(sidecar_path), "context": context},
            ) from exc
        if not isinstance(raw_obj, Mapping):
            raise ContractValidationError(
                f"[{context or 'training'}] Sidecar metadata '{sidecar_path}' must be a JSON object.",
                agent_fix_hint="Store sidecar metadata as a JSON mapping with training_allowed/source_provider.",
                details={"sidecar_path": str(sidecar_path), "context": context},
            )
        assert_sidecar_training_allowed(raw_obj, context=context or str(sidecar_path))


def assert_anti_distillation_policy(
    license_spdx: str | None = None,
    source_model_id: str | None = None,
    *,
    target_model_family: str | None = None,
    context: str = "training",
    sidecar_meta: Mapping[str, Any] | None = None,
    asset_path: Path | str | None = None,
) -> None:
    """Unconditionally block cross-model training/distillation (NEG-HM01, NEG-EV03 & NEG-241-07a)."""
    if sidecar_meta is not None:
        assert_sidecar_training_allowed(sidecar_meta, context=context)
    if asset_path is not None:
        assert_asset_sidecar_training_allowed(asset_path, context=context)
    if _is_closed_api_nb3_source(
        license_spdx=license_spdx,
        source_model_id=source_model_id,
    ):
        raise AntiDistillationViolationError(
            f"[{context}] Blocked closed-API Nano Banana source (source_model_id={source_model_id!r}, "
            f"license={license_spdx!r}) from training/distillation (training_allowed=False / NEG-241-07a).",
            agent_fix_hint=(
                "Exclude all gemini-nano-banana-3 / closed-API derived artifacts from "
                "LoRA/DPO/GRPO/RSI training or distillation datasets."
            ),
            details={
                "source_model_id": source_model_id,
                "license_spdx": license_spdx,
                "target_model_family": target_model_family,
                "training_allowed": False,
                "rule": "NEG-241-07a",
            },
        )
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
    sidecar_meta: Mapping[str, Any] | None = None,
    asset_path: Path | str | None = None,
) -> None:
    """Fail closed on anti-distillation violations (ExitCode 42/10) or non-commercial training data (ExitCode 10).

    Under ``commercial_only=True``, ``require_license_metadata`` defaults to ``True``
    so unlabeled samples cannot silently bypass the commercial firewall (``NEG-V8-02``).
    When ``sidecar_meta`` or ``asset_path`` is provided, sibling ``.meta.json`` sidecars
    are automatically discovered and validated via :func:`assert_sidecar_training_allowed`.
    """
    assert_anti_distillation_policy(
        license_spdx=license_spdx,
        source_model_id=source_model_id,
        target_model_family=target_model_family,
        context=context,
        sidecar_meta=sidecar_meta,
        asset_path=asset_path,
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
