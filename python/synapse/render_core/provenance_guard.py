# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Perceptual / VLM judge provenance firewall (PLAN-0239 R239-F07 / NEG-239-10).

Prevents Tier-S CPU software-clay / ``preview_sw`` / Null-RHI outputs from ever
being scored by perceptual encoders (``DINOv2``, ``LPIPS``, ``CLIP``) or VLM defect
critics (``Visual-JEV``, ``QuadJevCritic``, ``FaceJevCritic``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from synapse.errors import BackendUnavailableError

SOFTWARE_CLAY_PROVENANCE: str = "software_clay_tier_s"
SOFTWARE_PREVIEW_FIDELITIES: frozenset[str] = frozenset(
    {
        "preview_sw",
        "software_clay",
        "software_clay_tier_s",
        "software_rasterizer",
        "null",
        "null_rhi",
        "mock_rasterizer",
    }
)


def tag_software_clay_meta(meta: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Attach canonical Tier-S software-clay provenance tags to a metadata dictionary."""
    out = dict(meta) if meta is not None else {}
    out["renderer_fidelity"] = "preview_sw"
    out["provenance"] = SOFTWARE_CLAY_PROVENANCE
    return out


def _detect_software_clay_token(item: Any) -> str | None:
    if isinstance(item, str):
        low = item.strip().lower()
        for tok in (
            "software_clay",
            "preview_sw",
            "software_rasterizer",
            "null_rhi",
            "renderer=preview_sw",
            "provenance=software_clay",
        ):
            if tok in low:
                return tok
        return None
    if isinstance(item, Mapping):
        for key in ("provenance", "renderer_fidelity", "renderer_backend", "renderer"):
            val = str(item.get(key, "")).strip().lower()
            if val in SOFTWARE_PREVIEW_FIDELITIES or (
                val and _detect_software_clay_token(val) is not None
            ):
                return f"{key}={val}"
        return None
    for attr in ("provenance", "renderer_fidelity", "renderer_backend"):
        raw = getattr(item, attr, None)
        if isinstance(raw, str):
            low_attr = raw.strip().lower()
            if low_attr in SOFTWARE_PREVIEW_FIDELITIES or (
                low_attr and _detect_software_clay_token(low_attr) is not None
            ):
                return f"{attr}={low_attr}"
    return None


def assert_real_pbr_for_perceptual_judge(
    image_or_meta: Any,
    *,
    strict_real: bool = True,
    judge_name: str = "perceptual_judge",
) -> None:
    """Fail closed (Exit 30) if Tier-S software-clay outputs reach perceptual/VLM judges."""
    if not strict_real or image_or_meta is None:
        return
    views_attr = getattr(image_or_meta, "views", None)
    if isinstance(views_attr, Mapping):
        for seq in views_attr.values():
            assert_real_pbr_for_perceptual_judge(
                seq, strict_real=strict_real, judge_name=judge_name
            )
        return
    if isinstance(image_or_meta, Mapping):
        hit_top = _detect_software_clay_token(image_or_meta)
        if hit_top is not None:
            raise BackendUnavailableError(
                f"NEG-239-10 violation: {judge_name} rejected Tier-S software-clay render "
                f"({hit_top}); real PBR rendering via fulgur (Vulkan/D3D12/Metal) or caelum-core "
                "is required for perceptual/VLM scoring.",
                agent_fix_hint=(
                    "Render multi-view PBR frames via fulgur.headless.render_multiview_pbr_aovs "
                    "or caelum-core before invoking DINOv2, LPIPS, CLIP, Visual-JEV, or FaceJevCritic."
                ),
            )
        for val in image_or_meta.values():
            if isinstance(val, (Mapping, list, tuple, set, frozenset, str)) or isinstance(
                getattr(val, "views", None), Mapping
            ):
                assert_real_pbr_for_perceptual_judge(
                    val, strict_real=strict_real, judge_name=judge_name
                )
        return
    items: Sequence[Any] = (
        tuple(image_or_meta)
        if isinstance(image_or_meta, (list, tuple, set, frozenset))
        else (image_or_meta,)
    )
    for it in items:
        if it is None:
            continue
        if isinstance(it, (Mapping, list, tuple, set, frozenset)) or isinstance(
            getattr(it, "views", None), Mapping
        ):
            assert_real_pbr_for_perceptual_judge(
                tuple(it) if isinstance(it, (set, frozenset)) else it,
                strict_real=strict_real,
                judge_name=judge_name,
            )
            continue
        hit = _detect_software_clay_token(it)
        if hit is not None:
            raise BackendUnavailableError(
                f"NEG-239-10 violation: {judge_name} rejected Tier-S software-clay render "
                f"({hit}); real PBR rendering via fulgur (Vulkan/D3D12/Metal) or caelum-core "
                "is required for perceptual/VLM scoring.",
                agent_fix_hint=(
                    "Render multi-view PBR frames via fulgur.headless.render_multiview_pbr_aovs "
                    "or caelum-core before invoking DINOv2, LPIPS, CLIP, Visual-JEV, or FaceJevCritic."
                ),
                details={
                    "judge_name": judge_name,
                    "detected_provenance": hit,
                    "redline": "NEG-239-10",
                },
            )


__all__ = [
    "SOFTWARE_CLAY_PROVENANCE",
    "SOFTWARE_PREVIEW_FIDELITIES",
    "assert_real_pbr_for_perceptual_judge",
    "tag_software_clay_meta",
]
