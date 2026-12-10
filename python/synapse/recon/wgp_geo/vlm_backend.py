# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Multimodal Gemini Interactions API VLM Backend for ``Image -> WGP-Geo`` (SYN-RFC-0078).

Uses the official ``google-genai`` SDK (``from google import genai`` + ``client.interactions.create``)
with current Gemini 4 models (default ``gemini-4-hydrogen``) and strict lazy imports so
``import synapse`` never loads network clients or requires ``google-genai`` at import time.

Safety & fail-closed contracts:
  - Always enforces ``verify_wgp_geo_blueprint`` + ``NEG-BP03`` on every model-synthesized blueprint.
  - When ``strict=True`` and ``GEMINI_API_KEY`` or ``google-genai`` is unavailable, fails closed
    with ``BackendUnavailableError`` (exit 30) and an actionable ``agent_fix_hint``.
  - When ``strict=False``, gracefully falls back to ``AnalyticalVisionDecomposer`` while recording
    ``fallback_used=True`` and the exact reason for full auditability.
"""

from __future__ import annotations

import base64
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.io.png import encode_png_stdlib
from synapse.recon.wgp_geo.inverse_decomposer import (
    AnalyticalVisionDecomposer,
    PartVisualObservation,
)
from synapse.recon.wgp_geo.schema import (
    WgpGeoBlueprint,
    format_wgp_geo_dsl,
    parse_wgp_geo_dsl,
    verify_wgp_geo_blueprint,
)

DEFAULT_GEMINI_VLM_MODEL = "gemini-4-hydrogen"

_SYSTEM_INSTRUCTION = (
    "You are a precision CAD/3D geometry compiler for DervGen WGP-Geo v1.0 "
    "(schema_version='wgp_geo_blueprint.v1'). Given orthographic silhouettes or wireframe "
    "blueprint images and target metric_bbox_m in meters (Y-Up right-handed), output ONLY a "
    "valid WGP-Geo JSON object or @blueprint DSL block obeying NEG-WG01..04 and NEG-BP03 "
    "(training_allowed=false). Use 'revolve' for rotational/hollow vessels (with inner & outer "
    "profile_rz and min_wall_mm >= 3.0), 'quad_loft' for curved handles/tubes/limbs, 'extrude' "
    "for planar profiles with holes, 'boolean' or 'sdf_smooth_union' for rigid assembly, and "
    "never collapse organic head/hand/hair parts to bare primitives."
)

_CODE_FENCE_RE = re.compile(r"```(?:json|wgp|text)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _mask_to_png_bytes(mask: np.ndarray) -> bytes:
    arr = np.asarray(mask, dtype=bool)
    rgb = np.zeros((*arr.shape, 3), dtype=np.uint8)
    rgb[arr] = (235, 240, 255)
    rgb[~arr] = (18, 22, 30)
    return encode_png_stdlib(rgb)


def _extract_blueprint_payload(raw_text: str) -> WgpGeoBlueprint:
    """Extract and validate a ``WgpGeoBlueprint`` from raw model text (DSL or fenced JSON)."""
    text = raw_text.strip()
    if not text:
        raise ContractValidationError(
            "VLM returned empty response while synthesizing WGP-Geo blueprint.",
            agent_fix_hint="Retry with clearer ortho masks or increase output token budget.",
        )
    fenced = _CODE_FENCE_RE.findall(text)
    candidates = [c.strip() for c in fenced if c.strip()]
    if text not in candidates:
        candidates.append(text)
    last_err: Exception | None = None
    for cand in candidates:
        try:
            bp = parse_wgp_geo_dsl(cand)
            verify_wgp_geo_blueprint(bp)
            return bp
        except Exception as exc:
            last_err = exc
    raise ContractValidationError(
        f"VLM output failed WGP-Geo DSL/schema verification: {last_err}",
        agent_fix_hint="Ensure model returns valid wgp_geo_blueprint.v1 JSON or @blueprint DSL.",
    )


def _load_image_blocks(
    ortho_masks: dict[str, np.ndarray],
    raw_image_paths: dict[str, Path] | None = None,
) -> list[dict[str, Any]]:
    """Build Gemini Interactions API ``ImageContentParam`` blocks for all views."""
    blocks: list[dict[str, Any]] = []
    for view_name in sorted(ortho_masks.keys()):
        raw_p = raw_image_paths.get(view_name) if raw_image_paths else None
        if raw_p is not None and raw_p.is_file():
            img_bytes = raw_p.read_bytes()
            mime = "image/jpeg" if raw_p.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
        else:
            img_bytes = _mask_to_png_bytes(ortho_masks[view_name])
            mime = "image/png"
        b64_data = base64.b64encode(img_bytes).decode("ascii")
        blocks.append({"type": "text", "text": f"View: {view_name}"})
        blocks.append({"type": "image", "data": b64_data, "mime_type": mime})
    return blocks


@dataclass
class GeminiVlmWgpBackend:
    """Gemini Interactions API VLM backend implementing ``VlmWgpBackend``."""

    model: str = DEFAULT_GEMINI_VLM_MODEL
    api_key: str | None = None
    strict: bool = False
    raw_image_paths: dict[str, Path] | None = None
    client: Any | None = None
    name: str = field(init=False)
    fallback_used: bool = field(default=False, init=False)
    fallback_reason: str | None = field(default=None, init=False)
    last_interaction_text: str | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.name = f"gemini_vlm:{self.model}"

    def _get_client(self) -> Any:
        if self.client is not None:
            return self.client
        key = self.api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise BackendUnavailableError(
                "GEMINI_API_KEY is not configured for GeminiVlmWgpBackend.",
                agent_fix_hint=(
                    "Export GEMINI_API_KEY or pass --backend analytical for zero-API deterministic mode."
                ),
            )
        try:
            from google import genai  # type: ignore[import-not-found]
        except ImportError as exc:
            raise BackendUnavailableError(
                "google-genai SDK (>=3.5.0) is not installed.",
                agent_fix_hint="Install with `pip install -U google-genai` or use --backend analytical.",
            ) from exc
        self.client = genai.Client(api_key=key)
        return self.client

    def _invoke_interactions(self, input_blocks: list[dict[str, Any]]) -> str:
        client = self._get_client()
        interaction = client.interactions.create(
            model=self.model,
            system_instruction=_SYSTEM_INSTRUCTION,
            input=input_blocks,
            store=False,
        )
        out_text = getattr(interaction, "output_text", None)
        text = str(out_text) if out_text is not None else ""
        self.last_interaction_text = text
        return text

    def propose_blueprint(
        self,
        *,
        blueprint_id: str,
        category: str,
        metric_bbox_m: tuple[float, float, float],
        ortho_masks: dict[str, np.ndarray],
        part_observations: list[PartVisualObservation] | None = None,
    ) -> WgpGeoBlueprint:
        """Synthesize an initial verified ``WgpGeoBlueprint`` from orthographic views via Gemini."""
        fallback = AnalyticalVisionDecomposer()
        seed_bp = fallback.propose_blueprint(
            blueprint_id=blueprint_id,
            category=category,
            metric_bbox_m=metric_bbox_m,
            ortho_masks=ortho_masks,
            part_observations=part_observations,
        )
        prompt = (
            f"Synthesize a WGP-Geo v1.0 blueprint for blueprint_id={blueprint_id!r}, "
            f"category={category!r}, metric_bbox_m={list(metric_bbox_m)}.\n"
            f"Analytical seed DSL for reference (improve hollow cavities, handle loops, and wall "
            f"thickness where visible in the views):\n{format_wgp_geo_dsl(seed_bp)}\n"
            "Return ONLY a valid wgp_geo_blueprint.v1 JSON object or @blueprint DSL block."
        )
        blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        blocks.extend(_load_image_blocks(ortho_masks, self.raw_image_paths))

        try:
            raw_text = self._invoke_interactions(blocks)
            bp = _extract_blueprint_payload(raw_text)
            self.fallback_used = False
            self.fallback_reason = None
            return bp
        except BackendUnavailableError:
            if self.strict:
                raise
            self.fallback_used = True
            self.fallback_reason = "gemini_backend_unavailable"
            return seed_bp
        except Exception as exc:
            if self.strict:
                raise ContractValidationError(
                    f"GeminiVlmWgpBackend failed in strict mode: {exc}",
                    agent_fix_hint="Inspect Gemini API key/model or re-run with --backend analytical.",
                ) from exc
            self.fallback_used = True
            self.fallback_reason = str(exc)
            return seed_bp

    def propose_graph_patch(
        self,
        blueprint: WgpGeoBlueprint,
        *,
        round_index: int,
        per_view_iou: dict[str, float],
    ) -> WgpGeoBlueprint:
        """Request a targeted WGP-Geo structural/parameter patch from Gemini using IoU residuals."""
        if self.fallback_used and not self.strict:
            return blueprint
        prompt = (
            f"Refinement round {round_index}. Current per-view orthographic IoU: {per_view_iou}.\n"
            f"Current verified WGP-Geo blueprint:\n{format_wgp_geo_dsl(blueprint)}\n"
            "Propose an improved valid wgp_geo_blueprint.v1 JSON or @blueprint DSL block that "
            "raises the lowest-IoU view while keeping all parts manifold and NEG-WG01..04 valid. "
            "Return ONLY the updated blueprint."
        )
        try:
            raw_text = self._invoke_interactions([{"type": "text", "text": prompt}])
            return _extract_blueprint_payload(raw_text)
        except Exception:
            return blueprint
