# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Multimodal Gemini Interactions API VLM Backend for ``Image -> WGP-Geo`` (SYN-RFC-0078).

Safety & fail-closed contracts (hardened in PR-M97-07):
  - Enforces ``verify_wgp_geo_blueprint`` + ``NEG-BP03`` on every synthesized blueprint and
    unconditionally stamps ``provenance=BlueprintProvenance(source="gemini_vlm", training_allowed=False)``.
  - Keeps ``api_key`` hidden from ``repr()`` / logs and enforces bounded image reads, timeouts,
    and output-token caps.
  - Propagates ``hollow_cavity`` and ``front_ink_mask`` into both the analytical seed and fallback.
  - Fails closed in ``strict=True`` mode across both ``propose_blueprint`` and ``propose_graph_patch``.
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.io.png import encode_png_stdlib
from synapse.recon.blueprint.schema import BlueprintProvenance
from synapse.recon.wgp_geo.inverse_decomposer import (
    AnalyticalVisionDecomposer,
    HollowCavitySpec,
    PartVisualObservation,
)
from synapse.recon.wgp_geo.schema import (
    WgpGeoBlueprint,
    format_wgp_geo_dsl,
    parse_wgp_geo_dsl,
    verify_wgp_geo_blueprint,
)

DEFAULT_GEMINI_VLM_MODEL = "gemini-4-hydrogen"
DEFAULT_MAX_IMAGE_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_OUTPUT_TOKENS = 8192
DEFAULT_VLM_TIMEOUT_SECONDS = 120.0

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


def _enforce_vlm_provenance(
    bp: WgpGeoBlueprint, *, model_name: str = DEFAULT_GEMINI_VLM_MODEL
) -> WgpGeoBlueprint:
    """Enforce NEG-BP03 and stamp non-trainable Gemini VLM provenance on synthesized blueprints."""
    if bp.provenance is not None and bp.provenance.training_allowed:
        raise ContractValidationError(
            "NEG-BP03: VLM-synthesized blueprint cannot declare training_allowed=True.",
            agent_fix_hint="Strip or set training_allowed=False on VLM outputs.",
        )
    vlm_prov = BlueprintProvenance(
        source="gemini_vlm",
        generator_ui=(bp.provenance.generator_ui if bp.provenance else model_name),
        training_allowed=False,
        commercial_eval_allowed=True,
        simhash64=(bp.provenance.simhash64 if bp.provenance else ""),
        created_date=(bp.provenance.created_date if bp.provenance else ""),
    )
    return bp.model_copy(update={"provenance": vlm_prov})


def _extract_blueprint_payload(raw_text: str) -> WgpGeoBlueprint:
    """Extract, NEG-BP03-stamp, and verify a ``WgpGeoBlueprint`` from raw model text."""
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
            bp = _enforce_vlm_provenance(parse_wgp_geo_dsl(cand))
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
    *,
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
) -> list[dict[str, Any]]:
    """Build Gemini Interactions API ``ImageContentParam`` blocks with strict size bounds."""
    blocks: list[dict[str, Any]] = []
    limit = max(1024, int(max_image_bytes))
    for view_name in sorted(ortho_masks.keys()):
        raw_p = raw_image_paths.get(view_name) if raw_image_paths else None
        if raw_p is not None and raw_p.is_file():
            sz = raw_p.stat().st_size
            if sz > limit:
                raise ContractValidationError(
                    f"Input image '{raw_p.name}' ({sz} bytes) exceeds VLM size cap ({limit} bytes).",
                    agent_fix_hint="Downscale reference image below 16 MiB before calling GeminiVlmWgpBackend.",
                )
            with raw_p.open("rb") as fh:
                img_bytes = fh.read(limit + 1)
            if len(img_bytes) > limit:
                raise ContractValidationError(
                    f"Input image '{raw_p.name}' exceeded VLM size cap ({limit} bytes).",
                    agent_fix_hint="Downscale reference image below 16 MiB.",
                )
            mime = "image/jpeg" if raw_p.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
        else:
            img_bytes = _mask_to_png_bytes(ortho_masks[view_name])
            mime = "image/png"
        b64_data = base64.b64encode(img_bytes).decode("ascii")
        blocks.append({"type": "text", "text": f"View: {view_name}"})
        blocks.append({"type": "image", "data": b64_data, "mime_type": mime})
    return blocks


def _resolve_gemini_api_key(explicit_key: str | None) -> str:
    """Resolve Gemini API key across canonical ecosystem environment variables."""
    from synapse.bridge.http_json import resolve_gemini_api_key

    return resolve_gemini_api_key(explicit_key).api_key


@dataclass
class GeminiVlmWgpBackend:
    """Gemini Interactions API VLM backend implementing ``VlmWgpBackend``."""

    model: str = DEFAULT_GEMINI_VLM_MODEL
    api_key: str | None = field(default=None, repr=False)
    strict: bool = False
    raw_image_paths: dict[str, Path] | None = None
    hollow_cavity: HollowCavitySpec | None = None
    front_ink_mask: np.ndarray | None = field(default=None, repr=False)
    timeout_seconds: float = DEFAULT_VLM_TIMEOUT_SECONDS
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES
    client: Any | None = field(default=None, repr=False)
    gateway_url: str | None = None
    bearer_token: str | None = field(default=None, repr=False)
    name: str = field(init=False)
    fallback_used: bool = field(default=False, init=False)
    fallback_reason: str | None = field(default=None, init=False)
    last_interaction_text: str | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.name = f"gemini_vlm:{self.model}"

    def _get_client(self) -> Any:
        if self.client is not None:
            return self.client
        key = _resolve_gemini_api_key(self.api_key)
        if not key:
            raise BackendUnavailableError(
                "DERVGEN_AI_GATEWAY_URL or GEMINI_API_KEY (GOOGLE_API_KEY / DERVGEN_GEMINI_API_KEY) "
                "is not configured for GeminiVlmWgpBackend.",
                agent_fix_hint=(
                    "Export DERVGEN_AI_GATEWAY_URL (preferred) or GEMINI_API_KEY, "
                    "or pass --backend analytical for zero-API deterministic mode."
                ),
            )
        try:
            import importlib

            genai = importlib.import_module("google.genai")
        except ImportError as exc:
            raise BackendUnavailableError(
                "google-genai SDK (>=3.5.0) is not installed.",
                agent_fix_hint="Install with `pip install -U google-genai` or use --backend analytical.",
            ) from exc
        http_opts = {"timeout": int(max(1.0, self.timeout_seconds) * 1000.0)}
        try:
            self.client = genai.Client(api_key=key, http_options=http_opts)
        except TypeError:
            self.client = genai.Client(api_key=key)
        return self.client

    @staticmethod
    def _extract_gateway_text(body: dict[str, Any]) -> str:
        out_text = body.get("output_text")
        if isinstance(out_text, str) and out_text.strip():
            return out_text
        outputs = body.get("outputs")
        if isinstance(outputs, list):
            texts = [
                str(item["text"])
                for item in outputs
                if isinstance(item, dict) and isinstance(item.get("text"), str)
            ]
            if texts:
                return "\n".join(texts)
        steps = body.get("steps")
        if isinstance(steps, list):
            for step in reversed(steps):
                content = step.get("content") if isinstance(step, dict) else None
                if isinstance(content, list):
                    texts = [
                        str(item["text"])
                        for item in content
                        if isinstance(item, dict) and isinstance(item.get("text"), str)
                    ]
                    if texts:
                        return "\n".join(texts)
        choices = body.get("choices")
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message") if isinstance(choices[0], dict) else None
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                return str(msg["content"])
        return ""

    def _invoke_interactions(self, input_blocks: list[dict[str, Any]]) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "system_instruction": _SYSTEM_INSTRUCTION,
            "input": input_blocks,
            "store": False,
            "generation_config": {"max_output_tokens": int(self.max_output_tokens)},
        }
        if self.client is None:
            from synapse.bridge.http_json import (
                http_json_request,
                resolve_ai_gateway_token,
                resolve_ai_gateway_url,
            )

            gw_url, _ = resolve_ai_gateway_url("/gemini/generate", explicit_url=self.gateway_url)
            if gw_url:
                gw_token = resolve_ai_gateway_token(self.bearer_token)
                body = http_json_request(
                    gw_url,
                    payload={
                        "model": self.model,
                        "api_version": "v1beta",
                        "request_body": kwargs,
                    },
                    bearer_token=gw_token or None,
                    timeout_sec=max(1.0, float(self.timeout_seconds)),
                    allow_loopback=True,
                )
                text = self._extract_gateway_text(body)
                self.last_interaction_text = text
                return text

        client = self._get_client()
        try:
            interaction = client.interactions.create(**kwargs)
        except TypeError:
            kwargs.pop("generation_config", None)
            interaction = client.interactions.create(**kwargs)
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
        fallback = AnalyticalVisionDecomposer(
            hollow_cavity=self.hollow_cavity,
            front_ink_mask=self.front_ink_mask,
        )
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
        blocks.extend(
            _load_image_blocks(
                ortho_masks,
                self.raw_image_paths,
                max_image_bytes=self.max_image_bytes,
            )
        )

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
        except BackendUnavailableError:
            if self.strict:
                raise
            self.fallback_used = True
            self.fallback_reason = "gemini_patch_backend_unavailable"
            return blueprint
        except Exception as exc:
            if self.strict:
                raise ContractValidationError(
                    f"GeminiVlmWgpBackend.propose_graph_patch failed in strict mode: {exc}",
                    agent_fix_hint="Inspect Gemini patch output or disable --strict-vlm.",
                ) from exc
            self.fallback_used = True
            self.fallback_reason = f"patch_error: {exc}"
            return blueprint
