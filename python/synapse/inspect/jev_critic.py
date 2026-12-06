"""Visual Jev & QuadJev calibrated logits critic for 3D asset defect detection.

Provides:
- ``JevTransportProtocol``: Protocol for VLM logprobs endpoints
- ``HttpJevTransport``: HTTP transport for remote VLM logprobs endpoints (OpenAI/vLLM)
- ``CascadeJevTransport``: 7B -> 72B gray-zone escalating transport
- ``MockJevTransport``: Deterministic 13-probe test transport
- ``JevProbeSpec`` & ``PROBE_REGISTRY``: 13-probe taxonomy across geometry/topology/rigging/texture
- ``JevViewBundle``: <=8-image per-request multimodal view router with prefix-cache grouping
- ``VisualJevCritic``: Backward-compatible 6-probe temperature-scaled critic (v2.0.0)
- ``QuadJevCritic``: Full 13-probe Quad/Rig/UV + appearance critic (v2.1.0)
- ``EnsembleJevCritic``: Multi-critic weighted ensemble with partial-failure tolerance

Heavy dependencies are NOT required for this module (pure math + stdlib + numpy + pydantic).
"""

from __future__ import annotations

import datetime
import json
import math
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Protocol, cast, runtime_checkable

import numpy as np

from synapse.errors import (
    BackendUnavailableError,
    ContractValidationError,
)
from synapse.inspect.schemas import (
    CalibrationProfileV1,
    DefectAnnotation3D,
    DefectCategory,
    InspectionReport,
    SuggestedAction,
    ViewMode,
)
from synapse.observability import get_probe

MAX_IMAGES_PER_PROMPT: int = 8
MAX_MACRO_ROIS_PER_PROBE: int = 2

ProbeDomain = Literal["geometry", "topology", "rigging", "texture"]

# -------------------------------------------------------------------
# 13-probe registry (RFC 0105 / RFC 0106 DESIGN-0106-03)
# -------------------------------------------------------------------


@dataclass(frozen=True)
class JevProbeSpec:
    """Declarative specification for a single calibrated binary defect probe."""

    probe_id: DefectCategory
    domain: ProbeDomain
    required_views: tuple[ViewMode, ...]
    prompt: str
    medium_action: SuggestedAction
    default_temperature: float = 1.5


BASE_DEFECT_PROBES: tuple[DefectCategory, ...] = (
    "mesh_crumple",
    "texture_stretch",
    "seam_tearing",
    "floating_debris",
    "anatomical_distortion",
    "plastic_shading",
)

QUAD_EXTRA_PROBES: tuple[DefectCategory, ...] = (
    "quad_pinch_or_bowtie",
    "quad_spiral_loop",
    "quad_joint_pole",
    "quad_semantic_flow_mismatch",
    "rig_joint_collapse_or_candy_wrapper",
    "rig_clipping_self_penetration",
    "uv_checker_distortion_or_mip_bleed",
)

ALL_DEFECT_PROBES: tuple[DefectCategory, ...] = BASE_DEFECT_PROBES + QUAD_EXTRA_PROBES

PROBE_REGISTRY: dict[DefectCategory, JevProbeSpec] = {
    "mesh_crumple": JevProbeSpec(
        probe_id="mesh_crumple",
        domain="geometry",
        required_views=("global_4view_grid", "clay_normal"),
        prompt=(
            "Does this 3D rendered image show mesh crumpling, "
            "folding, or self-intersection artifacts? "
            "Answer Yes or No."
        ),
        medium_action="auto_remesh",
    ),
    "texture_stretch": JevProbeSpec(
        probe_id="texture_stretch",
        domain="texture",
        required_views=("global_4view_grid", "uv_checker_render"),
        prompt=(
            "Does this 3D rendered image show texture "
            "stretching, distortion, or UV mapping artifacts? "
            "Answer Yes or No."
        ),
        medium_action="auto_inpaint_texture",
    ),
    "seam_tearing": JevProbeSpec(
        probe_id="seam_tearing",
        domain="texture",
        required_views=("global_4view_grid", "uv_checker_render"),
        prompt=(
            "Does this 3D rendered image show visible seam "
            "tearing or edge discontinuity artifacts? "
            "Answer Yes or No."
        ),
        medium_action="auto_inpaint_texture",
    ),
    "floating_debris": JevProbeSpec(
        probe_id="floating_debris",
        domain="geometry",
        required_views=("global_4view_grid", "clay_normal"),
        prompt=(
            "Does this 3D rendered image show floating debris, "
            "disconnected mesh fragments, or stray vertices? "
            "Answer Yes or No."
        ),
        medium_action="auto_remesh",
    ),
    "anatomical_distortion": JevProbeSpec(
        probe_id="anatomical_distortion",
        domain="geometry",
        required_views=("ref_rgb", "global_4view_grid", "clay_normal"),
        prompt=(
            "Does this 3D rendered image show anatomical "
            "distortion such as abnormal proportions, "
            "missing limbs, or impossible joint angles? "
            "Answer Yes or No."
        ),
        medium_action="manual_hitl",
    ),
    "plastic_shading": JevProbeSpec(
        probe_id="plastic_shading",
        domain="texture",
        required_views=("ref_rgb", "global_4view_grid"),
        prompt=(
            "Does this 3D rendered image show unrealistic "
            "plastic-like shading or overly smooth specular "
            "highlights? Answer Yes or No."
        ),
        medium_action="auto_inpaint_texture",
    ),
    "quad_pinch_or_bowtie": JevProbeSpec(
        probe_id="quad_pinch_or_bowtie",
        domain="topology",
        required_views=("wireframe_overlay", "zebra_subd1"),
        prompt=(
            "Inspect the quad wireframe and subdivision zebra stripes. "
            "Is there a quad pinch, high-valence star crease, or bowtie self-fold? "
            "Answer Yes or No."
        ),
        medium_action="mesh_edit_quad_flow",
    ),
    "quad_spiral_loop": JevProbeSpec(
        probe_id="quad_spiral_loop",
        domain="topology",
        required_views=("wireframe_overlay",),
        prompt=(
            "Inspect the wireframe edge loops around limbs and cylinders. "
            "Is there a quad spiral loop that fails to close into a ring? "
            "Answer Yes or No."
        ),
        medium_action="mesh_edit_quad_flow",
    ),
    "quad_joint_pole": JevProbeSpec(
        probe_id="quad_joint_pole",
        domain="topology",
        required_views=("wireframe_overlay", "clay_normal"),
        prompt=(
            "Inspect the deformation joint bands in the wireframe overlay. "
            "Is there a singular quad joint pole placed on an active bending zone? "
            "Answer Yes or No."
        ),
        medium_action="mesh_edit_quad_flow",
    ),
    "quad_semantic_flow_mismatch": JevProbeSpec(
        probe_id="quad_semantic_flow_mismatch",
        domain="topology",
        required_views=("wireframe_overlay", "clay_normal"),
        prompt=(
            "Inspect the overall wireframe topology against surface silhouettes and creases. "
            "Is there a quad semantic flow mismatch ignoring major anatomical or hard-surface edges? "
            "Answer Yes or No."
        ),
        medium_action="mesh_edit_quad_flow",
    ),
    "rig_joint_collapse_or_candy_wrapper": JevProbeSpec(
        probe_id="rig_joint_collapse_or_candy_wrapper",
        domain="rigging",
        required_views=("stress_pose_grid", "clay_normal"),
        prompt=(
            "Inspect the bent stress-pose renders of the skinned character. "
            "Is there a rig joint collapse or candy wrapper twisting artifact at a joint? "
            "Answer Yes or No."
        ),
        medium_action="adjust_rig_weights",
    ),
    "rig_clipping_self_penetration": JevProbeSpec(
        probe_id="rig_clipping_self_penetration",
        domain="rigging",
        required_views=("stress_pose_grid",),
        prompt=(
            "Inspect the posed renders for limb or garment contact. "
            "Is there rig clipping self penetration where geometry passes through itself? "
            "Answer Yes or No."
        ),
        medium_action="adjust_rig_weights",
    ),
    "uv_checker_distortion_or_mip_bleed": JevProbeSpec(
        probe_id="uv_checker_distortion_or_mip_bleed",
        domain="texture",
        required_views=("uv_checker_render", "global_4view_grid"),
        prompt=(
            "Inspect the UV checker render and highlighted seams. "
            "Is there severe uv checker distortion or mip bleed across seam boundaries? "
            "Answer Yes or No."
        ),
        medium_action="re_cut_uv_seam",
    ),
}

_PROBE_REGISTRY_BY_STR: Mapping[str, JevProbeSpec] = cast(
    Mapping[str, JevProbeSpec], PROBE_REGISTRY
)

_DEFECT_CATEGORIES: list[DefectCategory] = list(BASE_DEFECT_PROBES)

# -------------------------------------------------------------------
# Multimodal view bundle (R1056-F04: <= 8 images per vLLM prompt)
# -------------------------------------------------------------------


class JevViewBundle:
    """View-mode keyed image router enforcing Foundary's ``<= 8`` image-per-prompt quota."""

    def __init__(
        self,
        views: Mapping[ViewMode, Sequence[str]] | None = None,
        *,
        macro_rois: Mapping[str, Sequence[str]] | None = None,
        max_images: int = MAX_IMAGES_PER_PROMPT,
    ) -> None:
        if max_images < 1 or max_images > MAX_IMAGES_PER_PROMPT:
            raise ContractValidationError(
                f"JevViewBundle max_images must be in [1, {MAX_IMAGES_PER_PROMPT}], got {max_images}",
                agent_fix_hint="Foundary vLLM enforces --limit-mm-per-prompt image=8.",
            )
        self._max_images = int(max_images)
        self._views: dict[ViewMode, tuple[str, ...]] = {}
        if views:
            for mode, uris in views.items():
                cleaned = tuple(u for u in uris if isinstance(u, str) and u.strip())
                if cleaned:
                    self._views[mode] = cleaned
        self._macro_rois: dict[str, tuple[str, ...]] = {}
        if macro_rois:
            for probe_key, uris in macro_rois.items():
                cleaned = tuple(u for u in uris if isinstance(u, str) and u.strip())
                if cleaned:
                    self._macro_rois[str(probe_key)] = cleaned[:MAX_MACRO_ROIS_PER_PROBE]

    @classmethod
    def from_flat_uris(
        cls,
        image_uris: Sequence[str],
        *,
        max_images: int = MAX_IMAGES_PER_PROMPT,
        strict_limit: bool = False,
    ) -> JevViewBundle:
        """Build a view bundle from a legacy flat list of image URIs."""
        uris = [u for u in image_uris if isinstance(u, str) and u.strip()]
        if strict_limit and len(uris) > max_images:
            raise ContractValidationError(
                f"Received {len(uris)} images exceeding Foundary vLLM limit ({max_images}).",
                agent_fix_hint="Route views via JevViewBundle so each probe sends <= 8 images.",
            )
        return cls(views={"global_4view_grid": uris[:max_images]}, max_images=max_images)

    @property
    def all_uris(self) -> list[str]:
        """Return deduplicated list of all URIs in bundle order."""
        seen: set[str] = set()
        out: list[str] = []
        for uris in self._views.values():
            for u in uris:
                if u not in seen:
                    seen.add(u)
                    out.append(u)
        return out

    def select_for_probe(self, spec: JevProbeSpec) -> list[str]:
        """Select ``<= max_images`` URIs tailored to ``spec.required_views`` plus matched macro ROIs."""
        selected: list[str] = []
        seen: set[str] = set()

        def _append(uri: str) -> None:
            if uri not in seen and len(selected) < self._max_images:
                seen.add(uri)
                selected.append(uri)

        # Reserve slots for probe-matched macro crops (<= 2)
        matched_macros = list(self._macro_rois.get(spec.probe_id, ()))[:MAX_MACRO_ROIS_PER_PROBE]
        global_cap = max(1, self._max_images - len(matched_macros))

        for mode in spec.required_views:
            for uri in self._views.get(mode, ()):
                if len(selected) >= global_cap:
                    break
                _append(uri)

        # Fallback to available global views if a specialized diagnostic render wasn't supplied.
        if not selected:
            for uri in self.all_uris:
                if len(selected) >= global_cap:
                    break
                _append(uri)

        for m_uri in matched_macros:
            _append(m_uri)

        if len(selected) > self._max_images:
            raise ContractValidationError(
                f"Selected {len(selected)} images for probe '{spec.probe_id}' > {self._max_images}",
                agent_fix_hint="Ensure JevViewBundle respects Foundary's image=8 quota.",
            )
        return selected


# -------------------------------------------------------------------
# Transport protocol
# -------------------------------------------------------------------


@runtime_checkable
class JevTransportProtocol(Protocol):
    """Protocol for VLM logprobs query endpoints."""

    def query_logprobs(
        self,
        image_uris: list[str],
        prompt: str,
    ) -> dict[str, float]:
        """Return top-token log-probabilities.

        Args:
            image_uris: URIs to inspection images (``<= 8``).
            prompt: Binary Yes/No probe prompt.

        Returns:
            Mapping of token string to its log-probability,
            e.g. ``{"Yes": -0.5, "No": -1.2}``.
        """
        ...


# -------------------------------------------------------------------
# HTTP transport for OpenAI / vLLM endpoints
# -------------------------------------------------------------------


class HttpJevTransport:
    """HTTP transport for remote VLM logprobs endpoints (e.g. Foundary vLLM / OpenAI).

    Queries OpenAI-compatible ``/v1/chat/completions`` endpoint requesting
    first-token logprobs with ``top_logprobs``.
    """

    def __init__(
        self,
        endpoint_url: str,
        model: str = "default",
        api_key: str = "",
        timeout: float = 30.0,
        top_logprobs: int = 5,
        allow_loopback: bool = True,
        max_images_per_prompt: int = MAX_IMAGES_PER_PROMPT,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.model = model
        self.api_key = api_key
        self.timeout = float(timeout)
        self.top_logprobs = int(top_logprobs)
        self.allow_loopback = allow_loopback
        self.max_images_per_prompt = int(max_images_per_prompt)

    def query_logprobs(
        self,
        image_uris: list[str],
        prompt: str,
    ) -> dict[str, float]:
        """Query remote endpoint for top-token logprobs."""
        if len(image_uris) > self.max_images_per_prompt:
            raise ContractValidationError(
                f"HttpJevTransport received {len(image_uris)} images, exceeding Foundary vLLM "
                f"limit ({self.max_images_per_prompt}).",
                agent_fix_hint="Route views via JevViewBundle so each probe sends <= 8 images.",
            )

        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for uri in image_uris:
            content.append({"type": "image_url", "image_url": {"url": uri}})

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 1,
            "logprobs": True,
            "top_logprobs": self.top_logprobs,
            "temperature": 0.0,
        }

        req = urllib.request.Request(
            self.endpoint_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")

        try:
            from synapse.bridge.http_security import safe_urlopen

            with safe_urlopen(
                req, timeout=self.timeout, allow_loopback=self.allow_loopback
            ) as resp:
                resp_bytes = resp.read()
                data = json.loads(resp_bytes.decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
            raise ConnectionError(f"HTTP request to '{self.endpoint_url}' failed: {exc}") from exc

        choices = data.get("choices", [])
        if not choices:
            raise ContractValidationError(
                f"No choices returned from VLM endpoint '{self.endpoint_url}'",
                agent_fix_hint="Check remote VLM response format.",
            )

        logprobs_obj = choices[0].get("logprobs")
        if not logprobs_obj:
            raise ContractValidationError(
                f"Missing 'logprobs' in VLM response from '{self.endpoint_url}'",
                agent_fix_hint="Ensure the VLM endpoint supports logprobs=True.",
            )

        result_map: dict[str, float] = {}
        if isinstance(logprobs_obj, dict):
            if (
                "content" in logprobs_obj
                and isinstance(logprobs_obj["content"], list)
                and logprobs_obj["content"]
            ):
                top_items = logprobs_obj["content"][0].get("top_logprobs", [])
                for item in top_items:
                    if isinstance(item, dict) and "token" in item and "logprob" in item:
                        result_map[str(item["token"])] = float(item["logprob"])
            elif (
                "top_logprobs" in logprobs_obj
                and isinstance(logprobs_obj["top_logprobs"], list)
                and logprobs_obj["top_logprobs"]
            ):
                top_dict = logprobs_obj["top_logprobs"][0]
                if isinstance(top_dict, dict):
                    for tok, lp in top_dict.items():
                        result_map[str(tok)] = float(lp)

        if not result_map:
            raise ContractValidationError(
                f"Unable to extract top_logprobs from VLM response: {data}",
                agent_fix_hint="Verify VLM server complies with OpenAI chat completions logprobs API.",
            )

        return result_map


# -------------------------------------------------------------------
# Cascade 7B -> 72B transport (RFC 0106)
# -------------------------------------------------------------------


class CascadeJevTransport:
    """Two-tier cascading transport escalating ambiguous 7B queries to a 72B referee."""

    def __init__(
        self,
        lite_transport: JevTransportProtocol,
        heavy_transport: JevTransportProtocol,
        *,
        gray_zone: tuple[float, float] = (0.25, 0.75),
        temperature: float = 1.5,
    ) -> None:
        lo, hi = gray_zone
        if not (0.0 <= lo <= hi <= 1.0):
            raise ValueError(f"gray_zone must satisfy 0 <= lo <= hi <= 1; got {gray_zone}")
        if temperature <= 0.0 or not math.isfinite(temperature):
            raise ValueError("temperature must be a positive finite float")
        self._lite = lite_transport
        self._heavy = heavy_transport
        self._gray_low = float(lo)
        self._gray_high = float(hi)
        self._temperature = float(temperature)
        self.total_queries: int = 0
        self.escalated_queries: int = 0

    @property
    def escalation_rate(self) -> float:
        """Fraction of queries escalated from lite (7B) to heavy (72B)."""
        if self.total_queries == 0:
            return 0.0
        return self.escalated_queries / self.total_queries

    def query_logprobs(
        self,
        image_uris: list[str],
        prompt: str,
    ) -> dict[str, float]:
        """Query lite transport first and escalate to heavy transport if inside gray zone."""
        self.total_queries += 1
        lite_lp = self._lite.query_logprobs(image_uris, prompt)
        z_yes, z_no = _extract_yes_no_logprobs(lite_lp, "cascade_lite")
        diff = (z_yes - z_no) / self._temperature
        if diff >= 0.0:
            prob = 1.0 / (1.0 + math.exp(-diff))
        else:
            ez = math.exp(diff)
            prob = ez / (1.0 + ez)

        if self._gray_low <= prob <= self._gray_high:
            self.escalated_queries += 1
            return self._heavy.query_logprobs(image_uris, prompt)
        return lite_lp


# -------------------------------------------------------------------
# Mock transport for testing (all 13 probes)
# -------------------------------------------------------------------

_EXTRA_PROBE_MATCHERS: tuple[tuple[DefectCategory, tuple[str, ...]], ...] = (
    ("quad_pinch_or_bowtie", ("quad pinch", "bowtie", "quad_pinch_or_bowtie")),
    ("quad_spiral_loop", ("quad spiral", "spiral loop", "quad_spiral_loop")),
    ("quad_joint_pole", ("quad joint pole", "joint pole", "quad_joint_pole")),
    (
        "quad_semantic_flow_mismatch",
        ("quad semantic flow", "semantic flow mismatch", "quad_semantic_flow_mismatch"),
    ),
    (
        "rig_joint_collapse_or_candy_wrapper",
        ("rig joint collapse", "candy wrapper", "rig_joint_collapse_or_candy_wrapper"),
    ),
    (
        "rig_clipping_self_penetration",
        ("rig clipping", "self penetration", "rig_clipping_self_penetration"),
    ),
    (
        "uv_checker_distortion_or_mip_bleed",
        ("uv checker distortion", "mip bleed", "uv_checker_distortion_or_mip_bleed"),
    ),
)


class MockJevTransport:
    """Deterministic test transport returning synthetic logprobs for all 13 probes."""

    def __init__(
        self,
        defect_overrides: dict[str, float] | None = None,
        raise_on_connect: bool = False,
    ) -> None:
        self._overrides = defect_overrides or {}
        self._raise_on_connect = raise_on_connect
        self.recorded_calls: list[tuple[list[str], str]] = []

    def query_logprobs(
        self,
        image_uris: list[str],
        prompt: str,
    ) -> dict[str, float]:
        """Return synthetic logprobs for a defect probe."""
        if self._raise_on_connect:
            raise ConnectionError("Mock connection failure: endpoint unreachable")

        self.recorded_calls.append((list(image_uris), prompt))
        category = self._extract_category(prompt)
        severity = self._overrides.get(category, 0.05)

        severity = max(min(severity, 1.0 - 1e-10), 1e-10)
        yes_lp = math.log(severity)
        no_lp = math.log(1.0 - severity)
        return {"Yes": yes_lp, "No": no_lp}

    @staticmethod
    def _extract_category(prompt: str) -> str:
        """Parse probe prompt to identify defect category across all 13 probes."""
        prompt_lower = prompt.lower()
        for cat, keywords in _EXTRA_PROBE_MATCHERS:
            if any(kw in prompt_lower for kw in keywords):
                return cat
        for cat in BASE_DEFECT_PROBES:
            cat_spaced = cat.replace("_", " ")
            if cat_spaced in prompt_lower or cat in prompt_lower:
                return cat
            words = cat.split("_")
            if all(w[:5] in prompt_lower for w in words):
                return cat
        return "unknown"


# -------------------------------------------------------------------
# Token normalization helpers (R1056-F03: unified logsumexp)
# -------------------------------------------------------------------

_YES_TOKENS = frozenset({"yes", "y", "true"})
_NO_TOKENS = frozenset({"no", "n", "false"})


def _logsumexp(values: Sequence[float]) -> float:
    """Numerically stable log-sum-exp matching QLoRA training logit aggregation."""
    m = max(values)
    if len(values) == 1:
        return float(m)
    acc = sum(math.exp(v - m) for v in values)
    return float(m + math.log(acc))


def _extract_yes_no_logprobs(
    logprobs: dict[str, float],
    category: str,
) -> tuple[float, float]:
    """Extract normalized Yes/No log-probabilities via numerically stable ``logsumexp``.

    Normalizes token keys by stripping whitespace and case-folding so variants like
    ``" Yes"``, ``"yes"``, ``"Y"`` aggregate probability mass identically to training.

    Raises:
        ContractValidationError: If either Yes or No token logprob is
            missing or non-finite (anti-silent-pass enforcement, NEG-106-01).
    """
    yes_candidates: list[float] = []
    no_candidates: list[float] = []

    for token, lp in logprobs.items():
        if not isinstance(lp, (int, float)) or not math.isfinite(lp):
            raise ContractValidationError(
                f"Non-finite logprob for token {token!r} in probe '{category}': {lp}",
                agent_fix_hint=(
                    "Ensure VLM endpoint returns finite float logprobs for top tokens."
                ),
            )
        norm = token.strip().casefold()
        if norm in _YES_TOKENS:
            yes_candidates.append(float(lp))
        elif norm in _NO_TOKENS:
            no_candidates.append(float(lp))

    if not yes_candidates or not no_candidates:
        raise ContractValidationError(
            f"Missing Yes/No token logprobs for probe '{category}'; "
            f"got keys {list(logprobs.keys())}. Silent fallback to "
            "clean asset is FORBIDDEN.",
            agent_fix_hint=(
                "Ensure VLM query requests top_logprobs >= 5 and binary "
                "Yes/No tokens are present in the response."
            ),
        )

    return _logsumexp(yes_candidates), _logsumexp(no_candidates)


# -------------------------------------------------------------------
# Visual Jev Critic (base 6 probes, v2.0.0) & QuadJevCritic (13 probes, v2.1.0)
# -------------------------------------------------------------------


class VisualJevCritic:
    """Calibrated VLM-based 3D asset defect detector with per-probe temperatures."""

    DEFECT_PROBES: ClassVar[list[DefectCategory]] = list(BASE_DEFECT_PROBES)
    REPORT_SCHEMA_VERSION: ClassVar[Literal["2.0.0", "2.1.0"]] = "2.0.0"

    SEVERITY_HITL_THRESHOLD: float = 0.7
    SEVERITY_AUTO_THRESHOLD: float = 0.3
    SEVERITY_REPORT_THRESHOLD: float = 0.1

    _PROBE_PROMPTS: ClassVar[dict[DefectCategory, str]] = {
        k: v.prompt for k, v in PROBE_REGISTRY.items()
    }

    def __init__(
        self,
        transport: JevTransportProtocol,
        calibration_temperature: float = 1.5,
        *,
        probe_temperatures: Mapping[str, float] | None = None,
        calibration_profile: CalibrationProfileV1 | None = None,
        active_probes: Sequence[DefectCategory] | None = None,
    ) -> None:
        if calibration_temperature <= 0.0 or not math.isfinite(calibration_temperature):
            raise ValueError("calibration_temperature must be a positive finite float")
        self._transport = transport
        self._tc = float(calibration_temperature)
        self._calibration_profile: CalibrationProfileV1 | None = calibration_profile
        self._probe_temperatures: dict[str, float] = {}
        if calibration_profile is not None:
            for k, t_val in calibration_profile.probe_temperatures.items():
                self._probe_temperatures[str(k)] = float(t_val)
        if probe_temperatures is not None:
            for k, t_val in probe_temperatures.items():
                if t_val <= 0.0 or not math.isfinite(t_val):
                    raise ValueError(f"probe_temperature for '{k}' must be positive finite")
                self._probe_temperatures[str(k)] = float(t_val)
        self._active_probes: list[DefectCategory] = (
            list(active_probes) if active_probes is not None else list(self.DEFECT_PROBES)
        )
        self._traceboard_step: int = 0

    @property
    def active_probes(self) -> tuple[DefectCategory, ...]:
        """Tuple of defect probes executed by this critic instance."""
        return tuple(self._active_probes)

    def probe_temperature(self, category: str | None = None) -> float:
        """Resolve per-probe calibration temperature ``T_{c,k}`` or global fallback."""
        if category is not None and category in self._probe_temperatures:
            return self._probe_temperatures[category]
        return self._tc

    def calibrated_probability(
        self,
        z_yes: float,
        z_no: float,
        *,
        category: str | None = None,
    ) -> float:
        """Compute temperature-scaled defect probability in ``[0, 1]``."""
        tc = self.probe_temperature(category)
        a = z_yes / tc
        b = z_no / tc
        z_max = max(a, b)
        e_yes = math.exp(a - z_max)
        e_no = math.exp(b - z_max)
        return e_yes / (e_yes + e_no)

    def _route_action(
        self,
        category: str,
        severity: float,
    ) -> SuggestedAction:
        """Route defect to one of 7 remediation actions by severity and probe spec."""
        if severity >= self.SEVERITY_HITL_THRESHOLD:
            return "manual_hitl"
        if severity < self.SEVERITY_AUTO_THRESHOLD:
            return "accept"
        spec = _PROBE_REGISTRY_BY_STR.get(category)
        if spec is not None:
            return spec.medium_action
        return "manual_hitl"

    def _plan_probe_queries(
        self,
        image_uris: list[str],
        view_bundle: JevViewBundle | Mapping[ViewMode, Sequence[str]] | None,
    ) -> list[tuple[DefectCategory, list[str], str]]:
        """Plan per-probe ``(category, <=8 uris, prompt)`` grouped by image prefix for KV cache."""
        bundle: JevViewBundle | None = None
        if isinstance(view_bundle, JevViewBundle):
            bundle = view_bundle
        elif isinstance(view_bundle, Mapping):
            bundle = JevViewBundle(views=view_bundle)
        elif len(image_uris) > MAX_IMAGES_PER_PROMPT:
            bundle = JevViewBundle.from_flat_uris(image_uris, strict_limit=True)

        planned: list[tuple[DefectCategory, list[str], str]] = []
        for cat in self._active_probes:
            spec = PROBE_REGISTRY.get(cat)
            prompt = (
                spec.prompt
                if spec is not None
                else self._PROBE_PROMPTS.get(
                    cat, f"Is there a {cat} defect? Answer Yes or No."
                )
            )
            if bundle is not None and spec is not None:
                uris = bundle.select_for_probe(spec)
            else:
                uris = list(image_uris[:MAX_IMAGES_PER_PROMPT])
            planned.append((cat, uris, prompt))

        # Group queries sharing identical image prefix together to maximize vLLM KV prefix cache.
        grouped_order: list[tuple[tuple[str, ...], list[tuple[DefectCategory, list[str], str]]]] = []
        key_to_idx: dict[tuple[str, ...], int] = {}
        for item in planned:
            key = tuple(item[1])
            idx = key_to_idx.get(key)
            if idx is None:
                key_to_idx[key] = len(grouped_order)
                grouped_order.append((key, [item]))
            else:
                grouped_order[idx][1].append(item)

        ordered: list[tuple[DefectCategory, list[str], str]] = []
        for _, bucket in grouped_order:
            ordered.extend(bucket)
        return ordered

    def evaluate(
        self,
        asset_id: str,
        asset_name: str,
        image_uris: list[str],
        *,
        defect_rois: list[dict[str, Any]] | None = None,
        mesh_vertices: Any | None = None,
        macro_cameras: dict[str, Any] | None = None,
        view_bundle: JevViewBundle | Mapping[ViewMode, Sequence[str]] | None = None,
    ) -> InspectionReport:
        """Run all active defect probes and assemble an ``InspectionReport``."""
        try:
            planned = self._plan_probe_queries(image_uris, view_bundle)
            defects: list[DefectAnnotation3D] = []
            probe_severities: dict[str, float] = {}
            probe_temps: dict[str, float] = {}

            for i, (category, probe_uris, prompt) in enumerate(planned):
                logprobs = self._transport.query_logprobs(probe_uris, prompt)
                z_yes, z_no = _extract_yes_no_logprobs(logprobs, category)
                severity = self.calibrated_probability(z_yes, z_no, category=category)
                probe_severities[category] = round(severity, 6)
                probe_temps[category] = round(self.probe_temperature(category), 6)

                if severity > self.SEVERITY_REPORT_THRESHOLD:
                    action = self._route_action(category, severity)
                    p = severity
                    if p <= 1e-12 or p >= 1.0 - 1e-12:
                        entropy = 0.0
                    else:
                        entropy = -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))
                    entropy_conf = 1.0 - (entropy / math.log(2.0))
                    confidence = max(0.0, min(1.0, entropy_conf))

                    center_3d = [0.0, 0.0, 0.0]
                    radius_m = 0.05
                    affected_verts = 0
                    macro_cam = None

                    matched_roi = None
                    if defect_rois:
                        for r in defect_rois:
                            if r.get("category") == category:
                                matched_roi = r
                                break

                    if matched_roi:
                        center_3d = list(matched_roi.get("center_3d", [0.0, 0.0, 0.0]))
                        radius_m = float(matched_roi.get("bounding_radius_m", 0.05))
                        affected_verts = int(matched_roi.get("affected_vertices_count", 0))
                        macro_cam = matched_roi.get("macro_camera")
                    elif mesh_vertices is not None:
                        verts_arr = np.asarray(mesh_vertices, dtype=np.float64)
                        if verts_arr.ndim == 2 and verts_arr.shape[0] > 0:
                            center_3d = verts_arr.mean(axis=0).tolist()
                            radius_m = (
                                float(np.max(np.linalg.norm(verts_arr - center_3d, axis=1))) * 0.1
                            )
                        if macro_cameras and category in macro_cameras:
                            macro_cam = macro_cameras[category]
                    elif macro_cameras and category in macro_cameras:
                        macro_cam = macro_cameras[category]

                    defects.append(
                        DefectAnnotation3D(
                            defect_id=f"{asset_id}_defect_{i:03d}",
                            category=category,
                            severity=round(severity, 6),
                            confidence=round(confidence, 6),
                            center_3d=center_3d,
                            bounding_radius_m=radius_m,
                            affected_vertices_count=affected_verts,
                            macro_camera=macro_cam,
                            suggested_action=action,
                        )
                    )

            requires_hitl = any(
                d.severity >= 0.8 and d.category == "anatomical_distortion" for d in defects
            ) or any(d.suggested_action == "manual_hitl" for d in defects)

            max_sev = max((d.severity for d in defects), default=0.0)
            overall = max(0.0, 1.0 - max_sev)
            ts = datetime.datetime.now(datetime.UTC).isoformat()

            report = InspectionReport(
                schema_version=self.REPORT_SCHEMA_VERSION,
                asset_id=asset_id,
                asset_name=asset_name,
                inspection_timestamp=ts,
                overall_quality_score=round(overall, 6),
                defects=defects,
                requires_hitl=requires_hitl,
                probe_severities=probe_severities,
                probe_temperatures=probe_temps,
                production_eligible=not isinstance(self._transport, MockJevTransport),
            )

            step = self._traceboard_step
            self._traceboard_step += 1
            probe = get_probe()
            if probe is not None and probe.active:
                probe.log_scalar(
                    "inspect/jev/overall_quality",
                    report.overall_quality_score,
                    step=step,
                )
                probe.log_scalar(
                    "inspect/jev/defect_count",
                    float(len(defects)),
                    step=step,
                )
                probe.log_scalar(
                    "inspect/jev/requires_hitl",
                    float(requires_hitl),
                    step=step,
                )
                if defects:
                    columns: list[dict[str, str]] = [
                        {"name": "asset_id", "type": "string"},
                        {"name": "category", "type": "string"},
                        {"name": "severity", "type": "float"},
                        {"name": "action", "type": "string"},
                    ]
                    radar_rows: list[list[Any]] = [
                        [
                            asset_id,
                            d.category,
                            f"{float(d.severity):.4f}",
                            d.suggested_action,
                        ]
                        for d in defects
                    ]
                    probe.log_table("inspect/jev/defects", columns, radar_rows, step=step)

            return report

        except ConnectionError as exc:
            raise BackendUnavailableError(
                f"Jev transport connection failed: {exc}",
                agent_fix_hint=(
                    "Check that the vLLM/OpenAI-compatible endpoint is reachable and responding."
                ),
            ) from exc

    def _probe_all_severities(
        self,
        image_uris: list[str],
        *,
        view_bundle: JevViewBundle | Mapping[ViewMode, Sequence[str]] | None = None,
    ) -> dict[str, float]:
        """Query all active defect probes and return continuous calibrated severities in [0, 1]."""
        severities: dict[str, float] = {}
        try:
            planned = self._plan_probe_queries(image_uris, view_bundle)
            for category, probe_uris, prompt in planned:
                logprobs = self._transport.query_logprobs(probe_uris, prompt)
                z_yes, z_no = _extract_yes_no_logprobs(logprobs, category)
                severities[category] = float(
                    self.calibrated_probability(z_yes, z_no, category=category)
                )
        except ConnectionError as exc:
            raise BackendUnavailableError(
                f"Jev transport connection failed during continuous probe: {exc}",
                agent_fix_hint="Verify the VLM/Jev endpoint is reachable and responding.",
            ) from exc
        return severities

    def _aggregate_domain_scores(
        self,
        severities: Mapping[str, float],
        *,
        image_uris: list[str],
        prompt: str = "",
        raise_on_semantic_conn_err: bool = False,
    ) -> dict[str, float]:
        """Dynamically aggregate probe severities by domain (supports 6-probe and 13-probe sets)."""
        domain_buckets: dict[str, list[float]] = {
            "geometry": [],
            "texture": [],
            "topology": [],
            "rigging": [],
        }
        for cat, sev in severities.items():
            spec = _PROBE_REGISTRY_BY_STR.get(cat)
            dom = spec.domain if spec is not None else "geometry"
            domain_buckets[dom].append(float(sev))

        geom = (
            float(max(0.0, 1.0 - float(np.mean(domain_buckets["geometry"]))))
            if domain_buckets["geometry"]
            else 1.0
        )
        tex = (
            float(max(0.0, 1.0 - float(np.mean(domain_buckets["texture"]))))
            if domain_buckets["texture"]
            else 1.0
        )
        has_topo = bool(domain_buckets["topology"])
        has_rig = bool(domain_buckets["rigging"])
        topo = float(max(0.0, 1.0 - float(np.mean(domain_buckets["topology"])))) if has_topo else 1.0
        rig = float(max(0.0, 1.0 - float(np.mean(domain_buckets["rigging"])))) if has_rig else 1.0

        semantic = 0.5 * (geom + tex)
        if prompt.strip():
            try:
                lp = self._transport.query_logprobs(
                    list(image_uris[:MAX_IMAGES_PER_PROMPT]),
                    f"Does this rendered 3D asset faithfully depict '{prompt}'? Answer Yes or No.",
                )
                z_y, z_n = _extract_yes_no_logprobs(lp, "semantic_alignment")
                semantic = float(self.calibrated_probability(z_y, z_n))
            except ConnectionError as exc:
                if raise_on_semantic_conn_err:
                    raise BackendUnavailableError(
                        f"Jev transport connection failed on semantic probe: {exc}",
                        agent_fix_hint="Verify the VLM/Jev endpoint is reachable and responding.",
                    ) from exc
            except ContractValidationError:
                pass

        if has_topo or has_rig:
            overall = float(
                max(
                    0.0,
                    min(
                        1.0,
                        0.25 * geom + 0.20 * tex + 0.25 * topo + 0.15 * rig + 0.15 * semantic,
                    ),
                )
            )
            return {
                "geometry": round(geom, 6),
                "texture": round(tex, 6),
                "topology": round(topo, 6),
                "rigging": round(rig, 6),
                "semantic": round(semantic, 6),
                "overall": round(overall, 6),
            }

        overall = float(max(0.0, min(1.0, 0.40 * geom + 0.35 * tex + 0.25 * semantic)))
        return {
            "geometry": round(geom, 6),
            "texture": round(tex, 6),
            "semantic": round(semantic, 6),
            "overall": round(overall, 6),
        }

    def evaluate_hi3deval(
        self,
        asset_id: str,
        image_uris: list[str],
        *,
        prompt: str = "",
        view_bundle: JevViewBundle | Mapping[ViewMode, Sequence[str]] | None = None,
    ) -> dict[str, float]:
        """Compute Hi3DEval fine-grained domain scores in ``[0, 1]``."""
        del asset_id
        severities = self._probe_all_severities(image_uris, view_bundle=view_bundle)
        return self._aggregate_domain_scores(
            severities,
            image_uris=image_uris,
            prompt=prompt,
            raise_on_semantic_conn_err=False,
        )

    def compute_reward_score(
        self,
        asset_id: str,
        image_uris: list[str],
        *,
        prompt: str = "",
        weights: dict[str, float] | None = None,
        view_bundle: JevViewBundle | Mapping[ViewMode, Sequence[str]] | None = None,
    ) -> dict[str, Any]:
        """Compute continuous calibrated RL reward score in ``[0, 1]`` without HITL binarization."""
        severities = self._probe_all_severities(image_uris, view_bundle=view_bundle)
        w_map = weights or {cat: 1.0 for cat in self._active_probes}
        total_w = 0.0
        weighted_sev = 0.0
        entropies: list[float] = []
        for cat, sev in severities.items():
            w = max(0.0, float(w_map.get(cat, 1.0)))
            weighted_sev += w * sev
            total_w += w
            p = max(1e-12, min(1.0 - 1e-12, sev))
            entropies.append(
                1.0 - (-(p * math.log(p) + (1.0 - p) * math.log(1.0 - p)) / math.log(2.0))
            )

        mean_sev = weighted_sev / max(total_w, 1e-8)
        worst_sev = max(severities.values(), default=0.0)
        continuous_quality = max(0.0, min(1.0, 1.0 - (0.65 * mean_sev + 0.35 * worst_sev)))

        hi3d = self._aggregate_domain_scores(
            severities,
            image_uris=image_uris,
            prompt=prompt,
            raise_on_semantic_conn_err=True,
        )
        hi3d_overall = float(hi3d["overall"])
        blended = float(max(0.0, min(1.0, 0.5 * continuous_quality + 0.5 * hi3d_overall)))
        conf = float(np.mean(entropies)) if entropies else 0.0

        step = self._traceboard_step
        self._traceboard_step += 1
        probe = get_probe()
        if probe is not None and probe.active:
            probe.log_scalar("inspect/jev/reward_score", blended, step=step)

        return {
            "asset_id": asset_id,
            "overall_score": round(blended, 6),
            "confidence": round(conf, 6),
            "category_severities": {k: round(v, 6) for k, v in severities.items()},
            "hi3deval": hi3d,
            "production_eligible": not isinstance(self._transport, MockJevTransport),
        }


class QuadJevCritic(VisualJevCritic):
    """RFC 0105 / 0106 full 13-probe Quad/Rig/UV + appearance calibrated critic (v2.1.0)."""

    DEFECT_PROBES: ClassVar[list[DefectCategory]] = list(ALL_DEFECT_PROBES)
    REPORT_SCHEMA_VERSION: ClassVar[Literal["2.0.0", "2.1.0"]] = "2.1.0"


class EnsembleJevCritic:
    """Weighted multi-critic Visual Jev ensemble with graceful partial failure tolerance."""

    def __init__(
        self,
        critics: Sequence[VisualJevCritic],
        weights: Sequence[float] | None = None,
        *,
        require_heterogeneous: bool = False,
    ) -> None:
        if not critics:
            raise ContractValidationError(
                "EnsembleJevCritic requires at least one VisualJevCritic instance.",
                agent_fix_hint="Pass a non-empty list of VisualJevCritic instances.",
            )
        self._critics = list(critics)
        if require_heterogeneous:
            if len(self._critics) < 2:
                raise ContractValidationError(
                    "ADR-106-04 / NEG-106-08 violation: require_heterogeneous=True requires "
                    "at least 2 independent critics.",
                    agent_fix_hint=(
                        "Provide at least two critics with distinct (model_id, calibration_sha256) "
                        "identities (e.g. frozen Round k-1 Qwen2.5-VL + InternVL2.5-8B)."
                    ),
                )
            identities: set[tuple[str, str]] = set()
            for c in self._critics:
                cal = getattr(c, "_calibration_profile", None)
                cal_sha = str(getattr(cal, "val_calib_sha256", "")) if cal is not None else ""
                cal_model_raw: Any = getattr(cal, "model_id", None) if cal is not None else None
                transport_model_raw: Any = getattr(
                    getattr(c, "_transport", None), "model", type(c).__name__
                )
                model_id = str(cal_model_raw) if cal_model_raw else str(transport_model_raw)
                identities.add((model_id, cal_sha))
            if len(identities) < 2:
                raise ContractValidationError(
                    "ADR-106-04 / NEG-106-08 violation: homogeneous EnsembleJevCritic detected "
                    f"(all critics share identical identity {next(iter(identities))!r}). "
                    "Same-family echo-chamber self-judging is FORBIDDEN.",
                    agent_fix_hint=(
                        "Pair heterogeneous critics with distinct model_id or calibration_sha256."
                    ),
                )
        if weights is not None:
            if len(weights) != len(self._critics):
                raise ContractValidationError(
                    f"Ensemble weights length ({len(weights)}) != critics count ({len(self._critics)}).",
                    agent_fix_hint="Match weights length to critics length.",
                )
            self._weights = [max(0.0, float(w)) for w in weights]
        else:
            self._weights = [1.0] * len(self._critics)

    def compute_reward_score(
        self,
        asset_id: str,
        image_uris: list[str],
        *,
        prompt: str = "",
        view_bundle: JevViewBundle | Mapping[ViewMode, Sequence[str]] | None = None,
    ) -> dict[str, Any]:
        """Aggregate continuous Jev reward scores across ensemble members."""
        results: list[dict[str, Any]] = []
        active_weights: list[float] = []
        errors: list[str] = []

        for critic, weight in zip(self._critics, self._weights, strict=True):
            try:
                res = critic.compute_reward_score(
                    asset_id=asset_id,
                    image_uris=image_uris,
                    prompt=prompt,
                    view_bundle=view_bundle,
                )
                results.append(res)
                active_weights.append(weight)
            except BackendUnavailableError as exc:
                errors.append(str(exc))

        if not results:
            raise BackendUnavailableError(
                f"All {len(self._critics)} EnsembleJevCritic backends failed: {'; '.join(errors)}",
                agent_fix_hint="Ensure at least one VLM/Jev endpoint is reachable.",
            )

        tot_w = sum(active_weights)
        norm_w = (
            [w / tot_w for w in active_weights]
            if tot_w > 0.0
            else [1.0 / len(results)] * len(results)
        )
        scores = [float(r["overall_score"]) for r in results]
        agg_score = float(sum(w * s for w, s in zip(norm_w, scores, strict=True)))
        agg_conf = float(
            sum(w * float(r["confidence"]) for w, r in zip(norm_w, results, strict=True))
        )
        all_dims = ("geometry", "texture", "semantic", "overall")
        hi3d = {
            dim: round(
                float(
                    sum(
                        w * float(r["hi3deval"][dim])
                        for w, r in zip(norm_w, results, strict=True)
                    )
                ),
                6,
            )
            for dim in all_dims
        }
        return {
            "asset_id": asset_id,
            "overall_score": round(agg_score, 6),
            "confidence": round(agg_conf, 6),
            "disagreement_std": round(float(np.std(scores)), 6),
            "active_critics": len(results),
            "total_critics": len(self._critics),
            "hi3deval": hi3d,
            "production_eligible": all(bool(r.get("production_eligible", False)) for r in results),
        }
