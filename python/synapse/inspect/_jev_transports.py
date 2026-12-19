# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""HTTP, cascade, mock transports and logprob utilities for VisualJevCritic."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from synapse.bridge.http_json import http_json_request
from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.inspect._jev_probes import BASE_DEFECT_PROBES
from synapse.inspect.schemas import DefectCategory

MAX_IMAGES_PER_PROMPT: int = 8


@runtime_checkable
class JevTransportProtocol(Protocol):
    """Protocol for VLM logprobs query endpoints."""

    def query_logprobs(
        self,
        image_uris: list[str],
        prompt: str,
    ) -> dict[str, float]:
        """Return top-token log-probabilities for ``<= 8`` inspection images."""
        ...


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

        try:
            data = http_json_request(
                self.endpoint_url,
                payload=payload,
                bearer_token=self.api_key or None,
                timeout_sec=self.timeout,
                allow_loopback=self.allow_loopback,
            )
        except BackendUnavailableError as exc:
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
