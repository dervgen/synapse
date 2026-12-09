# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""FaceJevCritic: 10-probe facial PBR defect critic & NEG-FT09 non-override gate (Phase E3).

Implements ``DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md §5.2``:
- 10 domain-specific facial texture & relighting defect probes:
  ``baked_shadow_or_highlight``, ``plastic_wax_skin``, ``identity_drift``,
  ``uv_seam_or_stretch``, ``occluder_bleed``, ``double_feature_ghosting``,
  ``eye_catchlight_baked``, ``neck_skin_mismatch``, ``wrinkle_noise_artifact``,
  ``ear_nostril_collapse``.
- ``HttpFaceJevTransport`` for Foundary ``Qwen2.5-VL`` OpenAI/vLLM endpoints
  (<= 6 diagnostic panels per request).
- ``DeterministicHeuristicFaceJevTransport`` for zero-network CPU CI execution
  grounded in real physical/image signals.
- ``merge_face_jev_with_hard_gates`` enforcing ``NEG-FT09``: a perfect VLM score
  (``cleanliness_score == 1.0``) can NEVER override a failed physical, lighting,
  or MaterialIR v2 hard gate.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.metrics.face_texture import FaceTexMetricsReport
from synapse.style.aces_color import ciede2000_delta_e, rgb_to_cielab

FaceJevProbeId = Literal[
    "baked_shadow_or_highlight",
    "plastic_wax_skin",
    "identity_drift",
    "uv_seam_or_stretch",
    "occluder_bleed",
    "double_feature_ghosting",
    "eye_catchlight_baked",
    "neck_skin_mismatch",
    "wrinkle_noise_artifact",
    "ear_nostril_collapse",
]

FACE_JEV_PROBES: tuple[FaceJevProbeId, ...] = (
    "baked_shadow_or_highlight",
    "plastic_wax_skin",
    "identity_drift",
    "uv_seam_or_stretch",
    "occluder_bleed",
    "double_feature_ghosting",
    "eye_catchlight_baked",
    "neck_skin_mismatch",
    "wrinkle_noise_artifact",
    "ear_nostril_collapse",
)

MAX_FACE_JEV_IMAGES: int = 6


@dataclass(frozen=True)
class FaceJevProbeSpec:
    """Declarative specification for one FaceJevCritic facial defect probe."""

    probe_id: FaceJevProbeId
    title: str
    prompt: str
    weight: float = 1.0
    remediation_hint: str = ""


FACE_JEV_PROBE_REGISTRY: dict[FaceJevProbeId, FaceJevProbeSpec] = {
    "baked_shadow_or_highlight": FaceJevProbeSpec(
        probe_id="baked_shadow_or_highlight",
        title="Baked Shadow / Specular Highlight",
        prompt="Inspect nose wings, eye sockets, and forehead for residual baked directional shadows or blown-out oil highlights.",
        weight=1.4,
        remediation_hint="Re-run Stage 4 delighting (IC-Light / SH2 Huber) with stronger specular separation.",
    ),
    "plastic_wax_skin": FaceJevProbeSpec(
        probe_id="plastic_wax_skin",
        title="Plastic / Waxy Skin",
        prompt="Inspect macro skin patches for overly smooth wax/plastic appearance lacking realistic micro-pore structure.",
        weight=1.1,
        remediation_hint="Enable micro-pore normal synthesis and check T-zone vs cheek roughness contrast.",
    ),
    "identity_drift": FaceJevProbeSpec(
        probe_id="identity_drift",
        title="Facial Identity Drift",
        prompt="Compare input portrait against relit 3D renders for facial proportion drift, altered moles/freckles, or lost likeness.",
        weight=1.3,
        remediation_hint="Enforce NEG-FT03 visible-region protection lock and tighter multi-frame BA.",
    ),
    "uv_seam_or_stretch": FaceJevProbeSpec(
        probe_id="uv_seam_or_stretch",
        title="UV Seam / Texture Stretch",
        prompt="Inspect behind ears, jawline, hairline, and UV seam edges for visible color steps or texture stretching.",
        weight=1.0,
        remediation_hint="Enable multi-band Laplacian pyramid UV fusion and 16px UV gutter dilation.",
    ),
    "occluder_bleed": FaceJevProbeSpec(
        probe_id="occluder_bleed",
        title="Occluder Bleed (Glasses/Hair)",
        prompt="Inspect forehead and eye regions for dark glasses frames, hair bangs, or hand edges bleeding into skin albedo.",
        weight=1.1,
        remediation_hint="Verify 19-class CelebAMask-HQ occluder mask erosion before UV baking.",
    ),
    "double_feature_ghosting": FaceJevProbeSpec(
        probe_id="double_feature_ghosting",
        title="Double-Feature Ghosting",
        prompt="Inspect eyebrows, eyelids, and lip borders for misaligned multi-view registration causing doubled edges.",
        weight=1.0,
        remediation_hint="Tighten multi-frame BA reprojection error gate and grazing-angle weighting.",
    ),
    "eye_catchlight_baked": FaceJevProbeSpec(
        probe_id="eye_catchlight_baked",
        title="Baked Eye Corneal Catchlight",
        prompt="Inspect iris macro crop for unremoved bright white environmental reflection dots baked into iris albedo.",
        weight=0.9,
        remediation_hint="Enable polar-symmetry iris de-glinting in Stage 4 eye sub-pack extraction.",
    ),
    "neck_skin_mismatch": FaceJevProbeSpec(
        probe_id="neck_skin_mismatch",
        title="Head-Neck Skin Tone Mismatch",
        prompt="Inspect jaw-to-neck transition for abrupt hue, warmth, or luminance discontinuity.",
        weight=0.8,
        remediation_hint="Apply affine CIE Lab color matching along the face-to-neck transition band.",
    ),
    "wrinkle_noise_artifact": FaceJevProbeSpec(
        probe_id="wrinkle_noise_artifact",
        title="Dynamic Wrinkle Noise / Misalignment",
        prompt="Inspect expression renders and wrinkle normal map for striping artifacts or anatomically misplaced creases.",
        weight=0.7,
        remediation_hint="Increase temporal smoothing on expression bank and clamp wrinkle normal magnitude.",
    ),
    "ear_nostril_collapse": FaceJevProbeSpec(
        probe_id="ear_nostril_collapse",
        title="Ear / Nostril Black Collapse",
        prompt="Inspect ears, nostrils, and mouth corners for crushed black holes or smeared blotches.",
        weight=0.7,
        remediation_hint="Enable bilateral symmetry + Poisson completion on low-visibility cavity regions.",
    ),
}


@dataclass(frozen=True)
class FaceJevProbeResult:
    """Structured result for one FaceJevCritic probe (severity in ``{0.0, 0.5, 1.0}``)."""

    probe_id: FaceJevProbeId
    severity: float
    rationale: str
    bbox_xywh: tuple[float, float, float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "severity": round(float(self.severity), 3),
            "rationale": self.rationale,
            "bbox_xywh": list(self.bbox_xywh) if self.bbox_xywh is not None else None,
        }


@dataclass
class FaceJevAuditReport:
    """Aggregated 10-probe FaceJevCritic audit report."""

    asset_id: str
    transport_id: str
    probes: dict[FaceJevProbeId, FaceJevProbeResult] = field(default_factory=dict)
    cleanliness_score: float = 1.0
    flagged_defects: list[FaceJevProbeId] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "transport_id": self.transport_id,
            "cleanliness_score": round(float(self.cleanliness_score), 4),
            "flagged_defects": list(self.flagged_defects),
            "probes": {k: v.to_dict() for k, v in self.probes.items()},
            "warnings": list(self.warnings),
        }


@dataclass
class FaceJevObservation:
    """Multimodal & physical signal payload passed into a ``FaceJevTransportProtocol``."""

    asset_id: str
    metrics: FaceTexMetricsReport
    panel_data_uris: list[str] = field(default_factory=list)
    albedo_uv: np.ndarray | None = None
    neck_mask: np.ndarray | None = None
    face_core_mask: np.ndarray | None = None
    ear_nostril_mask: np.ndarray | None = None


@runtime_checkable
class FaceJevTransportProtocol(Protocol):
    """Protocol for VLM or deterministic heuristic FaceJevCritic evaluation backends."""

    transport_id: str

    def evaluate_probes(
        self,
        obs: FaceJevObservation,
        probes: Sequence[FaceJevProbeSpec],
    ) -> dict[FaceJevProbeId, FaceJevProbeResult]: ...


def _snap_severity(val: float) -> float:
    """Snap continuous defect risk score into canonical discrete VLM tiers ``{0.0, 0.5, 1.0}``."""
    v = float(np.clip(val, 0.0, 1.0))
    if v < 0.25:
        return 0.0
    if v < 0.75:
        return 0.5
    return 1.0


class DeterministicHeuristicFaceJevTransport:
    """Offline calibrated physics/image-signal FaceJev transport for deterministic CPU CI."""

    transport_id: str = "deterministic_heuristic_face_jev"

    def evaluate_probes(
        self,
        obs: FaceJevObservation,
        probes: Sequence[FaceJevProbeSpec],
    ) -> dict[FaceJevProbeId, FaceJevProbeResult]:
        m = obs.metrics
        out: dict[FaceJevProbeId, FaceJevProbeResult] = {}

        # Precompute optional UV-based neck mismatch & ear/nostril black collapse signals
        neck_de = 0.0
        if (
            obs.albedo_uv is not None
            and obs.neck_mask is not None
            and obs.face_core_mask is not None
        ):
            alb = np.clip(np.asarray(obs.albedo_uv, dtype=np.float64), 0.0, 1.0)
            nm = np.asarray(obs.neck_mask, dtype=np.float64) > 0.4
            fm = np.asarray(obs.face_core_mask, dtype=np.float64) > 0.4
            if np.any(nm) and np.any(fm):
                mean_neck = np.mean(alb[nm], axis=0).reshape(1, 1, 3)
                mean_face = np.mean(alb[fm], axis=0).reshape(1, 1, 3)
                neck_de = float(
                    ciede2000_delta_e(rgb_to_cielab(mean_neck), rgb_to_cielab(mean_face))[0, 0]
                )

        crush_ratio = 0.0
        if obs.albedo_uv is not None:
            alb = np.clip(np.asarray(obs.albedo_uv, dtype=np.float64), 0.0, 1.0)
            lum = 0.2126 * alb[..., 0] + 0.7152 * alb[..., 1] + 0.0722 * alb[..., 2]
            if obs.ear_nostril_mask is not None and np.any(obs.ear_nostril_mask > 0.4):
                em = np.asarray(obs.ear_nostril_mask, dtype=np.float64) > 0.4
                crush_ratio = float(np.mean(lum[em] < 0.02))
            else:
                crush_ratio = float(np.mean(lum < 0.02))

        for spec in probes:
            pid = spec.probe_id
            if pid == "baked_shadow_or_highlight":
                sev = (
                    1.0
                    if (m.light_flip_albedo_delta_e00 > 6.0 or m.specular_leak_ratio > 0.05)
                    else (
                        0.5
                        if (m.light_flip_albedo_delta_e00 > 3.8 or m.specular_leak_ratio > 0.015)
                        else 0.0
                    )
                )
                rat = f"light_flip_ΔE00={m.light_flip_albedo_delta_e00:.2f}, spec_leak={m.specular_leak_ratio:.3f}"
            elif pid == "plastic_wax_skin":
                sev = (
                    1.0
                    if m.pore_psd_score < 0.15
                    else (
                        0.5
                        if (m.pore_psd_score < 0.35 or m.tzone_roughness_contrast < 0.01)
                        else 0.0
                    )
                )
                rat = f"pore_psd={m.pore_psd_score:.3f}, tzone_contrast={m.tzone_roughness_contrast:.3f}"
            elif pid == "identity_drift":
                sev = 1.0 if m.id_cosine_sim < 0.65 else (0.5 if m.id_cosine_sim < 0.78 else 0.0)
                rat = f"id_cosine_sim={m.id_cosine_sim:.3f}"
            elif pid == "uv_seam_or_stretch":
                sev = (
                    1.0
                    if m.uv_seam_discontinuity_ratio > 2.6
                    else (0.5 if m.uv_seam_discontinuity_ratio > 1.8 else 0.0)
                )
                rat = f"uv_seam_ratio={m.uv_seam_discontinuity_ratio:.2f}"
            elif pid == "occluder_bleed":
                sev = (
                    1.0
                    if m.visible_protect_delta_e00 > 3.5
                    else (0.5 if m.visible_protect_delta_e00 > 1.5 else 0.0)
                )
                rat = f"visible_protect_ΔE00={m.visible_protect_delta_e00:.2f}"
            elif pid == "double_feature_ghosting":
                sev = 1.0 if m.relight_ssim < 0.65 else (0.5 if m.relight_ssim < 0.78 else 0.0)
                rat = f"relight_ssim={m.relight_ssim:.3f}"
            elif pid == "eye_catchlight_baked":
                sev = (
                    1.0
                    if m.eye_glint_residual > 0.04
                    else (0.5 if m.eye_glint_residual > 0.01 else 0.0)
                )
                rat = f"eye_glint_residual={m.eye_glint_residual:.4f}"
            elif pid == "neck_skin_mismatch":
                sev = 1.0 if neck_de > 10.0 else (0.5 if neck_de > 5.0 else 0.0)
                rat = f"neck_face_ΔE00={neck_de:.2f}"
            elif pid == "wrinkle_noise_artifact":
                sev = (
                    1.0
                    if m.normal_unit_err > 0.04
                    else (0.5 if (m.normal_unit_err > 0.01 or m.wrinkle_corr < -0.15) else 0.0)
                )
                rat = f"normal_unit_err={m.normal_unit_err:.4f}, wrinkle_corr={m.wrinkle_corr:.3f}"
            else:  # ear_nostril_collapse
                sev = (
                    1.0
                    if (crush_ratio > 0.15 or m.uv_valid_coverage < 0.90)
                    else (0.5 if (crush_ratio > 0.05 or m.uv_valid_coverage < 0.97) else 0.0)
                )
                rat = f"black_crush_ratio={crush_ratio:.3f}, uv_cov={m.uv_valid_coverage:.3f}"

            out[pid] = FaceJevProbeResult(probe_id=pid, severity=sev, rationale=rat)
        return out


class HttpFaceJevTransport:
    """OpenAI/vLLM multimodal HTTP client targeting Foundary ``Qwen2.5-VL`` (<= 6 panels)."""

    transport_id: str = "http_vllm_qwen25vl_face_jev"

    def __init__(
        self,
        endpoint_url: str,
        *,
        model: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        api_key: str = "",
        timeout_sec: float = 30.0,
    ) -> None:
        self.endpoint_url = endpoint_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_sec = float(timeout_sec)

    def evaluate_probes(
        self,
        obs: FaceJevObservation,
        probes: Sequence[FaceJevProbeSpec],
    ) -> dict[FaceJevProbeId, FaceJevProbeResult]:
        if len(obs.panel_data_uris) > MAX_FACE_JEV_IMAGES:
            raise ContractValidationError(
                f"FaceJevCritic received {len(obs.panel_data_uris)} panels > limit {MAX_FACE_JEV_IMAGES}.",
                agent_fix_hint="Pass at most 6 diagnostic panels (input, albedo, relights, macro).",
            )
        probe_lines = "\n".join(f"- {p.probe_id}: {p.prompt}" for p in probes)
        sys_prompt = (
            "You are FaceJevCritic, an industrial facial PBR lookdev auditor. "
            "Evaluate the provided 6-panel facial reconstruction images and return ONLY valid JSON "
            'mapping each probe_id to {"severity": 0.0 | 0.5 | 1.0, "rationale": str, "bbox_xywh": null | [x,y,w,h]}.'
        )
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": f"Audit asset {obs.asset_id} on these 10 probes:\n{probe_lines}",
            }
        ]
        for uri in obs.panel_data_uris:
            content.append({"type": "image_url", "image_url": {"url": uri}})

        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": content},
                ],
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            f"{self.endpoint_url}/v1/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )
        from synapse.bridge.http_security import safe_urlopen

        try:
            with safe_urlopen(req, timeout=self.timeout_sec, allow_loopback=True) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise BackendUnavailableError(
                f"FaceJevCritic VLM endpoint unreachable ({self.endpoint_url}): {exc}",
                agent_fix_hint="Start Foundary Qwen2.5-VL vLLM or omit '--vlm-url' to use deterministic heuristic critic.",
            ) from exc

        try:
            msg_text = str(raw_resp["choices"][0]["message"]["content"])
            parsed = json.loads(msg_text)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise ContractValidationError(
                f"Malformed FaceJevCritic VLM JSON response: {exc}"
            ) from exc

        results: dict[FaceJevProbeId, FaceJevProbeResult] = {}
        for spec in probes:
            entry = parsed.get(spec.probe_id, {})
            sev = _snap_severity(float(entry.get("severity", 0.0)))
            rat = str(entry.get("rationale", "vlm_scored"))
            raw_box = entry.get("bbox_xywh")
            bbox: tuple[float, float, float, float] | None = None
            if isinstance(raw_box, list) and len(raw_box) == 4:
                bbox = (float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3]))
            results[spec.probe_id] = FaceJevProbeResult(
                probe_id=spec.probe_id, severity=sev, rationale=rat, bbox_xywh=bbox
            )
        return results


class MockFaceJevTransport:
    """Deterministic unit-test transport returning fixed per-probe severities."""

    transport_id: str = "mock_face_jev"

    def __init__(self, overrides: Mapping[FaceJevProbeId, float] | None = None) -> None:
        self._overrides = dict(overrides or {})

    def evaluate_probes(
        self,
        obs: FaceJevObservation,
        probes: Sequence[FaceJevProbeSpec],
    ) -> dict[FaceJevProbeId, FaceJevProbeResult]:
        return {
            p.probe_id: FaceJevProbeResult(
                probe_id=p.probe_id,
                severity=_snap_severity(self._overrides.get(p.probe_id, 0.0)),
                rationale=f"mock({obs.asset_id})",
            )
            for p in probes
        }


class FaceJevCritic:
    """10-probe facial PBR texture & relighting defect auditor (DESIGN §5.2)."""

    def __init__(
        self,
        transport: FaceJevTransportProtocol | None = None,
        *,
        probes: Sequence[FaceJevProbeId] = FACE_JEV_PROBES,
    ) -> None:
        self._transport: FaceJevTransportProtocol = (
            transport if transport is not None else DeterministicHeuristicFaceJevTransport()
        )
        self._specs = [FACE_JEV_PROBE_REGISTRY[p] for p in probes]

    def audit(self, obs: FaceJevObservation) -> FaceJevAuditReport:
        """Run all 10 facial defect probes and compute weighted ``cleanliness_score`` in ``[0, 1]``."""
        results = self._transport.evaluate_probes(obs, self._specs)
        total_w = 0.0
        penalty_w = 0.0
        flagged: list[FaceJevProbeId] = []
        for spec in self._specs:
            res = results[spec.probe_id]
            total_w += spec.weight
            penalty_w += spec.weight * float(np.clip(res.severity, 0.0, 1.0))
            if res.severity >= 0.5:
                flagged.append(spec.probe_id)
        cleanliness = float(np.clip(1.0 - penalty_w / max(total_w, 1e-8), 0.0, 1.0))
        return FaceJevAuditReport(
            asset_id=obs.asset_id,
            transport_id=self._transport.transport_id,
            probes=results,
            cleanliness_score=round(cleanliness, 4),
            flagged_defects=flagged,
        )


def merge_face_jev_with_hard_gates(
    jev_report: FaceJevAuditReport,
    hard_violations: Sequence[str],
    *,
    min_cleanliness: float = 0.65,
) -> tuple[bool, list[str]]:
    """Enforce NEG-FT09: FaceJevCritic high score can NEVER override failed physical/relight gates.

    Returns ``(final_passed, combined_violations)``.
    """
    combined = list(hard_violations)
    if jev_report.cleanliness_score < min_cleanliness:
        combined.append(
            f"face_jev_cleanliness_score={jev_report.cleanliness_score:.3f} < {min_cleanliness} "
            f"(defects={jev_report.flagged_defects})"
        )
    # NEG-FT09 invariant: if ANY hard gate failed, final_passed is strictly False regardless of VLM score!
    final_passed = (len(hard_violations) == 0) and (jev_report.cleanliness_score >= min_cleanliness)
    return final_passed, combined
