"""Visual Jev & QuadJev calibrated logits critic for 3D asset defect detection (pure math + stdlib + numpy + pydantic)."""

from __future__ import annotations

import datetime
import math
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

import numpy as np

from synapse.errors import (
    BackendUnavailableError,
    ContractValidationError,
)
from synapse.inspect._jev_probes import (
    _DEFECT_CATEGORIES as _DEFECT_CATEGORIES,
)
from synapse.inspect._jev_probes import (
    _PROBE_REGISTRY_BY_STR as _PROBE_REGISTRY_BY_STR,
)
from synapse.inspect._jev_probes import (
    ALL_DEFECT_PROBES as ALL_DEFECT_PROBES,
)
from synapse.inspect._jev_probes import (
    BASE_DEFECT_PROBES as BASE_DEFECT_PROBES,
)
from synapse.inspect._jev_probes import (
    PROBE_REGISTRY as PROBE_REGISTRY,
)
from synapse.inspect._jev_probes import (
    QUAD_EXTRA_PROBES as QUAD_EXTRA_PROBES,
)
from synapse.inspect._jev_probes import (
    JevProbeSpec as JevProbeSpec,
)
from synapse.inspect._jev_probes import (
    ProbeDomain as ProbeDomain,
)
from synapse.inspect._jev_transports import (
    _EXTRA_PROBE_MATCHERS as _EXTRA_PROBE_MATCHERS,
)
from synapse.inspect._jev_transports import (
    _NO_TOKENS as _NO_TOKENS,
)
from synapse.inspect._jev_transports import (
    _YES_TOKENS as _YES_TOKENS,
)
from synapse.inspect._jev_transports import (
    CascadeJevTransport as CascadeJevTransport,
)
from synapse.inspect._jev_transports import (
    HttpJevTransport as HttpJevTransport,
)
from synapse.inspect._jev_transports import (
    JevTransportProtocol as JevTransportProtocol,
)
from synapse.inspect._jev_transports import (
    MockJevTransport as MockJevTransport,
)
from synapse.inspect._jev_transports import (
    _extract_yes_no_logprobs as _extract_yes_no_logprobs,
)
from synapse.inspect._jev_transports import (
    _logsumexp as _logsumexp,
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
from synapse.render_core.provenance_guard import assert_real_pbr_for_perceptual_judge

MAX_IMAGES_PER_PROMPT: int = 8
MAX_MACRO_ROIS_PER_PROBE: int = 2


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
        """Build a view bundle from a flat list of image URIs."""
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
# Token normalization helpers (R1056-F03: unified logsumexp)
# -------------------------------------------------------------------

# -------------------------------------------------------------------
# Visual Jev Critic (base 6 probes) & QuadJevCritic (13 probes), v2.1.0
# -------------------------------------------------------------------


class VisualJevCritic:
    """Calibrated VLM-based 3D asset defect detector with per-probe temperatures."""

    DEFECT_PROBES: ClassVar[list[DefectCategory]] = list(BASE_DEFECT_PROBES)
    REPORT_SCHEMA_VERSION: ClassVar[Literal["2.1.0"]] = "2.1.0"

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
                else self._PROBE_PROMPTS.get(cat, f"Is there a {cat} defect? Answer Yes or No.")
            )
            if bundle is not None and spec is not None:
                uris = bundle.select_for_probe(spec)
            else:
                uris = list(image_uris[:MAX_IMAGES_PER_PROMPT])
            planned.append((cat, uris, prompt))

        # Group queries sharing identical image prefix together to maximize vLLM KV prefix cache.
        grouped_order: list[
            tuple[tuple[str, ...], list[tuple[DefectCategory, list[str], str]]]
        ] = []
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
        assert_real_pbr_for_perceptual_judge(
            (image_uris, view_bundle), judge_name="VisualJevCritic"
        )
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
        topo = (
            float(max(0.0, 1.0 - float(np.mean(domain_buckets["topology"])))) if has_topo else 1.0
        )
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
                    sum(w * float(r["hi3deval"][dim]) for w, r in zip(norm_w, results, strict=True))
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
