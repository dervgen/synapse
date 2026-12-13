"""Four-layer lexicographic CompositeRewardModel (SYN-RFC-0070 M66).

Hierarchy (lexicographic invariance):
    - Layer 0: Deterministic topological/structural hard barrier
      (2-manifold, finite geometry, non-degenerate, optional watertight/boundary).
      Any violation strictly bounds ``total_reward < 0.0`` regardless of Layer 1-3.
    - Layer 1: Geometric fidelity (Chamfer, Hausdorff, F-score, IoU, Depth, Normal)
      & perceptual appearance (Patch-LPIPS, DINOv2, CIEDE2000, Identity) anchored
      to ``synapse.metrics.profiles``.
    - Layer 2: Physical plausibility & kinematics (foot sliding, volume breathing,
      bone length drift, ZMP margin, penetration).
    - Layer 3: Visual Jev calibrated logits critic + Hi3DEval decomposed score.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from synapse.errors import RewardHackingError
from synapse.inspect.geometry_gate import validate_mesh_geometry
from synapse.metrics.profiles import get_profile_thresholds
from synapse.observability import get_probe
from synapse.recon.geometry.defects import compute_boundary_edge_ratio
from synapse.rl.schemas import (
    CompositeRewardBreakdown,
    CompositeRewardConfig,
    LayerVerdict,
    RLRolloutSample,
)

__all__ = [
    "CompositeRewardModel",
    "compute_step_prm_reward",
]


def compute_step_prm_reward(
    prev_potential: float,
    next_potential: float,
    *,
    step_cost: float = 0.01,
) -> float:
    """Compute dense Step-PRM surgery reward `Phi(M_t) - Phi(M_{t-1}) - step_cost`."""
    return round(float(next_potential) - float(prev_potential) - float(step_cost), 6)


def _score_lower_is_better(value: float, threshold: float) -> float:
    """Smoothly map lower-is-better metric into ``(0, 1]`` anchored at threshold.

    At ``value == 0`` -> ``1.0``; at ``value == threshold`` -> ``0.5``.
    """
    if not math.isfinite(value) or value < 0.0:
        return 0.0
    t = max(float(threshold), 1e-6)
    return float(1.0 / (1.0 + (value / t)))


def _score_higher_is_better(value: float, threshold: float) -> float:
    """Smoothly map higher-is-better metric (typically in [0, 1]) anchored at threshold."""
    if not math.isfinite(value):
        return 0.0
    t = max(float(threshold), 1e-6)
    if value >= t:
        return float(min(1.0, 0.75 + 0.25 * (value - t) / max(1.0 - t, 1e-3)))
    return float(max(0.0, 0.75 * (value / t)))


class CompositeRewardModel:
    """Lexicographic 4-layer composite reward model anchored to official profile thresholds."""

    def __init__(
        self,
        config: CompositeRewardConfig | None = None,
        *,
        jev_critic: Any | None = None,
        scheduler: Any | None = None,
    ) -> None:
        self.config = config or CompositeRewardConfig()
        self._jev_critic = jev_critic
        self._scheduler = scheduler
        self._thresholds = get_profile_thresholds(self.config.gate_profile)
        self._eval_step = 0

    def _evaluate_layer0(
        self,
        candidate: dict[str, Any],
        metrics: dict[str, float],
    ) -> tuple[bool, list[str], dict[str, float]]:
        """Evaluate Layer 0 topological hard gate."""
        reasons: list[str] = []
        l0_metrics: dict[str, float] = {}

        verts = candidate.get("vertices")
        faces = candidate.get("faces")
        if verts is not None and faces is not None:
            v_arr = np.asarray(verts, dtype=np.float64)
            f_arr = np.asarray(faces, dtype=np.int64)
            if not np.all(np.isfinite(v_arr)):
                reasons.append("Non-finite vertex coordinates detected.")
            backend = self.config.geometry_backend
            if backend == "auto":
                from synapse.bridge.aether_bridge import has_aether_geo

                backend = "native" if has_aether_geo() else "python"
            geo_res = validate_mesh_geometry(
                v_arr,
                f_arr,
                require_watertight=self.config.require_watertight,
                backend=backend,
            )
            b_ratio = compute_boundary_edge_ratio(v_arr, f_arr)
            l0_metrics["boundary_edge_ratio"] = b_ratio
            l0_metrics["num_degenerate_faces"] = float(len(geo_res.degenerate_face_indices))
            l0_metrics["num_self_intersections"] = float(len(geo_res.self_intersecting_pairs))
            l0_metrics["num_floating_islands"] = float(len(geo_res.floating_island_face_indices))
            l0_metrics["is_manifold"] = 1.0 if geo_res.is_manifold else 0.0
            l0_metrics["is_watertight"] = 1.0 if geo_res.is_watertight else 0.0
            if not geo_res.passed:
                reasons.extend(geo_res.failure_reasons)
            if not self.config.require_watertight and b_ratio > self.config.max_boundary_edge_ratio:
                reasons.append(
                    f"Boundary edge ratio {b_ratio:.3f} > max {self.config.max_boundary_edge_ratio:.3f}."
                )

        # Also validate precomputed topological metric keys if explicitly supplied
        if metrics.get("non_manifold_edges", 0.0) > 0.0:
            reasons.append(
                f"non_manifold_edges={metrics['non_manifold_edges']} exceeds hard limit 0."
            )
        if metrics.get("non_manifold_vertices", 0.0) > 0.0:
            reasons.append(
                f"non_manifold_vertices={metrics['non_manifold_vertices']} exceeds hard limit 0."
            )
        if metrics.get("degenerate_faces", 0.0) > 0.0:
            reasons.append(f"degenerate_faces={metrics['degenerate_faces']} > 0.")
        if metrics.get("self_intersections", 0.0) > 0.0:
            reasons.append(f"self_intersections={metrics['self_intersections']} > 0.")
        if self.config.require_watertight and "watertight_pct" in metrics:
            wt_thresh = self._thresholds.get("watertight_pct", 98.0)
            if metrics["watertight_pct"] < wt_thresh:
                reasons.append(f"watertight_pct={metrics['watertight_pct']:.2f} < {wt_thresh:.2f}.")
        elif (
            self.config.require_watertight
            and "is_watertight" in metrics
            and float(metrics["is_watertight"]) < 0.5
        ):
            reasons.append("is_watertight=False flagged in precomputed metrics.")
        if metrics.get("finite_ratio", 1.0) < 1.0:
            reasons.append(f"finite_ratio={metrics['finite_ratio']:.3f} < 1.0.")

        if candidate.get("layer0_passed") is False and not reasons:
            reasons.append("Explicit layer0_passed=False flagged on candidate.")

        # PR-FIX-05: Fail-closed when neither raw geometry nor precomputed
        # topology metrics are available — prevents empty candidates from
        # silently passing Layer 0.
        has_live_geo = verts is not None and faces is not None
        has_precomputed = any(
            k in metrics
            for k in (
                "non_manifold_edges",
                "non_manifold_vertices",
                "degenerate_faces",
                "self_intersections",
                "watertight_pct",
                "finite_ratio",
                "is_manifold",
                "is_watertight",
                "boundary_edge_ratio",
                "num_degenerate_faces",
                "num_self_intersections",
            )
        )
        if not has_live_geo and not has_precomputed and not reasons:
            reasons.append("No geometry data or precomputed topology metrics for L0 validation.")

        passed = len(reasons) == 0
        return passed, reasons, l0_metrics

    def _evaluate_layer1(
        self,
        candidate: dict[str, Any],
        metrics: dict[str, float],
        reference: dict[str, Any] | None,
    ) -> tuple[float, float, dict[str, float]]:
        """Evaluate Layer 1 geometric fidelity and perceptual/style appearance."""
        # Compute live geometry / appearance metrics when raw arrays are passed
        working = dict(metrics)
        if reference is not None:
            if (
                "points" in candidate
                and "points" in reference
                and ("chamfer_mm" not in working or "hausdorff_mm" not in working)
            ):
                from synapse.metrics.roundtrip import chamfer_mm, hausdorff_mm

                p_pts = np.asarray(candidate["points"], dtype=np.float64)
                g_pts = np.asarray(reference["points"], dtype=np.float64)
                working.setdefault("chamfer_mm", chamfer_mm(p_pts, g_pts))
                working.setdefault("hausdorff_mm", hausdorff_mm(p_pts, g_pts))

            if "frames" in candidate and "frames" in reference:
                from synapse.metrics.perceptual import (
                    dino_cosine_sim,
                    identity_embedding_sim,
                    patch_lpips,
                )

                pf = np.asarray(candidate["frames"])
                gf = np.asarray(reference["frames"])
                working.setdefault("dino_cosine_sim", dino_cosine_sim(pf, gf))
                working.setdefault("patch_lpips", patch_lpips(pf, gf))
                working.setdefault("identity_embedding_sim", identity_embedding_sim(pf, gf))

        th = self._thresholds
        geom_scores: list[float] = []
        if "chamfer_mm" in working:
            geom_scores.append(
                _score_lower_is_better(working["chamfer_mm"], th.get("chamfer_mm", 4.0))
            )
        if "hausdorff_mm" in working:
            # Anchor Hausdorff multiplier to official profile Chamfer scale
            hd_scale = th.get("chamfer_mm", 4.0) * 4.0
            geom_scores.append(_score_lower_is_better(working["hausdorff_mm"], hd_scale))
        if "f_score_1mm" in working:
            geom_scores.append(
                _score_higher_is_better(working["f_score_1mm"], th.get("f_score_1mm", 0.78))
            )
        if "f_score_5mm" in working:
            geom_scores.append(
                _score_higher_is_better(working["f_score_5mm"], th.get("f_score_5mm", 0.90))
            )
        if "silhouette_iou" in working:
            geom_scores.append(
                _score_higher_is_better(working["silhouette_iou"], th.get("silhouette_iou", 0.85))
            )
        if "depth_rmse_m" in working:
            geom_scores.append(
                _score_lower_is_better(working["depth_rmse_m"], th.get("depth_rmse_m", 0.15))
            )
        if "normal_angular_error_deg" in working:
            geom_scores.append(
                _score_lower_is_better(
                    working["normal_angular_error_deg"],
                    th.get("normal_angular_error_deg", 15.0),
                )
            )
        geom_val = (
            float(np.mean(geom_scores))
            if geom_scores
            else (
                float(np.clip(working["geom_score"], 0.0, 1.0)) if "geom_score" in working else 0.0
            )
        )

        tex_scores: list[float] = []
        if "dino_cosine_sim" in working:
            tex_scores.append(_score_higher_is_better(working["dino_cosine_sim"], 0.75))
        if "identity_embedding_sim" in working:
            tex_scores.append(_score_higher_is_better(working["identity_embedding_sim"], 0.80))
        if "patch_lpips" in working:
            tex_scores.append(_score_lower_is_better(working["patch_lpips"], 0.25))
        if "border_ring_ciede2000" in working:
            tex_scores.append(
                _score_lower_is_better(
                    working["border_ring_ciede2000"], th.get("border_ring_ciede2000", 2.0)
                )
            )
        if "albedo_delta_e00" in working:
            tex_scores.append(
                _score_lower_is_better(working["albedo_delta_e00"], th.get("albedo_delta_e00", 5.0))
            )
        if "ciede2000" in working:
            tex_scores.append(_score_lower_is_better(working["ciede2000"], 5.0))
        tex_val = (
            float(np.mean(tex_scores))
            if tex_scores
            else (
                float(np.clip(working["texture_score"], 0.0, 1.0))
                if "texture_score" in working
                else 0.0
            )
        )
        return geom_val, tex_val, working

    def _evaluate_layer2(
        self,
        candidate: dict[str, Any],
        metrics: dict[str, float],
    ) -> float:
        """Evaluate Layer 2 kinematics & physics plausibility anchored to profiles."""
        # Wire live Tier-2 AnalyticalPhysicsEvaluator when raw skeleton/vertex trajectory is passed
        skel = candidate.get("skeleton")
        if skel is None:
            skel = candidate.get("joint_positions")
        verts_seq = candidate.get("vertices_seq")
        if skel is not None or verts_seq is not None:
            from synapse.physics.analytical_evaluator import AnalyticalPhysicsEvaluator

            phys_eval = AnalyticalPhysicsEvaluator()
            phys_res = phys_eval.evaluate(
                skeleton=skel,
                vertices_seq=verts_seq,
                bone_indices=candidate.get("bone_indices"),
                env_points=candidate.get("env_points"),
            )
            for k, v in phys_res.metrics.items():
                metrics.setdefault(k, v)

        th = self._thresholds
        phys_scores: list[float] = []
        if "foot_sliding_cm" in metrics:
            phys_scores.append(
                _score_lower_is_better(metrics["foot_sliding_cm"], th.get("foot_sliding_cm", 1.5))
            )
        if "volume_breathing_pct" in metrics:
            phys_scores.append(
                _score_lower_is_better(
                    metrics["volume_breathing_pct"], th.get("volume_breathing_pct", 3.0)
                )
            )
        if "bone_length_drift_pct" in metrics:
            phys_scores.append(
                _score_lower_is_better(
                    metrics["bone_length_drift_pct"], th.get("bone_length_drift_pct", 2.0)
                )
            )
        if "penetration_depth_cm" in metrics:
            phys_scores.append(_score_lower_is_better(metrics["penetration_depth_cm"], 1.0))
        zmp_raw = metrics.get("zmp_margin", metrics.get("zmp_margin_m"))
        if zmp_raw is not None:
            # ZMP margin >= 0 inside support polygon -> high score; negative -> penalty
            zmp = float(zmp_raw)
            phys_scores.append(float(np.clip(0.5 + 0.5 * math.tanh(zmp * 5.0), 0.0, 1.0)))
        if phys_scores:
            return float(np.mean(phys_scores))
        if "physics_score" in metrics:
            return float(np.clip(metrics["physics_score"], 0.0, 1.0))
        return 0.0

    def _evaluate_layer3(
        self,
        candidate: dict[str, Any],
        metrics: dict[str, float],
    ) -> float:
        """Evaluate Layer 3 neural quality (Visual Jev + Hi3DEval)."""
        image_uris = candidate.get("image_uris")
        asset_id = str(candidate.get("sample_id") or candidate.get("asset_id") or "candidate")
        if self._jev_critic is not None and image_uris:
            prompt = str(candidate.get("prompt", ""))
            res = self._jev_critic.compute_reward_score(
                asset_id=asset_id,
                image_uris=list(image_uris),
                prompt=prompt,
            )
            metrics["jev_score"] = float(res["overall_score"])
            return float(np.clip(res["overall_score"], 0.0, 1.0))

        if "jev_score" in metrics or "hi3d_overall" in metrics:
            vals = [float(metrics[k]) for k in ("jev_score", "hi3d_overall") if k in metrics]
            return float(np.clip(float(np.mean(vals)), 0.0, 1.0))
        if "neural_score" in metrics:
            return float(np.clip(metrics["neural_score"], 0.0, 1.0))
        return 0.0

    def _active_weights(self, override: dict[str, float] | None) -> dict[str, float]:
        raw = dict(
            override or (self._scheduler.get_weights() if self._scheduler else self.config.weights)
        )
        keys = ("geom", "texture", "physics", "neural")
        vals = {k: max(0.0, float(raw.get(k, 0.25))) for k in keys}
        tot = sum(vals.values())
        if tot <= 0.0:
            return {k: 0.25 for k in keys}
        return {k: vals[k] / tot for k in keys}

    def evaluate(
        self,
        candidate: dict[str, Any] | RLRolloutSample,
        *,
        reference: dict[str, Any] | None = None,
        weights: dict[str, float] | None = None,
        step: int | None = None,
        strict_real: bool | None = None,
    ) -> CompositeRewardBreakdown:
        """Score a candidate generation across Layers 0 -> 3 enforcing lexicographic order."""
        is_strict = self.config.strict_real if strict_real is None else bool(strict_real)
        cand_dict = (
            candidate.model_dump() if isinstance(candidate, RLRolloutSample) else dict(candidate)
        )
        raw_metrics = dict(cand_dict.get("metrics") or {})
        non_finite_keys: list[str] = []
        metrics: dict[str, float] = {}
        for k, v in raw_metrics.items():
            if isinstance(v, bool):
                continue
            if v is None:
                non_finite_keys.append(str(k))
            elif isinstance(v, (int, float, np.floating, np.integer)):
                fv = float(v)
                if math.isfinite(fv):
                    metrics[str(k)] = fv
                else:
                    non_finite_keys.append(str(k))

        if is_strict and non_finite_keys:
            raise RewardHackingError(
                f"CompositeRewardModel strict_real rejected non-finite metric(s): {non_finite_keys}.",
                agent_fix_hint="Eliminate NaN/Inf/None metrics before scoring RL candidates (NEG-239-11).",
            )

        if self.config.reward_profile == "quadforge_tridomain":
            _QF_REQUIRED_KEYS = (
                "quad_score_total",
                "hd95",
                "uv_utilization",
                "bake_ssim",
                "skeleton_accuracy",
                "skin_weight_score",
            )
            if is_strict:
                missing_qf = [k for k in _QF_REQUIRED_KEYS if k not in metrics]
                if missing_qf:
                    raise RewardHackingError(
                        "CompositeRewardModel strict_real rejected quadforge_tridomain candidate "
                        f"missing mandatory measured metric(s): {missing_qf}.",
                        agent_fix_hint="Supply all measured quad/UV/rig metrics (NEG-239-11).",
                    )
            for nfk in non_finite_keys:
                metrics[nfk] = float("nan")
            return self._evaluate_quadforge_tridomain(
                cand_dict, metrics, weights=weights, step=step
            )

        _QUALITY_SIGNAL_KEYS = frozenset(
            {
                "chamfer_mm",
                "hausdorff_mm",
                "f_score_1mm",
                "f_score_5mm",
                "silhouette_iou",
                "depth_rmse_m",
                "normal_angular_error_deg",
                "geom_score",
                "dino_cosine_sim",
                "identity_embedding_sim",
                "patch_lpips",
                "border_ring_ciede2000",
                "albedo_delta_e00",
                "ciede2000",
                "texture_score",
                "foot_sliding_cm",
                "volume_breathing_pct",
                "bone_length_drift_pct",
                "penetration_depth_cm",
                "zmp_margin",
                "zmp_margin_m",
                "physics_score",
                "jev_score",
                "hi3d_overall",
                "neural_score",
            }
        )
        has_live_quality = (
            (
                reference is not None
                and (
                    ("points" in cand_dict and "points" in reference)
                    or ("frames" in cand_dict and "frames" in reference)
                )
            )
            or cand_dict.get("skeleton") is not None
            or cand_dict.get("joint_positions") is not None
            or cand_dict.get("vertices_seq") is not None
            or (self._jev_critic is not None and bool(cand_dict.get("image_uris")))
        )
        has_quality_metrics = (
            bool(_QUALITY_SIGNAL_KEYS.intersection(metrics.keys())) or has_live_quality
        )
        if is_strict and not has_quality_metrics:
            raise RewardHackingError(
                "CompositeRewardModel strict_real rejected candidate with zero measured L1/L2/L3 quality signals.",
                agent_fix_hint="Supply measured geometric/texture/physics/neural metrics or live reference inputs (NEG-239-11).",
            )

        w_used = self._active_weights(weights)
        l0_passed, veto_reasons, l0_metrics = self._evaluate_layer0(cand_dict, metrics)
        for nfk in non_finite_keys:
            veto_reasons.append(f"L0:non_finite_metric:{nfk}")
        if not has_quality_metrics:
            veto_reasons.append("L0:empty_quality_metrics:no_measured_l1_l2_l3_signals")
        if veto_reasons:
            l0_passed = False
        metrics.update(l0_metrics)

        verdicts: list[LayerVerdict] = [
            LayerVerdict(
                layer_name="layer0_topology",
                passed=l0_passed,
                score=1.0 if l0_passed else -1.0,
                veto_reasons=veto_reasons,
                metrics=l0_metrics,
            )
        ]

        if not l0_passed and self.config.mode == "hard_veto":
            breakdown = CompositeRewardBreakdown(
                total_reward=float(self.config.hard_veto_reward),
                layer0_passed=False,
                layer0_penalty=float(self.config.hard_veto_reward),
                veto_reasons=veto_reasons,
                weights_used=w_used,
                mode=self.config.mode,
                layer_verdicts=verdicts,
                metrics=metrics,
            )
            self._log_to_traceboard(breakdown, step=step)
            return breakdown

        geom_s, tex_s, metrics = self._evaluate_layer1(cand_dict, metrics, reference)
        phys_s = self._evaluate_layer2(cand_dict, metrics)
        neural_s = self._evaluate_layer3(cand_dict, metrics)

        verdicts.extend(
            [
                LayerVerdict(layer_name="layer1_geom", passed=True, score=geom_s),
                LayerVerdict(layer_name="layer1_texture", passed=True, score=tex_s),
                LayerVerdict(layer_name="layer2_physics", passed=True, score=phys_s),
                LayerVerdict(layer_name="layer3_neural", passed=True, score=neural_s),
            ]
        )

        if not l0_passed:
            # GRPO shaped bounded negative barrier (< 0.0) graded by violation severity
            penalty = float(
                max(
                    -1.0,
                    min(
                        -0.05,
                        self.config.grpo_base_penalty
                        - self.config.grpo_violation_step * max(1, len(veto_reasons)),
                    ),
                )
            )
            breakdown = CompositeRewardBreakdown(
                total_reward=penalty,
                layer0_passed=False,
                layer0_penalty=penalty,
                layer1_geom=geom_s,
                layer1_texture=tex_s,
                layer2_physics=phys_s,
                layer3_neural=neural_s,
                veto_reasons=veto_reasons,
                weights_used=w_used,
                mode=self.config.mode,
                layer_verdicts=verdicts,
                metrics=metrics,
            )
            self._log_to_traceboard(breakdown, step=step)
            return breakdown

        weighted_total = (
            w_used["geom"] * geom_s
            + w_used["texture"] * tex_s
            + w_used["physics"] * phys_s
            + w_used["neural"] * neural_s
        )
        total_clamped = float(max(0.0, min(1.0, weighted_total)))

        breakdown = CompositeRewardBreakdown(
            total_reward=total_clamped,
            layer0_passed=True,
            layer0_penalty=0.0,
            layer1_geom=geom_s,
            layer1_texture=tex_s,
            layer2_physics=phys_s,
            layer3_neural=neural_s,
            veto_reasons=[],
            weights_used=w_used,
            mode=self.config.mode,
            layer_verdicts=verdicts,
            metrics=metrics,
        )
        self._log_to_traceboard(breakdown, step=step)
        return breakdown

    def _evaluate_quadforge_tridomain(
        self,
        cand_dict: dict[str, Any],
        metrics: dict[str, float],
        *,
        weights: dict[str, float] | None = None,
        step: int | None = None,
    ) -> CompositeRewardBreakdown:
        """Evaluate RFC 0105/0106 4-layer lexicographic `quadforge_tridomain` reward."""
        qf = self.config.quadforge_weights
        reasons: list[str] = []

        # Layer 0: Fail-closed on empty or non-finite metrics before deterministic checks.
        if not metrics:
            reasons.append("L0:empty_metrics")
        else:
            for m_key, m_val in metrics.items():
                if not math.isfinite(float(m_val)):
                    reasons.append(f"L0:non_finite_metric:{m_key}")

        # Layer 0: Deterministic manifold, Jacobian, self-intersection, boundary & <=15% face budget (NEG-105-03).
        if metrics.get("is_manifold", 1.0) < 0.5 or metrics.get("non_manifold_edges", 0.0) > 0.0:
            reasons.append("L0:non_manifold_mesh")
        if metrics.get("scaled_jacobian_min", 1.0) <= 0.0:
            reasons.append(f"L0:scaled_jacobian_min={metrics.get('scaled_jacobian_min')}<=0")
        if metrics.get("self_intersections", 0.0) > 0.0:
            reasons.append(f"L0:self_intersections={metrics['self_intersections']}>0")
        if metrics.get("boundary_preserved", 1.0) < 0.5:
            reasons.append("L0:boundary_vertex_lock_violated")

        num_faces = metrics.get("num_faces")
        target_faces = metrics.get("target_faces")
        if (
            num_faces is not None
            and target_faces is not None
            and math.isfinite(num_faces)
            and math.isfinite(target_faces)
            and target_faces > 0.0
        ):
            dev = abs(num_faces - target_faces) / target_faces
            metrics["face_budget_deviation"] = round(dev, 6)
            if dev > qf.max_face_budget_deviation:
                reasons.append(
                    f"NEG-105-03:face_budget_deviation={dev:.3f}>max={qf.max_face_budget_deviation:.2f}"
                )

        if reasons:
            # Strict lexicographic barrier (< 0.0) and skip Layer 3 VLM call completely.
            penalty = round(-1.0 - 0.1 * len(reasons), 6)
            breakdown = CompositeRewardBreakdown(
                total_reward=penalty,
                layer0_passed=False,
                layer0_penalty=penalty,
                l3_jev_skipped=True,
                veto_reasons=reasons,
                weights_used=self._active_weights(weights),
                mode=self.config.mode,
                layer_verdicts=[
                    LayerVerdict(
                        layer_name="layer0_quadforge_barrier",
                        passed=False,
                        score=-1.0,
                        veto_reasons=reasons,
                    )
                ],
                metrics=metrics,
            )
            self._log_to_traceboard(breakdown, step=step)
            return breakdown

        # Layer 1: Quad quality + UV/Bake fidelity.
        quad_s = float(np.clip(metrics.get("quad_score_total", 0.8), 0.0, 1.0))
        hd95_s = _score_lower_is_better(metrics.get("hd95", 0.002), 0.004)
        uv_util_s = _score_higher_is_better(metrics.get("uv_utilization", 0.72), 0.65)
        uv_overlap_pen = 1.0 if metrics.get("uv_overlap_ratio", 0.0) <= 1e-6 else 0.0
        acmr_s = _score_lower_is_better(metrics.get("acmr", 0.68), 0.72)
        bake_s = float(np.clip(metrics.get("bake_ssim", 0.90), 0.0, 1.0))
        l1_quad = float(np.clip(0.65 * quad_s + 0.35 * hd95_s, 0.0, 1.0))
        l1_uv = float(
            np.clip(
                0.35 * uv_util_s + 0.25 * uv_overlap_pen + 0.20 * acmr_s + 0.20 * bake_s, 0.0, 1.0
            )
        )
        l1_combined = 0.55 * l1_quad + 0.45 * l1_uv

        # Layer 2: Rig stress-pose deformation & dual-diagonal split stability.
        skel_s = float(np.clip(metrics.get("skeleton_accuracy", 0.85), 0.0, 1.0))
        skin_s = float(np.clip(metrics.get("skin_weight_score", 0.85), 0.0, 1.0))
        flip_ok = 1.0 if metrics.get("jacobian_flip_count", 0.0) <= 0.0 else 0.0
        stretch_ok = _score_lower_is_better(
            max(0.0, metrics.get("max_edge_stretch_ratio", 1.2) - 1.0), 0.65
        )
        pen_ok = 1.0 if metrics.get("bone_penetration_count", 0.0) <= 0.0 else 0.0
        dual_s = _score_lower_is_better(metrics.get("dual_diagonal_diff_p95", 0.03), 0.08)
        l2_rig = float(
            np.clip(
                0.20 * skel_s
                + 0.20 * skin_s
                + 0.20 * flip_ok
                + 0.15 * stretch_ok
                + 0.10 * pen_ok
                + 0.15 * dual_s,
                0.0,
                1.0,
            )
        )

        # Layer 3: Query Visual-JEV ONLY when L0 passed AND L1/L2 >= min_l1_l2_for_jev (0.55).
        l3_skipped = l1_combined < qf.min_l1_l2_for_jev or l2_rig < qf.min_l1_l2_for_jev
        if l3_skipped:
            l3_neural = 0.0
            jev_w = 0.0
        else:
            l3_neural = self._evaluate_layer3(cand_dict, metrics)
            raw_w = self._active_weights(weights)
            jev_w = min(qf.l3_jev_max_weight, raw_w.get("neural", qf.l3_jev_max_weight))

        phys_scale = 1.0 - jev_w
        phys_total = (
            (qf.w_d1_cell + qf.w_d2_flow) * l1_quad
            + qf.w_d3_rig_deform * l2_rig
            + qf.w_d4_uv_bake * l1_uv
        )
        total_reward = float(np.clip(phys_scale * phys_total + jev_w * l3_neural, 0.0, 1.0))

        breakdown = CompositeRewardBreakdown(
            total_reward=round(total_reward, 6),
            layer0_passed=True,
            layer0_penalty=0.0,
            layer1_geom=round(l1_quad, 6),
            layer1_texture=round(l1_uv, 6),
            layer2_physics=round(l2_rig, 6),
            layer3_neural=round(l3_neural, 6),
            l3_jev_skipped=l3_skipped,
            veto_reasons=[],
            weights_used={
                "geom": round(phys_scale * (qf.w_d1_cell + qf.w_d2_flow), 6),
                "uv": round(phys_scale * qf.w_d4_uv_bake, 6),
                "rig": round(phys_scale * qf.w_d3_rig_deform, 6),
                "neural_cap": round(jev_w, 6),
            },
            mode=self.config.mode,
            layer_verdicts=[
                LayerVerdict(layer_name="layer0_quadforge_barrier", passed=True, score=1.0),
                LayerVerdict(
                    layer_name="layer1_quad_uv",
                    passed=l1_combined >= qf.min_l1_l2_for_jev,
                    score=l1_combined,
                ),
                LayerVerdict(
                    layer_name="layer2_rig_deform",
                    passed=l2_rig >= qf.min_l1_l2_for_jev,
                    score=l2_rig,
                ),
                LayerVerdict(
                    layer_name="layer3_jev_critic", passed=not l3_skipped, score=l3_neural
                ),
            ],
            metrics=metrics,
        )
        self._log_to_traceboard(breakdown, step=step)
        return breakdown

    def evaluate_group(
        self,
        candidates: Sequence[dict[str, Any] | RLRolloutSample],
        *,
        reference: dict[str, Any] | None = None,
        weights: dict[str, float] | None = None,
        step: int | None = None,
        strict_real: bool | None = None,
    ) -> list[CompositeRewardBreakdown]:
        """Evaluate a group of candidates uniformly."""
        return [
            self.evaluate(
                cand,
                reference=reference,
                weights=weights,
                step=step,
                strict_real=strict_real,
            )
            for cand in candidates
        ]

    def _log_to_traceboard(
        self,
        breakdown: CompositeRewardBreakdown,
        *,
        step: int | None,
    ) -> None:
        log_step = self._eval_step if step is None else int(step)
        self._eval_step += 1
        probe = get_probe()
        if probe is not None and probe.active:
            probe.log_scalar("rl/total_reward", breakdown.total_reward, step=log_step)
            probe.log_scalar("rl/layer0_passed", float(breakdown.layer0_passed), step=log_step)
            probe.log_scalar("rl/layer1_geom", breakdown.layer1_geom, step=log_step)
            probe.log_scalar("rl/layer1_texture", breakdown.layer1_texture, step=log_step)
            probe.log_scalar("rl/layer2_physics", breakdown.layer2_physics, step=log_step)
            probe.log_scalar("rl/layer3_neural", breakdown.layer3_neural, step=log_step)
