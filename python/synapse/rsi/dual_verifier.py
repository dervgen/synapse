"""Dual physical + PRM verifier engine for RSI candidates.

Provides:
- ``PhysicsCheckResult``: Result of deterministic physics checks
- ``DualVerifierEngine``: Conjunctive verifier that enforces
  physical geometry checks BEFORE any neural evaluation

**Anti echo-chamber redline**: Every RSI candidate MUST pass at
least one closed-form physical geometry check. Pure neural
self-evaluation as sole judge is STRICTLY FORBIDDEN.
"""

from __future__ import annotations

import math
import numbers
from typing import Any, Literal

from pydantic import BaseModel, Field

from synapse.errors import ContractValidationError
from synapse.metrics.profiles import (
    RSI_PROMOTION,
    GateProfileName,
    get_profile_thresholds,
)
from synapse.observability import get_probe

# -------------------------------------------------------------------
# Physical check thresholds
# -------------------------------------------------------------------


class PhysicsThresholds(BaseModel):
    """Deterministic physical verification thresholds.

    Defaults are sourced directly from ``synapse.metrics.profiles.RSI_PROMOTION``
    (SSOT aligned with ``DESIGN_REVIEW_AND_ALIGNMENT.md`` §3.4).

    Attributes:
        interpenetration_volume_ratio: Max interpenetration volume.
        foot_sliding_cm: Max foot horizontal displacement during stance (cm).
        foot_slide_velocity_ms: Legacy max foot sliding speed (m/s).
        silhouette_iou: Minimum silhouette IoU.
        depth_rmse_m: Maximum depth RMSE in metres.
        normal_angular_error_deg: Maximum normal error in degrees.
        manifold_watertight: Whether manifold must be watertight.
    """

    interpenetration_volume_ratio: float = Field(
        default=0.001,
        ge=0.0,
    )
    foot_sliding_cm: float = Field(
        default=float(RSI_PROMOTION["foot_sliding_cm"]),
        ge=0.0,
    )
    foot_slide_velocity_ms: float = Field(
        default=0.02,
        ge=0.0,
    )
    silhouette_iou: float = Field(
        default=float(RSI_PROMOTION["silhouette_iou"]),
        ge=0.0,
        le=1.0,
    )
    depth_rmse_m: float = Field(
        default=float(RSI_PROMOTION["depth_rmse_m"]),
        ge=0.0,
    )
    normal_angular_error_deg: float = Field(
        default=float(RSI_PROMOTION["normal_angular_error_deg"]),
        ge=0.0,
    )
    manifold_watertight: bool = False
    zmp_margin_min_m: float = 0.0
    penetration_depth_max_cm: float = Field(default=2.0, ge=0.0)

    @classmethod
    def from_profile(
        cls,
        profile: GateProfileName = "rsi_promotion",
    ) -> PhysicsThresholds:
        """Construct thresholds from a canonical ``synapse.metrics.profiles`` profile."""
        table = get_profile_thresholds(profile)
        return cls(
            foot_sliding_cm=table["foot_sliding_cm"],
            silhouette_iou=table["silhouette_iou"],
            depth_rmse_m=table["depth_rmse_m"],
            normal_angular_error_deg=table["normal_angular_error_deg"],
        )


# -------------------------------------------------------------------
# Failure attribution labels
# -------------------------------------------------------------------

# Maps failure reason to LoRA category for targeted retraining
_FAILURE_TO_LORA_BUCKET: dict[str, str] = {
    "SILHOUETTE_DRIFT": "control",
    "DEPTH_INCONSISTENCY": "control",
    "NORMAL_ERROR": "control",
    "FOOT_SLIPPING": "motion",
    "INTERPENETRATION": "motion",
    "ZMP_INSTABILITY": "motion",
    "PENETRATION_DEPTH": "motion",
    "COLOR_DRIFT": "style",
    "TEXTURE_ARTIFACT": "style",
    "IDENTITY_LOSS": "identity",
    "WHITEBOX_MISMATCH": "whitebox",
    "NON_MANIFOLD": "control",
}


# -------------------------------------------------------------------
# Physics check result
# -------------------------------------------------------------------


class PhysicsCheckResult(BaseModel):
    """Result of deterministic physical geometry checks.

    Attributes:
        passed: Whether ALL physics checks passed.
        checks: Individual check results.
        failures: List of failure attribution labels.
        lora_buckets: LoRA categories to retrain.
    """

    passed: bool = True
    checks: dict[str, Any] = Field(default_factory=dict)
    failures: list[str] = Field(default_factory=list)
    lora_buckets: list[str] = Field(default_factory=list)


# -------------------------------------------------------------------
# Verification verdict
# -------------------------------------------------------------------


class VerificationVerdict(BaseModel):
    """Combined dual-verification result.

    Attributes:
        sample_id: Candidate sample identifier.
        physics_passed: Whether physics checks passed.
        prm_score: Process Reward Model score (0-1).
        verdict: Final verdict (ACCEPT / HARD_NEGATIVE / REJECT).
        failure_attributions: Failure reason labels.
        target_lora_buckets: LoRA categories for retraining.
        physics_details: Detailed physics check results.
    """

    sample_id: str
    physics_passed: bool = True
    prm_score: float = Field(default=0.0, ge=0.0, le=1.0)
    verdict: Literal[
        "ACCEPT",
        "HARD_NEGATIVE",
        "REJECT",
    ] = "ACCEPT"
    failure_attributions: list[str] = Field(
        default_factory=list,
    )
    target_lora_buckets: list[str] = Field(
        default_factory=list,
    )
    physics_details: dict[str, Any] = Field(
        default_factory=dict,
    )


# -------------------------------------------------------------------
# DualVerifierEngine
# -------------------------------------------------------------------


class DualVerifierEngine:
    """Conjunctive physical + PRM dual verifier.

    Enforces the anti echo-chamber redline: every candidate
    sample MUST first pass deterministic physics checks before
    any neural (PRM/VLM) evaluation is considered.

    Args:
        thresholds: Physics check thresholds.
        prm_accept_threshold: PRM score threshold for ACCEPT.
        prm_reject_threshold: PRM score below this is REJECT.
    """

    def __init__(
        self,
        thresholds: PhysicsThresholds | None = None,
        prm_accept_threshold: float = 0.7,
        prm_reject_threshold: float = 0.3,
    ) -> None:
        self._thresholds = thresholds or PhysicsThresholds()
        self._prm_accept = prm_accept_threshold
        self._prm_reject = prm_reject_threshold
        self._traceboard_step: int = 0

    @property
    def thresholds(self) -> PhysicsThresholds:
        """Return the physics thresholds."""
        return self._thresholds

    def verify_physics(
        self,
        sample_id: str,
        physics_metrics: dict[str, float],
    ) -> PhysicsCheckResult:
        """Run deterministic physics verification.

        This check is MANDATORY and must run BEFORE any neural
        evaluation. Missing or non-finite required metrics cause an
        immediate ``ContractValidationError(10)``.

        Args:
            sample_id: Candidate sample identifier.
            physics_metrics: Dict of measured physical metrics.
                Required keys: ``silhouette_iou``,
                ``depth_rmse_m``, ``normal_angular_error_deg``.
                Optional: ``interpenetration_volume_ratio``,
                ``foot_slide_velocity_ms``,
                ``is_manifold_watertight``.

        Returns:
            Physics check result with pass/fail and attributions.

        Raises:
            ContractValidationError: If required physics metrics
                are missing or non-finite (exit code 10). This enforces
                the anti echo-chamber redline.
        """
        required_keys = [
            "silhouette_iou",
            "depth_rmse_m",
            "normal_angular_error_deg",
        ]
        if self._thresholds.manifold_watertight:
            required_keys.append("is_manifold_watertight")
        missing = [k for k in required_keys if k not in physics_metrics]
        if missing:
            raise ContractValidationError(
                f"Missing required physics metrics for sample "
                f"'{sample_id}': {missing}. "
                "Pure neural self-evaluation without physical "
                "geometry checks is FORBIDDEN.",
                agent_fix_hint=(
                    "Provide all required physics metrics: "
                    + ", ".join(required_keys)
                    + ". Run SynapseReconBackend / fgpp_fidelity to "
                    "compute them."
                ),
            )

        # Allow bool for is_manifold_watertight; reject NaN / Inf / bool values across other physics metrics
        for key, val in physics_metrics.items():
            if key == "is_manifold_watertight":
                if not isinstance(val, (bool, numbers.Real)):
                    raise ContractValidationError(
                        f"Invalid physics metric '{key}'={val!r} for sample '{sample_id}'. Expected bool or numeric.",
                        agent_fix_hint="Pass boolean True/False or 1.0/0.0 for is_manifold_watertight.",
                    )
                continue
            if (
                isinstance(val, bool)
                or not isinstance(val, numbers.Real)
                or not math.isfinite(float(val))
            ):
                raise ContractValidationError(
                    f"Non-finite physics metric '{key}'={val!r} for "
                    f"sample '{sample_id}'. NaN/Inf values are "
                    "FORBIDDEN in physical verification.",
                    agent_fix_hint=(
                        f"Check geometry/depth computation for '{key}' to eliminate NaN/Inf."
                    ),
                )

        t = self._thresholds
        checks: dict[str, Any] = {}
        failures: list[str] = []
        buckets: list[str] = []

        # Silhouette IoU
        sil = physics_metrics["silhouette_iou"]
        checks["silhouette_iou"] = {
            "value": sil,
            "threshold": t.silhouette_iou,
            "passed": sil >= t.silhouette_iou,
        }
        if sil < t.silhouette_iou:
            failures.append("SILHOUETTE_DRIFT")

        # Depth RMSE
        depth = physics_metrics["depth_rmse_m"]
        checks["depth_rmse_m"] = {
            "value": depth,
            "threshold": t.depth_rmse_m,
            "passed": depth <= t.depth_rmse_m,
        }
        if depth > t.depth_rmse_m:
            failures.append("DEPTH_INCONSISTENCY")

        # Normal angular error
        nae = physics_metrics["normal_angular_error_deg"]
        checks["normal_angular_error_deg"] = {
            "value": nae,
            "threshold": t.normal_angular_error_deg,
            "passed": nae <= t.normal_angular_error_deg,
        }
        if nae > t.normal_angular_error_deg:
            failures.append("NORMAL_ERROR")

        # Optional: interpenetration (reject negative volume collapse)
        interp = physics_metrics.get(
            "interpenetration_volume_ratio",
        )
        if interp is not None:
            # Reject negative volume collapse (abs check)
            if interp < 0:
                raise ContractValidationError(
                    f"Negative interpenetration_volume_ratio={interp!r} for "
                    f"sample '{sample_id}'. Negative volume collapse is FORBIDDEN.",
                    agent_fix_hint=(
                        "Check geometry volume computation; "
                        "interpenetration_volume_ratio must be >= 0."
                    ),
                )
            checks["interpenetration_volume_ratio"] = {
                "value": interp,
                "threshold": t.interpenetration_volume_ratio,
                "passed": interp <= t.interpenetration_volume_ratio,
            }
            if interp > t.interpenetration_volume_ratio:
                failures.append("INTERPENETRATION")

        # Optional: foot sliding (canonical foot_sliding_cm + legacy foot_slide_velocity_ms)
        fs_cm = physics_metrics.get("foot_sliding_cm")
        if fs_cm is not None:
            checks["foot_sliding_cm"] = {
                "value": fs_cm,
                "threshold": t.foot_sliding_cm,
                "passed": fs_cm <= t.foot_sliding_cm,
            }
            if fs_cm > t.foot_sliding_cm and "FOOT_SLIPPING" not in failures:
                failures.append("FOOT_SLIPPING")

        fs = physics_metrics.get("foot_slide_velocity_ms")
        if fs is not None:
            checks["foot_slide_velocity_ms"] = {
                "value": fs,
                "threshold": t.foot_slide_velocity_ms,
                "passed": fs <= t.foot_slide_velocity_ms,
            }
            if fs > t.foot_slide_velocity_ms and "FOOT_SLIPPING" not in failures:
                failures.append("FOOT_SLIPPING")

        # Manifold watertight check
        wt = physics_metrics.get("is_manifold_watertight")
        if wt is not None and t.manifold_watertight:
            passed_wt = bool(wt)
            checks["is_manifold_watertight"] = {
                "value": wt,
                "required": True,
                "passed": passed_wt,
            }
            if not passed_wt:
                failures.append("NON_MANIFOLD")

        # Optional: Y-up ZMP stability margin and continuous penetration depth (SYN-RFC-0070 M68)
        zmp_m = physics_metrics.get("zmp_margin_m")
        if zmp_m is not None:
            passed_zmp = zmp_m >= t.zmp_margin_min_m
            checks["zmp_margin_m"] = {
                "value": zmp_m,
                "threshold": t.zmp_margin_min_m,
                "passed": passed_zmp,
            }
            if not passed_zmp:
                failures.append("ZMP_INSTABILITY")

        pen_cm = physics_metrics.get("penetration_depth_cm")
        if pen_cm is not None:
            if pen_cm < 0:
                raise ContractValidationError(
                    f"Negative penetration_depth_cm={pen_cm!r} for sample '{sample_id}'.",
                    agent_fix_hint="penetration_depth_cm must be >= 0.0.",
                )
            passed_pen = pen_cm <= t.penetration_depth_max_cm
            checks["penetration_depth_cm"] = {
                "value": pen_cm,
                "threshold": t.penetration_depth_max_cm,
                "passed": passed_pen,
            }
            if not passed_pen:
                failures.append("PENETRATION_DEPTH")

        # Map failures to LoRA buckets
        for f in failures:
            bucket = _FAILURE_TO_LORA_BUCKET.get(f)
            if bucket and bucket not in buckets:
                buckets.append(bucket)

        result = PhysicsCheckResult(
            passed=len(failures) == 0,
            checks=checks,
            failures=failures,
            lora_buckets=buckets,
        )

        # --- Traceboard instrumentation (low-cardinality tags + explicit step) ---
        step = self._traceboard_step
        self._traceboard_step += 1
        probe = get_probe()
        if probe is not None and probe.active:
            probe.log_scalar("rsi/verifier/physics_passed", float(result.passed), step=step)
            for check_name, check_data in checks.items():
                if isinstance(check_data, dict) and "value" in check_data:
                    probe.log_scalar(
                        f"rsi/verifier/{check_name}",
                        float(check_data["value"]),
                        step=step,
                    )
            if failures:
                probe.log_text(
                    "rsi/verifier/failures",
                    f"{sample_id}: {', '.join(failures)}",
                    step=step,
                )

        return result

    def verify(
        self,
        sample_id: str,
        physics_metrics: dict[str, float],
        prm_score: float = 0.5,
    ) -> VerificationVerdict:
        """Run dual physics + PRM verification.

        Physics checks are run FIRST. If physics fails, the
        sample is classified as HARD_NEGATIVE regardless of
        PRM score (anti echo-chamber enforcement).

        Args:
            sample_id: Candidate sample identifier.
            physics_metrics: Physical verification metrics.
            prm_score: Neural PRM score in [0, 1].

        Returns:
            Combined verification verdict.
        """
        if not math.isfinite(prm_score) or not (0.0 <= prm_score <= 1.0):
            raise ContractValidationError(
                f"Invalid prm_score={prm_score!r} for sample "
                f"'{sample_id}'; must be finite in [0, 1].",
                agent_fix_hint="Provide a finite PRM score in [0, 1].",
            )

        physics = self.verify_physics(
            sample_id,
            physics_metrics,
        )

        if not physics.passed:
            # Physics failure -> HARD_NEGATIVE regardless of PRM
            vd = VerificationVerdict(
                sample_id=sample_id,
                physics_passed=False,
                prm_score=prm_score,
                verdict="HARD_NEGATIVE",
                failure_attributions=physics.failures,
                target_lora_buckets=physics.lora_buckets,
                physics_details=physics.checks,
            )
            self._log_verdict(vd, step=max(0, self._traceboard_step - 1))
            return vd

        # Physics passed: use PRM score for final verdict
        verdict: Literal["ACCEPT", "HARD_NEGATIVE", "REJECT"]
        if prm_score >= self._prm_accept:
            verdict = "ACCEPT"
        elif prm_score < self._prm_reject:
            verdict = "REJECT"
        else:
            verdict = "HARD_NEGATIVE"

        vd = VerificationVerdict(
            sample_id=sample_id,
            physics_passed=True,
            prm_score=prm_score,
            verdict=verdict,
            failure_attributions=[],
            target_lora_buckets=[],
            physics_details=physics.checks,
        )
        self._log_verdict(vd, step=max(0, self._traceboard_step - 1))
        return vd

    @staticmethod
    def _log_verdict(vd: VerificationVerdict, *, step: int = 0) -> None:
        """Log dual verification verdict to Traceboard using low-cardinality tags."""
        probe = get_probe()
        if probe is not None and probe.active:
            probe.log_scalar("rsi/verifier/prm_score", vd.prm_score, step=step)
            probe.log_text("rsi/verifier/verdict", vd.verdict, step=step)
            probe.log_table(
                "rsi/verifier/verdicts",
                [
                    {"name": "sample_id", "type": "string"},
                    {"name": "physics_passed", "type": "string"},
                    {"name": "prm_score", "type": "float"},
                    {"name": "verdict", "type": "string"},
                ],
                [
                    [
                        vd.sample_id,
                        str(vd.physics_passed),
                        f"{float(vd.prm_score):.4f}",
                        vd.verdict,
                    ]
                ],
                step=step,
            )


# -------------------------------------------------------------------
# QuadForge Tri-Domain Mesh Physics Checker (RFC 0105 PR-160-16)
# -------------------------------------------------------------------


class MeshTriDomainPhysicsThresholds(BaseModel):
    """Deterministic closed-form thresholds for Quad + Rig + UV RSI candidates."""

    min_scaled_jacobian: float = Field(default=0.0, ge=-1.0)
    max_self_intersections: int = Field(default=0, ge=0)
    max_hausdorff_p95: float = Field(default=0.01, gt=0.0)
    min_quad_score: float = Field(default=0.70, ge=0.0, le=1.0)
    min_rig_stress_score: float = Field(default=0.70, ge=0.0, le=1.0)
    min_uv_bake_score: float = Field(default=0.70, ge=0.0, le=1.0)
    max_dual_diagonal_diff_p95: float = Field(default=0.08, ge=0.0)


class MeshTriDomainPhysicsChecker:
    """Enforces ``NEG-105-08``: physical 3D mesh/rig/UV failures ALWAYS map to ``HARD_NEGATIVE``.

    Never allows a physically invalid mesh into the SFT positive pool even if the
    Visual-JEV neural critic assigns a high score. Routes failure attributions via
    Tier-1 ``synapse.metrics.attribution.attribute_tridomain_failure_to_track``.
    """

    def __init__(
        self,
        thresholds: MeshTriDomainPhysicsThresholds | None = None,
        *,
        jev_accept_threshold: float = 0.75,
        jev_reject_threshold: float = 0.35,
    ) -> None:
        self._thresholds = thresholds or MeshTriDomainPhysicsThresholds()
        self._jev_accept = jev_accept_threshold
        self._jev_reject = jev_reject_threshold

    def verify_mesh_candidate(
        self,
        sample_id: str,
        metrics: dict[str, Any],
        *,
        jev_score: float,
    ) -> VerificationVerdict:
        """Run deterministic Quad/Rig/UV physics checks before considering ``jev_score``."""
        if not math.isfinite(jev_score) or not (0.0 <= jev_score <= 1.0):
            raise ContractValidationError(
                f"Invalid jev_score={jev_score!r} for mesh sample '{sample_id}'; expected [0, 1].",
                agent_fix_hint="Provide a calibrated finite jev_score in [0, 1].",
            )

        required = (
            "is_manifold",
            "scaled_jacobian_min",
            "self_intersection_count",
            "hausdorff_p95",
            "quad_score_total",
            "rig_stress_score",
            "uv_bake_score",
        )
        missing = [k for k in required if k not in metrics]
        if missing:
            raise ContractValidationError(
                f"Missing required tri-domain physics metrics for '{sample_id}': {missing}.",
                agent_fix_hint="Run @aether//geo diagnostics + rig/UV checks before RSI verification.",
            )

        t = self._thresholds
        failures: list[str] = []
        is_manifold = bool(metrics["is_manifold"])
        scaled_jac = float(metrics["scaled_jacobian_min"])
        raw_self_inter = metrics["self_intersection_count"]
        hd95 = float(metrics["hausdorff_p95"])
        quad_sc = float(metrics["quad_score_total"])
        rig_sc = float(metrics["rig_stress_score"])
        uv_sc = float(metrics["uv_bake_score"])
        dual_diag = float(metrics.get("dual_diagonal_diff_p95", 0.0))
        pole_cnt = float(metrics.get("pole_on_deform_zone_count", 0.0))
        spiral_cnt = float(metrics.get("spiral_ring_count", 0.0))

        numeric_fields: dict[str, float] = {
            "scaled_jacobian_min": scaled_jac,
            "hausdorff_p95": hd95,
            "quad_score_total": quad_sc,
            "rig_stress_score": rig_sc,
            "uv_bake_score": uv_sc,
            "dual_diagonal_diff_p95": dual_diag,
            "pole_on_deform_zone_count": pole_cnt,
            "spiral_ring_count": spiral_cnt,
        }
        for m_name, m_val in numeric_fields.items():
            if not math.isfinite(m_val):
                failures.append(f"NON_FINITE_METRIC:{m_name}")

        raw_self_inter_f = float(raw_self_inter)
        if not math.isfinite(raw_self_inter_f):
            failures.append("NON_FINITE_METRIC:self_intersection_count")
            self_intersections = -1
        else:
            self_intersections = int(raw_self_inter_f)

        if not is_manifold:
            failures.append("NON_MANIFOLD")
        if not math.isfinite(scaled_jac) or scaled_jac <= t.min_scaled_jacobian:
            failures.append("NEGATIVE_SCALED_JACOBIAN")
        if self_intersections < 0 or self_intersections > t.max_self_intersections:
            failures.append("SELF_INTERSECTION")
        if not math.isfinite(hd95) or hd95 > t.max_hausdorff_p95:
            failures.append("HAUSDORFF_REGRESSION")
        if not math.isfinite(quad_sc) or quad_sc < t.min_quad_score:
            failures.append("QUAD_TOPOLOGY_DEFICIT")
        if not math.isfinite(rig_sc) or rig_sc < t.min_rig_stress_score:
            failures.append("RIG_STRESS_COLLAPSE")
        if not math.isfinite(uv_sc) or uv_sc < t.min_uv_bake_score:
            failures.append("UV_BAKE_DEFICIT")
        if not math.isfinite(dual_diag) or dual_diag > t.max_dual_diagonal_diff_p95:
            failures.append("DUAL_DIAGONAL_ASYMMETRY")

        from synapse.metrics.attribution import attribute_tridomain_failure_to_track

        safe_quad = quad_sc if math.isfinite(quad_sc) else 0.0
        safe_uv = uv_sc if math.isfinite(uv_sc) else 0.0
        safe_rig = rig_sc if math.isfinite(rig_sc) else 0.0
        safe_dual = dual_diag if math.isfinite(dual_diag) else 1.0
        safe_pole = pole_cnt if math.isfinite(pole_cnt) else 0.0
        safe_spiral = spiral_cnt if math.isfinite(spiral_cnt) else 0.0

        attr = attribute_tridomain_failure_to_track(
            stage_scores={
                "stage2_retopo": safe_quad,
                "stage3_bake": safe_uv,
                "stage4_rig": safe_rig,
                "stage5_visual": jev_score,
            },
            quad_diag_metrics={
                "quad_score_total": safe_quad,
                "dual_diagonal_diff_p95": safe_dual,
                "pole_on_deform_zone_count": safe_pole,
                "spiral_ring_count": safe_spiral,
            },
            pass_threshold=t.min_quad_score,
        )
        target_buckets: list[str] = [str(attr.target_track)] if attr.target_track != "none" else []

        physics_details: dict[str, Any] = {
            "is_manifold": is_manifold,
            "scaled_jacobian_min": scaled_jac,
            "self_intersection_count": self_intersections,
            "hausdorff_p95": hd95,
            "quad_score_total": quad_sc,
            "rig_stress_score": rig_sc,
            "uv_bake_score": uv_sc,
            "dual_diagonal_diff_p95": dual_diag,
            "attributed_track": attr.target_track,
        }

        if failures:
            # NEG-105-08: physics failure ALWAYS maps to HARD_NEGATIVE (never SFT positive)
            return VerificationVerdict(
                sample_id=sample_id,
                physics_passed=False,
                prm_score=jev_score,
                verdict="HARD_NEGATIVE",
                failure_attributions=failures,
                target_lora_buckets=target_buckets,
                physics_details=physics_details,
            )

        verdict: Literal["ACCEPT", "HARD_NEGATIVE", "REJECT"]
        if jev_score >= self._jev_accept:
            verdict = "ACCEPT"
        elif jev_score < self._jev_reject:
            verdict = "REJECT"
        else:
            verdict = "HARD_NEGATIVE"

        return VerificationVerdict(
            sample_id=sample_id,
            physics_passed=True,
            prm_score=jev_score,
            verdict=verdict,
            failure_attributions=[],
            target_lora_buckets=target_buckets if verdict != "ACCEPT" else [],
            physics_details=physics_details,
        )
