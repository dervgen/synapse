# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Fail-closed verifier enforcing all SYN-RFC-0081 negative invariants (NEG-MR01 ~ NEG-MR07)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from synapse.errors import (
    BackendUnavailableError,
    ContractValidationError,
    ExitCode,
    PhysicsSolverError,
    QualityGateError,
)
from synapse.models.spdx import (
    is_anti_distillation_restricted_source,
    is_commercial_spdx_license,
    is_non_commercial_source_model,
)
from synapse.recon.muscle_detail.contracts import (
    MAX_FITZPATRICK_F1_SPREAD,
    MAX_VEIN_HEIGHT_MM,
    MAX_VOLUME_DRIFT_PCT,
    MuscleSurfaceDetailSpec,
    MuscleTissueIRBundle,
    anatomical_bulge_ceiling_mm,
)
from synapse.recon.muscle_detail.fiber_fitter import verify_spring_physics_stability
from synapse.recon.muscle_detail.subdermal_baker import count_isolated_speckles

MAX_OUT_OF_BAND_VEIN_MEAN_MM: float = 1e-3
MAX_DARK_SKIN_FALSE_SULCUS_DROP: float = 0.05


@dataclass(frozen=True)
class MuscleReconVerificationReport:
    """Deterministic verification report covering ``NEG-MR01 ~ NEG-MR07``."""

    passed: bool
    exit_code: int
    checks: dict[str, bool]
    volume_drift_pct: float
    max_bulge_utilization: float
    contour_iou_gain: float
    max_vein_height_mm: float
    out_of_band_vein_mean_mm: float
    isolated_speckle_count: int
    fitzpatrick_f1_spread: float
    physics_stable: bool
    violations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "exit_code": self.exit_code,
            "checks": dict(self.checks),
            "volume_drift_pct": round(self.volume_drift_pct, 4),
            "max_bulge_utilization": round(self.max_bulge_utilization, 4),
            "contour_iou_gain": round(self.contour_iou_gain, 5),
            "max_vein_height_mm": round(self.max_vein_height_mm, 4),
            "out_of_band_vein_mean_mm": round(self.out_of_band_vein_mean_mm, 6),
            "isolated_speckle_count": self.isolated_speckle_count,
            "fitzpatrick_f1_spread": round(self.fitzpatrick_f1_spread, 4),
            "physics_stable": self.physics_stable,
            "violations": list(self.violations),
        }


def check_commercial_cleanroom_policy(
    *,
    source_model_id: str,
    license_spdx: str,
    commercial_only: bool = True,
) -> list[str]:
    """Validate ``NEG-MR07`` commercial clean-room policy against ``synapse.models.spdx`` SSOT."""
    violations: list[str] = []
    if is_anti_distillation_restricted_source(
        license_spdx=license_spdx,
        source_model_id=source_model_id,
    ):
        violations.append(
            f"NEG-MR07: anti-distillation restricted source "
            f"(model={source_model_id!r}, license={license_spdx!r}) is disallowed."
        )
    if not commercial_only:
        return violations
    if not is_commercial_spdx_license(license_spdx, allow_internal=True):
        violations.append(
            f"NEG-MR07: non-commercial or unapproved license_spdx={license_spdx!r} "
            "rejected under commercial_only=True."
        )
    if source_model_id.strip() and is_non_commercial_source_model(source_model_id):
        violations.append(
            f"NEG-MR07: non-commercial human scan/model weight '{source_model_id}' "
            "rejected under commercial_only=True."
        )
    return violations


def verify_muscle_recon_outputs(
    bundle: MuscleTissueIRBundle,
    *,
    surface_detail: MuscleSurfaceDetailSpec | None = None,
    volume_drift_pct: float = 0.0,
    contour_iou_gain: float = 0.0,
    vein_displacement_mm: np.ndarray | None = None,
    vascular_band_mask: np.ndarray | None = None,
    sulcus_ao_map: np.ndarray | None = None,
    fitzpatrick_f1_scores: Sequence[float] | None = None,
    dark_skin_control_sulcus_ao: np.ndarray | None = None,
    require_non_degenerate: bool = True,
    commercial_only: bool = True,
    require_gpu_backend: bool = False,
    gpu_backend_available: bool = False,
    stability_steps: int = 60,
    stability_hz: float = 120.0,
    raise_on_failure: bool = False,
) -> MuscleReconVerificationReport:
    """Strictly verify inverse muscle/soft-tissue/subdermal outputs against ``NEG-MR01 ~ NEG-MR07``."""
    violations: list[str] = []
    checks: dict[str, bool] = {f"NEG-MR0{i}": True for i in range(1, 8)}
    exit_codes: list[int] = []

    sd = surface_detail if surface_detail is not None else bundle.surface_detail

    # NEG-MR01: Isovolumetric conservation <= 3.0%
    vol_drift = float(volume_drift_pct)
    if not math.isfinite(vol_drift) or vol_drift > MAX_VOLUME_DRIFT_PCT:
        checks["NEG-MR01"] = False
        exit_codes.append(int(ExitCode.CIRCUIT_BREAKER))
        violations.append(
            f"NEG-MR01: local volume drift {vol_drift:.3f}% exceeds ceiling {MAX_VOLUME_DRIFT_PCT:.1f}%."
        )

    # NEG-MR02: Anatomical bulge envelope ceilings
    max_util = 0.0
    for fib in bundle.muscle_fibers:
        ceil = anatomical_bulge_ceiling_mm(fib.name, fib.muscle_group)
        bulge = float(fib.max_radial_bulge_mm)
        if not math.isfinite(bulge) or bulge < 0.0 or bulge > ceil:
            checks["NEG-MR02"] = False
            exit_codes.append(int(ExitCode.CONTRACT_ERROR))
            violations.append(
                f"NEG-MR02: fiber '{fib.name}' max_radial_bulge_mm={bulge:.2f} mm "
                f"exceeds anatomical ceiling {ceil:.2f} mm."
            )
        if ceil > 0.0 and math.isfinite(bulge):
            max_util = max(max_util, bulge / ceil)

    # NEG-MR03: Relaxed vs flexed zero-degeneration gate
    iou_gain = float(contour_iou_gain)
    sulcus_drop = (
        float(np.max(1.0 - np.asarray(sulcus_ao_map, dtype=np.float64)))
        if (sulcus_ao_map is not None and np.asarray(sulcus_ao_map).size > 0)
        else 0.0
    )
    vein_peak_for_diff = (
        float(np.max(np.asarray(vein_displacement_mm, dtype=np.float64)))
        if (vein_displacement_mm is not None and np.asarray(vein_displacement_mm).size > 0)
        else (float(sd.vein_max_height_mm) if sd is not None else 0.0)
    )
    if require_non_degenerate:
        if not math.isfinite(iou_gain) or iou_gain <= 0.0:
            checks["NEG-MR03"] = False
            exit_codes.append(int(ExitCode.CIRCUIT_BREAKER))
            violations.append(
                f"NEG-MR03: flexed vs relaxed contour IoU gain ({iou_gain:.5f}) must be > 0."
            )
        if max(sulcus_drop, vein_peak_for_diff) <= 1e-4:
            checks["NEG-MR03"] = False
            exit_codes.append(int(ExitCode.CIRCUIT_BREAKER))
            violations.append(
                "NEG-MR03: flexed vs relaxed subdermal/sulcus differential is zero (degenerate static map)."
            )

    # NEG-MR04: Subdermal vein height <= 1.2 mm, strictly inside legal bands, zero isolated speckles
    max_vein_mm = float(sd.vein_max_height_mm) if sd is not None else 0.0
    out_of_band_mean = 0.0
    speckle_count = 0
    if sd is not None and (
        not math.isfinite(sd.vein_max_height_mm) or sd.vein_max_height_mm > MAX_VEIN_HEIGHT_MM
    ):
        checks["NEG-MR04"] = False
        exit_codes.append(int(ExitCode.CIRCUIT_BREAKER))
        violations.append(
            f"NEG-MR04: spec vein_max_height_mm={sd.vein_max_height_mm:.3f} mm > {MAX_VEIN_HEIGHT_MM:.1f} mm."
        )
    if vein_displacement_mm is not None and np.asarray(vein_displacement_mm).size > 0:
        vmap = np.asarray(vein_displacement_mm, dtype=np.float64)
        if not bool(np.all(np.isfinite(vmap))):
            checks["NEG-MR04"] = False
            exit_codes.append(int(ExitCode.CIRCUIT_BREAKER))
            violations.append("NEG-MR04: vein_displacement_mm contains NaN/Inf values.")
        else:
            max_vein_mm = float(np.max(vmap))
            if max_vein_mm > MAX_VEIN_HEIGHT_MM + 1e-6 or float(np.min(vmap)) < -1e-6:
                checks["NEG-MR04"] = False
                exit_codes.append(int(ExitCode.CIRCUIT_BREAKER))
                violations.append(
                    f"NEG-MR04: vein_displacement_mm range [{float(np.min(vmap)):.3f}, {max_vein_mm:.3f}] "
                    f"exceeds [0.0, {MAX_VEIN_HEIGHT_MM:.1f}] mm."
                )
            if vascular_band_mask is not None:
                vm = np.asarray(vascular_band_mask, dtype=np.float64)
                outside = vm < 0.5
                if bool(np.any(outside)):
                    out_of_band_mean = float(np.mean(np.abs(vmap[outside])))
                    if out_of_band_mean > MAX_OUT_OF_BAND_VEIN_MEAN_MM:
                        checks["NEG-MR04"] = False
                        exit_codes.append(int(ExitCode.CIRCUIT_BREAKER))
                        violations.append(
                            f"NEG-MR04: out-of-band vein mean ({out_of_band_mean:.5f} mm) > "
                            f"{MAX_OUT_OF_BAND_VEIN_MEAN_MM:.4f} mm."
                        )
            speckle_count = count_isolated_speckles(vmap)
            if speckle_count > 0:
                checks["NEG-MR04"] = False
                exit_codes.append(int(ExitCode.CIRCUIT_BREAKER))
                violations.append(
                    f"NEG-MR04: detected {speckle_count} isolated noise speckle pixel(s) in vein map."
                )

    # NEG-MR05: Fitzpatrick I-VI fairness (F1 spread <= 0.08 & zero dark-skin false sulcus shadows)
    f1_spread = 0.0
    if fitzpatrick_f1_scores is not None and len(fitzpatrick_f1_scores) >= 2:
        vals = [float(s) for s in fitzpatrick_f1_scores]
        if not all(math.isfinite(v) for v in vals):
            checks["NEG-MR05"] = False
            exit_codes.append(int(ExitCode.CIRCUIT_BREAKER))
            violations.append("NEG-MR05: non-finite Fitzpatrick F1 score.")
        else:
            f1_spread = max(vals) - min(vals)
            if f1_spread > MAX_FITZPATRICK_F1_SPREAD + 1e-9:
                checks["NEG-MR05"] = False
                exit_codes.append(int(ExitCode.CIRCUIT_BREAKER))
                violations.append(
                    f"NEG-MR05: Fitzpatrick I-VI F1 spread ({f1_spread:.4f}) > "
                    f"{MAX_FITZPATRICK_F1_SPREAD:.2f}."
                )
    if dark_skin_control_sulcus_ao is not None and np.asarray(dark_skin_control_sulcus_ao).size > 0:
        dark_drop = float(1.0 - np.min(np.asarray(dark_skin_control_sulcus_ao, dtype=np.float64)))
        if dark_drop > MAX_DARK_SKIN_FALSE_SULCUS_DROP:
            checks["NEG-MR05"] = False
            exit_codes.append(int(ExitCode.CIRCUIT_BREAKER))
            violations.append(
                f"NEG-MR05: flat dark-skin control produced false sulcus AO drop ({dark_drop:.4f}) > "
                f"{MAX_DARK_SKIN_FALSE_SULCUS_DROP:.2f}."
            )

    # NEG-MR06: 60-step 120 Hz semi-implicit spring/XPBD forward stability (exit 62)
    physics_stable = True
    physics_err: PhysicsSolverError | None = None
    if bundle.spring_bones:
        try:
            verify_spring_physics_stability(
                bundle.spring_bones,
                num_steps=stability_steps,
                hz=stability_hz,
            )
        except PhysicsSolverError as exc:
            physics_stable = False
            physics_err = exc
            checks["NEG-MR06"] = False
            exit_codes.append(int(ExitCode.PHYSICS_SOLVER_FAILURE))
            violations.append(str(exc))

    # NEG-MR07: Commercial clean-room & external GPU backend fail-closed (exit 10 / 30)
    comm_violations = check_commercial_cleanroom_policy(
        source_model_id=bundle.source_model_id,
        license_spdx=bundle.license_spdx,
        commercial_only=commercial_only,
    )
    if comm_violations:
        checks["NEG-MR07"] = False
        exit_codes.append(int(ExitCode.CONTRACT_ERROR))
        violations.extend(comm_violations)

    if require_gpu_backend and not gpu_backend_available:
        checks["NEG-MR07"] = False
        exit_codes.append(int(ExitCode.BACKEND_UNAVAILABLE))
        violations.append(
            "NEG-MR07: external GPU backend required (require_gpu_backend=True) but unavailable; failing closed."
        )

    passed = len(violations) == 0
    # Deterministic exit-code priority: 62 > 30 > 10 > 40 > 0
    if passed:
        final_code = int(ExitCode.OK)
    elif int(ExitCode.PHYSICS_SOLVER_FAILURE) in exit_codes:
        final_code = int(ExitCode.PHYSICS_SOLVER_FAILURE)
    elif int(ExitCode.BACKEND_UNAVAILABLE) in exit_codes:
        final_code = int(ExitCode.BACKEND_UNAVAILABLE)
    elif int(ExitCode.CONTRACT_ERROR) in exit_codes:
        final_code = int(ExitCode.CONTRACT_ERROR)
    else:
        final_code = int(ExitCode.CIRCUIT_BREAKER)

    report = MuscleReconVerificationReport(
        passed=passed,
        exit_code=final_code,
        checks=checks,
        volume_drift_pct=vol_drift,
        max_bulge_utilization=max_util,
        contour_iou_gain=iou_gain,
        max_vein_height_mm=max_vein_mm,
        out_of_band_vein_mean_mm=out_of_band_mean,
        isolated_speckle_count=speckle_count,
        fitzpatrick_f1_spread=f1_spread,
        physics_stable=physics_stable,
        violations=tuple(violations),
    )

    if raise_on_failure and not passed:
        summary = "; ".join(violations)
        if final_code == int(ExitCode.PHYSICS_SOLVER_FAILURE):
            if physics_err is not None:
                raise physics_err
            raise PhysicsSolverError(
                summary,
                agent_fix_hint="Stabilize SecondarySpringBoneSpec stiffness/damping within 120 Hz Courant bounds.",
                details=report.to_dict(),
            )
        if final_code == int(ExitCode.BACKEND_UNAVAILABLE):
            raise BackendUnavailableError(
                summary,
                agent_fix_hint="Provision the external GPU backend or disable require_gpu_backend for analytical CPU mode.",
                details=report.to_dict(),
            )
        if final_code == int(ExitCode.CONTRACT_ERROR):
            raise ContractValidationError(
                summary,
                agent_fix_hint="Fix NEG-MR02 anatomical bulge ceilings or NEG-MR07 commercial SPDX compliance.",
                details=report.to_dict(),
            )
        raise QualityGateError(
            summary,
            agent_fix_hint="Inspect NEG-MR01/03/04/05 violations in report details and re-fit.",
            details=report.to_dict(),
        )

    return report


__all__ = [
    "MAX_DARK_SKIN_FALSE_SULCUS_DROP",
    "MAX_OUT_OF_BAND_VEIN_MEAN_MM",
    "MuscleReconVerificationReport",
    "check_commercial_cleanroom_policy",
    "verify_muscle_recon_outputs",
]
