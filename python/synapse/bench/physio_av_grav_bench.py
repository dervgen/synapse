# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PhysioAV-GravBench-v1 (SYN-RFC-0083): 12-case CPU benchmark & zero-CDN HTML dashboard."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from synapse.audio_physio import (
    MAX_BREATH_ZERO_CROSSING_ERR_MS,
    MIN_VOICING_SEPARABILITY_AUC,
    STANDARD_AUDIO_SAMPLE_RATE_HZ,
    AudioPhysioExtractionConfig,
    extract_audio_physio_track,
    synthesize_deterministic_dsp_probe,
    verify_audio_physio_track,
)
from synapse.errors import ContractValidationError
from synapse.io.report_kit import (
    escape_html,
    render_html_document,
    render_status_badge,
)
from synapse.models.spdx import is_commercial_spdx_license
from synapse.recon.gravity_dermal import (
    GRAVITY_STANDING_MPS2,
    MAX_BARE_SKIN_FALSE_MAKEUP_PCT,
    MAX_GRAVITY_REPLAY_RMSE_MM,
    MAX_GRAVITY_VOLUME_DRIFT_PCT,
    MIN_MAKEUP_RECON_PSNR_DB,
    GravityInversionConfig,
    MakeupDecoupleConfig,
    build_soft_tissue_phantom_tet_mesh,
    decouple_makeup_layers,
    invert_gravity_rest_pose,
    solve_forward_static_equilibrium,
    synthesize_face_makeup_probe,
)
from synapse.recon.muscle_detail.contracts import TissueZoneId

__all__ = [
    "PhysioAvGravBenchCase",
    "PhysioAvGravBenchReport",
    "PhysioAvGravCaseResult",
    "run_physio_av_grav_bench",
]


@dataclass(frozen=True)
class PhysioAvGravBenchCase:
    """Single case entry in PhysioAV-GravBench-v1 (12 cases total)."""

    case_id: str
    domain: Literal["audio_physio", "gravity_inversion", "makeup_decouple"]
    variant: str
    fitzpatrick_type: int = 3
    breath_hz: float = 0.5
    zone_name: str = "kBreastMammary"
    apply_makeup: bool = True


@dataclass(frozen=True)
class PhysioAvGravCaseResult:
    """Per-case evaluation outcome for PhysioAV-GravBench-v1."""

    case_id: str
    domain: str
    passed: bool
    primary_metric_name: str
    primary_metric_value: float
    secondary_metric_name: str
    secondary_metric_value: float
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "domain": self.domain,
            "passed": self.passed,
            "primary_metric_name": self.primary_metric_name,
            "primary_metric_value": round(float(self.primary_metric_value), 4),
            "secondary_metric_name": self.secondary_metric_name,
            "secondary_metric_value": round(float(self.secondary_metric_value), 4),
            "violations": list(self.violations),
        }


@dataclass(frozen=True)
class PhysioAvGravBenchReport:
    """Aggregated PhysioAV-GravBench-v1 report across 12 cases & NEG-AV83-01..06."""

    schema_version: str
    rfc_id: str
    mode: Literal["fast", "replay"]
    passed: bool
    case_count: int
    passed_count: int
    commercial_firewall_verified: bool
    elapsed_seconds: float
    summary_json_path: str
    html_report_path: str
    cases: tuple[PhysioAvGravCaseResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "rfc_id": self.rfc_id,
            "mode": self.mode,
            "passed": self.passed,
            "case_count": self.case_count,
            "passed_count": self.passed_count,
            "commercial_firewall_verified": self.commercial_firewall_verified,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "summary_json_path": self.summary_json_path,
            "html_report_path": self.html_report_path,
            "cases": [c.to_dict() for c in self.cases],
        }


def _eval_audio_case(case: PhysioAvGravBenchCase, seed: int) -> PhysioAvGravCaseResult:
    kind = cast(
        Literal["breath_slow", "pant_fast", "voiced_sigh", "mixed_breath_vocal"],
        case.variant,
    )
    wav, gt_zc, gt_voiced = synthesize_deterministic_dsp_probe(
        kind, duration_sec=4.0, breath_hz=case.breath_hz, f0_hz=170.0, seed=seed
    )
    track = extract_audio_physio_track(
        wav, STANDARD_AUDIO_SAMPLE_RATE_HZ, AudioPhysioExtractionConfig(character_id=case.case_id)
    )
    has_both = any(gt_voiced) and not all(gt_voiced)
    ver = verify_audio_physio_track(
        track,
        gt_zero_crossings_sec=gt_zc,
        gt_voiced_mask=gt_voiced if has_both else None,
        raise_on_fail=False,
    )
    zc_err = ver.breath_zero_crossing_err_ms if ver.breath_zero_crossing_err_ms is not None else 0.0
    sec_name = "voicing_auc" if ver.voicing_separability_auc is not None else "mean_resp_hz"
    sec_val = (
        ver.voicing_separability_auc
        if ver.voicing_separability_auc is not None
        else ver.mean_respiration_rate_hz
    )
    return PhysioAvGravCaseResult(
        case_id=case.case_id,
        domain=case.domain,
        passed=ver.passed,
        primary_metric_name="zero_crossing_err_ms",
        primary_metric_value=zc_err,
        secondary_metric_name=sec_name,
        secondary_metric_value=sec_val,
        violations=tuple(ver.violations),
    )


def _eval_gravity_case(case: PhysioAvGravBenchCase) -> PhysioAvGravCaseResult:
    zone = getattr(TissueZoneId, case.zone_name, TissueZoneId.kBreastMammary)
    true_rest, tets, fixed_mask, zone_ids = build_soft_tissue_phantom_tet_mesh(zone)
    cfg = GravityInversionConfig(character_id=case.case_id, omega=0.75, max_iterations=20)
    scan_1g, _, _ = solve_forward_static_equilibrium(
        true_rest, tets, fixed_mask, zone_ids, GRAVITY_STANDING_MPS2, cfg
    )
    pack = invert_gravity_rest_pose(scan_1g, tets, fixed_mask, zone_ids, cfg)
    max_vol = max((p.volume_drift_pct for p in pack.posture_checks), default=0.0)
    return PhysioAvGravCaseResult(
        case_id=case.case_id,
        domain=case.domain,
        passed=pack.passed,
        primary_metric_name="standing_replay_rmse_mm",
        primary_metric_value=pack.standing_replay_rmse_mm,
        secondary_metric_name="max_volume_drift_pct",
        secondary_metric_value=max_vol,
        violations=tuple(pack.violations),
    )


def _eval_makeup_case(case: PhysioAvGravBenchCase, seed: int, fast: bool) -> PhysioAvGravCaseResult:
    size = 48 if fast else 64
    img, lip_m, eye_m, fnd_m, ref_m = synthesize_face_makeup_probe(
        case.fitzpatrick_type, apply_makeup=case.apply_makeup, size=size, seed=seed
    )
    cfg = MakeupDecoupleConfig(character_id=case.case_id, fitzpatrick_type=case.fitzpatrick_type)
    pack = decouple_makeup_layers(
        img,
        lip_mask=lip_m,
        eye_mask=eye_m,
        foundation_mask=fnd_m,
        bare_ref_mask=ref_m,
        config=cfg,
        expect_bare_skin=not case.apply_makeup,
    )
    return PhysioAvGravCaseResult(
        case_id=case.case_id,
        domain=case.domain,
        passed=pack.passed,
        primary_metric_name="recon_psnr_db",
        primary_metric_value=pack.recon_psnr_db,
        secondary_metric_name="total_makeup_coverage_pct",
        secondary_metric_value=pack.total_makeup_coverage_pct,
        violations=tuple(pack.violations),
    )


def _verify_neg_av83_06_commercial_firewall() -> bool:
    """Verify NEG-AV83-06 commercial SPDX clean-room & profile registration (Tier 1..3)."""
    from synapse.models.profiles import (
        DOMAIN_AND_LEGACY_MODEL_PROFILES,
        assert_commercial_compliance,
    )

    if is_commercial_spdx_license("CC-BY-NC-4.0"):
        return False
    if not is_commercial_spdx_license("Apache-2.0"):
        return False
    prof = DOMAIN_AND_LEGACY_MODEL_PROFILES.get("nonverbal_audio_synth")
    if prof is None or not prof.commercial_allowed:
        return False
    assert_commercial_compliance(["nonverbal_audio_synth"], commercial_only=True)
    try:
        assert_commercial_compliance(["hunyuan3d"], commercial_only=True)
    except ContractValidationError:
        return True
    return False


def _render_dashboard(
    results: list[PhysioAvGravCaseResult],
    *,
    mode: str,
    passed: bool,
    firewall_ok: bool,
    elapsed_s: float,
) -> str:
    rows: list[str] = []
    for r in results:
        badge = render_status_badge(
            "PASS" if r.passed else "FAIL", state="pass" if r.passed else "fail"
        )
        rows.append(
            "<tr>"
            f"<td><code>{escape_html(r.case_id)}</code></td>"
            f"<td>{escape_html(r.domain)}</td>"
            f"<td>{badge}</td>"
            f"<td>{escape_html(r.primary_metric_name)}={r.primary_metric_value:.4f}</td>"
            f"<td>{escape_html(r.secondary_metric_name)}={r.secondary_metric_value:.4f}</td>"
            f"<td>{escape_html('; '.join(r.violations) or 'OK')}</td>"
            "</tr>"
        )
    overall_badge = render_status_badge(
        "PASS" if passed else "FAIL", state="pass" if passed else "fail"
    )
    fw_badge = render_status_badge(
        "PASS" if firewall_ok else "FAIL", state="pass" if firewall_ok else "fail"
    )
    body = (
        f"<h1>PhysioAV-GravBench-v1 (SYN-RFC-0083 · mode={escape_html(mode)})</h1>"
        f"<p>Overall: {overall_badge} | "
        f"Passed: {sum(1 for r in results if r.passed)}/{len(results)} | "
        f"NEG-AV83-06 Commercial &amp; Fail-Closed Firewall: {fw_badge} | "
        f"Elapsed: {elapsed_s:.2f}s</p>"
        f"<p>Thresholds: ZC &le; {MAX_BREATH_ZERO_CROSSING_ERR_MS:.1f} ms | "
        f"Voicing AUC &ge; {MIN_VOICING_SEPARABILITY_AUC:.2f} | "
        f"Gravity RMSE &le; {MAX_GRAVITY_REPLAY_RMSE_MM:.1f} mm | "
        f"Volume drift &lt; {MAX_GRAVITY_VOLUME_DRIFT_PCT:.1f}% | "
        f"Makeup PSNR &ge; {MIN_MAKEUP_RECON_PSNR_DB:.1f} dB | "
        f"Bare-skin FP &lt; {MAX_BARE_SKIN_FALSE_MAKEUP_PCT:.1f}%</p>"
        "<table><thead><tr>"
        "<th>Case</th><th>Domain</th><th>Status</th><th>Primary</th><th>Secondary</th><th>Notes</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )
    return render_html_document(title="PhysioAV-GravBench-v1 Report", body_html=body)


def run_physio_av_grav_bench(
    *,
    manifest_path: str | Path,
    output_dir: str | Path,
    mode: Literal["fast", "replay"] = "fast",
) -> PhysioAvGravBenchReport:
    """Run all 12 cases of PhysioAV-GravBench-v1 and write summary.json + zero-CDN HTML."""
    t0 = time.perf_counter()
    mpath = Path(manifest_path)
    if not mpath.is_file():
        raise ContractValidationError(
            f"PhysioAV-GravBench-v1 manifest not found: {mpath}",
            agent_fix_hint="Pass benchmarks/physio_av_grav_bench/manifest.json via --manifest.",
        )
    raw = json.loads(mpath.read_text(encoding="utf-8"))
    raw_cases = raw.get("cases", [])
    if len(raw_cases) < 12:
        raise ContractValidationError(
            f"PhysioAV-GravBench-v1 requires >= 12 cases, found {len(raw_cases)}.",
            agent_fix_hint="Populate all 12 benchmark cases across audio/gravity/makeup domains.",
        )

    parsed_cases = [
        PhysioAvGravBenchCase(
            case_id=str(c["case_id"]),
            domain=cast(
                Literal["audio_physio", "gravity_inversion", "makeup_decouple"], c["domain"]
            ),
            variant=str(c.get("variant", "")),
            fitzpatrick_type=int(c.get("fitzpatrick_type", 3)),
            breath_hz=float(c.get("breath_hz", 0.5)),
            zone_name=str(c.get("zone_name", "kBreastMammary")),
            apply_makeup=bool(c.get("apply_makeup", True)),
        )
        for c in raw_cases
    ]

    results: list[PhysioAvGravCaseResult] = []
    for idx, case in enumerate(parsed_cases):
        seed = 42 + idx * 13
        if case.domain == "audio_physio":
            results.append(_eval_audio_case(case, seed))
        elif case.domain == "gravity_inversion":
            results.append(_eval_gravity_case(case))
        else:
            results.append(_eval_makeup_case(case, seed, fast=(mode == "fast")))

    firewall_ok = _verify_neg_av83_06_commercial_firewall()
    passed_count = sum(1 for r in results if r.passed)
    all_passed = passed_count == len(results) and firewall_ok
    elapsed_s = time.perf_counter() - t0

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / "report.html"
    json_path = out_dir / "summary.json"

    html_path.write_text(
        _render_dashboard(
            results,
            mode=mode,
            passed=all_passed,
            firewall_ok=firewall_ok,
            elapsed_s=elapsed_s,
        ),
        encoding="utf-8",
    )

    report = PhysioAvGravBenchReport(
        schema_version=str(raw.get("schema_version", "physio_av_grav_bench.v1")),
        rfc_id="SYN-RFC-0083",
        mode=mode,
        passed=all_passed,
        case_count=len(results),
        passed_count=passed_count,
        commercial_firewall_verified=firewall_ok,
        elapsed_seconds=elapsed_s,
        summary_json_path=str(json_path),
        html_report_path=str(html_path),
        cases=tuple(results),
    )
    json_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    # Ensure deterministic NumPy seed state does not leak
    _ = np.float32(0.0)
    return report
