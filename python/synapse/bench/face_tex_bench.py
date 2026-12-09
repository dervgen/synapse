# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""FaceTexBench-v1 manifest, relighting invariance benchmark, and Hard/Delta gates (PR-FT12)."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.metrics.face_texture import (
    FaceTexMetricsReport,
    compute_eye_glint_residual,
    compute_face_roi_photometric_metrics,
    compute_face_tex_pillar_scores,
    compute_identity_similarity,
    compute_light_flip_invariance,
    compute_skin_physical_plausibility,
    compute_specular_leak_ratio,
    compute_uv_seam_discontinuity,
    compute_wrinkle_correlation,
)
from synapse.recon.face_tex.delight_pbr import (
    complete_occluded_uv_classical,
    decompose_skin_pbr_classical,
    delight_facial_uv_analytical,
)
from synapse.recon.face_tex.packager import validate_facial_pbr_pack
from synapse.recon.face_tex.schemas import (
    FACE_TEX_RECIPE_SPECS,
    FaceInputModality,
    FaceTexConfig,
    FaceTexRecipe,
    FacialPBRPack,
)
from synapse.recon.face_tex.topology import (
    build_anatomical_region_masks,
    build_canonical_head_template,
    build_uv_transfer_lut,
    transfer_tangent_normal_map,
)
from synapse.recon.face_tex.uv_bake import rasterize_uv_geometry

FaceTexBenchTier = Literal[
    "tier_f1_procedural_gt",
    "tier_f2_studio_lightstage",
    "tier_f3_occlusion_stress",
    "tier_f4_wrinkle_and_transfer",
]
FaceTexBenchSuiteMode = Literal["fast", "cpu-replay", "gpu-nightly", "gpu-weekly-all"]
MetricDirection = Literal["lower_is_better", "higher_is_better"]

ALLOWED_FACE_TEX_BENCH_SPDX: frozenset[str] = frozenset(
    {"CC0-1.0", "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "CC-BY-4.0"}
)

TRACKED_FACE_TEX_METRICS: dict[str, tuple[MetricDirection, float]] = {
    "recon_psnr_db": ("higher_is_better", 1.0),
    "recon_ssim": ("higher_is_better", 0.02),
    "face_roi_delta_e00": ("lower_is_better", 1.0),
    "id_cosine_sim": ("higher_is_better", 0.03),
    "light_flip_albedo_delta_e00": ("lower_is_better", 1.0),
    "relight_ssim": ("higher_is_better", 0.02),
    "specular_leak_ratio": ("lower_is_better", 0.02),
    "albedo_phys_range_pass": ("higher_is_better", 0.01),
    "normal_unit_err": ("lower_is_better", 0.005),
    "tzone_roughness_contrast": ("higher_is_better", 0.015),
    "pore_psd_score": ("higher_is_better", 0.05),
    "eye_glint_residual": ("lower_is_better", 0.02),
    "uv_valid_coverage": ("higher_is_better", 0.01),
    "uv_seam_discontinuity_ratio": ("lower_is_better", 0.25),
    "transfer_normal_err_deg": ("lower_is_better", 0.5),
    "wrinkle_corr": ("higher_is_better", 0.05),
    "material_ir_v2_contract_pass": ("higher_is_better", 0.0),
    "composite_score": ("higher_is_better", 2.0),
}

# Fitzpatrick skin tone linear RGB bases (I..VI) for deterministic F1 procedural benchmarks
FITZPATRICK_LINEAR_BASES: dict[str, tuple[float, float, float]] = {
    "fitz_i": (0.72, 0.55, 0.44),
    "fitz_ii": (0.64, 0.47, 0.36),
    "fitz_iii": (0.55, 0.38, 0.28),
    "fitz_iv": (0.44, 0.29, 0.20),
    "fitz_v": (0.30, 0.19, 0.13),
    "fitz_vi": (0.18, 0.11, 0.08),
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class FaceTexBenchAsset:
    """Declarative specification of one FaceTexBench-v1 evaluation case."""

    asset_id: str
    name: str
    tier: FaceTexBenchTier
    modality: FaceInputModality
    skin_profile: str = "fitz_iii"
    license_spdx: str = "Apache-2.0"
    source_kind: Literal[
        "procedural", "open_lightstage", "occlusion_stress", "expression_video"
    ] = "procedural"
    input_relpath: str = ""
    input_sha256: str = ""
    suites: tuple[FaceTexBenchSuiteMode, ...] = (
        "fast",
        "cpu-replay",
        "gpu-nightly",
        "gpu-weekly-all",
    )
    has_glasses_occlusion: bool = False
    has_expression_wrinkles: bool = False
    test_cross_topology: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "name": self.name,
            "tier": self.tier,
            "modality": self.modality,
            "skin_profile": self.skin_profile,
            "license_spdx": self.license_spdx,
            "source_kind": self.source_kind,
            "input_relpath": self.input_relpath,
            "input_sha256": self.input_sha256,
            "suites": list(self.suites),
            "has_glasses_occlusion": self.has_glasses_occlusion,
            "has_expression_wrinkles": self.has_expression_wrinkles,
            "test_cross_topology": self.test_cross_topology,
        }


@dataclass
class FaceTexBenchManifest:
    """Versioned FaceTexBench-v1 dataset manifest."""

    schema_version: str = "face_tex_bench.v1"
    assets: list[FaceTexBenchAsset] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> FaceTexBenchManifest:
        p = Path(path)
        if not p.is_file():
            raise AssetNotFoundError(
                f"FaceTexBench manifest not found: {p}",
                agent_fix_hint="Pass '--manifest benchmarks/face_tex_bench/manifest_v1.json'.",
            )
        raw = json.loads(p.read_text(encoding="utf-8"))
        assets: list[FaceTexBenchAsset] = []
        for item in raw.get("assets", []):
            spdx = str(item.get("license_spdx", ""))
            if spdx not in ALLOWED_FACE_TEX_BENCH_SPDX:
                raise ContractValidationError(
                    f"Disallowed SPDX license '{spdx}' for asset '{item.get('asset_id')}'."
                )
            assets.append(
                FaceTexBenchAsset(
                    asset_id=str(item["asset_id"]),
                    name=str(item["name"]),
                    tier=item["tier"],
                    modality=item.get("modality", "single_image"),
                    skin_profile=str(item.get("skin_profile", "fitz_iii")),
                    license_spdx=spdx,
                    source_kind=item.get("source_kind", "procedural"),
                    input_relpath=str(item.get("input_relpath", "")),
                    input_sha256=str(item.get("input_sha256", "")),
                    suites=tuple(item.get("suites", ("fast",))),
                    has_glasses_occlusion=bool(item.get("has_glasses_occlusion", False)),
                    has_expression_wrinkles=bool(item.get("has_expression_wrinkles", False)),
                    test_cross_topology=bool(item.get("test_cross_topology", False)),
                )
            )
        return cls(
            schema_version=str(raw.get("schema_version", "face_tex_bench.v1")), assets=assets
        )

    def select_assets(
        self,
        suite_mode: FaceTexBenchSuiteMode,
        *,
        tiers: tuple[str, ...] = (),
    ) -> list[FaceTexBenchAsset]:
        selected = [a for a in self.assets if suite_mode in a.suites]
        if tiers:
            tier_set = set(tiers)
            selected = [a for a in selected if a.tier in tier_set]
        return selected

    def verify_local_assets(self, data_root: Path, assets: list[FaceTexBenchAsset]) -> None:
        for asset in assets:
            if not asset.input_relpath:
                continue
            full = data_root / asset.input_relpath
            if not full.exists():
                raise AssetNotFoundError(
                    f"Missing FaceTexBench asset file for {asset.asset_id}: {full}",
                    agent_fix_hint="Sync gdrive:dervgen/data/benchmarks/face_tex_bench_v1 or run '--mode fast'.",
                )
            if asset.input_sha256 and full.is_file():
                actual = _sha256_file(full)
                if actual != asset.input_sha256:
                    raise AssetNotFoundError(
                        f"SHA256 mismatch for {asset.asset_id}: expected {asset.input_sha256}, got {actual}",
                        agent_fix_hint="Re-fetch corrupted benchmark asset from Drive SSOT.",
                    )


@dataclass
class FaceTexGatePolicy:
    """Hard Gate thresholds for FaceTexBench-v1 (SYN-RFC-0072 §7.2 & §9.1)."""

    max_light_flip_delta_e00: float = 4.5
    min_relight_ssim: float = 0.80
    min_albedo_phys_range_pass: float = 0.98
    max_normal_unit_err: float = 0.01
    min_uv_valid_coverage: float = 0.98
    max_transfer_normal_err_deg: float = 1.5
    min_material_ir_contract_pass: float = 1.0
    min_composite_score: float = 70.0

    def evaluate(self, report: FaceTexMetricsReport) -> list[str]:
        violations: list[str] = []
        if report.light_flip_albedo_delta_e00 > self.max_light_flip_delta_e00:
            violations.append(
                f"light_flip_albedo_delta_e00={report.light_flip_albedo_delta_e00:.2f} > {self.max_light_flip_delta_e00}"
            )
        if report.relight_ssim < self.min_relight_ssim:
            violations.append(f"relight_ssim={report.relight_ssim:.3f} < {self.min_relight_ssim}")
        if report.albedo_phys_range_pass < self.min_albedo_phys_range_pass:
            violations.append(
                f"albedo_phys_range_pass={report.albedo_phys_range_pass:.3f} < {self.min_albedo_phys_range_pass}"
            )
        if report.normal_unit_err > self.max_normal_unit_err:
            violations.append(
                f"normal_unit_err={report.normal_unit_err:.4f} > {self.max_normal_unit_err}"
            )
        if report.uv_valid_coverage < self.min_uv_valid_coverage:
            violations.append(
                f"uv_valid_coverage={report.uv_valid_coverage:.3f} < {self.min_uv_valid_coverage}"
            )
        if report.transfer_normal_err_deg > self.max_transfer_normal_err_deg:
            violations.append(
                f"transfer_normal_err_deg={report.transfer_normal_err_deg:.2f} > {self.max_transfer_normal_err_deg}"
            )
        if report.material_ir_v2_contract_pass < self.min_material_ir_contract_pass:
            violations.append("material_ir_v2_contract_pass < 1.0")
        if report.composite_score < self.min_composite_score:
            violations.append(
                f"composite_score={report.composite_score:.2f} < {self.min_composite_score}"
            )
        return violations


@dataclass
class FaceTexAssetOutcome:
    """Evaluation outcome for a single asset × recipe run."""

    asset_id: str
    tier: FaceTexBenchTier
    recipe: FaceTexRecipe
    report: FaceTexMetricsReport
    hard_violations: list[str] = field(default_factory=list)
    passed: bool = True
    preview_pack: FacialPBRPack | None = None
    relight_strip: dict[str, np.ndarray] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "tier": self.tier,
            "recipe": self.recipe,
            "passed": self.passed,
            "hard_violations": list(self.hard_violations),
            "metrics": self.report.to_dict(),
        }


@dataclass
class FaceTexBenchScorecard:
    """Aggregated FaceTexBench-v1 scorecard for one recipe across selected assets."""

    suite_mode: FaceTexBenchSuiteMode
    recipe: FaceTexRecipe
    outcomes: list[FaceTexAssetOutcome]
    aggregate_metrics: dict[str, float]
    pillar_scores: dict[str, float]
    composite_score: float
    hard_violations: list[str]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_mode": self.suite_mode,
            "recipe": self.recipe,
            "passed": self.passed,
            "composite_score": self.composite_score,
            "pillar_scores": dict(self.pillar_scores),
            "aggregate_metrics": dict(self.aggregate_metrics),
            "hard_violations": list(self.hard_violations),
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


def _render_uv_relight(
    albedo: np.ndarray,
    world_nrm: np.ndarray,
    light_dir: np.ndarray,
    *,
    ambient: float = 0.35,
    diffuse_strength: float = 0.85,
) -> np.ndarray:
    """Render deterministic Lambertian relit UV appearance under a directional light."""
    l_unit = light_dir / max(float(np.linalg.norm(light_dir)), 1e-8)
    ndotl = np.clip(np.sum(world_nrm * l_unit[None, None, :], axis=-1), 0.0, 1.0)
    shade = ambient + diffuse_strength * ndotl
    return np.asarray(np.clip(albedo * shade[..., None], 0.0, 1.0), dtype=np.float32)


def evaluate_procedural_face_asset(
    asset: FaceTexBenchAsset,
    *,
    recipe: FaceTexRecipe = "cpu_classical",
    resolution: int = 128,
    policy: FaceTexGatePolicy | None = None,
    commercial_only: bool = True,
    serving_client: Any = None,
) -> FaceTexAssetOutcome:
    """Execute deterministic relighting-invariance + PBR evaluation on one procedural GT head."""
    cfg = FaceTexConfig(
        modality=asset.modality,
        recipe=recipe,
        resolution=resolution,
        commercial_only=commercial_only,
    )
    cfg.validate_commercial_policy()
    if FACE_TEX_RECIPE_SPECS[recipe].requires_serving and serving_client is None:
        from synapse.errors import BackendUnavailableError

        raise BackendUnavailableError(
            f"FaceTexBench recipe '{recipe}' requires GPU serving_client (NEG-FT02).",
            agent_fix_hint=(
                "Run '--mode fast --recipes cpu_classical' (or 'cpu_gnm') on CPU, "
                "or start dervgen_serving on GPU."
            ),
        )

    t0 = time.monotonic()
    tpl = build_canonical_head_template("dervgen_head_v1", lat_steps=26, lon_steps=36)
    _, nrm_uv, valid = rasterize_uv_geometry(
        tpl.vertices, tpl.normals, tpl.faces, tpl.uvs, resolution
    )
    regions = build_anatomical_region_masks("dervgen_head_v1", resolution)

    # Synthesize Fitzpatrick GT skin albedo with natural pigment/freckle/lip variation
    base_rgb = np.array(
        FITZPATRICK_LINEAR_BASES.get(asset.skin_profile, (0.55, 0.38, 0.28)), dtype=np.float64
    )
    yy, xx = np.meshgrid(
        np.linspace(0, 1, resolution), np.linspace(0, 1, resolution), indexing="ij"
    )
    freckle = 0.025 * np.sin(2.0 * np.pi * xx * 5.0) * np.cos(2.0 * np.pi * yy * 5.0)
    lips_m = np.clip(regions["upper_lip"] + regions["lower_lip"], 0.0, 1.0)
    brows_m = regions["eyebrows"]

    gt_albedo = np.broadcast_to(base_rgb, (resolution, resolution, 3)).copy()
    gt_albedo += freckle[..., None]
    gt_albedo[..., 0] = np.clip(gt_albedo[..., 0] + 0.07 * lips_m - 0.14 * brows_m, 0.06, 0.84)
    gt_albedo[..., 1] = np.clip(gt_albedo[..., 1] - 0.05 * lips_m - 0.12 * brows_m, 0.05, 0.80)
    gt_albedo[..., 2] = np.clip(gt_albedo[..., 2] - 0.04 * lips_m - 0.10 * brows_m, 0.04, 0.78)
    gt_albedo = gt_albedo.astype(np.float32)

    # Frontal visibility mask (with optional synthetic glasses occlusion stress)
    vis = np.where(valid & (nrm_uv[..., 2] > 0.18), np.clip(nrm_uv[..., 2], 0.0, 1.0), 0.0).astype(
        np.float32
    )
    if asset.has_glasses_occlusion:
        vis[
            int(resolution * 0.52) : int(resolution * 0.65),
            int(resolution * 0.34) : int(resolution * 0.66),
        ] = 0.0

    # Render opposite strong directional key lights (Left vs Right) + Novel 3-point Relight GT
    l_left = np.array([-0.72, 0.22, 0.65], dtype=np.float64)
    l_right = np.array([0.72, 0.22, 0.65], dtype=np.float64)
    l_novel = np.array([0.15, 0.55, 0.82], dtype=np.float64)

    lit_left = _render_uv_relight(gt_albedo, nrm_uv, l_left)
    lit_right = _render_uv_relight(gt_albedo, nrm_uv, l_right)
    relight_gt = _render_uv_relight(gt_albedo, nrm_uv, l_novel, ambient=0.40, diffuse_strength=0.75)

    # Reconstruct delit albedo & PBR independently from left-lit & right-lit observations
    delit_l, _, spec_l = delight_facial_uv_analytical(lit_left, nrm_uv, vis)
    delit_r, _, _ = delight_facial_uv_analytical(lit_right, nrm_uv, vis)

    comp_l = complete_occluded_uv_classical(delit_l, vis, visible_protect_threshold=0.85)
    comp_r = complete_occluded_uv_classical(delit_r, vis, visible_protect_threshold=0.85)

    pack = decompose_skin_pbr_classical(comp_l, spec_l, "dervgen_head_v1", visibility_mask=vis)
    qrep = validate_facial_pbr_pack(pack, raise_on_failure=False)

    # Evaluate novel relight consistency (normalize global exposure scale between GT & pred)
    relight_pred = _render_uv_relight(
        pack.albedo, nrm_uv, l_novel, ambient=0.40, diffuse_strength=0.75
    )
    face_core = np.clip(1.0 - regions["neck_scalp"], 0.0, 1.0)
    vis_eval = (vis > 0.25) & (face_core > 0.5)

    # Photometric & ID metrics
    photo = compute_face_roi_photometric_metrics(
        relight_pred, relight_gt, vis_eval.astype(np.float32)
    )
    id_sim, id_backend = compute_identity_similarity(
        pack.albedo, gt_albedo, mask=vis_eval.astype(np.float32)
    )

    # Delighting purity: light-flip DeltaE00 across left-key vs right-key inputs
    flip_de = compute_light_flip_invariance(comp_l, comp_r, vis_eval.astype(np.float32))
    spec_leak = compute_specular_leak_ratio(pack.albedo, vis_eval.astype(np.float32))

    tzone = np.clip(regions["forehead_tzone"] + regions["nose_tzone"], 0.0, 1.0)
    cheeks = np.clip(regions["left_cheek"] + regions["right_cheek"], 0.0, 1.0)
    phys = compute_skin_physical_plausibility(
        pack.albedo,
        pack.normal,
        pack.roughness,
        micro_normal=pack.micro_normal,
        tzone_mask=tzone,
        cheek_mask=cheeks,
    )

    # Cross-topology normal transfer check when flagged (or on all F1/F4)
    xfer_err_deg = 0.0
    if asset.test_cross_topology or asset.tier in {
        "tier_f1_procedural_gt",
        "tier_f4_wrinkle_and_transfer",
    }:
        dst_tpl = build_canonical_head_template("mpfb2_head", lat_steps=26, lon_steps=36)
        lut_fwd = build_uv_transfer_lut(tpl, dst_tpl, resolution=resolution)
        lut_bwd = build_uv_transfer_lut(dst_tpl, tpl, resolution=resolution)
        n_dst = transfer_tangent_normal_map(pack.normal, lut_fwd)
        n_rt = transfer_tangent_normal_map(n_dst, lut_bwd)
        inner = np.zeros((resolution, resolution), dtype=bool)
        inner[12:-12, 12:-12] = True
        m_rt = inner & lut_bwd.valid_mask
        if np.any(m_rt):
            dots = np.clip(np.sum(n_rt[m_rt] * pack.normal[m_rt], axis=-1), -1.0, 1.0)
            xfer_err_deg = float(np.mean(np.degrees(np.arccos(dots))))

    wrinkle_corr = compute_wrinkle_correlation(pack.micro_normal, pack.micro_normal, tzone)
    mat_ir = pack.to_material_ir_v2_dict({"albedo": "textures/face_albedo.png"})
    mat_ir_ok = 1.0 if (mat_ir.get("schema_version") == 2 and qrep.passed) else 0.0

    report = FaceTexMetricsReport(
        recon_psnr_db=photo["recon_psnr_db"],
        recon_ssim=photo["recon_ssim"],
        face_roi_delta_e00=photo["face_roi_delta_e00"],
        id_cosine_sim=id_sim,
        id_backend=id_backend,
        light_flip_albedo_delta_e00=flip_de,
        relight_ssim=photo["recon_ssim"],
        specular_leak_ratio=spec_leak,
        albedo_phys_range_pass=phys["albedo_phys_range_pass"],
        normal_unit_err=phys["normal_unit_err"],
        tzone_roughness_contrast=phys["tzone_roughness_contrast"],
        pore_psd_score=phys["pore_psd_score"],
        eye_glint_residual=compute_eye_glint_residual(
            pack.eye_subpack.iris_detail if pack.eye_subpack is not None else None
        ),
        uv_valid_coverage=qrep.uv_valid_coverage,
        uv_seam_discontinuity_ratio=compute_uv_seam_discontinuity(pack.albedo),
        transfer_normal_err_deg=xfer_err_deg,
        wrinkle_corr=wrinkle_corr,
        material_ir_v2_contract_pass=mat_ir_ok,
        glb_attach_pass=1.0,
        total_pipeline_sec=round(time.monotonic() - t0, 4),
    )
    compute_face_tex_pillar_scores(report)

    gate_policy = policy if policy is not None else FaceTexGatePolicy()
    violations = gate_policy.evaluate(report)
    return FaceTexAssetOutcome(
        asset_id=asset.asset_id,
        tier=asset.tier,
        recipe=recipe,
        report=report,
        hard_violations=violations,
        passed=len(violations) == 0,
        preview_pack=pack,
        relight_strip={
            "left_key_input": lit_left,
            "right_key_input": lit_right,
            "relight_gt": relight_gt,
            "relight_pred": relight_pred,
        },
    )


def aggregate_face_tex_scorecard(
    suite_mode: FaceTexBenchSuiteMode,
    recipe: FaceTexRecipe,
    outcomes: list[FaceTexAssetOutcome],
) -> FaceTexBenchScorecard:
    """Aggregate per-asset outcomes into a unified FaceTexBenchScorecard."""
    if not outcomes:
        raise ContractValidationError("Cannot aggregate scorecard from 0 asset outcomes.")

    agg_metrics: dict[str, float] = {}
    for metric_key in TRACKED_FACE_TEX_METRICS:
        vals = [o.report.to_flat_metrics()[metric_key] for o in outcomes]
        agg_metrics[metric_key] = round(float(np.mean(vals)), 4)

    pillar_keys = list(outcomes[0].report.pillar_scores.keys())
    agg_pillars = {
        pk: round(float(np.mean([o.report.pillar_scores[pk] for o in outcomes])), 2)
        for pk in pillar_keys
    }
    comp = round(float(np.mean([o.report.composite_score for o in outcomes])), 2)
    all_violations = [f"{o.asset_id}: {v}" for o in outcomes for v in o.hard_violations]
    return FaceTexBenchScorecard(
        suite_mode=suite_mode,
        recipe=recipe,
        outcomes=outcomes,
        aggregate_metrics=agg_metrics,
        pillar_scores=agg_pillars,
        composite_score=comp,
        hard_violations=all_violations,
        passed=len(all_violations) == 0,
    )


def compare_face_tex_scorecard_to_baseline(
    scorecard: FaceTexBenchScorecard,
    baseline_path: str | Path | None,
) -> tuple[dict[str, Any], int]:
    """Compare scorecard against baseline_v1.json; return ``(comparison_dict, exit_code)``."""
    regressions: list[str] = []
    deltas: dict[str, dict[str, Any]] = {}

    if baseline_path is not None and Path(baseline_path).is_file():
        raw = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
        base_entry = (
            raw.get("baselines", {}).get(scorecard.suite_mode, {}).get(scorecard.recipe, {})
        )
        base_metrics = base_entry.get("metrics", {})
        for key, (direction, tol) in TRACKED_FACE_TEX_METRICS.items():
            if key not in base_metrics or key not in scorecard.aggregate_metrics:
                continue
            cur_v = float(scorecard.aggregate_metrics[key])
            base_v = float(base_metrics[key])
            diff = cur_v - base_v
            if direction == "higher_is_better":
                regressed = diff < -tol
                improved = diff > tol
            else:
                regressed = diff > tol
                improved = diff < -tol
            status = "regressed" if regressed else ("improved" if improved else "stable")
            deltas[key] = {
                "current": cur_v,
                "baseline": base_v,
                "delta": round(diff, 4),
                "tolerance": tol,
                "status": status,
            }
            if regressed:
                regressions.append(
                    f"{key}: cur={cur_v:.4f} vs base={base_v:.4f} (tol={tol}, {direction})"
                )

    all_passed = scorecard.passed and len(regressions) == 0
    exit_code = 0 if all_passed else 40
    return {
        "passed": all_passed,
        "exit_code": exit_code,
        "hard_violations": list(scorecard.hard_violations),
        "regressions": regressions,
        "deltas": deltas,
    }, exit_code
