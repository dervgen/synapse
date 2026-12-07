"""ReconBench-v1 dataset manifest, Hard/Delta gate policy, and baseline comparator.

Mirrors ``synapse.bench.motion_bench`` for 3D Model Reconstruction from Whitebox
Multi-View & Turntable Video inputs (``SYN-RFC-0071``):

- Versioned 6-tier GT asset catalog (``Tier A–F``, 24 curated models from simple
  primitives to full-spectrum articulated humanoids) with SPDX compliance and
  ``SimHash64`` zero-leakage auditing (``NEG-RB01`` / ``NEG-RB02``).
- Hard Gate + Baseline Delta Gate evaluation returning deterministic exit codes
  ``0`` (pass) or ``40`` (``QualityGateError``).
- Multi-model × multi-recipe ablation scorecard aggregation.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.bench.jev_eval_bench import hamming_distance_64
from synapse.errors import AssetNotFoundError, ContractValidationError, RewardHackingError
from synapse.metrics.recon_fidelity import (
    ReconFidelityReport,
    ShadingMode,
    TopologyPolicyMode,
)

ReconBenchTier = Literal[
    "tier_a_primitives",
    "tier_b_hardsurface",
    "tier_c_thin_and_topo",
    "tier_d_organic_sculpt",
    "tier_e_humanoid",
    "tier_f_adversarial",
]
ReconBenchSuiteMode = Literal["fast", "cpu-replay", "gpu-nightly", "gpu-weekly-all"]
ReconBenchRenderer = Literal["fulgur", "caelum", "both"]
MetricDirection = Literal["lower_is_better", "higher_is_better"]

ALLOWED_RECON_BENCH_SPDX: frozenset[str] = frozenset(
    {"CC0-1.0", "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "CC-BY-4.0", "ODC-By-1.0"}
)

# Canonical tracked reconstruction metrics with optimization direction & default delta tolerance.
TRACKED_RECON_METRICS: dict[str, tuple[MetricDirection, float]] = {
    "sim3_chamfer_mm": ("lower_is_better", 1.5),
    "chamfer_sum_mm": ("lower_is_better", 3.0),
    "accuracy_p2s_mm": ("lower_is_better", 1.5),
    "completeness_p2s_mm": ("lower_is_better", 1.5),
    "hd95_bbox_pct": ("lower_is_better", 0.5),
    "f_score_1pct": ("higher_is_better", 0.02),
    "f_score_2pct": ("higher_is_better", 0.02),
    "normal_consistency_cos": ("higher_is_better", 0.02),
    "volumetric_iou_3d": ("higher_is_better", 0.02),
    "metric_scale_abs_err": ("lower_is_better", 0.03),
    "novel_silhouette_iou": ("higher_is_better", 0.02),
    "novel_depth_l1_norm": ("lower_is_better", 0.015),
    "novel_normal_err_deg": ("lower_is_better", 1.5),
    "novel_ssim": ("higher_is_better", 0.02),
    "novel_psnr_db": ("higher_is_better", 0.8),
    "novel_dino_cos_sim": ("higher_is_better", 0.02),
    "cross_renderer_iou": ("higher_is_better", 0.01),
    "roi_head_hand_foot_chamfer_mm": ("lower_is_better", 2.0),
    "bilateral_symmetry_err_mm": ("lower_is_better", 1.5),
    "limb_proportion_err_pct": ("lower_is_better", 1.5),
    "whitebox_coarseness_pass": ("higher_is_better", 0.0),
    "is_manifold": ("higher_is_better", 0.0),
    "is_watertight": ("higher_is_better", 0.0),
    "open_boundary_preserved": ("higher_is_better", 0.0),
    "non_manifold_edges": ("lower_is_better", 0.0),
    "degenerate_face_ratio": ("lower_is_better", 0.005),
    "sliver_face_ratio": ("lower_is_better", 0.01),
    "floating_island_ratio": ("lower_is_better", 0.005),
    "self_intersecting_ratio": ("lower_is_better", 0.005),
    "interior_shell_ratio": ("lower_is_better", 0.01),
    "surface_roughness_var": ("lower_is_better", 0.02),
    "quad_score_composite": ("higher_is_better", 0.02),
    "acmr_vcache": ("lower_is_better", 0.03),
    "jev_cleanliness_score": ("higher_is_better", 0.03),
    "glb_export_contract_pass": ("higher_is_better", 0.0),
    "composite_score": ("higher_is_better", 2.0),
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class ReconBenchAsset:
    """Declarative specification of one Ground-Truth 3D asset in ReconBench-v1."""

    asset_id: str
    name: str
    tier: ReconBenchTier
    source_kind: Literal["procedural", "open_3d_catalog", "humanoid_rig", "adversarial"]
    topology_policy: TopologyPolicyMode = "strict"
    default_camera_rig: str = "rig_8v_studio"
    gt_mesh_relpath: str = ""
    gt_mesh_sha256: str = ""
    views_dir_relpath: str = ""
    eval_views_dir_relpath: str = ""
    camera_rig_relpath: str = ""
    orbit_video_relpath: str = ""
    orbit_video_sha256: str = ""
    replay_mesh_relpath: str = ""
    procedural_recipe: str = ""
    simhash64: int = 0
    metric_height_m: float = 1.0
    is_humanoid: bool = False
    is_symmetric_x: bool = False
    anatomy_rois: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = field(
        default_factory=dict
    )
    suites: tuple[str, ...] = ("gpu-weekly-all", "cpu-replay")
    tags: tuple[str, ...] = ()
    license_spdx: str = "Apache-2.0"
    commercial_allowed: bool = True

    def __post_init__(self) -> None:
        if self.commercial_allowed and self.license_spdx not in ALLOWED_RECON_BENCH_SPDX:
            raise ContractValidationError(
                f"Asset '{self.asset_id}' declares commercial_allowed=True with disallowed "
                f"license '{self.license_spdx}' (NEG-RB01).",
                agent_fix_hint=(
                    f"Use a whitelisted SPDX license ({sorted(ALLOWED_RECON_BENCH_SPDX)}) "
                    "or set commercial_allowed=False."
                ),
            )

    def to_dict(self) -> dict[str, Any]:
        rois_serialized: dict[str, list[list[float]]] = {
            k: [list(v[0]), list(v[1])] for k, v in self.anatomy_rois.items()
        }
        return {
            "asset_id": self.asset_id,
            "name": self.name,
            "tier": self.tier,
            "source_kind": self.source_kind,
            "topology_policy": self.topology_policy,
            "default_camera_rig": self.default_camera_rig,
            "gt_mesh_relpath": self.gt_mesh_relpath,
            "gt_mesh_sha256": self.gt_mesh_sha256,
            "views_dir_relpath": self.views_dir_relpath,
            "eval_views_dir_relpath": self.eval_views_dir_relpath,
            "camera_rig_relpath": self.camera_rig_relpath,
            "orbit_video_relpath": self.orbit_video_relpath,
            "orbit_video_sha256": self.orbit_video_sha256,
            "replay_mesh_relpath": self.replay_mesh_relpath,
            "procedural_recipe": self.procedural_recipe,
            "simhash64": self.simhash64,
            "metric_height_m": self.metric_height_m,
            "is_humanoid": self.is_humanoid,
            "is_symmetric_x": self.is_symmetric_x,
            "anatomy_rois": rois_serialized,
            "suites": list(self.suites),
            "tags": list(self.tags),
            "license_spdx": self.license_spdx,
            "commercial_allowed": self.commercial_allowed,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ReconBenchAsset:
        rois_raw = raw.get("anatomy_rois") or {}
        rois: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {}
        if isinstance(rois_raw, dict):
            for k, bounds in rois_raw.items():
                if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
                    lo = tuple(float(x) for x in bounds[0][:3])
                    hi = tuple(float(x) for x in bounds[1][:3])
                    if len(lo) == 3 and len(hi) == 3:
                        rois[str(k)] = (
                            (lo[0], lo[1], lo[2]),
                            (hi[0], hi[1], hi[2]),
                        )
        topo_raw = str(raw.get("topology_policy", "strict"))
        topo: TopologyPolicyMode = (
            "open_surface_allowed" if topo_raw == "open_surface_allowed" else "strict"
        )
        return cls(
            asset_id=str(raw["asset_id"]),
            name=str(raw["name"]),
            tier=raw["tier"],
            source_kind=raw.get("source_kind", "open_3d_catalog"),
            topology_policy=topo,
            default_camera_rig=str(raw.get("default_camera_rig", "rig_8v_studio")),
            gt_mesh_relpath=str(raw.get("gt_mesh_relpath", "")),
            gt_mesh_sha256=str(raw.get("gt_mesh_sha256", "")),
            views_dir_relpath=str(raw.get("views_dir_relpath", "")),
            eval_views_dir_relpath=str(raw.get("eval_views_dir_relpath", "")),
            camera_rig_relpath=str(raw.get("camera_rig_relpath", "")),
            orbit_video_relpath=str(raw.get("orbit_video_relpath", "")),
            orbit_video_sha256=str(raw.get("orbit_video_sha256", "")),
            replay_mesh_relpath=str(raw.get("replay_mesh_relpath", "")),
            procedural_recipe=str(raw.get("procedural_recipe", "")),
            simhash64=int(raw.get("simhash64", 0)),
            metric_height_m=float(raw.get("metric_height_m", 1.0)),
            is_humanoid=bool(raw.get("is_humanoid", False)),
            is_symmetric_x=bool(raw.get("is_symmetric_x", False)),
            anatomy_rois=rois,
            suites=tuple(str(s) for s in raw.get("suites", ("gpu-weekly-all", "cpu-replay"))),
            tags=tuple(str(t) for t in raw.get("tags", ())),
            license_spdx=str(raw.get("license_spdx", "Apache-2.0")),
            commercial_allowed=bool(raw.get("commercial_allowed", True)),
        )


@dataclass(frozen=True)
class ReconBenchGatePolicy:
    """Hard correctness thresholds & regression delta tolerances for ReconBench-v1."""

    max_sim3_chamfer_mm_by_tier: dict[str, float] = field(
        default_factory=lambda: {
            "tier_a_primitives": 15.0,
            "tier_b_hardsurface": 20.0,
            "tier_c_thin_and_topo": 25.0,
            "tier_d_organic_sculpt": 22.0,
            "tier_e_humanoid": 24.0,
            "tier_f_adversarial": 28.0,
        }
    )
    max_hd95_bbox_pct: float = 8.0
    min_f_score_1pct: float = 0.35
    min_normal_consistency_cos: float = 0.72
    min_novel_silhouette_iou: float = 0.78
    min_cross_renderer_iou: float = 0.95
    max_roi_humanoid_chamfer_mm: float = 30.0
    max_bilateral_symmetry_err_mm: float = 28.0
    max_degenerate_face_ratio: float = 0.05
    max_floating_island_ratio: float = 0.08
    max_sliver_face_ratio: float = 0.25
    require_manifold: bool = True
    require_watertight_for_strict: bool = False
    require_whitebox_coarseness_for_humanoid: bool = True
    min_composite_score: float = 55.0
    delta_tolerances: dict[str, float] = field(
        default_factory=lambda: {k: tol for k, (_, tol) in TRACKED_RECON_METRICS.items()}
    )

    def evaluate_asset_hard_gates(
        self,
        report: ReconFidelityReport,
        asset: ReconBenchAsset,
    ) -> list[str]:
        """Return Hard Gate violation messages for one evaluated asset."""
        v: list[str] = []
        aid = asset.asset_id

        if report.glb_export_contract_pass < 0.5:
            v.append(f"{aid}: glb_export_contract_pass=0")
        if self.require_manifold and report.is_manifold < 0.5:
            v.append(
                f"{aid}: non-manifold mesh (non_manifold_edges={int(report.non_manifold_edges)})"
            )
        if not report.tier0_topology_passed:
            v.append(f"{aid}: tier0_topology_passed=False (NEG-RB05)")

        # NEG-RB06: honor open_surface_allowed instead of enforcing watertightness
        if asset.topology_policy == "open_surface_allowed":
            if report.open_boundary_preserved < 0.5:
                v.append(f"{aid}: open_boundary_preserved=0 (open surface was sealed)")
        elif self.require_watertight_for_strict and report.is_watertight < 0.5:
            v.append(f"{aid}: is_watertight=0 under strict topology_policy")

        if report.degenerate_face_ratio > self.max_degenerate_face_ratio:
            v.append(
                f"{aid}: degenerate_face_ratio={report.degenerate_face_ratio:.4f} > "
                f"{self.max_degenerate_face_ratio:.4f}"
            )
        if report.floating_island_ratio > self.max_floating_island_ratio:
            v.append(
                f"{aid}: floating_island_ratio={report.floating_island_ratio:.4f} > "
                f"{self.max_floating_island_ratio:.4f}"
            )
        if report.sliver_face_ratio > self.max_sliver_face_ratio:
            v.append(
                f"{aid}: sliver_face_ratio={report.sliver_face_ratio:.4f} > "
                f"{self.max_sliver_face_ratio:.4f}"
            )

        max_cd = float(self.max_sim3_chamfer_mm_by_tier.get(asset.tier, 25.0))
        if report.sim3_chamfer_mm is not None and report.sim3_chamfer_mm > max_cd:
            v.append(f"{aid}: sim3_chamfer_mm={report.sim3_chamfer_mm:.2f} > {max_cd:.2f}")
        if report.hd95_bbox_pct is not None and report.hd95_bbox_pct > self.max_hd95_bbox_pct:
            v.append(
                f"{aid}: hd95_bbox_pct={report.hd95_bbox_pct:.2f} > {self.max_hd95_bbox_pct:.2f}"
            )
        if report.f_score_1pct is not None and report.f_score_1pct < self.min_f_score_1pct:
            v.append(f"{aid}: f_score_1pct={report.f_score_1pct:.4f} < {self.min_f_score_1pct:.4f}")
        if (
            report.normal_consistency_cos is not None
            and report.normal_consistency_cos < self.min_normal_consistency_cos
        ):
            v.append(
                f"{aid}: normal_consistency_cos={report.normal_consistency_cos:.4f} < "
                f"{self.min_normal_consistency_cos:.4f}"
            )
        if (
            report.novel_silhouette_iou is not None
            and report.novel_silhouette_iou < self.min_novel_silhouette_iou
        ):
            v.append(
                f"{aid}: novel_silhouette_iou={report.novel_silhouette_iou:.4f} < "
                f"{self.min_novel_silhouette_iou:.4f}"
            )
        if (
            report.cross_renderer_iou is not None
            and report.cross_renderer_iou < self.min_cross_renderer_iou
        ):
            v.append(
                f"{aid}: cross_renderer_iou={report.cross_renderer_iou:.4f} < "
                f"{self.min_cross_renderer_iou:.4f}"
            )

        if asset.is_humanoid:
            if (
                self.require_whitebox_coarseness_for_humanoid
                and report.whitebox_coarseness_pass is not None
                and report.whitebox_coarseness_pass < 0.5
            ):
                v.append(f"{aid}: whitebox_coarseness_pass=0 (RFC 0044 humanoid floor violated)")
            if (
                report.roi_head_hand_foot_chamfer_mm is not None
                and report.roi_head_hand_foot_chamfer_mm > self.max_roi_humanoid_chamfer_mm
            ):
                v.append(
                    f"{aid}: roi_head_hand_foot_chamfer_mm="
                    f"{report.roi_head_hand_foot_chamfer_mm:.2f} > "
                    f"{self.max_roi_humanoid_chamfer_mm:.2f}"
                )
        if (
            asset.is_symmetric_x
            and report.bilateral_symmetry_err_mm is not None
            and report.bilateral_symmetry_err_mm > self.max_bilateral_symmetry_err_mm
        ):
            v.append(
                f"{aid}: bilateral_symmetry_err_mm={report.bilateral_symmetry_err_mm:.2f} > "
                f"{self.max_bilateral_symmetry_err_mm:.2f}"
            )

        if report.composite_score < self.min_composite_score:
            v.append(
                f"{aid}: composite_score={report.composite_score:.2f} < "
                f"{self.min_composite_score:.2f}"
            )
        return v


def audit_recon_simhash_zero_collision(
    assets: Sequence[ReconBenchAsset],
    train_simhashes: Sequence[int],
    *,
    min_hamming: int = 6,
) -> None:
    """Enforce ``NEG-RB02``: reject evaluation if any GT asset collides with training data."""
    if not train_simhashes:
        return
    collisions: list[str] = []
    for asset in assets:
        if asset.simhash64 == 0:
            continue
        for th in train_simhashes:
            if th == 0:
                continue
            dist = hamming_distance_64(asset.simhash64, int(th))
            if dist < min_hamming:
                collisions.append(f"{asset.asset_id} (hamming={dist} < {min_hamming})")
                break
    if collisions:
        raise RewardHackingError(
            f"SimHash64 benchmark contamination detected (NEG-RB02): {', '.join(collisions)}",
            agent_fix_hint=(
                "Exclude contaminated training assets within Hamming < 6 of ReconBench-v1 "
                "GT meshes and re-train before evaluation."
            ),
            details={"collisions": collisions, "min_hamming": min_hamming},
        )


@dataclass(frozen=True)
class ReconBenchManifest:
    """Versioned catalog of ReconBench-v1 GT assets and Drive storage location."""

    version: str
    drive_root: str
    default_renderer: ReconBenchRenderer
    default_shading: ShadingMode
    assets: tuple[ReconBenchAsset, ...]

    def select_assets(
        self,
        suite_mode: ReconBenchSuiteMode,
        *,
        tiers: Sequence[str] | None = None,
        commercial_only: bool = False,
    ) -> list[ReconBenchAsset]:
        """Filter manifest assets by suite mode, optional tier subset, and license flag."""
        selected = (
            list(self.assets)
            if suite_mode == "gpu-weekly-all"
            else [a for a in self.assets if suite_mode in a.suites]
        )
        if tiers:
            tier_set = set(tiers)
            selected = [a for a in selected if a.tier in tier_set]
        if commercial_only:
            selected = [a for a in selected if a.commercial_allowed]
        return selected

    def verify_local_assets(
        self,
        data_root: str | Path,
        *,
        suite_mode: ReconBenchSuiteMode = "gpu-weekly-all",
        require_views: bool = True,
        require_gt_mesh: bool = True,
    ) -> list[str]:
        """Verify local GT meshes, rendered views, and SHA256 digests exist and match."""
        root = Path(data_root)
        errors: list[str] = []
        for asset in self.select_assets(suite_mode):
            if require_gt_mesh and asset.gt_mesh_relpath:
                gp = root / asset.gt_mesh_relpath
                if not gp.is_file():
                    errors.append(f"{asset.asset_id}: missing GT mesh '{gp}'")
                elif asset.gt_mesh_sha256:
                    actual = _sha256_file(gp)
                    if actual.lower() != asset.gt_mesh_sha256.lower():
                        errors.append(
                            f"{asset.asset_id}: sha256 mismatch for '{gp}' "
                            f"(expected={asset.gt_mesh_sha256[:12]} actual={actual[:12]})"
                        )
            if require_views and asset.views_dir_relpath:
                vp = root / asset.views_dir_relpath
                if not vp.is_dir():
                    errors.append(f"{asset.asset_id}: missing views dir '{vp}'")
            if asset.orbit_video_relpath and asset.orbit_video_sha256:
                ov = root / asset.orbit_video_relpath
                if ov.is_file():
                    actual_v = _sha256_file(ov)
                    if actual_v.lower() != asset.orbit_video_sha256.lower():
                        errors.append(f"{asset.asset_id}: orbit video sha256 mismatch for '{ov}'")
        return errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "drive_root": self.drive_root,
            "default_renderer": self.default_renderer,
            "default_shading": self.default_shading,
            "asset_count": len(self.assets),
            "assets": [a.to_dict() for a in self.assets],
        }

    def to_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def from_json(cls, path: str | Path) -> ReconBenchManifest:
        p = Path(path)
        if not p.is_file():
            raise AssetNotFoundError(
                f"ReconBench manifest not found: {p}",
                agent_fix_hint="Generate or check out benchmarks/recon_bench/manifest_v1.json.",
            )
        raw = json.loads(p.read_text(encoding="utf-8"))
        assets_raw = raw.get("assets")
        if not isinstance(assets_raw, list) or not assets_raw:
            raise ContractValidationError(
                f"ReconBench manifest '{p}' must contain a non-empty 'assets' list."
            )
        shading_raw = str(raw.get("default_shading", "clay_matte"))
        shading: ShadingMode = (
            shading_raw  # type: ignore[assignment]
            if shading_raw in ("clay_matte", "clay_normal", "textured_pbr")
            else "clay_matte"
        )
        return cls(
            version=str(raw.get("version", "1.0.0")),
            drive_root=str(raw.get("drive_root", "gdrive:dervgen/data/benchmarks/recon_bench_v1")),
            default_renderer=raw.get("default_renderer", "fulgur"),
            default_shading=shading,
            assets=tuple(ReconBenchAsset.from_dict(a) for a in assets_raw),
        )


@dataclass
class AssetEvalOutcome:
    """Evaluation outcome for a single asset, model adapter, and pipeline recipe."""

    asset_id: str
    asset_name: str
    tier: ReconBenchTier
    report: ReconFidelityReport
    pre_sec: float = 0.0
    recon_sec: float = 0.0
    post_sec: float = 0.0
    peak_vram_gb: float | None = None
    hard_violations: list[str] = field(default_factory=list)
    preview_thumbnails_b64: dict[str, str] = field(default_factory=dict)
    alignment_warning: str | None = None
    failure_category: str | None = None

    @property
    def total_sec(self) -> float:
        return round(self.pre_sec + self.recon_sec + self.post_sec, 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "asset_name": self.asset_name,
            "tier": self.tier,
            "report": self.report.to_dict(),
            "pre_sec": round(self.pre_sec, 4),
            "recon_sec": round(self.recon_sec, 4),
            "post_sec": round(self.post_sec, 4),
            "total_sec": self.total_sec,
            "peak_vram_gb": (
                round(self.peak_vram_gb, 3) if self.peak_vram_gb is not None else None
            ),
            "hard_violations": list(self.hard_violations),
            "alignment_warning": self.alignment_warning,
            "failure_category": self.failure_category,
            "passed": len(self.hard_violations) == 0,
        }


@dataclass
class ReconBenchScorecard:
    """Aggregated ReconBench-v1 scorecard for one ``(model_id, recipe_id)`` run."""

    manifest_version: str
    suite_mode: ReconBenchSuiteMode
    model_id: str
    recipe_id: str
    renderer: ReconBenchRenderer
    shading_mode: ShadingMode
    git_sha: str
    timestamp_utc: str
    commercial_allowed: bool = True
    outcomes: list[AssetEvalOutcome] = field(default_factory=list)
    aggregate_metrics: dict[str, float] = field(default_factory=dict)
    tier_scores: dict[str, float] = field(default_factory=dict)
    pillar_scores: dict[str, float | None] = field(default_factory=dict)
    hard_violations: list[str] = field(default_factory=list)

    def recompute_aggregates(self) -> None:
        """Compute mean tracked metrics, per-tier scores, 5-pillar means, and violations."""
        buckets: dict[str, list[float]] = {}
        tier_buckets: dict[str, list[float]] = {}
        pillar_buckets: dict[str, list[float]] = {}
        all_violations: list[str] = []

        for out in self.outcomes:
            all_violations.extend(out.hard_violations)
            d = out.report.to_dict()
            for key in TRACKED_RECON_METRICS:
                val = d.get(key)
                if isinstance(val, (int, float)):
                    buckets.setdefault(key, []).append(float(val))
            tier_buckets.setdefault(out.tier, []).append(float(out.report.composite_score))
            for pk, pv in out.report.pillar_scores.items():
                if isinstance(pv, (int, float)):
                    pillar_buckets.setdefault(pk, []).append(float(pv))

        self.aggregate_metrics = {
            k: round(float(np.mean(vals)), 4) for k, vals in buckets.items() if vals
        }
        # PLAN-M87: Always emit robust outlier-resistant percentiles alongside arithmetic means
        if buckets.get("sim3_chamfer_mm"):
            cd_vals = buckets["sim3_chamfer_mm"]
            self.aggregate_metrics["sim3_chamfer_median_mm"] = round(float(np.median(cd_vals)), 4)
            self.aggregate_metrics["sim3_chamfer_p90_mm"] = round(
                float(np.percentile(cd_vals, 90)), 4
            )
        if buckets.get("composite_score"):
            comp_vals = buckets["composite_score"]
            self.aggregate_metrics["composite_score_median"] = round(float(np.median(comp_vals)), 4)
        self.tier_scores = {
            t: round(float(np.mean(vals)), 2) for t, vals in tier_buckets.items() if vals
        }
        self.pillar_scores = {
            pk: round(float(np.mean(vals)), 2) for pk, vals in pillar_buckets.items() if vals
        }
        self.hard_violations = all_violations

    @property
    def passed(self) -> bool:
        return len(self.hard_violations) == 0 and len(self.outcomes) > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_version": self.manifest_version,
            "suite_mode": self.suite_mode,
            "model_id": self.model_id,
            "recipe_id": self.recipe_id,
            "renderer": self.renderer,
            "shading_mode": self.shading_mode,
            "git_sha": self.git_sha,
            "timestamp_utc": self.timestamp_utc,
            "commercial_allowed": self.commercial_allowed,
            "asset_count": len(self.outcomes),
            "passed": self.passed,
            "aggregate_metrics": dict(self.aggregate_metrics),
            "tier_scores": dict(self.tier_scores),
            "pillar_scores": dict(self.pillar_scores),
            "hard_violations": list(self.hard_violations),
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


@dataclass(frozen=True)
class ReconBaselineDeltaItem:
    """Metric delta between current run and pinned ReconBench baseline."""

    metric: str
    direction: MetricDirection
    baseline: float
    current: float
    delta: float
    tolerance: float
    status: Literal["improved", "stable", "regressed"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "direction": self.direction,
            "baseline": round(self.baseline, 4),
            "current": round(self.current, 4),
            "delta": round(self.delta, 4),
            "tolerance": round(self.tolerance, 4),
            "status": self.status,
        }


@dataclass(frozen=True)
class ReconBaselineComparisonResult:
    """Combined Hard Gate + Baseline Regression Delta verdict."""

    passed: bool
    exit_code: int
    hard_violations: list[str]
    delta_regressions: list[str]
    items: list[ReconBaselineDeltaItem]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "exit_code": self.exit_code,
            "hard_violations": list(self.hard_violations),
            "delta_regressions": list(self.delta_regressions),
            "items": [i.to_dict() for i in self.items],
        }


def compare_recon_scorecard_to_baseline(
    scorecard: ReconBenchScorecard,
    baseline_metrics: dict[str, float] | None,
    *,
    policy: ReconBenchGatePolicy | None = None,
) -> ReconBaselineComparisonResult:
    """Evaluate Hard Gates + baseline regression deltas (returns exit code ``0`` or ``40``)."""
    pol = policy or ReconBenchGatePolicy()
    items: list[ReconBaselineDeltaItem] = []
    regressions: list[str] = []

    if baseline_metrics:
        for metric, (direction, default_tol) in TRACKED_RECON_METRICS.items():
            if metric not in scorecard.aggregate_metrics or metric not in baseline_metrics:
                continue
            curr = float(scorecard.aggregate_metrics[metric])
            base = float(baseline_metrics[metric])
            delta = curr - base
            tol = float(pol.delta_tolerances.get(metric, default_tol))

            if direction == "lower_is_better":
                if delta > tol + 1e-12:
                    status: Literal["improved", "stable", "regressed"] = "regressed"
                    regressions.append(
                        f"{metric}: {base:.4f} -> {curr:.4f} (+{delta:.4f} > tol +{tol:.4f})"
                    )
                elif delta < -max(tol * 0.25, 1e-6):
                    status = "improved"
                else:
                    status = "stable"
            else:
                if delta < -(tol + 1e-12):
                    status = "regressed"
                    regressions.append(
                        f"{metric}: {base:.4f} -> {curr:.4f} ({delta:.4f} < -tol -{tol:.4f})"
                    )
                elif delta > max(tol * 0.25, 1e-6):
                    status = "improved"
                else:
                    status = "stable"

            items.append(
                ReconBaselineDeltaItem(
                    metric=metric,
                    direction=direction,
                    baseline=base,
                    current=curr,
                    delta=delta,
                    tolerance=tol,
                    status=status,
                )
            )

    passed = (
        len(scorecard.hard_violations) == 0
        and len(regressions) == 0
        and len(scorecard.outcomes) > 0
    )
    return ReconBaselineComparisonResult(
        passed=passed,
        exit_code=0 if passed else 40,
        hard_violations=list(scorecard.hard_violations),
        delta_regressions=regressions,
        items=items,
    )


__all__ = [
    "ALLOWED_RECON_BENCH_SPDX",
    "TRACKED_RECON_METRICS",
    "AssetEvalOutcome",
    "MetricDirection",
    "ReconBaselineComparisonResult",
    "ReconBaselineDeltaItem",
    "ReconBenchAsset",
    "ReconBenchGatePolicy",
    "ReconBenchManifest",
    "ReconBenchRenderer",
    "ReconBenchScorecard",
    "ReconBenchSuiteMode",
    "ReconBenchTier",
    "audit_recon_simhash_zero_collision",
    "compare_recon_scorecard_to_baseline",
]
