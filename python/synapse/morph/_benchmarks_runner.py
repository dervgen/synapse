"""Slice-0 Dual Pilot Runner & 46-Case RFC 0124 Golden Benchmark Suites.

Implements ``DESIGN-0124-03 §4`` and ``PLAN-0192 §3 (Slice-0 S0-1..6) & §4``:
- ``run_slice0_pilots()`` -> :class:`Slice0Report` covering ``S0-1..6`` (Pilot A Bordeaux ->
  Champagne flute ``M1-A`` with real ``DualEllipseRevolveCalibrator`` + ``preserve_min_clearance``
  + Tier 2 optical parity; Pilot B 3-view neutral head -> smile +15% ``M1-C`` with
  ``/meshes/head/rest_positions`` frozen ``disp === 0.0 mm`` + feathered 7-region attribution
  Top-1 nose + commercial SPDX Exit 10 + negative mutations).
- ``build_rfc0124_benchmark_catalog()`` & ``run_benchmark_suite()`` -> **46 cases**:
  1. ``Glassware-Morph-Bench`` (12 cases)
  2. ``Face-Expr-3View-Bench`` (16 cases, synthetic/authorized digital humans only, ``pii_free=True``)
  3. ``Character-Morph-Bench`` (18 cases: hands, feet, hair, including explicit AI noisy &
     ``NEG-124-06..10`` anti-cheat negative cases with ``100%`` blocking rate).
"""

from __future__ import annotations

from typing import Literal

from synapse.morph._benchmarks_cases import (
    BenchmarkCaseSpec,
)
from synapse.morph._benchmarks_slice0 import (
    SpdxBucket,
    _fixture_uri,
)
from synapse.morph.attribution import (
    FACE_SEVEN_REGIONS,
)
from synapse.morph.controller import (
    MorphRouteId,
    SimulatedStepPlan,
    Tier0AnatomyReport,
    Tier2OpticalReport,
)
from synapse.morph.schemas import (
    DonorAssetMetadata,
    ImageReference,
    MorphTargetSpec,
    TextDeltaConstraint,
)


def _build_face_cases() -> list[BenchmarkCaseSpec]:
    """Build 16 Face-Expr-3View-Bench cases (100% synthetic/authorized, pii_free=True)."""
    specs: list[BenchmarkCaseSpec] = []
    # (case_id, title, intent_layer, target_reg, frozen_regs, commercial_only, spdx_bucket)
    configs: list[
        tuple[str, str, Literal["pose_expr", "rest_shape"], str, tuple[str, ...], bool, SpdxBucket]
    ] = [
        (
            "face_01_smile_15pct_m1c",
            "Smile +15% AU12",
            "pose_expr",
            "mouth",
            ("eyes", "brows", "cheeks"),
            True,
            "permissive",
        ),
        (
            "face_02_brow_raise_au2_m1c",
            "Outer brow raise AU2",
            "pose_expr",
            "brows",
            ("mouth", "jawline"),
            True,
            "permissive",
        ),
        (
            "face_03_jaw_open_au26_m1c",
            "Jaw open AU26 oral check",
            "pose_expr",
            "mouth",
            ("eyes", "forehead"),
            True,
            "permissive",
        ),
        (
            "face_04_asym_smirk_m1c",
            "Asymmetric smirk AU12L",
            "pose_expr",
            "mouth",
            ("eyes", "nose"),
            True,
            "permissive",
        ),
        (
            "face_05_eye_blink_au45_m1c",
            "Soft blink AU45 cornea",
            "pose_expr",
            "eyes",
            ("mouth", "jawline"),
            True,
            "permissive",
        ),
        (
            "face_06_lip_pucker_au18_m1c",
            "Lip pucker AU18",
            "pose_expr",
            "mouth",
            ("eyes", "brows"),
            True,
            "permissive",
        ),
        (
            "face_07_surprise_au1_26_m1c",
            "Surprise brow+jaw",
            "pose_expr",
            "brows",
            ("nose", "jawline"),
            True,
            "permissive",
        ),
        (
            "face_08_calm_frown_au4_m1c",
            "Subtle brow lower AU4",
            "pose_expr",
            "brows",
            ("mouth", "cheeks"),
            True,
            "permissive",
        ),
        (
            "face_09_nose_bridge_narrow_m1b",
            "Narrow nasal bridge 2mm",
            "rest_shape",
            "nose",
            ("eyes", "mouth"),
            True,
            "permissive",
        ),
        (
            "face_10_cheekbone_lift_m1b",
            "Zygomatic cheekbone lift",
            "rest_shape",
            "cheeks",
            ("eyes", "mouth"),
            True,
            "permissive",
        ),
        (
            "face_11_jawline_soften_m1b",
            "Soften mandibular jawline",
            "rest_shape",
            "jawline",
            ("eyes", "nose"),
            True,
            "permissive",
        ),
        (
            "face_12_forehead_contour_m1b",
            "Forehead contour refine",
            "rest_shape",
            "forehead",
            ("eyes", "mouth"),
            True,
            "permissive",
        ),
        (
            "face_13_eye_canthus_tilt_m1b",
            "Outer canthus subtle tilt",
            "rest_shape",
            "eyes",
            ("nose", "mouth"),
            True,
            "permissive",
        ),
        (
            "face_14_mouth_fullness_m1b",
            "Upper lip volume balance",
            "rest_shape",
            "mouth",
            ("eyes", "nose"),
            True,
            "permissive",
        ),
        (
            "face_15_nose_tip_refine_m1b",
            "Nasal tip rotation +1.5mm",
            "rest_shape",
            "nose",
            ("eyes", "brows"),
            True,
            "permissive",
        ),
        (
            "face_16_research_arcface_ablation",
            "Research-Eval ArcFace 3-view",
            "pose_expr",
            "mouth",
            ("eyes", "nose"),
            False,
            "research_only",
        ),
    ]

    for idx, (cid, title, intent, tgt, frozen, comm_only, bucket) in enumerate(configs):
        exp_route: MorphRouteId = "M1-C" if intent == "pose_expr" else "M1-B"
        req_models = (
            (
                "sam2",
                "segformer_face_parsing",
                "mediapipe_face_landmarker",
                "face_landmark_ba",
                "dinov2_embed",
                "dervgen_head_v1",
            )
            if comm_only
            else ("sam2", "arcface_r100", "smirk_flame_fit")
        )
        req_uvs = ("dervgen_head_v1",) if comm_only else ("flame_2023",)
        donor = (
            DonorAssetMetadata(
                donor_id="mpfb2_synthetic_head",
                uri=_fixture_uri("meshes/dervgen_head_v1_neutral.glb"),
                license_id="CC0-1.0",
                research_only=False,
            )
            if comm_only
            else DonorAssetMetadata(
                donor_id="synthetic_research_head",
                uri=_fixture_uri("meshes/dervgen_head_v1_neutral.glb"),
                license_id="CC-BY-NC-4.0",
                research_only=True,
            )
        )
        view_cos = (
            {
                "0_35": 0.85 + (idx % 3) * 0.01,
                "35_70": 0.78 + (idx % 3) * 0.01,
                "0_70": 0.72 + (idx % 3) * 0.01,
            }
            if comm_only
            else {"0_35": 0.81, "35_70": 0.74, "0_70": 0.67}
        )
        morph_spec = MorphTargetSpec(
            task_id=cid,
            category="character_face",
            base_asset_uri=donor.uri,
            image_refs=(
                ImageReference(
                    image_uri=_fixture_uri("images/head_front_0deg.png"),
                    view_hint="front",
                    provenance="studio_scan",
                ),
                ImageReference(
                    image_uri=_fixture_uri("images/head_3q_35deg.png"),
                    view_hint="three_quarter",
                    provenance="studio_scan",
                ),
                ImageReference(
                    image_uri=_fixture_uri("images/head_side_70deg.png"),
                    view_hint="side_70",
                    provenance="studio_scan",
                ),
                ImageReference(
                    image_uri=_fixture_uri("images/head_profile_90deg.png"),
                    view_hint="profile_90",
                    provenance="studio_scan",
                ),
            ),
            text_constraint=TextDeltaConstraint(
                raw_prompt=f"Synthetic digital human morph: {title}",
                target_regions=(tgt,),
                frozen_regions=frozen,
                intent_layer=intent,
            ),
            commercial_only=comm_only,
        )
        plan = SimulatedStepPlan(
            silhouette_iou=0.975,
            contour_chamfer_norm=0.006,
            rest_shape_delta_norm=0.0 if exp_route == "M1-C" else 0.035,
            pose_expr_delta_norm=0.14 if exp_route == "M1-C" else 0.0,
            frozen_vertex_max_disp_mm=0.0 if exp_route == "M1-C" else 0.022,
            uv_albedo_frozen_delta_e00=0.45,
            view_pair_cos=view_cos,
            profile_90_silhouette_iou=0.962,
            joint_ba_visible_reproj_px=1.32,
            au_passed=True,
            au_target_err=0.038,
            au_crosstalk_err=0.021,
            tier0=Tier0AnatomyReport(
                is_manifold=True,
                loop_guard_5pole_count=0,
                quad_ratio=0.965,
                cornea_clearance_mm=0.20,
                oral_cavity_leak_count=0,
            ),
            tier2=Tier2OpticalReport(
                renderer_backend="caelum-core",
                sim_cache_pin_sha256="d" * 64,
                lpips=0.085,
                ssim=0.928,
                microsurface_b256_passed=True,
                jev_cleanliness_score=0.92,
            ),
        )
        attr_reg = tgt if tgt in FACE_SEVEN_REGIONS else "nose"
        specs.append(
            BenchmarkCaseSpec(
                case_id=cid,
                suite="Face-Expr-3View-Bench",
                title=title,
                morph_spec=morph_spec,
                spdx_bucket=bucket,
                pii_free=True,
                tier_git_size_mib=0.26,
                expected_route=exp_route,
                requested_models=req_models,
                requested_uv_spaces=req_uvs,
                donor=donor,
                step_plans=(plan,),
                attribution_target_region=attr_reg,
            )
        )
    return specs
