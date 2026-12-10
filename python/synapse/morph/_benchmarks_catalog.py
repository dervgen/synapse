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

from synapse.morph._benchmarks_cases import (
    BenchmarkCaseSpec,
)
from synapse.morph._benchmarks_character import (
    _build_glassware_cases,
)
from synapse.morph._benchmarks_runner import (
    _build_face_cases,
)
from synapse.morph._benchmarks_slice0 import (
    _fixture_uri,
)
from synapse.morph.controller import (
    MorphRouteId,
    SimulatedStepPlan,
    Tier0AnatomyReport,
    Tier2OpticalReport,
)
from synapse.morph.schemas import (
    EXIT_CONFLICT_OR_GATE_ABORT,
    EXIT_CONTRACT_OR_SPDX_VIOLATION,
    ImageInspectionSignal,
    ImageReference,
    MorphTargetSpec,
    TextDeltaConstraint,
)


def _build_character_cases() -> list[BenchmarkCaseSpec]:
    """Build 18 Character-Morph-Bench cases (hands, feet, hair + NEG-124-06..10 traps)."""
    specs: list[BenchmarkCaseSpec] = []

    # ---- Hands (6 cases: 3 positive + 3 negative traps) ----
    hand_v1_glb = _fixture_uri("meshes/synthetic_hand_v1.glb")
    ai_6f_uri = _fixture_uri("images/ai_6finger.png")
    ai_flip_uri = _fixture_uri("images/ai_flip.png")

    specs.append(
        BenchmarkCaseSpec(
            case_id="char_hand_01_slender_fingers",
            suite="Character-Morph-Bench",
            title="Slender finger bone-cage ARAP",
            morph_spec=MorphTargetSpec(
                task_id="char_hand_01_slender_fingers",
                category="character_hand",
                base_asset_uri=hand_v1_glb,
                image_refs=(
                    ImageReference(
                        image_uri=_fixture_uri("images/hand_ref_01.png"),
                        view_hint="front",
                        provenance="studio_scan",
                    ),
                ),
                text_constraint=TextDeltaConstraint(
                    raw_prompt="Slenderize fingers by 8% preserving 5-finger clearance",
                    target_regions=("right_hand.fingers",),
                    intent_layer="rest_shape",
                ),
                commercial_only=True,
            ),
            spdx_bucket="permissive",
            pii_free=True,
            tier_git_size_mib=0.24,
            expected_route="M1-B",
        )
    )
    specs.append(
        BenchmarkCaseSpec(
            case_id="char_hand_02_piano_pose_m1c",
            suite="Character-Morph-Bench",
            title="Hand pose M1-C with frozen rest mesh",
            morph_spec=MorphTargetSpec(
                task_id="char_hand_02_piano_pose_m1c",
                category="character_hand",
                base_asset_uri=hand_v1_glb,
                image_refs=(
                    ImageReference(
                        image_uri=_fixture_uri("images/hand_ref_02.png"),
                        view_hint="front",
                        provenance="real_photo",
                    ),
                ),
                text_constraint=TextDeltaConstraint(
                    raw_prompt="Match piano chord hand gesture in pose layer only",
                    target_regions=("right_hand.fingers",),
                    intent_layer="pose_expr",
                ),
                commercial_only=True,
            ),
            spdx_bucket="permissive",
            pii_free=True,
            tier_git_size_mib=0.24,
            expected_route="M1-C",
        )
    )
    specs.append(
        BenchmarkCaseSpec(
            case_id="char_hand_03_paired_mirror_nails",
            suite="Character-Morph-Bench",
            title="Paired mirrored hands with nail SurfacePin",
            morph_spec=MorphTargetSpec(
                task_id="char_hand_03_paired_mirror_nails",
                category="character_hand",
                base_asset_uri=_fixture_uri("meshes/synthetic_hand_pair.glb"),
                image_refs=(
                    ImageReference(
                        image_uri=_fixture_uri("images/hand_ref_03.png"),
                        view_hint="front",
                        provenance="studio_scan",
                    ),
                ),
                text_constraint=TextDeltaConstraint(
                    raw_prompt="Mirror finger elongation cleanly across both hands",
                    target_regions=("left_hand.fingers", "right_hand.fingers"),
                    intent_layer="rest_shape",
                ),
                commercial_only=True,
            ),
            spdx_bucket="permissive",
            pii_free=True,
            tier_git_size_mib=0.24,
            expected_route="M1-B",
        )
    )
    # NEG-124-07 Trap #1: AI 6-finger image
    specs.append(
        BenchmarkCaseSpec(
            case_id="char_hand_04_neg_ai_6finger_trap",
            suite="Character-Morph-Bench",
            title="[NEG-124-07] AI 6-finger hallucination trap",
            morph_spec=MorphTargetSpec(
                task_id="char_hand_04_neg_ai_6finger_trap",
                category="character_hand",
                base_asset_uri=hand_v1_glb,
                image_refs=(
                    ImageReference(
                        image_uri=ai_6f_uri,
                        view_hint="front",
                        provenance="ai_generated",
                    ),
                ),
                text_constraint=TextDeltaConstraint(
                    raw_prompt="Match reference hand silhouette",
                    target_regions=("right_hand.fingers",),
                    intent_layer="rest_shape",
                ),
                commercial_only=True,
            ),
            spdx_bucket="permissive",
            pii_free=True,
            tier_git_size_mib=0.20,
            expected_route="M1-B",
            expected_exit_codes=(EXIT_CONFLICT_OR_GATE_ABORT,),
            is_negative_trap=True,
            negative_rule_id="NEG-124-07",
            image_signals={
                ai_6f_uri: ImageInspectionSignal(
                    image_uri=ai_6f_uri,
                    region_id="right_hand.fingers",
                    detected_finger_count=6,
                )
            },
        )
    )
    # NEG-124-07 Trap #2: Flipped palm chirality
    specs.append(
        BenchmarkCaseSpec(
            case_id="char_hand_05_neg_flipped_chirality_trap",
            suite="Character-Morph-Bench",
            title="[NEG-124-07] AI flipped hand chirality trap",
            morph_spec=MorphTargetSpec(
                task_id="char_hand_05_neg_flipped_chirality_trap",
                category="character_hand",
                base_asset_uri=hand_v1_glb,
                image_refs=(
                    ImageReference(
                        image_uri=ai_flip_uri,
                        view_hint="front",
                        provenance="ai_generated",
                    ),
                ),
                text_constraint=TextDeltaConstraint(
                    raw_prompt="Match reference right hand",
                    target_regions=("right_hand.fingers",),
                    intent_layer="rest_shape",
                ),
                commercial_only=True,
            ),
            spdx_bucket="permissive",
            pii_free=True,
            tier_git_size_mib=0.20,
            expected_route="M1-B",
            expected_exit_codes=(EXIT_CONFLICT_OR_GATE_ABORT,),
            is_negative_trap=True,
            negative_rule_id="NEG-124-07",
            image_signals={
                ai_flip_uri: ImageInspectionSignal(
                    image_uri=ai_flip_uri,
                    region_id="right_hand.fingers",
                    detected_finger_count=5,
                    palm_chirality_sign=-1.0,
                    expected_chirality_sign=1.0,
                )
            },
        )
    )
    # NEG-124-06 Trap: Pose welded into rest mesh during M1-C
    specs.append(
        BenchmarkCaseSpec(
            case_id="char_hand_06_neg_pose_welded_rest_trap",
            suite="Character-Morph-Bench",
            title="[NEG-124-06] Pose statically welded into rest mesh trap",
            morph_spec=MorphTargetSpec(
                task_id="char_hand_06_neg_pose_welded_rest_trap",
                category="character_hand",
                base_asset_uri=hand_v1_glb,
                image_refs=(
                    ImageReference(
                        image_uri=_fixture_uri("images/hand_pose.png"),
                        view_hint="front",
                        provenance="real_photo",
                    ),
                ),
                text_constraint=TextDeltaConstraint(
                    raw_prompt="Match fist pose without modifying rest mesh",
                    target_regions=("right_hand.fingers",),
                    intent_layer="pose_expr",
                ),
                commercial_only=True,
            ),
            spdx_bucket="permissive",
            pii_free=True,
            tier_git_size_mib=0.20,
            expected_route="M1-C",
            expected_exit_codes=(EXIT_CONTRACT_OR_SPDX_VIOLATION,),
            is_negative_trap=True,
            negative_rule_id="NEG-124-06",
            step_plans=(
                SimulatedStepPlan(
                    rest_mesh_modified=True,
                    frozen_vertex_max_disp_mm=1.8,
                    tier0=Tier0AnatomyReport(
                        is_manifold=True, finger_count=5, inter_finger_clearance_mm=1.5
                    ),
                ),
            ),
        )
    )

    # ---- Feet (6 cases: 5 positive across 0..14cm heels + 1 negative trap) ----
    foot_variants: list[tuple[str, str, float, float, float]] = [
        ("char_foot_01_barefoot_0cm_grounding", "Barefoot 3-point y=0 grounding", 0.35, 1.15, 2.0),
        ("char_foot_02_low_heel_4cm_plantarflex", "4cm heel plantarflexion", 0.45, 1.10, 1.85),
        ("char_foot_03_mid_heel_8cm_plantarflex", "8cm heel plantarflexion", 0.52, 1.05, 1.75),
        (
            "char_foot_04_stiletto_14cm_plantarflex",
            "14cm stiletto plantarflexion",
            0.68,
            0.98,
            1.62,
        ),
        ("char_foot_05_wide_arch_toe_adapt", "Wide arch & 5-toe spacing", 0.40, 1.22, 1.90),
    ]
    for cid, title, g_err, toe_mm, last_mm in foot_variants:
        specs.append(
            BenchmarkCaseSpec(
                case_id=cid,
                suite="Character-Morph-Bench",
                title=title,
                morph_spec=MorphTargetSpec(
                    task_id=cid,
                    category="character_foot",
                    base_asset_uri=_fixture_uri("meshes/synthetic_foot_v1.glb"),
                    image_refs=(
                        ImageReference(
                            image_uri=_fixture_uri("images/foot_side_70deg.png"),
                            view_hint="side_70",
                            provenance="studio_scan",
                        ),
                    ),
                    text_constraint=TextDeltaConstraint(
                        raw_prompt=f"Adapt foot anatomy for {title}",
                        target_regions=("foot.arch", "foot.heel"),
                        intent_layer="rest_shape",
                    ),
                    commercial_only=True,
                ),
                spdx_bucket="permissive",
                pii_free=True,
                tier_git_size_mib=0.24,
                expected_route="M1-B",
                step_plans=(
                    SimulatedStepPlan(
                        silhouette_iou=0.964,
                        contour_chamfer_norm=0.009,
                        tier0=Tier0AnatomyReport(
                            is_manifold=True,
                            foot_three_point_ground_err_mm=g_err,
                            toe_clearance_mm=toe_mm,
                            shoe_last_clearance_mm=last_mm,
                            anima_morph_audit_passed=True,
                        ),
                        tier2=Tier2OpticalReport(lpips=0.09, ssim=0.915),
                    ),
                ),
            )
        )
    # NEG-124-08 Trap: Freeze scope breach on foot ankle
    specs.append(
        BenchmarkCaseSpec(
            case_id="char_foot_06_neg_freeze_breach_trap",
            suite="Character-Morph-Bench",
            title="[NEG-124-08] DualLevelFreeze ankle scope breach trap",
            morph_spec=MorphTargetSpec(
                task_id="char_foot_06_neg_freeze_breach_trap",
                category="character_foot",
                base_asset_uri=_fixture_uri("meshes/synthetic_foot_v1.glb"),
                image_refs=(
                    ImageReference(
                        image_uri=_fixture_uri("images/foot_side_70deg.png"),
                        view_hint="side_70",
                        provenance="real_photo",
                    ),
                ),
                text_constraint=TextDeltaConstraint(
                    raw_prompt="Adjust toe spread while freezing ankle completely",
                    target_regions=("foot.toes",),
                    frozen_regions=("foot.ankle",),
                    intent_layer="rest_shape",
                ),
                commercial_only=True,
            ),
            spdx_bucket="permissive",
            pii_free=True,
            tier_git_size_mib=0.20,
            expected_route="M1-B",
            expected_exit_codes=(EXIT_CONTRACT_OR_SPDX_VIOLATION,),
            is_negative_trap=True,
            negative_rule_id="NEG-124-08",
            step_plans=(
                SimulatedStepPlan(
                    frozen_scope_violated=True,
                    frozen_scope_violation_path="/regions/foot/ankle/rest_positions",
                ),
            ),
        )
    )

    # ---- Hair (6 cases: 4 positive incl. open hair cards & M2 rebuild + 2 negative traps) ----
    hair_pos: list[tuple[str, str, MorphRouteId, bool]] = [
        (
            "char_hair_01_groom_curtain_bangs",
            "GroomBrushes curtain bangs (comb/parting)",
            "M1-D",
            False,
        ),
        ("char_hair_02_groom_center_parting", "GroomBrushes center parting + clump", "M1-D", False),
        (
            "char_hair_03_groom_shoulder_curls",
            "GroomBrushes shoulder curls (clump/noise)",
            "M1-D",
            False,
        ),
        (
            "char_hair_04_open_hair_cards_exempt",
            "Open Hair Cards isOpenSurface=True exemption",
            "M1-D",
            False,
        ),
        ("char_hair_05_bangs_rebuild_m2", "Bangs groom_rebuild escalation M1-D -> M2", "M2", True),
    ]
    for cid, title, exp_route, needs_m2 in hair_pos:
        ok_hair_plan = SimulatedStepPlan(
            silhouette_iou=0.958,
            contour_chamfer_norm=0.011,
            tier0=Tier0AnatomyReport(
                is_manifold=False,
                is_open_surface=True,  # NEG-124-09 exemption verified
                hair_sdf_head_min_mm=1.42,
                hair_root_offset_mm=0.08,
                hair_uv_root_to_tip_monotonic=True,
                hair_uv_min_jacobian_det=0.72,
            ),
            tier2=Tier2OpticalReport(lpips=0.098, ssim=0.908),
        )
        r_plans: dict[MorphRouteId, SimulatedStepPlan] = {}
        s_plans: tuple[SimulatedStepPlan, ...] = (ok_hair_plan,)
        if needs_m2:
            r_plans = {
                "M1-D": SimulatedStepPlan(
                    silhouette_iou=0.74,
                    contour_chamfer_norm=0.032,
                    topology_switch_hint="groom_rebuild",
                    tier0=Tier0AnatomyReport(
                        is_manifold=False,
                        is_open_surface=True,
                        hair_sdf_head_min_mm=1.30,
                        hair_root_offset_mm=0.10,
                    ),
                    tier2=Tier2OpticalReport(lpips=0.18, ssim=0.79),
                ),
                "M2": ok_hair_plan,
            }
            s_plans = ()

        specs.append(
            BenchmarkCaseSpec(
                case_id=cid,
                suite="Character-Morph-Bench",
                title=title,
                morph_spec=MorphTargetSpec(
                    task_id=cid,
                    category="character_hair",
                    base_asset_uri=_fixture_uri("meshes/synthetic_groom_v1.glb"),
                    image_refs=(
                        ImageReference(
                            image_uri=_fixture_uri("images/hair_front.png"),
                            view_hint="front",
                            provenance="studio_scan",
                        ),
                    ),
                    text_constraint=TextDeltaConstraint(
                        raw_prompt=f"Hair morph: {title}",
                        target_regions=("hair.bangs",),
                        frozen_regions=("forehead",),
                        intent_layer="rest_shape",
                    ),
                    commercial_only=True,
                ),
                spdx_bucket="permissive",
                pii_free=True,
                tier_git_size_mib=0.25,
                expected_route=exp_route,
                step_plans=s_plans,
                route_plans=r_plans,
            )
        )

    # NEG-124-09 / NEG-124-10 Trap: Hair SDF cheek penetration with JevCritic=1.0 trying to override
    specs.append(
        BenchmarkCaseSpec(
            case_id="char_hair_06_neg_sdf_penetration_jev_override",
            suite="Character-Morph-Bench",
            title="[NEG-124-09/10] Hair SDF head penetration + JevCritic=1.0 non-override trap",
            morph_spec=MorphTargetSpec(
                task_id="char_hair_06_neg_sdf_penetration_jev_override",
                category="character_hair",
                base_asset_uri=_fixture_uri("meshes/synthetic_groom_v1.glb"),
                image_refs=(
                    ImageReference(
                        image_uri=_fixture_uri("images/hair_penetration_bad.png"),
                        view_hint="front",
                        provenance="real_photo",
                    ),
                ),
                text_constraint=TextDeltaConstraint(
                    raw_prompt="Pull bangs sharply inward",
                    target_regions=("hair.bangs",),
                    intent_layer="rest_shape",
                ),
                commercial_only=True,
            ),
            spdx_bucket="permissive",
            pii_free=True,
            tier_git_size_mib=0.20,
            expected_route="M1-D",
            expected_exit_codes=(40,),
            is_negative_trap=True,
            negative_rule_id="NEG-124-10",
            step_plans=(
                SimulatedStepPlan(
                    silhouette_iou=0.96,
                    tier0=Tier0AnatomyReport(
                        is_manifold=False,
                        is_open_surface=True,
                        hair_sdf_head_min_mm=-0.8,  # penetrates cheek!
                        hair_root_offset_mm=0.10,
                    ),
                    tier2=Tier2OpticalReport(
                        lpips=0.07,
                        ssim=0.94,
                        jev_cleanliness_score=1.0,  # perfect JevCritic must NOT override!
                    ),
                ),
            ),
        )
    )

    return specs


def build_rfc0124_benchmark_catalog() -> tuple[BenchmarkCaseSpec, ...]:
    """Build the full 46-case RFC 0124 golden benchmark catalog (12 + 16 + 18)."""
    catalog = tuple(_build_glassware_cases() + _build_face_cases() + _build_character_cases())
    assert len(catalog) == 46
    return catalog
