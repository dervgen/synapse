# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""13-probe defect registry for VisualJevCritic and QuadJevCritic."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, cast

from synapse.inspect.schemas import DefectCategory, SuggestedAction, ViewMode

ProbeDomain = Literal["geometry", "topology", "rigging", "texture"]

# -------------------------------------------------------------------
# 13-probe registry (RFC 0105 / RFC 0106 DESIGN-0106-03)
# -------------------------------------------------------------------


@dataclass(frozen=True)
class JevProbeSpec:
    """Declarative specification for a single calibrated binary defect probe."""

    probe_id: DefectCategory
    domain: ProbeDomain
    required_views: tuple[ViewMode, ...]
    prompt: str
    medium_action: SuggestedAction
    default_temperature: float = 1.5


BASE_DEFECT_PROBES: tuple[DefectCategory, ...] = (
    "mesh_crumple",
    "texture_stretch",
    "seam_tearing",
    "floating_debris",
    "anatomical_distortion",
    "plastic_shading",
)

QUAD_EXTRA_PROBES: tuple[DefectCategory, ...] = (
    "quad_pinch_or_bowtie",
    "quad_spiral_loop",
    "quad_joint_pole",
    "quad_semantic_flow_mismatch",
    "rig_joint_collapse_or_candy_wrapper",
    "rig_clipping_self_penetration",
    "uv_checker_distortion_or_mip_bleed",
)

ALL_DEFECT_PROBES: tuple[DefectCategory, ...] = BASE_DEFECT_PROBES + QUAD_EXTRA_PROBES

PROBE_REGISTRY: dict[DefectCategory, JevProbeSpec] = {
    "mesh_crumple": JevProbeSpec(
        probe_id="mesh_crumple",
        domain="geometry",
        required_views=("global_4view_grid", "clay_normal"),
        prompt=(
            "Does this 3D rendered image show mesh crumpling, "
            "folding, or self-intersection artifacts? "
            "Answer Yes or No."
        ),
        medium_action="auto_remesh",
    ),
    "texture_stretch": JevProbeSpec(
        probe_id="texture_stretch",
        domain="texture",
        required_views=("global_4view_grid", "uv_checker_render"),
        prompt=(
            "Does this 3D rendered image show texture "
            "stretching, distortion, or UV mapping artifacts? "
            "Answer Yes or No."
        ),
        medium_action="auto_inpaint_texture",
    ),
    "seam_tearing": JevProbeSpec(
        probe_id="seam_tearing",
        domain="texture",
        required_views=("global_4view_grid", "uv_checker_render"),
        prompt=(
            "Does this 3D rendered image show visible seam "
            "tearing or edge discontinuity artifacts? "
            "Answer Yes or No."
        ),
        medium_action="auto_inpaint_texture",
    ),
    "floating_debris": JevProbeSpec(
        probe_id="floating_debris",
        domain="geometry",
        required_views=("global_4view_grid", "clay_normal"),
        prompt=(
            "Does this 3D rendered image show floating debris, "
            "disconnected mesh fragments, or stray vertices? "
            "Answer Yes or No."
        ),
        medium_action="auto_remesh",
    ),
    "anatomical_distortion": JevProbeSpec(
        probe_id="anatomical_distortion",
        domain="geometry",
        required_views=("ref_rgb", "global_4view_grid", "clay_normal"),
        prompt=(
            "Does this 3D rendered image show anatomical "
            "distortion such as abnormal proportions, "
            "missing limbs, or impossible joint angles? "
            "Answer Yes or No."
        ),
        medium_action="manual_hitl",
    ),
    "plastic_shading": JevProbeSpec(
        probe_id="plastic_shading",
        domain="texture",
        required_views=("ref_rgb", "global_4view_grid"),
        prompt=(
            "Does this 3D rendered image show unrealistic "
            "plastic-like shading or overly smooth specular "
            "highlights? Answer Yes or No."
        ),
        medium_action="auto_inpaint_texture",
    ),
    "quad_pinch_or_bowtie": JevProbeSpec(
        probe_id="quad_pinch_or_bowtie",
        domain="topology",
        required_views=("wireframe_overlay", "zebra_subd1"),
        prompt=(
            "Inspect the quad wireframe and subdivision zebra stripes. "
            "Is there a quad pinch, high-valence star crease, or bowtie self-fold? "
            "Answer Yes or No."
        ),
        medium_action="mesh_edit_quad_flow",
    ),
    "quad_spiral_loop": JevProbeSpec(
        probe_id="quad_spiral_loop",
        domain="topology",
        required_views=("wireframe_overlay",),
        prompt=(
            "Inspect the wireframe edge loops around limbs and cylinders. "
            "Is there a quad spiral loop that fails to close into a ring? "
            "Answer Yes or No."
        ),
        medium_action="mesh_edit_quad_flow",
    ),
    "quad_joint_pole": JevProbeSpec(
        probe_id="quad_joint_pole",
        domain="topology",
        required_views=("wireframe_overlay", "clay_normal"),
        prompt=(
            "Inspect the deformation joint bands in the wireframe overlay. "
            "Is there a singular quad joint pole placed on an active bending zone? "
            "Answer Yes or No."
        ),
        medium_action="mesh_edit_quad_flow",
    ),
    "quad_semantic_flow_mismatch": JevProbeSpec(
        probe_id="quad_semantic_flow_mismatch",
        domain="topology",
        required_views=("wireframe_overlay", "clay_normal"),
        prompt=(
            "Inspect the overall wireframe topology against surface silhouettes and creases. "
            "Is there a quad semantic flow mismatch ignoring major anatomical or hard-surface edges? "
            "Answer Yes or No."
        ),
        medium_action="mesh_edit_quad_flow",
    ),
    "rig_joint_collapse_or_candy_wrapper": JevProbeSpec(
        probe_id="rig_joint_collapse_or_candy_wrapper",
        domain="rigging",
        required_views=("stress_pose_grid", "clay_normal"),
        prompt=(
            "Inspect the bent stress-pose renders of the skinned character. "
            "Is there a rig joint collapse or candy wrapper twisting artifact at a joint? "
            "Answer Yes or No."
        ),
        medium_action="adjust_rig_weights",
    ),
    "rig_clipping_self_penetration": JevProbeSpec(
        probe_id="rig_clipping_self_penetration",
        domain="rigging",
        required_views=("stress_pose_grid",),
        prompt=(
            "Inspect the posed renders for limb or garment contact. "
            "Is there rig clipping self penetration where geometry passes through itself? "
            "Answer Yes or No."
        ),
        medium_action="adjust_rig_weights",
    ),
    "uv_checker_distortion_or_mip_bleed": JevProbeSpec(
        probe_id="uv_checker_distortion_or_mip_bleed",
        domain="texture",
        required_views=("uv_checker_render", "global_4view_grid"),
        prompt=(
            "Inspect the UV checker render and highlighted seams. "
            "Is there severe uv checker distortion or mip bleed across seam boundaries? "
            "Answer Yes or No."
        ),
        medium_action="re_cut_uv_seam",
    ),
}

_PROBE_REGISTRY_BY_STR: Mapping[str, JevProbeSpec] = cast(
    Mapping[str, JevProbeSpec], PROBE_REGISTRY
)

_DEFECT_CATEGORIES: list[DefectCategory] = list(BASE_DEFECT_PROBES)
