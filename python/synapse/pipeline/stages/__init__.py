"""Pipeline stage adapters for training, RSI, 3D inspection, reconstruction,
and anatomical refinement.

Consolidates ``@register_stage`` wiring inside ``synapse.pipeline.stages``
so domain modules (``synapse.training``, ``synapse.rsi``, ``synapse.inspect``,
``synapse.recon``, ``synapse.refine``) remain pure, side-effect-free libraries
that never import ``synapse.pipeline``.
"""

from __future__ import annotations

from synapse.pipeline.stages.blueprint import (
    handle_blueprint_assemble,
    handle_blueprint_grow_part,
    handle_extremity_skin_bake,
    handle_skin_detail_bake,
    handle_wgp_geo_compile,
    handle_wgp_geo_decompose,
)
from synapse.pipeline.stages.core import (
    handle_fgpp_validate,
    handle_neural_video_generate,
    handle_style_extract_and_map,
    handle_surgical_composite,
)
from synapse.pipeline.stages.human_detail import (
    handle_muscle_detail_recon,
    handle_oral_auricular_micro_groom,
    handle_physio_av_gravity_dermal,
)
from synapse.pipeline.stages.inspect import (
    handle_asset_inspect_3d,
    handle_inspect_export_rl,
    handle_inspect_refine,
)
from synapse.pipeline.stages.recon import (
    handle_composable_human_export,
    handle_delight_albedo,
    handle_domain_recon_bench,
    handle_domain_recon_run,
    handle_face_texture_recon,
    handle_inverse_render_loop,
    handle_judge_solver_hybrid,
    handle_kinematic_distill,
    handle_recon_bench_eval,
    handle_text_to_motion,
    handle_video_to_3d_invert,
)
from synapse.pipeline.stages.refine import handle_anatomical_refine
from synapse.pipeline.stages.rl import (
    handle_rl_flow_grpo_train,
    handle_rl_local_dpo_construct,
    handle_rl_pair_mine,
    handle_rl_reward_eval,
)
from synapse.pipeline.stages.rsi import (
    handle_rsi_dual_verify,
    handle_rsi_quadforge_round,
)
from synapse.pipeline.stages.training import (
    handle_lora_package,
    handle_lora_preencode,
    handle_lora_train,
)
from synapse.pipeline.stages.workflow import (
    handle_couture_synth,
    handle_morph_run,
    handle_video_to_asset,
)

__all__ = [
    "handle_anatomical_refine",
    "handle_asset_inspect_3d",
    "handle_blueprint_assemble",
    "handle_blueprint_grow_part",
    "handle_composable_human_export",
    "handle_couture_synth",
    "handle_delight_albedo",
    "handle_domain_recon_bench",
    "handle_domain_recon_run",
    "handle_extremity_skin_bake",
    "handle_face_texture_recon",
    "handle_fgpp_validate",
    "handle_inspect_export_rl",
    "handle_inspect_refine",
    "handle_inverse_render_loop",
    "handle_judge_solver_hybrid",
    "handle_kinematic_distill",
    "handle_lora_package",
    "handle_lora_preencode",
    "handle_lora_train",
    "handle_morph_run",
    "handle_muscle_detail_recon",
    "handle_neural_video_generate",
    "handle_oral_auricular_micro_groom",
    "handle_physio_av_gravity_dermal",
    "handle_recon_bench_eval",
    "handle_rl_flow_grpo_train",
    "handle_rl_local_dpo_construct",
    "handle_rl_pair_mine",
    "handle_rl_reward_eval",
    "handle_rsi_dual_verify",
    "handle_rsi_quadforge_round",
    "handle_skin_detail_bake",
    "handle_style_extract_and_map",
    "handle_surgical_composite",
    "handle_text_to_motion",
    "handle_video_to_3d_invert",
    "handle_video_to_asset",
    "handle_wgp_geo_compile",
    "handle_wgp_geo_decompose",
]
