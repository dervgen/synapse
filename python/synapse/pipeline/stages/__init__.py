"""Pipeline stage adapters for training, RSI, 3D inspection, reconstruction,
and anatomical refinement.

Consolidates ``@register_stage`` wiring inside ``synapse.pipeline.stages``
so domain modules (``synapse.training``, ``synapse.rsi``, ``synapse.inspect``,
``synapse.recon``, ``synapse.refine``) remain pure, side-effect-free libraries
that never import ``synapse.pipeline``.

Topic 04/08 physical isolation (PR-M105-04):
- Eagerly imports ONLY Topic 04 production stage modules (``blueprint``, ``core``,
  ``human_detail``, ``inspect``, ``recon``, ``refine``, ``workflow``).
- Registers the 9 Topic 08 offline training/RL/RSI stages via statically typed
  lazy loader callables and exposes their ``handle_*`` symbols through PEP 562
  ``__getattr__`` so cold imports and Topic 04 worker runs load **0**
  ``synapse.{training,rl,rsi}`` modules.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from synapse.pipeline.registry import register_lazy_stage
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
from synapse.pipeline.stages.workflow import (
    handle_couture_synth,
    handle_morph_run,
    handle_reverse_extract,
    handle_scene_layer_nb3_edit,
    handle_terrain_generate,
    handle_video_to_asset,
)


def _load_lora_preencode() -> Callable[..., dict[str, Any]]:
    from synapse.pipeline.stages.training import handle_lora_preencode

    return handle_lora_preencode


def _load_lora_train() -> Callable[..., dict[str, Any]]:
    from synapse.pipeline.stages.training import handle_lora_train

    return handle_lora_train


def _load_lora_package() -> Callable[..., dict[str, Any]]:
    from synapse.pipeline.stages.training import handle_lora_package

    return handle_lora_package


def _load_rl_reward_eval() -> Callable[..., dict[str, Any]]:
    from synapse.pipeline.stages.rl import handle_rl_reward_eval

    return handle_rl_reward_eval


def _load_rl_pair_mine() -> Callable[..., dict[str, Any]]:
    from synapse.pipeline.stages.rl import handle_rl_pair_mine

    return handle_rl_pair_mine


def _load_rl_local_dpo_construct() -> Callable[..., dict[str, Any]]:
    from synapse.pipeline.stages.rl import handle_rl_local_dpo_construct

    return handle_rl_local_dpo_construct


def _load_rl_flow_grpo_train() -> Callable[..., dict[str, Any]]:
    from synapse.pipeline.stages.rl import handle_rl_flow_grpo_train

    return handle_rl_flow_grpo_train


def _load_rsi_dual_verify() -> Callable[..., dict[str, Any]]:
    from synapse.pipeline.stages.rsi import handle_rsi_dual_verify

    return handle_rsi_dual_verify


def _load_rsi_quadforge_round() -> Callable[..., dict[str, Any]]:
    from synapse.pipeline.stages.rsi import handle_rsi_quadforge_round

    return handle_rsi_quadforge_round


_TOPIC08_LOADERS: dict[str, Callable[[], Callable[..., dict[str, Any]]]] = {
    "handle_lora_preencode": _load_lora_preencode,
    "handle_lora_train": _load_lora_train,
    "handle_lora_package": _load_lora_package,
    "handle_rl_reward_eval": _load_rl_reward_eval,
    "handle_rl_pair_mine": _load_rl_pair_mine,
    "handle_rl_local_dpo_construct": _load_rl_local_dpo_construct,
    "handle_rl_flow_grpo_train": _load_rl_flow_grpo_train,
    "handle_rsi_dual_verify": _load_rsi_dual_verify,
    "handle_rsi_quadforge_round": _load_rsi_quadforge_round,
}

for _attr_name, _loader_fn in _TOPIC08_LOADERS.items():
    register_lazy_stage(_attr_name.removeprefix("handle_"), _loader_fn)


def __getattr__(name: str) -> Any:
    loader = _TOPIC08_LOADERS.get(name)
    if loader is not None:
        val = loader()
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(__all__))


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
    "handle_reverse_extract",
    "handle_rl_flow_grpo_train",
    "handle_rl_local_dpo_construct",
    "handle_rl_pair_mine",
    "handle_rl_reward_eval",
    "handle_rsi_dual_verify",
    "handle_rsi_quadforge_round",
    "handle_scene_layer_nb3_edit",
    "handle_skin_detail_bake",
    "handle_style_extract_and_map",
    "handle_surgical_composite",
    "handle_terrain_generate",
    "handle_text_to_motion",
    "handle_video_to_3d_invert",
    "handle_video_to_asset",
    "handle_wgp_geo_compile",
    "handle_wgp_geo_decompose",
]
