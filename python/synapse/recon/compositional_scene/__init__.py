# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""RFC 0145 compositional everyday multi-object & articulated scene reconstruction."""

from synapse.recon.compositional_scene.pipeline import (
    MAX_RESIDUAL_DROP_MM,
    MAX_STATIC_PENETRATION_MM,
    ArticulatedMechanismSpec,
    CompositionalObjectSpec,
    CompositionalSceneConfig,
    CompositionalSceneResult,
    HeadlessSettleCheckResult,
    reconstruct_compositional_scene,
    validate_compositional_scene_settled,
)

__all__ = [
    "MAX_RESIDUAL_DROP_MM",
    "MAX_STATIC_PENETRATION_MM",
    "ArticulatedMechanismSpec",
    "CompositionalObjectSpec",
    "CompositionalSceneConfig",
    "CompositionalSceneResult",
    "HeadlessSettleCheckResult",
    "reconstruct_compositional_scene",
    "validate_compositional_scene_settled",
]
