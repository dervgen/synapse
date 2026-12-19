# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Isolated namespace for legacy CG <-> Video interop stack & experimental stage gates (PLAN-0239 PR-239-02).

Isolates legacy video generation/compositing/refinement stages under ``synapse.video_legacy``
while preserving ``ClosureType`` wire routability (``X239-06``). When ``SYNAPSE_DISABLE_VIDEO_LEGACY=1``
or ``params["disable_video_legacy"] = True`` is active, legacy video stages deterministically
fail closed with ``ExitCode.NOT_IMPLEMENTED`` (exit code ``50``).

Also provides honest ``experimental`` production gating for weightless heuristic stages
(``SYN-RFC-0077`` / ``SYN-RFC-0079..0083``) so strict production runs fail closed with exit ``50``
unless ``allow_experimental=True`` is explicitly passed.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from synapse.errors import NotImplementedStageError

__all__ = [
    "EXPERIMENTAL_HEURISTIC_STAGES",
    "LEGACY_VIDEO_CLOSURE_TYPES",
    "LEGACY_VIDEO_ENTRYPOINTS",
    "LEGACY_VIDEO_STAGES",
    "assert_experimental_stage_allowed",
    "assert_video_legacy_enabled",
    "is_strict_production_mode",
    "is_video_legacy_enabled",
]

LEGACY_VIDEO_STAGES: frozenset[str] = frozenset(
    {
        "neural_video_generate",
        "surgical_composite",
        "anatomical_refine",
    }
)

LEGACY_VIDEO_ENTRYPOINTS: frozenset[str] = LEGACY_VIDEO_STAGES | frozenset(
    {
        "bench_video",
        "bench_run",
        "video_closed_loop",
        "video_to_asset_orchestration",
    }
)

LEGACY_VIDEO_CLOSURE_TYPES: frozenset[str] = frozenset(
    {
        "neural_video_generation",
        "surgical_compositing",
        "anatomical_refinement",
    }
)

EXPERIMENTAL_HEURISTIC_STAGES: frozenset[str] = frozenset(
    {
        "blueprint_grow_part",
        "blueprint_assemble",
        "skin_detail_bake",
        "extremity_skin_bake",
        "muscle_detail_recon",
        "oral_auricular_micro_groom",
        "physio_av_gravity_dermal",
    }
)


def __getattr__(name: str) -> Any:
    if name == "adapters":
        import synapse.adapters as _adapters

        return _adapters
    if name == "composite":
        import synapse.composite as _composite

        return _composite
    if name == "refine":
        import synapse.refine as _refine

        return _refine
    raise AttributeError(f"module 'synapse.video_legacy' has no attribute {name!r}")


def is_video_legacy_enabled(params: Mapping[str, Any] | None = None) -> bool:
    """Return False when legacy CG<->video stages are explicitly disabled."""
    if params is not None and bool(params.get("disable_video_legacy", False)):
        return False
    return os.environ.get("SYNAPSE_DISABLE_VIDEO_LEGACY", "").strip() != "1"


def assert_video_legacy_enabled(
    stage: str,
    params: Mapping[str, Any] | None = None,
) -> None:
    """Fail closed with Exit 50 if a legacy video stage is invoked while disabled (X239-06)."""
    if stage in LEGACY_VIDEO_ENTRYPOINTS and not is_video_legacy_enabled(params):
        raise NotImplementedStageError(
            f"Legacy video stage '{stage}' is isolated under synapse.video_legacy and disabled "
            "in pure 3D asset production mode (exit_code=50).",
            agent_fix_hint=(
                "Unset SYNAPSE_DISABLE_VIDEO_LEGACY / params['disable_video_legacy'], or use "
                "the v9.0 AI 3D asset pipeline stages."
            ),
            details={"stage": stage, "namespace": "synapse.video_legacy"},
        )


def is_strict_production_mode(params: Mapping[str, Any] | None = None) -> bool:
    """Return True when strict production mode blocks weightless experimental heuristics."""
    if params is not None and bool(params.get("strict_production", False)):
        return True
    return os.environ.get("SYNAPSE_STRICT_PRODUCTION", "").strip() == "1"


def assert_experimental_stage_allowed(
    stage: str,
    params: Mapping[str, Any] | None = None,
) -> None:
    """Fail closed with Exit 50 when an experimental heuristic stage runs under strict production."""
    if stage not in EXPERIMENTAL_HEURISTIC_STAGES:
        return
    if not is_strict_production_mode(params):
        return
    allow_exp = (
        params is not None and bool(params.get("allow_experimental", False))
    ) or os.environ.get("SYNAPSE_ALLOW_EXPERIMENTAL", "").strip() == "1"
    if not allow_exp:
        raise NotImplementedStageError(
            f"Stage '{stage}' uses weightless experimental heuristics (tier='experimental') "
            "and is blocked in strict production mode (NEG-239-02, exit_code=50).",
            agent_fix_hint=(
                "Pass params['allow_experimental']=True (or SYNAPSE_ALLOW_EXPERIMENTAL=1) "
                "for experimental evaluation, or use production-ready 3D asset stages."
            ),
            details={"stage": stage, "runtime_tier": "experimental"},
        )
