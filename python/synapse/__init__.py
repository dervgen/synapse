"""Synapse --- AI-Native 3D Asset Construction Algorithm Core (Layer 2.5, v9.2).

Unifies AI-driven 3D reconstruction, motion capture, LLM/VLM WGP-Geo direct modeling,
and visual QA/Best-of-N selection with lower-layer classical C++20 kernels
(``@aether//geo``, ``@aether//animation``, ``fulgur``, ``wgp``).

Submodules:
    recon         AI 3D reconstruction, multi-part assembly, WGP-Geo direct modeling & face PBR
    mocap         3D motion capture extraction, HY-Motion 1.0 & zero-slip IK
    couture       Multi-part garment & wearable OpenPBR synthesis
    pipeline      4 canonical AI-3D hybrid pipelines (A/B/C/D1) & JobBundle worker
    inspect       3D asset inspection, Visual-JEV defect critique & pose alignment
    bridge        Thin cross-repo bridges to @aether, fulgur, wgp & foundary
    metrics       3D geometric, perceptual (DINOv2/LPIPS/CLIP) & physics quality metrics
    bench         ReconBench-v1, FaceTexBench-v2, MotionBench-v1.1, WGP-Calib-v1
    physics       Analytical Y-up ZMP, Humanoid-53 skeleton recovery & optional MuJoCo evaluation
    rl            Composite rewards, self-paced curriculum & Flow-GRPO closed-loop RL
    rsi           Recursive Self-Improvement flywheel
    training      LoRA training pipeline & offline/external corpus ingestion
    fgpp          FGPP (Feature Guidance Package Protocol) SDK
    style         ACEScg style extraction, bounded C1 soft-knee tonemap & color alignment
    render_core   Tier-0 shared rendering primitives & provenance firewall
    video_legacy  Isolated legacy neural video adapters/compositing namespace
    cli           Stateless single-shot CLI entry points
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

__version__ = "9.2.2"

# ---------------------------------------------------------------------------
# PEP 562 lazy loading — all subpackages are imported on first access only.
# ---------------------------------------------------------------------------

_SUBMODULES = frozenset(
    {
        "adapters",
        "audio_physio",
        "bench",
        "bridge",
        "cli",
        "composite",
        "couture",
        "errors",
        "fgpp",
        "inspect",
        "io",
        "metrics",
        "mocap",
        "models",
        "morph",
        "observability",
        "orchestration",
        "physics",
        "pipeline",
        "recon",
        "refine",
        "render_core",
        "reverse",
        "rl",
        "rsi",
        "style",
        "telemetry",
        "terrain",
        "training",
        "video_legacy",
        "viewer",
    }
)

if TYPE_CHECKING:  # pragma: no cover — static analysis only
    from synapse import (
        adapters,
        audio_physio,
        bench,
        bridge,
        cli,
        composite,
        couture,
        errors,
        fgpp,
        inspect,
        io,
        metrics,
        mocap,
        models,
        morph,
        observability,
        orchestration,
        physics,
        pipeline,
        recon,
        refine,
        render_core,
        reverse,
        rl,
        rsi,
        style,
        telemetry,
        terrain,
        training,
        video_legacy,
        viewer,
    )


def __getattr__(name: str) -> object:
    if name in _SUBMODULES:
        return importlib.import_module(f"synapse.{name}")
    raise AttributeError(f"module 'synapse' has no attribute {name!r}")


def __dir__() -> list[str]:
    return [*sorted(_SUBMODULES), "__version__"]


__all__ = [
    "__version__",
    "adapters",
    "audio_physio",
    "bench",
    "bridge",
    "cli",
    "composite",
    "couture",
    "errors",
    "fgpp",
    "inspect",
    "io",
    "metrics",
    "mocap",
    "models",
    "morph",
    "observability",
    "orchestration",
    "physics",
    "pipeline",
    "recon",
    "refine",
    "render_core",
    "reverse",
    "rl",
    "rsi",
    "style",
    "telemetry",
    "terrain",
    "training",
    "video_legacy",
    "viewer",
]
