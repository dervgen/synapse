# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Thin compatibility bridge to geometry and material processing backends.

.. deprecated:: 8.0
   New callers should import :class:`VgBackend` / :class:`MockVgBackend` from
   :mod:`synapse.bridge.backend` and production 3D reconstruction operators
   directly from :mod:`synapse.recon.backend`. This module remains as a thin
   Tier-0 registry shim for backward compatibility.
"""

from __future__ import annotations

import os
from collections.abc import Callable

from synapse.bridge.backend import MockVgBackend, VgBackend
from synapse.errors import ContractValidationError
from synapse.fgpp.schema import (
    MIN_CHARACTER_WHITEBOX_VERTICES,
    validate_whitebox_coarseness_floor,
)

# Tier-0 Registry: Tier 2 (synapse.recon) registers its concrete implementation
# to prevent upward architectural imports from Tier 0 to Tier 2.
_RECON_BACKEND_CLS: type[VgBackend] | None = None
_RECON_BACKEND_FACTORY: Callable[..., VgBackend] | None = None


def register_recon_backend(
    cls: type[VgBackend],
    factory: Callable[..., VgBackend] | None = None,
) -> None:
    """Register the production 3D reconstruction backend from Tier 2."""
    global _RECON_BACKEND_CLS, _RECON_BACKEND_FACTORY
    _RECON_BACKEND_CLS = cls
    _RECON_BACKEND_FACTORY = factory or cls


def get_recon_backend(mock: bool = False) -> VgBackend:
    """Obtain the registered reconstruction backend instance."""
    if mock:
        return MockVgBackend()
    if _RECON_BACKEND_FACTORY is not None:
        try:
            return _RECON_BACKEND_FACTORY(mock=mock)
        except TypeError:
            return _RECON_BACKEND_FACTORY()
    from synapse.errors import BackendUnavailableError

    raise BackendUnavailableError(
        "No production 3D reconstruction backend registered. Import 'synapse.recon' or enable mock mode.",
        agent_fix_hint="Import synapse.recon or pass mock=True to use MockVgBackend.",
    )


__all__ = [
    "MockVgBackend",
    "SynapseReconBackend",  # noqa: F822  # lazy via __getattr__
    "VgBackend",
    "enforce_distillation_geometry_gate",
    "get_recon_backend",
    "get_vg_backend",
    "register_recon_backend",
]


def __getattr__(name: str) -> object:
    """Resolve registered Tier-2 backend symbols dynamically."""
    if name == "SynapseReconBackend":
        if _RECON_BACKEND_CLS is not None:
            return _RECON_BACKEND_CLS
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}. "
            "SynapseReconBackend is registered by 'synapse.recon'. "
            "Import 'synapse.recon' directly."
        )
    if name == "get_recon_backend":
        return get_recon_backend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_vg_backend(mock: bool = False, fallback_to_recon: bool = True) -> VgBackend:
    """Obtain a :class:`VgBackend` instance.

    Synapse is self-contained with native C++20 geometry operators and
    the :class:`SynapseReconBackend`. External ``vg-core`` is deprecated and
    removed.

    Args:
        mock: If ``True`` (or env var ``SYNAPSE_VG_MOCK=1``), return a
            :class:`MockVgBackend`.
        fallback_to_recon: Maintained for backward compatibility. Always
            delegates to :class:`SynapseReconBackend`.

    Returns:
        A ready-to-use backend instance.
    """
    if mock or os.environ.get("SYNAPSE_VG_MOCK", "") == "1":
        return MockVgBackend()

    if _RECON_BACKEND_FACTORY is not None:
        return _RECON_BACKEND_FACTORY()

    from synapse.errors import BackendUnavailableError

    raise BackendUnavailableError(
        "No production 3D reconstruction backend registered. Import 'synapse.recon' or enable mock mode.",
        agent_fix_hint="Import synapse.recon or pass mock=True to use MockVgBackend.",
    )


# -----------------------------------------------------------------------
# Track-B whitebox anti-paradox gate (RFC 0044 §4.1 & §4.4)
# -----------------------------------------------------------------------


_VALID_DISTILLATION_TRACKS: frozenset[str] = frozenset(
    {
        "track_a",
        "track_a_caelum",
        "track_a_pathtracer",
        "track_b_whitebox",
        "track_c_gen3d",
    }
)


def enforce_distillation_geometry_gate(
    track: str,
    has_gen3d_highpoly: bool,
    vertex_count: int,
    has_articulated_limbs: bool,
    is_character: bool,
) -> None:
    """Enforce the Track-B whitebox anti-paradox geometry gate.

    Track-B coarse whitebox proxies **must** pass through a generative
    3D reconstruction step (TRELLIS / Hunyuan3D) before AI-video texture
    back-projection is permitted.  Character proxies additionally must
    satisfy the whitebox coarseness floor (≥1500 vertices, articulated
    limbs).

    Args:
        track: Pipeline track identifier (must be a member of
            ``_VALID_DISTILLATION_TRACKS``).
        has_gen3d_highpoly: Whether the asset has been through
            generative 3D high-poly reconstruction.
        vertex_count: Mesh vertex count.
        has_articulated_limbs: Whether the mesh has articulated joints.
        is_character: Whether this is a character asset.

    Raises:
        ContractValidationError: If the track is unrecognized or gate fails (exit_code=10).
    """
    if track not in _VALID_DISTILLATION_TRACKS:
        raise ContractValidationError(
            f"Unrecognized distillation track '{track}'. Allowed values: "
            f"{sorted(_VALID_DISTILLATION_TRACKS)}",
            agent_fix_hint=(
                "Pass a canonical track identifier ('track_a', 'track_a_caelum', "
                "'track_b_whitebox', or 'track_c_gen3d')."
            ),
        )

    if track != "track_b_whitebox":
        return  # Verified Track-A / Track-C pipelines are unconstrained

    if not has_gen3d_highpoly:
        raise ContractValidationError(
            "Track-B whitebox proxy must pass generative 3D "
            "reconstruction before texture back-projection",
            agent_fix_hint=(
                "Run foundary TRELLIS/Hunyuan3D reconstruction and "
                "quad_remesh before texture back-projection."
            ),
        )

    if is_character and not validate_whitebox_coarseness_floor(
        vertex_count, has_articulated_limbs, is_character
    ):
        raise ContractValidationError(
            f"Track-B character whitebox proxy failed coarseness floor: "
            f"vertex_count={vertex_count} "
            f"(min={MIN_CHARACTER_WHITEBOX_VERTICES}), "
            f"articulated_limbs={has_articulated_limbs}",
            agent_fix_hint=(
                "Run foundary TRELLIS/Hunyuan3D reconstruction and "
                "quad_remesh before texture back-projection."
            ),
        )
