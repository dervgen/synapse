"""RFC 0101 / PLAN-0142 PR-142-13: Fauna anatomy topology priors & open-surface guard.

Delegates to compiled C++20 ``aether_geo`` functions
(``build_fauna_topology_guide``, ``fauna_archetype_requires_open_surface``)
when available, and falls back to a deterministic JSON-spec metadata builder
matching ``aether/geo/src/fauna_topology_priors.cc`` 1:1 when an older
``aether_geo`` wheel is installed.

Strict R-PY-01 / NEG-0100-07 / NEG-0142-08 compliance:
- Zero imperative Python loops (no ``for`` / ``while`` statements).
- Zero per-vertex / per-face mesh iteration.
- Zero GPL dependencies.
- Enforces ``kOpenSurfaceAllowed`` (``open_surface_allowed=True`` /
  ``seal_boundary_holes=False``) for thin-sheet fauna archetypes so feathers,
  wings, and fins are never erroneously sealed into solid watertight blobs.
"""

from __future__ import annotations

import math
from typing import Any

from synapse.bridge.aether_bridge import get_aether_geo

CANONICAL_FAUNA_ARCHETYPES: tuple[str, ...] = (
    "piscean",
    "theropod",
    "quadruped_carnivore",
    "quadruped_gravigrade",
    "avian_winged",
    "arthropod_segmented",
)

# Canonical clades whose anatomy contains thin-sheet open-surface fins/feathers/wings.
# Matches aether/geo/src/fauna_topology_priors.cc (`kPiscean` | `kAvianWinged`).
_CANONICAL_OPEN_SURFACE_ARCHETYPES: frozenset[str] = frozenset(
    {
        "piscean",
        "avian_winged",
    }
)

# Alias mapping (asset-forge PR-142-11 templates + thin-sheet anatomy hints -> canonical clade).
_FAUNA_ARCHETYPE_ALIASES: dict[str, str] = {
    # Canonical 6
    "piscean": "piscean",
    "theropod": "theropod",
    "quadruped_carnivore": "quadruped_carnivore",
    "quadruped_gravigrade": "quadruped_gravigrade",
    "avian_winged": "avian_winged",
    "arthropod_segmented": "arthropod_segmented",
    # asset-forge rig template names & anatomical aliases
    "piscean_24": "piscean",
    "fish": "piscean",
    "fin": "piscean",
    "marine_fish": "piscean",
    "shark": "piscean",
    "theropod_38": "theropod",
    "dinosaur": "theropod",
    "tyrannosaur": "theropod",
    "raptor": "theropod",
    "quadruped": "quadruped_carnivore",
    "quadruped_carnivore_42": "quadruped_carnivore",
    "carnivore": "quadruped_carnivore",
    "ungulate": "quadruped_carnivore",
    "gravigrade": "quadruped_gravigrade",
    "quadruped_gravigrade_48": "quadruped_gravigrade",
    "mammoth": "quadruped_gravigrade",
    "triceratops": "quadruped_gravigrade",
    "elephant": "quadruped_gravigrade",
    "avian": "avian_winged",
    "avian_winged_44": "avian_winged",
    "bird": "avian_winged",
    "pterosaur": "avian_winged",
    "feather": "avian_winged",
    "wing_membrane": "avian_winged",
    "wing": "avian_winged",
    "winged": "avian_winged",
    "insect_winged": "avian_winged",
    "arthropod": "arthropod_segmented",
    "trilobite": "arthropod_segmented",
    "centipede": "arthropod_segmented",
    "scorpion": "arthropod_segmented",
    "insect": "arthropod_segmented",
}

_FORBIDDEN_OPEN_SURFACE_POLICIES: frozenset[str] = frozenset(
    {
        "strict",
        "watertight",
        "kstrict",
        "force_watertight",
    }
)

_FORBIDDEN_OPEN_SURFACE_PRESETS: frozenset[str] = frozenset(
    {
        "print_watertight",
    }
)


class OpenSurfaceSealingViolationError(ValueError):
    """Raised when watertight hole-sealing is forced on a thin-sheet fauna archetype (NEG-0142-08)."""

    error_code: str = "ERR_OPEN_SURFACE_SEALING_FORBIDDEN"


def canonicalize_fauna_archetype(archetype: str) -> str:
    """Normalize a fauna archetype or anatomy alias into one of the 6 canonical RFC 0101 clades."""
    if not isinstance(archetype, str) or not archetype.strip():
        raise ValueError(
            "Invalid fauna_archetype: expected non-empty string; "
            f"canonical clades: {list(CANONICAL_FAUNA_ARCHETYPES)}"
        )
    token = archetype.strip().lower().replace("-", "_").replace(" ", "_")
    canonical = _FAUNA_ARCHETYPE_ALIASES.get(token)
    if canonical is None:
        raise ValueError(
            f"Unknown fauna_archetype {archetype!r}; "
            f"expected one of {list(CANONICAL_FAUNA_ARCHETYPES)}"
        )
    return canonical


def resolve_fauna_open_surface_policy(
    archetype: str,
    *,
    backend: Any | None = None,
) -> dict[str, Any]:
    """Resolve ``kOpenSurfaceAllowed`` thin-sheet policy for a fauna archetype.

    Delegates to ``aether_geo.fauna_archetype_requires_open_surface`` when
    present; falls back to the 1:1 canonical clade table otherwise.
    """
    canonical = canonicalize_fauna_archetype(archetype)
    geo = backend if backend is not None else get_aether_geo()
    native_fn = (
        getattr(geo, "fauna_archetype_requires_open_surface", None) if geo is not None else None
    )
    if callable(native_fn):
        requires_open = bool(native_fn(canonical))
        policy_backend = "aether_geo_cpp20"
    else:
        requires_open = canonical in _CANONICAL_OPEN_SURFACE_ARCHETYPES
        policy_backend = "spec_fallback"

    return {
        "archetype": canonical,
        "requested_archetype": archetype,
        "requires_open_surface": requires_open,
        "topology_policy": "open_surface_allowed" if requires_open else "strict",
        "cpp_topology_policy": "kOpenSurfaceAllowed" if requires_open else "kStrict",
        "open_surface_allowed": requires_open,
        "allow_open_surface": requires_open,
        "seal_boundary_holes": not requires_open,
        "forbid_watertight_sealing": requires_open,
        "policy_backend": policy_backend,
    }


def guard_fauna_open_surface_policy(
    archetype: str,
    *,
    policy: str | None = None,
    preset: str | None = None,
    repair_for_print: bool = False,
    seal_boundary_holes: bool | None = None,
    backend: Any | None = None,
) -> dict[str, Any]:
    """Enforce NEG-0142-08 / NEG-0100-03 thin-sheet protection against forced watertight sealing.

    Raises :class:`OpenSurfaceSealingViolationError` if a caller attempts to force
    watertight closing or boundary hole-filling on an open-surface fauna archetype
    (e.g., ``avian_winged``, ``piscean``, ``feather``, ``fin``, ``wing_membrane``).
    """
    resolved = resolve_fauna_open_surface_policy(archetype, backend=backend)
    if not resolved["requires_open_surface"]:
        return resolved

    norm_policy = policy.strip().lower() if isinstance(policy, str) and policy.strip() else None
    norm_preset = preset.strip().lower() if isinstance(preset, str) and preset.strip() else None

    if norm_policy in _FORBIDDEN_OPEN_SURFACE_POLICIES:
        raise OpenSurfaceSealingViolationError(
            f"{OpenSurfaceSealingViolationError.error_code}: NEG-0142-08 / NEG-0100-03 violation — "
            f"cannot apply watertight policy={policy!r} to open-surface fauna archetype "
            f"{archetype!r} (canonical={resolved['archetype']!r}); kOpenSurfaceAllowed is mandatory."
        )
    if norm_preset in _FORBIDDEN_OPEN_SURFACE_PRESETS:
        raise OpenSurfaceSealingViolationError(
            f"{OpenSurfaceSealingViolationError.error_code}: NEG-0142-08 / NEG-0100-03 violation — "
            f"cannot apply watertight preset={preset!r} to open-surface fauna archetype "
            f"{archetype!r} (canonical={resolved['archetype']!r}); kOpenSurfaceAllowed is mandatory."
        )
    if repair_for_print:
        raise OpenSurfaceSealingViolationError(
            f"{OpenSurfaceSealingViolationError.error_code}: NEG-0142-08 / NEG-0100-03 violation — "
            f"repair_for_print=True (watertight hole sealing) is forbidden for open-surface fauna "
            f"archetype {archetype!r} (canonical={resolved['archetype']!r})."
        )
    if seal_boundary_holes is True:
        raise OpenSurfaceSealingViolationError(
            f"{OpenSurfaceSealingViolationError.error_code}: NEG-0142-08 / NEG-0100-03 violation — "
            f"seal_boundary_holes=True is forbidden for open-surface fauna archetype "
            f"{archetype!r} (canonical={resolved['archetype']!r}); kOpenSurfaceAllowed is mandatory."
        )
    return resolved


def _make_joint_ring(
    label: str,
    center: list[float],
    axis_normal: list[float],
    radius: float,
    radial_segments: int,
    min_bend_rings: int,
) -> dict[str, Any]:
    even_segs = radial_segments if (radial_segments % 2 == 0) else (radial_segments + 1)
    return {
        "label": label,
        "center": center,
        "axis_normal": axis_normal,
        "bend_hinge_axis": [1.0, 0.0, 0.0],
        "radius": float(radius),
        "band_half_width": float(radius * 0.5),
        "min_bend_rings": int(min_bend_rings),
        "radial_segments": int(even_segs),
        "require_zero_spiral": True,
    }


def _make_pole_zone(
    label: str,
    center: list[float],
    radius: float,
    is_avoidance: bool = True,
) -> dict[str, Any]:
    return {
        "label": label,
        "center": center,
        "radius": float(radius),
        "is_avoidance": bool(is_avoidance),
        "penalty_weight": 60.0 if is_avoidance else 10.0,
    }


def _build_fallback_spec_components(
    canonical: str,
    length_m: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic fixed-size TopologyGuideSpec metadata matching fauna_topology_priors.cc."""
    half = 0.5 * length_m
    dorsal_spine: dict[str, Any] = {
        "label": "dorsal_spine",
        "kind": "symmetry_axis",
        "points": [
            [0.0, 0.25 * length_m, -half],
            [0.0, 0.28 * length_m, 0.0],
            [0.0, 0.25 * length_m, half],
        ],
        "influence_radius": 0.12 * length_m,
        "weight": 10.0,
    }

    if canonical in ("quadruped_carnivore", "quadruped_gravigrade"):
        is_gravi = canonical == "quadruped_gravigrade"
        limb_r = (0.14 if is_gravi else 0.08) * length_m
        segs = 16 if is_gravi else 12
        rings: list[dict[str, Any]] = [
            _make_joint_ring(
                "shoulder_L",
                [-0.18 * length_m, 0.22 * length_m, 0.28 * length_m],
                [0.0, -1.0, 0.0],
                limb_r,
                segs,
                3,
            ),
            _make_joint_ring(
                "shoulder_R",
                [0.18 * length_m, 0.22 * length_m, 0.28 * length_m],
                [0.0, -1.0, 0.0],
                limb_r,
                segs,
                3,
            ),
            _make_joint_ring(
                "hip_L",
                [-0.18 * length_m, 0.22 * length_m, -0.28 * length_m],
                [0.0, -1.0, 0.0],
                limb_r,
                segs,
                3,
            ),
            _make_joint_ring(
                "hip_R",
                [0.18 * length_m, 0.22 * length_m, -0.28 * length_m],
                [0.0, -1.0, 0.0],
                limb_r,
                segs,
                3,
            ),
            _make_joint_ring(
                "neck",
                [0.0, 0.28 * length_m, 0.42 * length_m],
                [0.0, 0.3, 0.95],
                1.2 * limb_r,
                segs,
                3,
            ),
            _make_joint_ring(
                "tail_base",
                [0.0, 0.24 * length_m, -0.45 * length_m],
                [0.0, -0.1, -0.99],
                0.6 * limb_r,
                8,
                3,
            ),
        ]
        if is_gravi:
            rings.append(
                _make_joint_ring(
                    "proboscis_trunk",
                    [0.0, 0.22 * length_m, 0.62 * length_m],
                    [0.0, -0.8, 0.6],
                    0.07 * length_m,
                    12,
                    5,
                )
            )
        poles = [
            _make_pole_zone(
                "shoulder_avoid_L",
                [-0.18 * length_m, 0.24 * length_m, 0.28 * length_m],
                1.3 * limb_r,
            ),
            _make_pole_zone(
                "shoulder_avoid_R",
                [0.18 * length_m, 0.24 * length_m, 0.28 * length_m],
                1.3 * limb_r,
            ),
            _make_pole_zone(
                "hip_avoid_L", [-0.18 * length_m, 0.24 * length_m, -0.28 * length_m], 1.3 * limb_r
            ),
            _make_pole_zone(
                "hip_avoid_R", [0.18 * length_m, 0.24 * length_m, -0.28 * length_m], 1.3 * limb_r
            ),
        ]
        return [dorsal_spine], rings, poles

    if canonical == "theropod":
        rings = [
            _make_joint_ring(
                "pelvis_hip_L",
                [-0.14 * length_m, 0.26 * length_m, -0.05 * length_m],
                [0.0, -1.0, 0.0],
                0.11 * length_m,
                16,
                3,
            ),
            _make_joint_ring(
                "pelvis_hip_R",
                [0.14 * length_m, 0.26 * length_m, -0.05 * length_m],
                [0.0, -1.0, 0.0],
                0.11 * length_m,
                16,
                3,
            ),
            _make_joint_ring(
                "tail_cantilever",
                [0.0, 0.26 * length_m, -0.35 * length_m],
                [0.0, 0.0, -1.0],
                0.10 * length_m,
                12,
                5,
            ),
            _make_joint_ring(
                "neck_s_curve",
                [0.0, 0.34 * length_m, 0.32 * length_m],
                [0.0, 0.4, 0.91],
                0.08 * length_m,
                12,
                3,
            ),
        ]
        poles = [
            _make_pole_zone(
                "pelvis_hip_avoid_L",
                [-0.14 * length_m, 0.26 * length_m, -0.05 * length_m],
                0.15 * length_m,
            ),
            _make_pole_zone(
                "pelvis_hip_avoid_R",
                [0.14 * length_m, 0.26 * length_m, -0.05 * length_m],
                0.15 * length_m,
            ),
        ]
        return [dorsal_spine], rings, poles

    if canonical == "piscean":
        lateral_line: dict[str, Any] = {
            "label": "lateral_line_fin_open_surface",
            "kind": "directional_stroke",
            "points": [
                [0.08 * length_m, 0.0, 0.45 * length_m],
                [0.10 * length_m, 0.0, 0.0],
                [0.02 * length_m, 0.0, -0.45 * length_m],
            ],
            "influence_radius": 0.08 * length_m,
            "weight": 8.0,
        }
        rings = [
            _make_joint_ring(
                "caudal_peduncle",
                [0.0, 0.0, -0.38 * length_m],
                [0.0, 0.0, -1.0],
                0.04 * length_m,
                12,
                4,
            ),
            _make_joint_ring(
                "pectoral_fin_root_L",
                [-0.09 * length_m, -0.04 * length_m, 0.18 * length_m],
                [-1.0, 0.0, 0.0],
                0.03 * length_m,
                8,
                2,
            ),
            _make_joint_ring(
                "pectoral_fin_root_R",
                [0.09 * length_m, -0.04 * length_m, 0.18 * length_m],
                [1.0, 0.0, 0.0],
                0.03 * length_m,
                8,
                2,
            ),
        ]
        poles = [
            _make_pole_zone("caudal_peduncle_avoid", [0.0, 0.0, -0.38 * length_m], 0.06 * length_m),
        ]
        return [dorsal_spine, lateral_line], rings, poles

    if canonical == "avian_winged":
        wing_leading: dict[str, Any] = {
            "label": "wing_leading_edge_open_surface",
            "kind": "hard_crease",
            "points": [
                [-0.85 * length_m, 0.18 * length_m, 0.10 * length_m],
                [0.0, 0.22 * length_m, 0.18 * length_m],
                [0.85 * length_m, 0.18 * length_m, 0.10 * length_m],
            ],
            "influence_radius": 0.10 * length_m,
            "weight": 12.0,
        }
        rings = [
            _make_joint_ring(
                "wing_shoulder_L",
                [-0.15 * length_m, 0.20 * length_m, 0.12 * length_m],
                [-1.0, 0.0, 0.0],
                0.07 * length_m,
                12,
                3,
            ),
            _make_joint_ring(
                "wing_shoulder_R",
                [0.15 * length_m, 0.20 * length_m, 0.12 * length_m],
                [1.0, 0.0, 0.0],
                0.07 * length_m,
                12,
                3,
            ),
            _make_joint_ring(
                "wing_wrist_L",
                [-0.48 * length_m, 0.19 * length_m, 0.14 * length_m],
                [-1.0, 0.0, 0.0],
                0.05 * length_m,
                10,
                3,
            ),
            _make_joint_ring(
                "wing_wrist_R",
                [0.48 * length_m, 0.19 * length_m, 0.14 * length_m],
                [1.0, 0.0, 0.0],
                0.05 * length_m,
                10,
                3,
            ),
        ]
        poles = [
            _make_pole_zone(
                "wing_shoulder_avoid_L",
                [-0.15 * length_m, 0.20 * length_m, 0.12 * length_m],
                0.09 * length_m,
            ),
            _make_pole_zone(
                "wing_shoulder_avoid_R",
                [0.15 * length_m, 0.20 * length_m, 0.12 * length_m],
                0.09 * length_m,
            ),
        ]
        return [dorsal_spine, wing_leading], rings, poles

    # arthropod_segmented (4 thoracic/abdominal segment rings matching fauna_topology_priors.cc)
    rings = [
        _make_joint_ring(
            "segment_ring",
            [0.0, 0.10 * length_m, 0.30 * length_m],
            [0.0, 0.0, 1.0],
            0.12 * length_m,
            12,
            2,
        ),
        _make_joint_ring(
            "segment_ring",
            [0.0, 0.10 * length_m, 0.10 * length_m],
            [0.0, 0.0, 1.0],
            0.12 * length_m,
            12,
            2,
        ),
        _make_joint_ring(
            "segment_ring",
            [0.0, 0.10 * length_m, -0.10 * length_m],
            [0.0, 0.0, 1.0],
            0.12 * length_m,
            12,
            2,
        ),
        _make_joint_ring(
            "segment_ring",
            [0.0, 0.10 * length_m, -0.30 * length_m],
            [0.0, 0.0, 1.0],
            0.12 * length_m,
            12,
            2,
        ),
    ]
    poles = [
        _make_pole_zone("carapace_center_avoid", [0.0, 0.10 * length_m, 0.0], 0.14 * length_m),
    ]
    return [dorsal_spine], rings, poles


def resolve_fauna_topology_guide(
    archetype: str,
    body_length_m: float = 2.0,
    enforce_x_symmetry: bool = True,
    target_quads: int = 20000,
    *,
    backend: Any | None = None,
) -> dict[str, Any]:
    """Build a canonical RFC 0101 ``TopologyGuideSpec`` JSON payload for a fauna archetype.

    Prefers C++20 ``aether_geo.build_fauna_topology_guide`` when available and
    guarantees full ``TopologyGuideSpec`` fields (``guide_curves``, ``joint_rings``,
    ``pole_zones``, ``enforce_x_symmetry``, ``symmetry_tolerance``, ``target_quads``,
    ``feature_angle_deg``, ``requires_open_surface``) plus ``aether_geo`` summary keys.
    """
    canonical = canonicalize_fauna_archetype(archetype)
    length_m = (
        float(body_length_m)
        if isinstance(body_length_m, (int, float))
        and math.isfinite(float(body_length_m))
        and float(body_length_m) > 0.05
        else 2.0
    )
    clamped_quads = max(1000, min(250000, int(target_quads)))
    policy_info = resolve_fauna_open_surface_policy(canonical, backend=backend)

    curves, rings, poles = _build_fallback_spec_components(canonical, length_m)
    requires_open = bool(policy_info["requires_open_surface"])
    spec: dict[str, Any] = {
        "archetype": canonical,
        "requested_archetype": archetype,
        "body_length_m": length_m,
        "guide_curves": curves,
        "joint_rings": rings,
        "pole_zones": poles,
        "enforce_x_symmetry": bool(enforce_x_symmetry),
        "symmetry_tolerance": 0.002,
        "target_quads": clamped_quads,
        "feature_angle_deg": 25.0 if requires_open else 40.0,
        "requires_open_surface": requires_open,
        "topology_policy": policy_info["topology_policy"],
        "cpp_topology_policy": policy_info["cpp_topology_policy"],
        "guide_curve_count": len(curves),
        "joint_ring_count": len(rings),
        "pole_zone_count": len(poles),
        "joint_ring_labels": [str(r["label"]) for r in rings],
        "guide_backend": "spec_fallback",
    }

    geo = backend if backend is not None else get_aether_geo()
    native_fn = getattr(geo, "build_fauna_topology_guide", None) if geo is not None else None
    if callable(native_fn):
        native_raw = dict(
            native_fn(
                canonical,
                float(length_m),
                bool(enforce_x_symmetry),
                int(clamped_quads),
            )
        )
        merged = dict(spec)
        merged.update(native_raw)
        native_requires = bool(merged["requires_open_surface"])
        merged["archetype"] = canonical
        merged["requested_archetype"] = archetype
        merged["topology_policy"] = "open_surface_allowed" if native_requires else "strict"
        merged["cpp_topology_policy"] = "kOpenSurfaceAllowed" if native_requires else "kStrict"
        merged["guide_backend"] = "aether_geo_cpp20"
        return merged

    return spec


__all__ = [
    "CANONICAL_FAUNA_ARCHETYPES",
    "OpenSurfaceSealingViolationError",
    "canonicalize_fauna_archetype",
    "guard_fauna_open_surface_policy",
    "resolve_fauna_open_surface_policy",
    "resolve_fauna_topology_guide",
]
