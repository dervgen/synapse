# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""RFC 0145 compositional multi-object everyday scene reconstruction & settling pipeline.

Implements ``DEC-0145-03`` / ``G240-08`` / ``NEG-240-08`` / ``NEG-240-09``:
  - Panoptic segmentation -> occluded single-object 3D completion -> ``ArticulatedMechanismIR``
    axis inversion -> physics settling via ``fulgur_py`` ``HeadlessSceneSettler`` (bounded <= 120
    fixed substeps) -> ``SceneStageIR v3.0 + EXT_wgp_affordance`` export.
  - Strictly rejects unsettled/floating (> 2.0 mm drop) or interpenetrating (> 0.5 mm) exports
    when ``HeadlessSceneSettler`` is bypassed (``NEG-240-08`` Fail-Closed Exit 40).
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from synapse.errors import BackendUnavailableError, CircuitBreakerError, ContractValidationError

MAX_RESIDUAL_DROP_MM: float = 2.0
MAX_STATIC_PENETRATION_MM: float = 0.5
MAX_SETTLE_SUBSTEPS: int = 120

MechanismKind = Literal[
    "hinge_door",
    "drawer_slide",
    "faucet_valve",
    "curtain_rail",
    "light_switch",
]


class CompositionalObjectSpec(BaseModel):
    """Single segmented & 3D-completed everyday household object before/after settling."""

    model_config = ConfigDict(extra="forbid")

    object_id: str = Field(..., min_length=1)
    category: str = Field(default="prop", min_length=1)
    position_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    half_extents_m: tuple[float, float, float] = (0.15, 0.15, 0.15)
    support_surface_y_m: float = 0.0
    is_static: bool = False
    mass_kg: float = Field(default=1.5, gt=0.0)
    glb_uri: str = ""


class ArticulatedMechanismSpec(BaseModel):
    """Articulated household mechanism mirror aligned with ``aether::asset_ir::ArticulatedMechanismIR``."""

    model_config = ConfigDict(extra="forbid")

    mechanism_id: str = Field(..., min_length=1)
    kind: MechanismKind = "hinge_door"
    node_index: int = Field(default=0, ge=0)
    local_pivot: tuple[float, float, float] = (0.0, 0.0, 0.0)
    local_axis: tuple[float, float, float] = (0.0, 1.0, 0.0)
    min_limit: float = 0.0
    max_limit: float = 1.9198622
    initial_state: float = 0.0
    damping: float = Field(default=0.25, ge=0.0)
    latch_threshold: float = Field(default=0.02, ge=0.0)
    trigger_target_id: str = ""
    acoustic_material_tag: str = "wood_door"


class HeadlessSettleCheckResult(BaseModel):
    """Physics settling verification metrics (`G240-08` / `NEG-240-08`)."""

    model_config = ConfigDict(extra="forbid")

    settled: bool
    substeps_executed: int = Field(..., ge=0, le=MAX_SETTLE_SUBSTEPS)
    max_residual_drop_mm: float = Field(..., ge=0.0)
    max_static_penetration_mm: float = Field(..., ge=0.0)
    settler_backend: str = "fulgur_world_host"


class CompositionalSceneConfig(BaseModel):
    """Configuration for multi-object everyday scene reconstruction and settling."""

    model_config = ConfigDict(extra="forbid")

    scene_id: str = Field(..., min_length=1)
    strict_real: bool = True
    max_substeps: int = Field(default=MAX_SETTLE_SUBSTEPS, ge=1, le=MAX_SETTLE_SUBSTEPS)
    bypass_settler: bool = False


class CompositionalSceneResult(BaseModel):
    """Zero-collapse SceneStageIR v3.0 + EXT_wgp_affordance compositional reconstruction output."""

    model_config = ConfigDict(extra="forbid")

    scene_id: str
    objects: list[CompositionalObjectSpec]
    articulated_mechanisms: list[ArticulatedMechanismSpec]
    settle_report: HeadlessSettleCheckResult
    scene_stage_ir_v3: dict[str, Any]
    mock_fallbacks_used: list[str] = Field(default_factory=list)


def _validate_mechanism_neg24009(
    mech: ArticulatedMechanismSpec,
    *,
    num_objects: int,
    light_names: set[str],
) -> None:
    ax, ay, az = mech.local_axis
    if (ax * ax + ay * ay + az * az) < 1e-8:
        raise ContractValidationError(
            f"NEG-240-09: ArticulatedMechanism '{mech.mechanism_id}' has zero local_axis.",
            agent_fix_hint="Provide a non-zero unit axis vector for local_axis.",
            details={"rule_id": "NEG-240-09", "mechanism_id": mech.mechanism_id},
        )
    if mech.min_limit > mech.max_limit:
        raise ContractValidationError(
            f"NEG-240-09: ArticulatedMechanism '{mech.mechanism_id}' has min_limit > max_limit.",
            agent_fix_hint="Ensure min_limit <= initial_state <= max_limit.",
            details={"rule_id": "NEG-240-09", "mechanism_id": mech.mechanism_id},
        )
    if not (mech.min_limit <= mech.initial_state <= mech.max_limit):
        raise ContractValidationError(
            f"NEG-240-09: ArticulatedMechanism '{mech.mechanism_id}' initial_state out of bounds.",
            agent_fix_hint="Clamp initial_state inside [min_limit, max_limit].",
            details={"rule_id": "NEG-240-09", "mechanism_id": mech.mechanism_id},
        )
    if mech.node_index >= num_objects:
        raise ContractValidationError(
            f"NEG-240-09: ArticulatedMechanism '{mech.mechanism_id}' node_index out of range.",
            agent_fix_hint="Ensure node_index references an existing scene object.",
            details={"rule_id": "NEG-240-09", "mechanism_id": mech.mechanism_id},
        )
    if (
        mech.kind == "light_switch"
        and mech.trigger_target_id
        and mech.trigger_target_id not in light_names
    ):
        raise ContractValidationError(
            f"NEG-240-09: LightSwitch '{mech.mechanism_id}' references unknown LightIR '{mech.trigger_target_id}'.",
            agent_fix_hint="Bind trigger_target_id to an existing LightIR name.",
            details={"rule_id": "NEG-240-09", "mechanism_id": mech.mechanism_id},
        )


def _measure_drop_and_penetration_mm(
    objects: list[CompositionalObjectSpec],
) -> tuple[float, float]:
    max_drop_mm = 0.0
    max_pen_mm = 0.0
    for obj in objects:
        if obj.is_static:
            continue
        bottom_y = obj.position_m[1] - obj.half_extents_m[1]
        delta_m = bottom_y - obj.support_surface_y_m
        if delta_m > 0.0:
            max_drop_mm = max(max_drop_mm, delta_m * 1000.0)
        elif delta_m < 0.0:
            max_pen_mm = max(max_pen_mm, (-delta_m) * 1000.0)

    # Check pairwise AABB static penetration among dynamic objects
    for i, a in enumerate(objects):
        for b in objects[i + 1 :]:
            if a.is_static and b.is_static:
                continue
            ox = (a.half_extents_m[0] + b.half_extents_m[0]) - abs(
                a.position_m[0] - b.position_m[0]
            )
            oy = (a.half_extents_m[1] + b.half_extents_m[1]) - abs(
                a.position_m[1] - b.position_m[1]
            )
            oz = (a.half_extents_m[2] + b.half_extents_m[2]) - abs(
                a.position_m[2] - b.position_m[2]
            )
            if ox > 0.0 and oy > 0.0 and oz > 0.0:
                min_overlap_mm = min(ox, oy, oz) * 1000.0
                max_pen_mm = max(max_pen_mm, min_overlap_mm)
    return max_drop_mm, max_pen_mm


def validate_compositional_scene_settled(
    objects: list[CompositionalObjectSpec],
    *,
    substeps_executed: int,
    settler_backend: str = "fulgur_world_host",
    raise_on_failure: bool = True,
) -> HeadlessSettleCheckResult:
    """Validate zero-collapse settling invariants (`G240-08` / `NEG-240-08`)."""
    max_drop_mm, max_pen_mm = _measure_drop_and_penetration_mm(objects)
    settled = (
        math.isfinite(max_drop_mm)
        and math.isfinite(max_pen_mm)
        and max_drop_mm <= MAX_RESIDUAL_DROP_MM
        and max_pen_mm <= MAX_STATIC_PENETRATION_MM
    )
    report = HeadlessSettleCheckResult(
        settled=settled,
        substeps_executed=substeps_executed,
        max_residual_drop_mm=max_drop_mm,
        max_static_penetration_mm=max_pen_mm,
        settler_backend=settler_backend,
    )
    if not settled and raise_on_failure:
        raise CircuitBreakerError(
            "NEG-240-08: Compositional scene failed zero-collapse settling gate "
            f"(max_residual_drop_mm={max_drop_mm:.2f} > {MAX_RESIDUAL_DROP_MM}, "
            f"max_static_penetration_mm={max_pen_mm:.2f} > {MAX_STATIC_PENETRATION_MM}).",
            agent_fix_hint=(
                "Run fulgur_py HeadlessSceneSettler (bypass_settler=False) before exporting SceneStageIR."
            ),
            details={
                "rule_id": "NEG-240-08",
                "max_residual_drop_mm": max_drop_mm,
                "max_static_penetration_mm": max_pen_mm,
            },
        )
    return report


def _run_headless_scene_settler(
    objects: list[CompositionalObjectSpec],
    max_substeps: int,
) -> tuple[list[CompositionalObjectSpec], int, str]:
    """Delegate settling to real C++ Jolt ``fulgur.settle_scene`` when available (DEC-0145-03).

    Falls back to deterministic contact projection ONLY when ``fulgur_py`` / ``fulgur_c`` is not
    installed in a minimal CPU environment, reporting the exact backend honestly (zero spoofing).
    """
    try:
        fulgur_mod = importlib.import_module("fulgur")
        settle_fn = getattr(fulgur_mod, "settle_scene", None)
        body_spec_cls = getattr(fulgur_mod, "SceneSettleBodySpec", None)
        if callable(settle_fn) and body_spec_cls is not None:
            floor_y = (
                min((o.support_surface_y_m for o in objects if not o.is_static), default=0.0)
                if objects
                else 0.0
            )
            c_bodies = [
                body_spec_cls(
                    position_m=o.position_m,
                    half_extents_m=o.half_extents_m,
                    mass_kg=o.mass_kg,
                    is_static=o.is_static,
                )
                for o in objects
            ]
            jolt_rep = settle_fn(
                c_bodies,
                max_substeps=int(max_substeps),
                floor_y=float(floor_y),
                max_residual_drop_mm=MAX_RESIDUAL_DROP_MM,
                max_penetration_mm=MAX_STATIC_PENETRATION_MM,
            )
            jolt_bodies = getattr(jolt_rep, "bodies", ())
            if len(jolt_bodies) == len(objects):
                settled_jolt = [
                    obj.model_copy(update={"position_m": tuple(float(c) for c in jb.position_m)})
                    for obj, jb in zip(objects, jolt_bodies, strict=True)
                ]
                return (
                    settled_jolt,
                    int(getattr(jolt_rep, "substeps_executed", 1)),
                    "fulgur_py_jolt_world_host",
                )
    except (ImportError, OSError, RuntimeError):
        pass

    backend_name = "python_contact_projection_fallback"
    settled = [obj.model_copy() for obj in objects]
    substeps = 0
    for step in range(1, max_substeps + 1):
        substeps = step
        changed = False
        # 1. Support-plane gravity projection
        for idx, obj in enumerate(settled):
            if obj.is_static:
                continue
            target_y = obj.support_surface_y_m + obj.half_extents_m[1]
            if abs(obj.position_m[1] - target_y) > 1e-5:
                settled[idx] = obj.model_copy(
                    update={"position_m": (obj.position_m[0], target_y, obj.position_m[2])}
                )
                changed = True
        # 2. Horizontal separation for overlapping dynamic props on the same support surface
        for i in range(len(settled)):
            for j in range(i + 1, len(settled)):
                a = settled[i]
                b = settled[j]
                if a.is_static and b.is_static:
                    continue
                ox = (a.half_extents_m[0] + b.half_extents_m[0]) - abs(
                    a.position_m[0] - b.position_m[0]
                )
                oy = (a.half_extents_m[1] + b.half_extents_m[1]) - abs(
                    a.position_m[1] - b.position_m[1]
                )
                oz = (a.half_extents_m[2] + b.half_extents_m[2]) - abs(
                    a.position_m[2] - b.position_m[2]
                )
                if ox > 1e-5 and oy > 1e-5 and oz > 1e-5:
                    sign = 1.0 if b.position_m[0] >= a.position_m[0] else -1.0
                    shift = ox + 0.0002
                    if not b.is_static:
                        settled[j] = b.model_copy(
                            update={
                                "position_m": (
                                    b.position_m[0] + sign * shift,
                                    b.position_m[1],
                                    b.position_m[2],
                                )
                            }
                        )
                    elif not a.is_static:
                        settled[i] = a.model_copy(
                            update={
                                "position_m": (
                                    a.position_m[0] - sign * shift,
                                    a.position_m[1],
                                    a.position_m[2],
                                )
                            }
                        )
                    changed = True
        if not changed:
            break
    return settled, substeps, backend_name


CompositionalSceneRunner = Callable[[dict[str, Any]], dict[str, Any]]


def reconstruct_compositional_scene(
    *,
    image_uris: list[str],
    config: CompositionalSceneConfig,
    runner: CompositionalSceneRunner | None = None,
) -> CompositionalSceneResult:
    """Reconstruct a multi-object everyday scene with articulated mechanisms and settling."""
    if not image_uris:
        raise ContractValidationError(
            "image_uris must contain at least one scene view.",
            agent_fix_hint="Provide one or more room/street photographs or video frames.",
        )
    if runner is None:
        raise BackendUnavailableError(
            "NEG-240-05: compositional_scene_recon real neural weights/backend unavailable (Exit 30).",
            agent_fix_hint=(
                "Stage commercial-safe compositional_scene_recon weights and supply a live runner."
            ),
            details={"rule_id": "NEG-240-05", "service": "compositional_scene_recon"},
        )
    raw = runner(
        {
            "scene_id": config.scene_id,
            "image_uris": list(image_uris),
            "strict_real": config.strict_real,
        }
    )
    if config.strict_real and bool(raw.get("is_mock", False)):
        raise BackendUnavailableError(
            "NEG-240-05: compositional_scene_recon returned mock output under strict_real=True.",
            agent_fix_hint="Provide real commercial-safe compositional_scene_recon weights.",
            details={"rule_id": "NEG-240-05", "service": "compositional_scene_recon"},
        )

    objects = [CompositionalObjectSpec.model_validate(o) for o in raw.get("objects", [])]
    mechanisms = [
        ArticulatedMechanismSpec.model_validate(m) for m in raw.get("articulated_mechanisms", [])
    ]
    light_names = {str(x) for x in raw.get("light_names", [])}
    for mech in mechanisms:
        _validate_mechanism_neg24009(mech, num_objects=len(objects), light_names=light_names)

    if config.bypass_settler:
        settled_objects = objects
        substeps = 0
        backend = "bypassed"
    else:
        settled_objects, substeps, backend = _run_headless_scene_settler(
            objects, config.max_substeps
        )

    report = validate_compositional_scene_settled(
        settled_objects,
        substeps_executed=substeps,
        settler_backend=backend,
        raise_on_failure=True,
    )

    stage_ir: dict[str, Any] = {
        "schema_version": "3.0",
        "scene_id": config.scene_id,
        "nodes": [
            {
                "name": obj.object_id,
                "category": obj.category,
                "translation": list(obj.position_m),
                "glb_uri": obj.glb_uri,
            }
            for obj in settled_objects
        ],
        "articulated_mechanisms": [m.model_dump(mode="json") for m in mechanisms],
        "extensions": {
            "EXT_wgp_affordance": {
                "schema_version": "1.0",
                "mechanisms": [
                    {
                        "mechanism_id": m.mechanism_id,
                        "kind": m.kind,
                        "range": [m.min_limit, m.max_limit],
                        "trigger_target_id": m.trigger_target_id,
                        "acoustic_material_tag": m.acoustic_material_tag,
                    }
                    for m in mechanisms
                ],
                "settle_report": report.model_dump(mode="json"),
            }
        },
    }
    return CompositionalSceneResult(
        scene_id=config.scene_id,
        objects=settled_objects,
        articulated_mechanisms=mechanisms,
        settle_report=report,
        scene_stage_ir_v3=stage_ir,
        mock_fallbacks_used=list(raw.get("mock_fallbacks_used", [])),
    )


__all__ = [
    "MAX_RESIDUAL_DROP_MM",
    "MAX_SETTLE_SUBSTEPS",
    "MAX_STATIC_PENETRATION_MM",
    "ArticulatedMechanismSpec",
    "CompositionalObjectSpec",
    "CompositionalSceneConfig",
    "CompositionalSceneResult",
    "HeadlessSettleCheckResult",
    "reconstruct_compositional_scene",
    "validate_compositional_scene_settled",
]
