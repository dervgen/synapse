# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Declarative Pydantic v2 contracts, static formal verifier, and compact DSL for WGP-Geo v1.0.

Mirrors ``@wgp`` Layer 0.5 ``schema/wgp_geo_blueprint.schema.json`` (SYN-RFC-0078) while
remaining self-contained on ``numpy`` + ``pydantic`` (zero heavy runtime dependencies).
Enforces ``NEG-WG01`` through ``NEG-WG04`` fail-closed with ``ContractValidationError`` (exit 10).
"""

from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from synapse.errors import ContractValidationError
from synapse.recon.blueprint.schema import (
    BOOLEAN_SKIN_CONNECTORS,
    HAIR_DOMAIN_CATEGORIES,
    AssemblyConnectorMode,
    BlueprintAxis,
    BlueprintDomainCategory,
    BlueprintProvenance,
    BlueprintTopologyPolicy,
    SocketKind,
    normalize_socket_name,
)

ORGANIC_DETAIL_CATEGORIES: frozenset[str] = frozenset(
    {"head_detail", "hand_detail", "hair_groom", "hair_clumps"}
)


class GeoParamDef(BaseModel):
    """Parameterized scalar dimension or ratio inside a WGP-Geo blueprint."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    default_value: float
    min_value: float | None = None
    max_value: float | None = None
    unit: str = ""


class GeoConstraint(BaseModel):
    """Compile-time boolean invariant over blueprint parameters."""

    model_config = ConfigDict(extra="forbid")

    expression: str = Field(..., min_length=1)
    message: str = ""


class GeoSocket(BaseModel):
    """Attachment interface socket exposed by a WGP-Geo part."""

    model_config = ConfigDict(extra="forbid")

    socket_name: str = Field(..., min_length=1)
    kind: SocketKind = "open_boundary_ring"
    axis: BlueprintAxis = "Y"
    ring_vertex_count: int = Field(default=16, ge=4, le=128)
    radius_m: float = Field(default=0.04, gt=0.0, le=5.0)
    pos_rel: tuple[float, float, float] | None = None
    local_position_m: tuple[float, float, float] | None = None
    local_normal: tuple[float, float, float] = (0.0, 1.0, 0.0)


class PrimOp(BaseModel):
    """Analytic 2-manifold primitive generator."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["prim"] = "prim"
    kind: Literal["box", "cylinder", "sphere", "cone", "capsule", "torus"]
    size_m: tuple[float, float, float] = (0.10, 0.10, 0.10)
    radius_m: float = Field(default=0.05, gt=0.0, le=25.0)
    minor_radius_m: float = Field(default=0.015, gt=0.0, le=10.0)
    height_m: float = Field(default=0.10, gt=0.0, le=50.0)
    radial_segments: int = Field(default=24, ge=3, le=256)
    rings: int = Field(default=12, ge=2, le=128)
    param_bindings: dict[str, str] = Field(default_factory=dict)


class RevolveOp(BaseModel):
    """Solid of revolution from a 2D ``(radius_m, height_m)`` half-profile."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["revolve"] = "revolve"
    axis: BlueprintAxis = "Y"
    angle_deg: float = Field(default=360.0, gt=0.0, le=360.0)
    radial_segments: int = Field(default=36, ge=6, le=256)
    profile_rz: list[tuple[float, float]] = Field(..., min_length=3)
    min_wall_mm: float = Field(default=0.0, ge=0.0, le=500.0)
    radial_scale_param: str | None = None
    height_scale_param: str | None = None


class ExtrudeOp(BaseModel):
    """Planar 2D polygon (with optional inner holes) extruded along a principal axis."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["extrude"] = "extrude"
    axis: BlueprintAxis = "Y"
    depth_m: float = Field(..., gt=0.0, le=50.0)
    taper_deg: float = Field(default=0.0, ge=-60.0, le=60.0)
    open_start_cap: bool = False
    open_end_cap: bool = False
    outer_loop_2d: list[tuple[float, float]] = Field(..., min_length=3)
    hole_loops_2d: list[list[tuple[float, float]]] = Field(default_factory=list)
    depth_param: str | None = None


class QuadLoftOp(BaseModel):
    """Pure-quad tubular sweep along a 3D spine with optional open socket rings."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["quad_loft"] = "quad_loft"
    spine_3d: list[tuple[float, float, float]] = Field(..., min_length=2)
    radii_profile_m: list[tuple[float, float]] = Field(..., min_length=2)
    ring_vertex_count: int = Field(default=16, ge=4, le=128)
    open_start_ring: bool = False
    open_end_ring: bool = False
    closed_loop: bool = False


class BooleanOp(BaseModel):
    """Manifold CSG or smooth-SDF boolean combination of two child operators."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["boolean"] = "boolean"
    mode: Literal["union", "difference", "intersection", "sdf_smooth_union"]
    blend_radius_mm: float = Field(default=0.0, ge=0.0, le=500.0)
    voxel_res: int = Field(default=48, ge=16, le=128)
    left: GeoOperator
    right: GeoOperator
    right_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    right_rotation_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)


class ModifierOp(BaseModel):
    """Deterministic symmetry, array, shell-solidify, or crease-bevel modifier."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["modifier"] = "modifier"
    kind: Literal["mirror", "linear_array", "circular_array", "shell", "bevel"]
    source_part_id: str | None = None
    child: GeoOperator | None = None
    axis: BlueprintAxis = "X"
    count: int = Field(default=2, ge=1, le=256)
    step_m: tuple[float, float, float] = (0.05, 0.0, 0.0)
    radius_m: float = Field(default=0.0, ge=0.0, le=25.0)
    wall_mm: float = Field(default=3.0, gt=0.0, le=200.0)
    bevel_width_mm: float = Field(default=1.5, gt=0.0, le=50.0)
    bevel_angle_deg: float = Field(default=35.0, ge=5.0, le=175.0)


class TemplatePriorOp(BaseModel):
    """Commercial-clean parametric anatomical or jewel template prior."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["template_prior"] = "template_prior"
    family: Literal["gnm_v3_head", "mpfb2_torso", "parametric_gem_cut"]
    shape_coeffs: list[float] = Field(default_factory=list, max_length=64)
    scale: float = Field(default=1.0, gt=0.0, le=10.0)


class FieldLeafOp(BaseModel):
    """WGP-bounded continuous field leaf delegating to SYN-RFC-0077 slice/hair engines."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["field_leaf"] = "field_leaf"
    engine: Literal["slice_sdf_512", "slice_triplanar_512", "hair_groom_pack"]
    axis: BlueprintAxis = "Y"
    pack_relpath: str = Field(..., min_length=1)
    layers: int | None = Field(default=None, ge=16, le=512)
    grid_res: int | None = Field(default=None, ge=16, le=256)


GeoOperator = Annotated[
    PrimOp
    | RevolveOp
    | ExtrudeOp
    | QuadLoftOp
    | BooleanOp
    | ModifierOp
    | TemplatePriorOp
    | FieldLeafOp,
    Field(discriminator="op"),
]

BooleanOp.model_rebuild()
ModifierOp.model_rebuild()


class GeoPart(BaseModel):
    """Single semantic component inside a WGP-Geo blueprint."""

    model_config = ConfigDict(extra="forbid")

    part_id: str = Field(..., min_length=1)
    domain_category: BlueprintDomainCategory = "generic_rigid"
    wearable_slot: str | None = None
    topology_policy: BlueprintTopologyPolicy = "strict"
    attach_to: str | None = None
    attach_at: str | None = None
    pos_rel: tuple[float, float, float] | None = None
    local_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    local_rotation_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    metric_bbox_m: tuple[float, float, float] | None = None
    operator: GeoOperator
    sockets: list[GeoSocket] = Field(default_factory=list)


class GeoConnection(BaseModel):
    """Explicit assembly connector pairing two parts in a WGP-Geo blueprint."""

    model_config = ConfigDict(extra="forbid")

    parent_part_id: str = Field(..., min_length=1)
    parent_socket: str | None = None
    child_part_id: str = Field(..., min_length=1)
    child_socket: str | None = None
    connector_mode: AssemblyConnectorMode
    blend_radius_mm: float = Field(default=4.0, ge=0.0, le=500.0)


_SAFE_BLUEPRINT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def validate_safe_blueprint_id(value: str) -> str:
    """Validate that *value* is a single-segment path-safe identifier (no traversal)."""
    if not _SAFE_BLUEPRINT_ID_RE.fullmatch(value) or ".." in value or "/" in value or "\\" in value:
        raise ContractValidationError(
            f"NEG-WG01: unsafe blueprint_id {value!r}; must match [A-Za-z0-9][A-Za-z0-9_.-]{{0,127}} without '..'.",
            agent_fix_hint="Use a plain identifier such as 'ceramic_mug_v1' without path separators or '..'.",
        )
    return value


def safe_output_path(root_dir: Path, filename: str) -> Path:
    """Resolve *filename* strictly inside *root_dir*, rejecting path traversal."""
    root_resolved = root_dir.resolve()
    candidate = (root_resolved / filename).resolve()
    if not candidate.is_relative_to(root_resolved) or candidate == root_resolved:
        raise ContractValidationError(
            f"NEG-WG01: output path {filename!r} escapes output directory {root_dir}.",
            agent_fix_hint="Use a single-segment filename inside the configured output directory.",
        )
    return candidate


class WgpGeoBlueprint(BaseModel):
    """Root WGP-Geo v1.0 deterministic 3D modeling blueprint (SYN-RFC-0078)."""

    model_config = ConfigDict(extra="forbid")

    wgp_version: Literal["2.0.0", "2.1"] = "2.0.0"
    schema_version: Literal["wgp_geo_blueprint.v1"] = "wgp_geo_blueprint.v1"
    blueprint_id: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    metric_bbox_m: tuple[float, float, float]
    params: list[GeoParamDef] = Field(default_factory=list)
    constraints: list[GeoConstraint] = Field(default_factory=list)
    parts: list[GeoPart] = Field(..., min_length=1)
    connections: list[GeoConnection] = Field(default_factory=list)
    provenance: BlueprintProvenance | None = None

    @field_validator("blueprint_id")
    @classmethod
    def _validate_blueprint_id(cls, value: str) -> str:
        return validate_safe_blueprint_id(value)


def _compute_revolve_min_radial_wall_mm(profile_rz: list[tuple[float, float]]) -> float | None:
    """Measure minimum radial wall thickness (mm) between outer & inner cavity walls at shared heights."""
    n = len(profile_rz)
    if n < 5:
        return None
    segs: list[tuple[float, float, float, float]] = []
    for i in range(n - 1):
        r0, y0 = float(profile_rz[i][0]), float(profile_rz[i][1])
        r1, y1 = float(profile_rz[i + 1][0]), float(profile_rz[i + 1][1])
        if abs(y1 - y0) > 1e-7 and (r0 > 1e-5 or r1 > 1e-5):
            segs.append((r0, y0, r1, y1))
    if len(segs) < 2:
        return None

    y_vals = sorted({y for _, y0, _, y1 in segs for y in (y0, y1)})
    min_wall_m: float | None = None
    for i in range(len(y_vals) - 1):
        ya, yb = y_vals[i], y_vals[i + 1]
        if yb - ya <= 1e-7:
            continue
        for frac in (0.15, 0.5, 0.85):
            yq = ya + frac * (yb - ya)
            rs: list[float] = []
            for r0, y0, r1, y1 in segs:
                ylo, yhi = (y0, y1) if y0 < y1 else (y1, y0)
                if ylo <= yq <= yhi:
                    t = (yq - y0) / (y1 - y0)
                    rq = r0 + t * (r1 - r0)
                    if rq > 1e-5:
                        rs.append(rq)
            if len(rs) >= 2:
                rs.sort()
                wall = abs(rs[-1] - rs[-2])
                if min_wall_m is None or wall < min_wall_m:
                    min_wall_m = wall
    return (min_wall_m * 1000.0) if min_wall_m is not None else None


def _eval_safe_constraint(expr: str, env: dict[str, float]) -> bool:
    """Evaluate a pure arithmetic/comparison boolean expression over scalar parameters."""
    py_expr = expr.replace("&&", " and ").replace("||", " or ")
    py_expr = re.sub(r"(?<![=!<>])!(?!=)", " not ", py_expr)
    py_expr = re.sub(r"\bAND\b", "and", py_expr, flags=re.IGNORECASE)
    py_expr = re.sub(r"\bOR\b", "or", py_expr, flags=re.IGNORECASE)
    py_expr = re.sub(r"\bNOT\b", "not", py_expr, flags=re.IGNORECASE)
    py_expr = re.sub(r"\btrue\b", "True", py_expr, flags=re.IGNORECASE)
    py_expr = re.sub(r"\bfalse\b", "False", py_expr, flags=re.IGNORECASE)
    tree = ast.parse(py_expr, mode="eval")

    def _walk(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float | bool):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise KeyError(f"Unknown parameter '{node.id}'")
            return env[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd | ast.Not):
            val = _walk(node.operand)
            if isinstance(node.op, ast.USub):
                return -float(val)
            if isinstance(node.op, ast.UAdd):
                return float(val)
            return not bool(val)
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, ast.Add | ast.Sub | ast.Mult | ast.Div
        ):
            lhs, rhs = float(_walk(node.left)), float(_walk(node.right))
            if isinstance(node.op, ast.Add):
                return lhs + rhs
            if isinstance(node.op, ast.Sub):
                return lhs - rhs
            if isinstance(node.op, ast.Mult):
                return lhs * rhs
            return lhs / rhs
        if isinstance(node, ast.BoolOp):
            vals = [bool(_walk(v)) for v in node.values]
            return all(vals) if isinstance(node.op, ast.And) else any(vals)
        if isinstance(node, ast.Compare):
            cur = float(_walk(node.left))
            for op, comp in zip(node.ops, node.comparators, strict=True):
                nxt = float(_walk(comp))
                ok = (
                    (abs(cur - nxt) <= 1e-9 if isinstance(op, ast.Eq) else False)
                    or (abs(cur - nxt) > 1e-9 if isinstance(op, ast.NotEq) else False)
                    or (cur < nxt if isinstance(op, ast.Lt) else False)
                    or (cur <= nxt if isinstance(op, ast.LtE) else False)
                    or (cur > nxt if isinstance(op, ast.Gt) else False)
                    or (cur >= nxt if isinstance(op, ast.GtE) else False)
                )
                if not ok:
                    return False
                cur = nxt
            return True
        raise ValueError(f"Unsupported AST construct '{type(node).__name__}'")

    return bool(_walk(tree))


def verify_wgp_geo_blueprint(
    blueprint: WgpGeoBlueprint,
    *,
    param_overrides: dict[str, float] | None = None,
) -> dict[str, float]:
    """Enforce ``NEG-WG01..04`` & ``NEG-BP03`` formal pre-compilation invariants."""
    validate_safe_blueprint_id(blueprint.blueprint_id)
    if (
        blueprint.provenance is not None
        and blueprint.provenance.training_allowed
        and blueprint.provenance.source in {"nano_banana_3", "gemini_vlm", "web_reference"}
    ):
        raise ContractValidationError(
            f"NEG-BP03: provenance source={blueprint.provenance.source!r} must set training_allowed=False.",
            agent_fix_hint="Set provenance.training_allowed=False for VLM/web-sourced blueprints.",
        )
    if any((not math.isfinite(d)) or d <= 0.0 or d > 50.0 for d in blueprint.metric_bbox_m):
        raise ContractValidationError(
            f"NEG-WG01: metric_bbox_m must be finite and in (0, 50] m, got {blueprint.metric_bbox_m}.",
            agent_fix_hint="Provide finite positive meter dimensions within (0, 50] m.",
        )

    resolved: dict[str, float] = {}
    overrides = param_overrides or {}
    for pdef in blueprint.params:
        val = float(overrides.get(pdef.name, pdef.default_value))
        if not math.isfinite(val):
            raise ContractValidationError(
                f"NEG-WG01: param '{pdef.name}' must be finite, got {val!r}.",
                agent_fix_hint=f"Provide a finite numeric value for '{pdef.name}'.",
            )
        if pdef.min_value is not None and val < pdef.min_value - 1e-9:
            raise ContractValidationError(
                f"NEG-WG01: param '{pdef.name}'={val} < min_value={pdef.min_value}.",
                agent_fix_hint=f"Increase '{pdef.name}' to >= {pdef.min_value}.",
            )
        if pdef.max_value is not None and val > pdef.max_value + 1e-9:
            raise ContractValidationError(
                f"NEG-WG01: param '{pdef.name}'={val} > max_value={pdef.max_value}.",
                agent_fix_hint=f"Decrease '{pdef.name}' to <= {pdef.max_value}.",
            )
        resolved[pdef.name] = val

    for cdef in blueprint.constraints:
        try:
            ok = _eval_safe_constraint(cdef.expression, resolved)
        except Exception as exc:
            raise ContractValidationError(
                f"NEG-WG01: invalid constraint '{cdef.expression}': {exc}",
                agent_fix_hint="Fix parameter names or syntax in @constraint expression.",
            ) from exc
        if not ok:
            msg = cdef.message or f"Constraint failed: {cdef.expression}"
            raise ContractValidationError(
                f"NEG-WG01: {msg}",
                agent_fix_hint=f"Adjust blueprint parameters to satisfy '{cdef.expression}'.",
            )

    parts_by_id: dict[str, GeoPart] = {}
    sockets_by_part: dict[str, dict[str, GeoSocket]] = {}
    adj: dict[str, list[str]] = {}

    for part in blueprint.parts:
        if part.part_id in parts_by_id:
            raise ContractValidationError(
                f"NEG-WG03: duplicate part_id '{part.part_id}'.",
                agent_fix_hint="Assign unique part_id identifiers across the blueprint.",
            )
        parts_by_id[part.part_id] = part
        adj[part.part_id] = []

        smap: dict[str, GeoSocket] = {}
        for sock in part.sockets:
            norm_name = normalize_socket_name(sock.socket_name)
            if norm_name != sock.socket_name:
                raise ContractValidationError(
                    f"NEG-WG01: socket '{sock.socket_name}' on '{part.part_id}' must be '{norm_name}'.",
                    agent_fix_hint=f"Rename socket to canonical '{norm_name}'.",
                )
            smap[sock.socket_name] = sock
        sockets_by_part[part.part_id] = smap

        if part.domain_category in HAIR_DOMAIN_CATEGORIES and part.topology_policy == "strict":
            raise ContractValidationError(
                f"NEG-WG04 (NEG-BP06): hair part '{part.part_id}' cannot use 'strict' watertight policy.",
                agent_fix_hint="Set topology_policy to 'curve_bundle' or 'open_surface_allowed'.",
            )

        op = part.operator
        if part.domain_category in ORGANIC_DETAIL_CATEGORIES:
            is_mirror = isinstance(op, ModifierOp) and op.kind == "mirror"
            if not isinstance(op, TemplatePriorOp | FieldLeafOp) and not is_mirror:
                raise ContractValidationError(
                    f"NEG-WG02: organic detail '{part.domain_category}' on '{part.part_id}' "
                    f"cannot use symbolic op='{op.op}'.",
                    agent_fix_hint="Route head/hand/hair parts to 'template_prior' or 'field_leaf'.",
                )

        if isinstance(op, RevolveOp):
            radii = [float(p[0]) for p in op.profile_rz]
            if any(r < 0.0 for r in radii) or max(radii, default=0.0) <= 1e-6:
                raise ContractValidationError(
                    f"NEG-WG04: revolve profile on '{part.part_id}' has negative or zero max radius.",
                    agent_fix_hint="Ensure all profile_rz radii >= 0 and max(r) > 0.",
                )
            if op.min_wall_mm > 0.0 and len(op.profile_rz) >= 5:
                r_scale = resolved.get(op.radial_scale_param, 1.0) if op.radial_scale_param else 1.0
                measured_wall_mm = _compute_revolve_min_radial_wall_mm(op.profile_rz)
                if measured_wall_mm is not None:
                    scaled_wall_mm = measured_wall_mm * float(r_scale)
                    if scaled_wall_mm + 1e-4 < op.min_wall_mm:
                        raise ContractValidationError(
                            f"NEG-WG04: revolve radial wall thickness on '{part.part_id}' "
                            f"({scaled_wall_mm:.3f} mm after r_scale={r_scale:.3f}) violates "
                            f"min_wall_mm={op.min_wall_mm}.",
                            agent_fix_hint="Increase wall thickness or tighten radial_scale_param lower bound.",
                        )
        elif isinstance(op, ModifierOp):
            if op.kind == "mirror" and not op.source_part_id and op.child is None:
                raise ContractValidationError(
                    f"NEG-WG03: mirror part '{part.part_id}' requires source_part_id or child.",
                    agent_fix_hint="Set source_part_id to an existing part.",
                )
            if op.kind != "mirror" and op.child is None:
                raise ContractValidationError(
                    f"NEG-WG01: modifier '{op.kind}' on '{part.part_id}' requires inline child op.",
                    agent_fix_hint="Provide 'child' operator inside array/shell modifier.",
                )

        has_open_ring = any(s.kind == "open_boundary_ring" for s in smap.values())
        if (
            has_open_ring
            and isinstance(op, QuadLoftOp)
            and not (op.open_start_ring or op.open_end_ring)
        ):
            raise ContractValidationError(
                f"NEG-WG04 (NEG-BP05): part '{part.part_id}' exposes open_boundary_ring "
                "but quad_loft caps both ends.",
                agent_fix_hint="Enable open_start_ring=True or open_end_ring=True on quad_loft.",
            )

    for pid, part in parts_by_id.items():
        if part.attach_to:
            if part.attach_to not in parts_by_id:
                raise ContractValidationError(
                    f"NEG-WG03: part '{pid}' attaches to unknown part '{part.attach_to}'.",
                    agent_fix_hint="Declare parent part before referencing it in attach_to.",
                )
            adj[part.attach_to].append(pid)
            if part.attach_at and part.attach_at not in sockets_by_part[part.attach_to]:
                raise ContractValidationError(
                    f"NEG-WG03: socket '{part.attach_at}' missing on parent '{part.attach_to}'.",
                    agent_fix_hint="Declare matching socket on parent part.",
                )
        if isinstance(part.operator, ModifierOp) and part.operator.kind == "mirror":
            src_id = part.operator.source_part_id
            if src_id:
                if src_id not in parts_by_id:
                    raise ContractValidationError(
                        f"NEG-WG03: mirror source '{src_id}' missing for '{pid}'.",
                        agent_fix_hint="Reference a valid source_part_id.",
                    )
                adj[src_id].append(pid)

    for conn in blueprint.connections:
        if conn.parent_part_id not in parts_by_id or conn.child_part_id not in parts_by_id:
            raise ContractValidationError(
                f"NEG-WG03: connection '{conn.parent_part_id} -> {conn.child_part_id}' "
                "references unknown part.",
                agent_fix_hint="Ensure both parent_part_id and child_part_id exist in parts.",
            )
        adj[conn.parent_part_id].append(conn.child_part_id)
        p_dom = parts_by_id[conn.parent_part_id].domain_category
        c_dom = parts_by_id[conn.child_part_id].domain_category
        if (
            p_dom in HAIR_DOMAIN_CATEGORIES or c_dom in HAIR_DOMAIN_CATEGORIES
        ) and conn.connector_mode in BOOLEAN_SKIN_CONNECTORS:
            raise ContractValidationError(
                f"NEG-WG04 (NEG-BP06): hair connection '{conn.parent_part_id} -> {conn.child_part_id}' "
                f"cannot use '{conn.connector_mode}'.",
                agent_fix_hint="Use connector_mode='scalp_surface_attach' for hair parts.",
            )
        if conn.parent_socket and conn.parent_socket not in sockets_by_part[conn.parent_part_id]:
            raise ContractValidationError(
                f"NEG-WG03: parent_socket '{conn.parent_socket}' missing on '{conn.parent_part_id}'.",
                agent_fix_hint="Declare parent_socket on parent part.",
            )
        if conn.child_socket and conn.child_socket not in sockets_by_part[conn.child_part_id]:
            raise ContractValidationError(
                f"NEG-WG03: child_socket '{conn.child_socket}' missing on '{conn.child_part_id}'.",
                agent_fix_hint="Declare child_socket on child part.",
            )
        if conn.connector_mode == "seam_loop_bridge":
            if not conn.parent_socket or not conn.child_socket:
                raise ContractValidationError(
                    "NEG-WG03: seam_loop_bridge requires both parent_socket and child_socket.",
                    agent_fix_hint="Specify paired open_boundary_ring sockets.",
                )
            ps = sockets_by_part[conn.parent_part_id][conn.parent_socket]
            cs = sockets_by_part[conn.child_part_id][conn.child_socket]
            if ps.ring_vertex_count != cs.ring_vertex_count:
                raise ContractValidationError(
                    f"NEG-WG03: seam_loop_bridge ring_vertex_count mismatch "
                    f"({ps.ring_vertex_count} vs {cs.ring_vertex_count}).",
                    agent_fix_hint="Align ring_vertex_count on paired interface sockets.",
                )

    color: dict[str, int] = {pid: 0 for pid in parts_by_id}

    def _visit(u: str) -> bool:
        color[u] = 1
        for v in adj[u]:
            if color[v] == 1 or (color[v] == 0 and _visit(v)):
                return True
        color[u] = 2
        return False

    for pid in sorted(parts_by_id):
        if color[pid] == 0 and _visit(pid):
            raise ContractValidationError(
                f"NEG-WG03: cyclic part dependency detected involving '{pid}'.",
                agent_fix_hint="Break attachment/connection cycles so parts form a DAG.",
            )

    return resolved


def verify_with_wgp_if_available(
    blueprint: WgpGeoBlueprint,
    *,
    param_overrides: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Optionally cross-verify a ``WgpGeoBlueprint`` via Layer 0.5 ``wgp.geo_verifier`` if installed."""
    resolved = verify_wgp_geo_blueprint(blueprint, param_overrides=param_overrides)
    try:
        import importlib

        wgp_gv = importlib.import_module("wgp.geo_verifier")
        verify_fn = getattr(wgp_gv, "verify_geo_blueprint", None)
    except ImportError:
        verify_fn = None

    if callable(verify_fn):
        doc = blueprint.model_dump(mode="json", exclude_none=True)
        if doc.get("wgp_version") == "2.1":
            doc["wgp_version"] = "2.0.0"
        report = verify_fn(doc, param_overrides=param_overrides)
        if not getattr(report, "valid", True):
            violations = [
                f"{getattr(v, 'rule_id', 'WGP')}: {getattr(v, 'message', str(v))}"
                for v in getattr(report, "violations", ())
            ]
            raise ContractValidationError(
                f"Layer 0.5 wgp.geo_verifier rejected '{blueprint.blueprint_id}': "
                + "; ".join(violations),
                agent_fix_hint="Fix WGP-Geo schema/invariant violations reported by wgp.geo_verifier.",
            )
        return {"verifier": "wgp+synapse", "resolved_params": resolved}
    return {"verifier": "synapse", "resolved_params": resolved}


def format_wgp_geo_dsl(blueprint: WgpGeoBlueprint) -> str:
    """Serialize a ``WgpGeoBlueprint`` into compact, deterministic WGP-Geo DSL text."""
    b_str = json.dumps(list(blueprint.metric_bbox_m))
    lines = [
        f'@blueprint {blueprint.blueprint_id} [category: "{blueprint.category}", bbox_m: {b_str}] {{'
    ]
    for p in blueprint.params:
        lines.append(f"  @param {p.name} {json.dumps(p.model_dump(exclude_none=True))}")
    for c in blueprint.constraints:
        lines.append(f"  @constraint {json.dumps(c.model_dump(exclude_none=True))}")
    for part in blueprint.parts:
        payload = part.model_dump(exclude_none=True)
        lines.append(f"  @part {part.part_id} {json.dumps(payload, sort_keys=True)}")
    for conn in blueprint.connections:
        lines.append(f"  @connect {json.dumps(conn.model_dump(exclude_none=True), sort_keys=True)}")
    if blueprint.provenance is not None:
        lines.append(
            f"  @provenance {json.dumps(blueprint.provenance.model_dump(exclude_none=True), sort_keys=True)}"
        )
    lines.append("}")
    return "\n".join(lines) + "\n"


_BP_HEADER_RE = re.compile(
    r'^@blueprint\s+([A-Za-z0-9][A-Za-z0-9_.-]{0,127})\s+\[category:\s*"([^"]+)",\s*bbox_m:\s*(\[[^\]]+\])\]\s*\{$'
)


def parse_wgp_geo_dsl(dsl_text: str) -> WgpGeoBlueprint:
    """Parse compact WGP-Geo DSL text (or raw JSON) into a validated ``WgpGeoBlueprint``."""
    stripped = dsl_text.strip()
    if stripped.startswith("{"):
        return WgpGeoBlueprint.model_validate(json.loads(stripped))

    bp_id = ""
    category = ""
    bbox: tuple[float, float, float] = (0.1, 0.1, 0.1)
    params: list[dict[str, Any]] = []
    constraints: list[dict[str, Any]] = []
    parts: list[dict[str, Any]] = []
    connections: list[dict[str, Any]] = []
    provenance: dict[str, Any] | None = None

    for raw_line in stripped.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line == "}":
            continue
        if line.startswith("@blueprint "):
            m = _BP_HEADER_RE.match(line)
            if not m:
                raise ContractValidationError(
                    f"NEG-WG01: malformed @blueprint header: {line!r}",
                    agent_fix_hint='Use: @blueprint <id> [category: "<cat>", bbox_m: [x, y, z]] {',
                )
            bp_id, category = validate_safe_blueprint_id(m.group(1)), m.group(2)
            b_list = json.loads(m.group(3))
            bbox = (float(b_list[0]), float(b_list[1]), float(b_list[2]))
        elif line.startswith("@param "):
            _, _, rest = line.partition(" ")
            _, _, json_part = rest.strip().partition(" ")
            params.append(json.loads(json_part))
        elif line.startswith("@constraint "):
            _, _, json_part = line.partition(" ")
            constraints.append(json.loads(json_part))
        elif line.startswith("@part "):
            _, _, rest = line.partition(" ")
            pid, _, json_part = rest.strip().partition(" ")
            obj = json.loads(json_part)
            obj.setdefault("part_id", pid)
            parts.append(obj)
        elif line.startswith("@connect "):
            _, _, json_part = line.partition(" ")
            connections.append(json.loads(json_part))
        elif line.startswith("@provenance "):
            _, _, json_part = line.partition(" ")
            provenance = json.loads(json_part)
        else:
            raise ContractValidationError(
                f"NEG-WG01: unrecognized WGP-Geo DSL directive: {line!r}",
                agent_fix_hint="Use @blueprint, @param, @constraint, @part, @connect, or @provenance.",
            )

    payload: dict[str, Any] = {
        "wgp_version": "2.0.0",
        "schema_version": "wgp_geo_blueprint.v1",
        "blueprint_id": bp_id,
        "category": category,
        "metric_bbox_m": bbox,
        "params": params,
        "constraints": constraints,
        "parts": parts,
        "connections": connections,
    }
    if provenance is not None:
        payload["provenance"] = provenance
    return WgpGeoBlueprint.model_validate(payload)
