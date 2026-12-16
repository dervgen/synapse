# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Static formal invariant verifier for WGP-Geo v1.0 3D modeling blueprints (SYN-RFC-0078 / PLAN-0265).

Migrated from Layer 0.5 ``wgp.geo_verifier`` into ``synapse.recon.wgp_geo`` with zero runtime
dependency on ``wgp``. Enforces pre-compilation structural, parametric, topological, and
domain-routing invariants without GPU, mesh-kernel, or network dependencies:

  - NEG-WG01: JSON Schema Draft-07 & parameter domain / X-1 constraint expression check.
  - NEG-WG02: Organic detail domain routing guard (prevents toy primitive collapse on head/hand/hair).
  - NEG-WG03: Part/connection DAG acyclicity & paired socket ring-vertex compatibility.
  - NEG-WG04: Revolve wall-thickness, open-boundary protection (NEG-BP05), and hair isolation (NEG-BP06).
  - NEG-BP03 / NEG-265-06: Anti-distillation provenance & NB3 multiplane ExitCode 42 guard.
"""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jsonschema import Draft7Validator

from synapse.errors import AntiDistillationViolationError, ContractValidationError, ExitCode

WGP_GEO_SCHEMA_FILENAME = "wgp_geo_blueprint.schema.json"
NB3_ANTI_DISTILLATION_EXIT_CODE: int = int(ExitCode.ANTI_DISTILLATION_VIOLATION)

ORGANIC_DETAIL_CATEGORIES: frozenset[str] = frozenset(
    {"head_detail", "hand_detail", "hair_groom", "hair_clumps"}
)
HAIR_CATEGORIES: frozenset[str] = frozenset({"hair_groom", "hair_clumps"})
SKIN_BOOLEAN_CONNECTORS: frozenset[str] = frozenset({"seam_loop_bridge", "sdf_smooth_union"})


@dataclass(frozen=True)
class GeoBlueprintViolation:
    """Single formal invariant violation detected in a WGP-Geo blueprint."""

    rule_id: str
    message: str
    part_id: str = ""


@dataclass(frozen=True)
class GeoVerificationReport:
    """Result of running ``verify_geo_blueprint`` on a WGP-Geo document."""

    valid: bool
    blueprint_id: str
    resolved_params: dict[str, float] = field(default_factory=dict)
    violations: list[GeoBlueprintViolation] = field(default_factory=list)


def get_wgp_geo_schema_path(schema_dir: Path | None = None) -> Path:
    """Return the canonical local path to ``wgp_geo_blueprint.schema.json``."""
    base_dir = schema_dir if schema_dir is not None else Path(__file__).resolve().parent
    return base_dir / WGP_GEO_SCHEMA_FILENAME


def load_wgp_geo_schema(schema_dir: Path | None = None) -> dict[str, Any]:
    """Load and parse the local ``wgp_geo_blueprint.schema.json`` Draft-07 schema."""
    schema_path = get_wgp_geo_schema_path(schema_dir)
    if not schema_path.is_file():
        raise FileNotFoundError(f"Schema {WGP_GEO_SCHEMA_FILENAME!r} not found at {schema_path}")
    data = json.loads(schema_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {schema_path}")
    return data


def _load_geo_schema_validator(
    schema_dir: Path | None = None,
    *,
    check_schema: bool = False,
) -> Draft7Validator:
    """Build a Draft-07 validator from the local ``synapse.recon.wgp_geo`` schema."""
    root = load_wgp_geo_schema(schema_dir)
    if check_schema:
        Draft7Validator.check_schema(root)

    schema_path = get_wgp_geo_schema_path(schema_dir)
    docs: dict[str, dict[str, Any]] = {
        WGP_GEO_SCHEMA_FILENAME: root,
        schema_path.resolve().as_uri(): root,
    }
    if "$id" in root:
        docs[str(root["$id"])] = root

    try:
        from referencing import Registry, Resource

        resources = [(key, Resource.from_contents(doc)) for key, doc in docs.items()]
        registry: Any = Registry().with_resources(resources)
        return Draft7Validator(root, registry=registry)
    except ImportError:
        return Draft7Validator(root)


_WORD_AND_RE = re.compile(r"\bAND\b", re.IGNORECASE)
_WORD_OR_RE = re.compile(r"\bOR\b", re.IGNORECASE)
_WORD_NOT_RE = re.compile(r"\bNOT\b", re.IGNORECASE)
_WORD_TRUE_RE = re.compile(r"\btrue\b", re.IGNORECASE)
_WORD_FALSE_RE = re.compile(r"\bfalse\b", re.IGNORECASE)
_BANG_NOT_RE = re.compile(r"(?<![=!<>])!(?!=)")


def _eval_constraint_expr(expr: str, env: dict[str, float]) -> bool:
    """Safely evaluate a WGP-Geo X-1 boolean/comparison constraint expression via Python AST."""
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("Constraint expression must be a non-empty string")
    py_expr = expr.strip()
    py_expr = py_expr.replace("&&", " and ").replace("||", " or ")
    py_expr = _BANG_NOT_RE.sub(" not ", py_expr)
    py_expr = _WORD_AND_RE.sub("and", py_expr)
    py_expr = _WORD_OR_RE.sub("or", py_expr)
    py_expr = _WORD_NOT_RE.sub("not", py_expr)
    py_expr = _WORD_TRUE_RE.sub("True", py_expr)
    py_expr = _WORD_FALSE_RE.sub("False", py_expr)

    tree = ast.parse(py_expr, mode="eval")

    def _walk(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float | bool):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise KeyError(f"Unknown parameter '{node.id}' in constraint expression")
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
            lhs = float(_walk(node.left))
            rhs = float(_walk(node.right))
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
                if isinstance(op, ast.Eq):
                    ok = abs(cur - nxt) <= 1e-9
                elif isinstance(op, ast.NotEq):
                    ok = abs(cur - nxt) > 1e-9
                elif isinstance(op, ast.Lt):
                    ok = cur < nxt
                elif isinstance(op, ast.LtE):
                    ok = cur <= nxt
                elif isinstance(op, ast.Gt):
                    ok = cur > nxt
                elif isinstance(op, ast.GtE):
                    ok = cur >= nxt
                else:
                    raise ValueError(f"Unsupported comparison op '{type(op).__name__}'")
                if not ok:
                    return False
                cur = nxt
            return True
        raise ValueError(f"Unsupported AST construct '{type(node).__name__}' in WGP-Geo constraint")

    return bool(_walk(tree))


def _check_revolve_wall(op_doc: dict[str, Any], part_id: str) -> list[GeoBlueprintViolation]:
    issues: list[GeoBlueprintViolation] = []
    pts = op_doc.get("profile_rz", [])
    radii = [float(p[0]) for p in pts]
    if any(r < 0.0 for r in radii) or max(radii, default=0.0) <= 1e-6:
        issues.append(
            GeoBlueprintViolation(
                rule_id="NEG-WG04",
                part_id=part_id,
                message="Revolve profile_rz requires r >= 0 and max(r) > 0.",
            )
        )
        return issues

    min_wall_mm = float(op_doc.get("min_wall_mm", 0.0) or 0.0)
    if min_wall_mm > 0.0 and len(pts) >= 5:
        segs: list[tuple[float, float, float, float]] = []
        for i in range(len(pts) - 1):
            r0, y0 = float(pts[i][0]), float(pts[i][1])
            r1, y1 = float(pts[i + 1][0]), float(pts[i + 1][1])
            if abs(y1 - y0) > 1e-7 and (r0 > 1e-5 or r1 > 1e-5):
                segs.append((r0, y0, r1, y1))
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
        if min_wall_m is not None and (min_wall_m * 1000.0) + 1e-4 < min_wall_mm:
            issues.append(
                GeoBlueprintViolation(
                    rule_id="NEG-WG04",
                    part_id=part_id,
                    message=(
                        f"Revolve radial wall thickness {min_wall_m * 1000.0:.2f} mm "
                        f"is below declared min_wall_mm={min_wall_mm:.2f} mm."
                    ),
                )
            )
    return issues


def _normalize_blueprint_version(doc: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(doc)
    if normalized.get("wgp_version") == "2.1":
        normalized["wgp_version"] = "2.0.0"
    return normalized


def verify_geo_blueprint(
    doc: dict[str, Any],
    *,
    param_overrides: dict[str, float] | None = None,
    schema_dir: Path | None = None,
) -> GeoVerificationReport:
    """Validate a ``wgp_geo_blueprint.v1`` document against schema and formal invariants."""
    normalized_doc = _normalize_blueprint_version(doc)
    violations: list[GeoBlueprintViolation] = []
    bp_id = str(normalized_doc.get("blueprint_id", "<unknown>"))

    validator = _load_geo_schema_validator(schema_dir=schema_dir)
    schema_errors = sorted(validator.iter_errors(normalized_doc), key=lambda e: list(e.path))
    for err in schema_errors:
        loc = ".".join(str(x) for x in err.path) or "<root>"
        violations.append(
            GeoBlueprintViolation(
                rule_id="NEG-WG01",
                message=f"Schema error at {loc}: {err.message}",
            )
        )
    if violations:
        return GeoVerificationReport(valid=False, blueprint_id=bp_id, violations=violations)

    prov = normalized_doc.get("provenance")
    if isinstance(prov, dict):
        src = str(prov.get("source", "")).lower()
        if prov.get("training_allowed") is True and any(
            tok in src for tok in ("nano_banana", "gemini", "ai_generated_web")
        ):
            violations.append(
                GeoBlueprintViolation(
                    rule_id="NEG-BP03",
                    part_id="",
                    message=(
                        f"NEG-BP03: provenance source={src!r} cannot set training_allowed=true."
                    ),
                )
            )

    # 1. Resolve parameters & check bounds / X-1 constraints (NEG-WG01)
    resolved_params: dict[str, float] = {}
    overrides = param_overrides or {}
    for pdef in normalized_doc.get("params", []):
        pname = str(pdef["name"])
        val = float(overrides.get(pname, pdef["default_value"]))
        pmin = pdef.get("min_value")
        pmax = pdef.get("max_value")
        if pmin is not None and val < float(pmin) - 1e-9:
            violations.append(
                GeoBlueprintViolation(
                    rule_id="NEG-WG01",
                    message=f"Parameter '{pname}'={val} violates min_value={pmin}.",
                )
            )
        if pmax is not None and val > float(pmax) + 1e-9:
            violations.append(
                GeoBlueprintViolation(
                    rule_id="NEG-WG01",
                    message=f"Parameter '{pname}'={val} violates max_value={pmax}.",
                )
            )
        resolved_params[pname] = val

    for cdef in normalized_doc.get("constraints", []):
        expr_str = str(cdef["expression"])
        try:
            if not _eval_constraint_expr(expr_str, resolved_params):
                msg = str(cdef.get("message") or f"Constraint failed: {expr_str}")
                violations.append(GeoBlueprintViolation(rule_id="NEG-WG01", message=msg))
        except Exception as exc:
            violations.append(
                GeoBlueprintViolation(
                    rule_id="NEG-WG01",
                    message=f"Invalid constraint expression '{expr_str}': {exc}",
                )
            )

    # 2. Index parts & sockets, enforce domain routing & open/hair guards (NEG-WG02, NEG-WG04)
    parts_by_id: dict[str, dict[str, Any]] = {}
    sockets_by_part: dict[str, dict[str, dict[str, Any]]] = {}
    adj: dict[str, list[str]] = {}

    for part in normalized_doc.get("parts", []):
        pid = str(part["part_id"])
        if pid in parts_by_id:
            violations.append(
                GeoBlueprintViolation(
                    rule_id="NEG-WG03",
                    part_id=pid,
                    message=f"Duplicate part_id '{pid}'.",
                )
            )
            continue
        parts_by_id[pid] = part
        adj[pid] = []

        smap: dict[str, dict[str, Any]] = {}
        for sock in part.get("sockets", []):
            sname = str(sock["socket_name"])
            if not sname.startswith("socket_") or len(sname) <= len("socket_"):
                violations.append(
                    GeoBlueprintViolation(
                        rule_id="NEG-WG01",
                        part_id=pid,
                        message=f"Socket '{sname}' must use canonical 'socket_<stem>' prefix.",
                    )
                )
            smap[sname] = sock
        sockets_by_part[pid] = smap

        dom = str(part.get("domain_category", "generic_rigid"))
        topo = str(part.get("topology_policy", "strict"))
        op_doc = part["operator"]
        op_type = str(op_doc["op"])

        if dom in HAIR_CATEGORIES and topo == "strict":
            violations.append(
                GeoBlueprintViolation(
                    rule_id="NEG-WG04",
                    part_id=pid,
                    message=f"NEG-BP06: Hair part '{pid}' cannot use watertight 'strict' topology.",
                )
            )

        if dom in ORGANIC_DETAIL_CATEGORIES:
            is_mirror = op_type == "modifier" and op_doc.get("kind") == "mirror"
            if op_type not in {"template_prior", "field_leaf"} and not is_mirror:
                violations.append(
                    GeoBlueprintViolation(
                        rule_id="NEG-WG02",
                        part_id=pid,
                        message=(
                            f"Organic detail category '{dom}' on part '{pid}' cannot collapse "
                            f"to symbolic op='{op_type}'; use 'template_prior' or 'field_leaf'."
                        ),
                    )
                )

        if op_type == "revolve":
            violations.extend(_check_revolve_wall(op_doc, pid))
        elif op_type == "modifier":
            mkind = str(op_doc.get("kind"))
            if mkind == "mirror":
                if not op_doc.get("source_part_id") and not op_doc.get("child"):
                    violations.append(
                        GeoBlueprintViolation(
                            rule_id="NEG-WG03",
                            part_id=pid,
                            message="Mirror modifier requires either 'source_part_id' or 'child'.",
                        )
                    )
            elif not op_doc.get("child"):
                violations.append(
                    GeoBlueprintViolation(
                        rule_id="NEG-WG01",
                        part_id=pid,
                        message=f"Modifier '{mkind}' on part '{pid}' requires inline 'child' op.",
                    )
                )

        # Open boundary ring protection (NEG-BP05)
        has_open_ring_socket = any(
            s.get("kind", "open_boundary_ring") == "open_boundary_ring" for s in smap.values()
        )
        if (
            has_open_ring_socket
            and op_type == "quad_loft"
            and not (op_doc.get("open_start_ring") or op_doc.get("open_end_ring"))
        ):
            violations.append(
                GeoBlueprintViolation(
                    rule_id="NEG-WG04",
                    part_id=pid,
                    message=(
                        f"NEG-BP05: Part '{pid}' exposes an open_boundary_ring socket "
                        "but quad_loft caps both ends."
                    ),
                )
            )

    # 3. Build dependency edges & check socket compatibility / hair connectors (NEG-WG03, NEG-WG04)
    for pid, part in parts_by_id.items():
        attach_to = part.get("attach_to")
        if attach_to:
            parent_id = str(attach_to)
            if parent_id not in parts_by_id:
                violations.append(
                    GeoBlueprintViolation(
                        rule_id="NEG-WG03",
                        part_id=pid,
                        message=f"attach_to references unknown part '{parent_id}'.",
                    )
                )
            else:
                adj[parent_id].append(pid)
                attach_at = part.get("attach_at")
                if attach_at and str(attach_at) not in sockets_by_part[parent_id]:
                    violations.append(
                        GeoBlueprintViolation(
                            rule_id="NEG-WG03",
                            part_id=pid,
                            message=(
                                f"attach_at socket '{attach_at}' not declared on parent '{parent_id}'."
                            ),
                        )
                    )
        op_doc = part["operator"]
        if op_doc["op"] == "modifier" and op_doc.get("kind") == "mirror":
            src_id = op_doc.get("source_part_id")
            if src_id:
                if str(src_id) not in parts_by_id:
                    violations.append(
                        GeoBlueprintViolation(
                            rule_id="NEG-WG03",
                            part_id=pid,
                            message=f"Mirror source_part_id '{src_id}' does not exist.",
                        )
                    )
                else:
                    adj[str(src_id)].append(pid)

    for conn in normalized_doc.get("connections", []):
        p_id = str(conn["parent_part_id"])
        c_id = str(conn["child_part_id"])
        mode = str(conn["connector_mode"])
        if p_id not in parts_by_id or c_id not in parts_by_id:
            violations.append(
                GeoBlueprintViolation(
                    rule_id="NEG-WG03",
                    message=f"Connection '{p_id} -> {c_id}' references undefined part.",
                )
            )
            continue
        adj[p_id].append(c_id)

        c_dom = str(parts_by_id[c_id].get("domain_category", "generic_rigid"))
        p_dom = str(parts_by_id[p_id].get("domain_category", "generic_rigid"))
        if (
            c_dom in HAIR_CATEGORIES or p_dom in HAIR_CATEGORIES
        ) and mode in SKIN_BOOLEAN_CONNECTORS:
            violations.append(
                GeoBlueprintViolation(
                    rule_id="NEG-WG04",
                    part_id=c_id,
                    message=(
                        f"NEG-BP06: Hair connection '{p_id} -> {c_id}' cannot use '{mode}'; "
                        "use 'scalp_surface_attach'."
                    ),
                )
            )

        ps_name = conn.get("parent_socket")
        cs_name = conn.get("child_socket")
        if ps_name and str(ps_name) not in sockets_by_part[p_id]:
            violations.append(
                GeoBlueprintViolation(
                    rule_id="NEG-WG03",
                    part_id=p_id,
                    message=f"Connection parent_socket '{ps_name}' missing on '{p_id}'.",
                )
            )
        if cs_name and str(cs_name) not in sockets_by_part[c_id]:
            violations.append(
                GeoBlueprintViolation(
                    rule_id="NEG-WG03",
                    part_id=c_id,
                    message=f"Connection child_socket '{cs_name}' missing on '{c_id}'.",
                )
            )
        if mode == "seam_loop_bridge":
            if not ps_name or not cs_name:
                violations.append(
                    GeoBlueprintViolation(
                        rule_id="NEG-WG03",
                        part_id=c_id,
                        message="seam_loop_bridge requires both parent_socket and child_socket.",
                    )
                )
            elif str(ps_name) in sockets_by_part[p_id] and str(cs_name) in sockets_by_part[c_id]:
                ps = sockets_by_part[p_id][str(ps_name)]
                cs = sockets_by_part[c_id][str(cs_name)]
                pv = int(ps.get("ring_vertex_count", 16))
                cv = int(cs.get("ring_vertex_count", 16))
                if pv != cv:
                    violations.append(
                        GeoBlueprintViolation(
                            rule_id="NEG-WG03",
                            part_id=c_id,
                            message=(
                                f"seam_loop_bridge ring_vertex_count mismatch: "
                                f"{p_id}.{ps_name}={pv} vs {c_id}.{cs_name}={cv}."
                            ),
                        )
                    )

    # 4. 3-color DFS cycle check across part assembly DAG (NEG-WG03)
    color: dict[str, int] = {pid: 0 for pid in parts_by_id}

    def _has_cycle(u: str) -> bool:
        color[u] = 1
        for v in adj.get(u, []):
            if color[v] == 1:
                return True
            if color[v] == 0 and _has_cycle(v):
                return True
        color[u] = 2
        return False

    for pid in sorted(parts_by_id):
        if color[pid] == 0 and _has_cycle(pid):
            violations.append(
                GeoBlueprintViolation(
                    rule_id="NEG-WG03",
                    part_id=pid,
                    message="Cyclic dependency detected in WGP-Geo part attachment/connection graph.",
                )
            )
            break

    return GeoVerificationReport(
        valid=len(violations) == 0,
        blueprint_id=bp_id,
        resolved_params=resolved_params,
        violations=violations,
    )


def compile_nb3_multiplane_cards(
    layers_manifest: dict[str, Any],
    *,
    fov_y_deg: float = 45.0,
    aspect_ratio: float = 16.0 / 9.0,
) -> dict[str, Any]:
    """Compile NB3 multiplane 2.5D matte cards with pinhole unprojection & ExitCode 42 guard.

    Enforces ``NEG-265-06`` / ``RFC 0146`` anti-distillation fail-closed lock:
    if ``training_allowed`` is ``True`` on the manifest or any layer, raises
    :class:`AntiDistillationViolationError` with exit code ``42``
    (``NB3_ANTI_DISTILLATION_EXIT_CODE``).
    """
    if layers_manifest.get("training_allowed") is True:
        raise AntiDistillationViolationError(
            "NEG-265-06: Anti-distillation violation — NB3 multiplane manifest cannot set "
            f"training_allowed=True (ExitCode {NB3_ANTI_DISTILLATION_EXIT_CODE}).",
            agent_fix_hint="Set training_allowed=False on all NB3 manifests and layers.",
            details={
                "exit_code": NB3_ANTI_DISTILLATION_EXIT_CODE,
                "field": "manifest.training_allowed",
            },
        )
    if layers_manifest.get("commercial_allowed") is False:
        raise ContractValidationError(
            "Compliance violation: manifest.commercial_allowed must be True for NB3 multiplane cards.",
            agent_fix_hint="Set commercial_allowed=True for commercial-clean NB3 matte cards.",
        )

    if not math.isfinite(fov_y_deg) or fov_y_deg <= 1.0 or fov_y_deg >= 175.0:
        raise ContractValidationError(
            f"Camera fov_y_deg must be finite and in (1, 175) degrees, got {fov_y_deg!r}.",
            agent_fix_hint="Provide a perspective camera vertical FOV in (1, 175) degrees.",
        )
    if not math.isfinite(aspect_ratio) or aspect_ratio <= 0.0:
        raise ContractValidationError(
            f"Camera aspect_ratio must be finite and > 0, got {aspect_ratio!r}.",
            agent_fix_hint="Provide a positive camera aspect ratio (e.g. 16/9).",
        )

    raw_layers = layers_manifest.get("layers")
    if not isinstance(raw_layers, list) or not raw_layers:
        raise ContractValidationError(
            "NB3 multiplane manifest must contain a non-empty 'layers' list.",
            agent_fix_hint="Provide at least one layer entry with layer_id and z_distance_m/depth_m.",
        )

    tan_half = math.tan(math.radians(fov_y_deg) * 0.5)
    seen_ids: set[str] = set()
    cards: list[dict[str, Any]] = []

    for idx, layer in enumerate(raw_layers):
        if not isinstance(layer, dict):
            raise ContractValidationError(
                f"Layer at index {idx} must be a mapping.",
                agent_fix_hint="Provide dict entries in manifest['layers'].",
            )
        layer_id = str(layer.get("layer_id") or "").strip()
        if not layer_id:
            raise ContractValidationError(
                f"NB3 layer at index {idx} requires a non-empty 'layer_id'.",
                agent_fix_hint="Assign unique non-empty layer_id strings.",
            )
        if layer.get("training_allowed") is True:
            raise AntiDistillationViolationError(
                f"NEG-265-06: Anti-distillation violation — NB3 layer '{layer_id}' cannot set "
                f"training_allowed=True (ExitCode {NB3_ANTI_DISTILLATION_EXIT_CODE}).",
                agent_fix_hint="Set training_allowed=False on every NB3 layer.",
                details={
                    "exit_code": NB3_ANTI_DISTILLATION_EXIT_CODE,
                    "layer_id": layer_id,
                    "field": "layer.training_allowed",
                },
            )
        if layer.get("commercial_allowed") is False:
            raise ContractValidationError(
                f"Compliance violation: NB3 layer '{layer_id}' has commercial_allowed=False.",
                agent_fix_hint="Set commercial_allowed=True for commercial-clean NB3 layers.",
            )
        if layer_id in seen_ids:
            raise ContractValidationError(
                f"Duplicate NB3 layer_id '{layer_id}'.",
                agent_fix_hint="Ensure every layer in the manifest has a unique layer_id.",
            )
        seen_ids.add(layer_id)

        raw_depth = layer.get("z_distance_m", layer.get("depth_m"))
        if raw_depth is None:
            raise ContractValidationError(
                f"NB3 layer '{layer_id}' requires 'z_distance_m' or 'depth_m'.",
                agent_fix_hint="Specify positive camera-space depth in meters.",
            )
        depth_m = float(raw_depth)
        if not math.isfinite(depth_m) or depth_m <= 0.0:
            raise ContractValidationError(
                f"NB3 layer '{layer_id}' depth must be finite and > 0, got {depth_m!r}.",
                agent_fix_hint="Provide positive depth in meters.",
            )

        world_height_m = 2.0 * depth_m * tan_half
        world_width_m = aspect_ratio * world_height_m
        cards.append(
            {
                "layer_id": layer_id,
                "rgba_uri": str(layer.get("rgba_uri", layer.get("rgba_png_path", ""))),
                "z_distance_m": depth_m,
                "world_width_m": world_width_m,
                "world_height_m": world_height_m,
                "training_allowed": False,
                "commercial_allowed": True,
                "keep_as_matte_card": bool(layer.get("keep_as_matte_card", True)),
            }
        )

    cards.sort(key=lambda item: float(item["z_distance_m"]), reverse=True)
    return {
        "schema_version": "nb3_multiplane_cards.v1",
        "stack_id": str(layers_manifest.get("stack_id", "nb3_stack")),
        "source_provider": str(layers_manifest.get("source_provider", "gemini-nano-banana-3")),
        "training_allowed": False,
        "commercial_allowed": True,
        "anti_distillation_exit_code": NB3_ANTI_DISTILLATION_EXIT_CODE,
        "depth_order": "far_to_near",
        "camera": {
            "fov_y_deg": float(fov_y_deg),
            "aspect_ratio": float(aspect_ratio),
        },
        "cards": cards,
    }


__all__ = [
    "HAIR_CATEGORIES",
    "NB3_ANTI_DISTILLATION_EXIT_CODE",
    "ORGANIC_DETAIL_CATEGORIES",
    "SKIN_BOOLEAN_CONNECTORS",
    "WGP_GEO_SCHEMA_FILENAME",
    "GeoBlueprintViolation",
    "GeoVerificationReport",
    "compile_nb3_multiplane_cards",
    "get_wgp_geo_schema_path",
    "load_wgp_geo_schema",
    "verify_geo_blueprint",
]
