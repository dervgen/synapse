# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""WGP-Geo v1.0 deterministic 3D modeling DSL, operators, and compiler (SYN-RFC-0078)."""

from __future__ import annotations

from synapse.recon.wgp_geo.compiler import (
    CompiledWgpAsset,
    WgpGeoCompiler,
    compile_wgp_geo_blueprint,
)
from synapse.recon.wgp_geo.schema import (
    BooleanOp,
    ExtrudeOp,
    FieldLeafOp,
    GeoConnection,
    GeoConstraint,
    GeoOperator,
    GeoParamDef,
    GeoPart,
    GeoSocket,
    ModifierOp,
    PrimOp,
    QuadLoftOp,
    RevolveOp,
    TemplatePriorOp,
    WgpGeoBlueprint,
    format_wgp_geo_dsl,
    parse_wgp_geo_dsl,
    verify_wgp_geo_blueprint,
)

__all__ = [
    "BooleanOp",
    "CompiledWgpAsset",
    "ExtrudeOp",
    "FieldLeafOp",
    "GeoConnection",
    "GeoConstraint",
    "GeoOperator",
    "GeoParamDef",
    "GeoPart",
    "GeoSocket",
    "ModifierOp",
    "PrimOp",
    "QuadLoftOp",
    "RevolveOp",
    "TemplatePriorOp",
    "WgpGeoBlueprint",
    "WgpGeoCompiler",
    "compile_wgp_geo_blueprint",
    "format_wgp_geo_dsl",
    "parse_wgp_geo_dsl",
    "verify_wgp_geo_blueprint",
]
