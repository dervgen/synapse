# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""CLI handlers for ``synapse terrain generate`` (PR-M106-02)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from synapse.cli.common import TraceContext, _run_with_json_mode
from synapse.terrain.generator import TerrainGenerationConfig, generate_terrain_bundle


def _cmd_terrain_generate(args: argparse.Namespace) -> dict[str, Any]:
    cfg = TerrainGenerationConfig(
        terrain_id=str(args.terrain_id),
        name=str(args.name),
        prompt=str(args.prompt),
        seed=int(args.seed),
        tiles_per_axis=int(args.tiles_per_axis),
        tile_cells=int(args.tile_cells),
        world_size_x=float(args.world_size_x),
        world_size_z=float(args.world_size_z),
        amplitude_m=float(args.amplitude_m),
        octaves=int(args.octaves),
        hydraulic_iterations=int(args.hydraulic_iterations),
        thermal_iterations=int(args.thermal_iterations),
        lod_count=int(args.lod_count),
    )
    out_dir = Path(str(args.out)) if args.out else None
    result = generate_terrain_bundle(
        cfg,
        output_dir=out_dir,
        include_inline_arrays=bool(args.include_inline),
    )
    return {
        "schema_version": result.terrain_ir["schema_version"],
        "generator_backend": result.terrain_ir["generator_backend"],
        "terrain_id": cfg.terrain_id,
        "flst_sha256": result.flst_sha256,
        "terrain_ir_path": str(result.terrain_ir_path) if result.terrain_ir_path else None,
        "flst_path": str(result.flst_path) if result.flst_path else None,
        "tile_count": len(result.tile_payloads),
        "terrain_ir": result.terrain_ir,
    }


def register_terrain_subparser(
    subparsers: argparse._SubParsersAction,  # type: ignore[type-arg]
    json_parent: argparse.ArgumentParser | None = None,
) -> argparse.ArgumentParser:
    """Register ``synapse terrain generate``."""
    parents = [json_parent] if json_parent is not None else []
    parser = subparsers.add_parser(
        "terrain",
        help="Deterministic TerrainIR / .flst terrain synthesis baseline",
        parents=parents,
    )
    sub = parser.add_subparsers(dest="terrain_command")

    gen = sub.add_parser(
        "generate", help="Generate procedural FBM baseline terrain bundle", parents=parents
    )
    gen.add_argument("--terrain-id", default="synapse_terrain_0")
    gen.add_argument("--name", default="SynapseGeneratedTerrain")
    gen.add_argument("--prompt", default="alpine mountain valley with rocky ridges")
    gen.add_argument("--seed", type=int, default=266)
    gen.add_argument("--tiles-per-axis", type=int, default=2)
    gen.add_argument("--tile-cells", type=int, default=16)
    gen.add_argument("--world-size-x", type=float, default=1024.0)
    gen.add_argument("--world-size-z", type=float, default=1024.0)
    gen.add_argument("--amplitude-m", type=float, default=180.0)
    gen.add_argument("--octaves", type=int, default=5)
    gen.add_argument("--hydraulic-iterations", type=int, default=24)
    gen.add_argument("--thermal-iterations", type=int, default=12)
    gen.add_argument("--lod-count", type=int, default=2)
    gen.add_argument("--out", default=None, help="Output directory for TerrainIR/.flst tiles")
    gen.add_argument("--include-inline", action="store_true")
    return parser  # type: ignore[no-any-return]


def dispatch_terrain(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: TraceContext,
    terrain_parser: argparse.ArgumentParser,
) -> int:
    """Dispatch ``synapse terrain`` subcommands."""
    if getattr(parsed, "terrain_command", None) == "generate":
        return _run_with_json_mode(_cmd_terrain_generate, parsed, json_mode, trace_ctx)
    terrain_parser.print_help()
    return 0


__all__ = [
    "dispatch_terrain",
    "register_terrain_subparser",
]
