"""AI & procedural terrain heightfield synthesis, erosion, and TerrainIR/.flst export (PLAN-0266)."""

from synapse.terrain.generator import (
    FLST_MAGIC,
    FLST_VERSION,
    TerrainGenerationConfig,
    TerrainGenerationResult,
    apply_hydraulic_erosion,
    apply_thermal_erosion,
    build_terrain_ir_dict,
    export_flst_manifest_and_tiles,
    generate_terrain_bundle,
    synthesize_splatmap_rgba8,
)

__all__ = [
    "FLST_MAGIC",
    "FLST_VERSION",
    "TerrainGenerationConfig",
    "TerrainGenerationResult",
    "apply_hydraulic_erosion",
    "apply_thermal_erosion",
    "build_terrain_ir_dict",
    "export_flst_manifest_and_tiles",
    "generate_terrain_bundle",
    "synthesize_splatmap_rgba8",
]
