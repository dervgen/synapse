"""Deterministic AI/procedural terrain generator with hydraulic/thermal erosion and TerrainIR/.flst output.

Emits canonical Layer-0 ``aether::asset_ir::TerrainIR`` JSON alongside byte-exact
``.flst`` v1 binary tile manifests and ``(N+1) x (N+1)`` shared-Halo tile payloads
consumable directly by ``wgp``, ``fulgur``, and ``caelum-core`` (`PLAN-0266` / `T266-10`).
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import ContractValidationError

FLST_MAGIC: bytes = b"FLST"
FLST_VERSION: int = 1
TERRAIN_PAGE_LAYER_HEIGHT: int = 0
TERRAIN_PAGE_LAYER_SPLAT: int = 1


@dataclass(frozen=True)
class TerrainGenerationConfig:
    """Configuration for deterministic terrain synthesis and tile cooking."""

    terrain_id: str = "synapse_terrain_0"
    name: str = "SynapseGeneratedTerrain"
    prompt: str = "alpine mountain valley with rocky ridges and grassy meadow"
    seed: int = 266
    tiles_per_axis: int = 2
    tile_cells: int = 16
    world_size_x: float = 1024.0
    world_size_z: float = 1024.0
    amplitude_m: float = 180.0
    octaves: int = 5
    hydraulic_iterations: int = 24
    thermal_iterations: int = 12
    talus_angle_deg: float = 38.0
    lod_count: int = 2
    biome_env_ref: str = ""
    foliage_pcg_ref: str = ""

    def validate(self) -> None:
        if not self.terrain_id:
            raise ContractValidationError("terrain_id must be non-empty")
        if self.tiles_per_axis < 1:
            raise ContractValidationError("tiles_per_axis must be >= 1")
        if self.tile_cells < 2:
            raise ContractValidationError("tile_cells must be >= 2")
        if not math.isfinite(self.world_size_x) or self.world_size_x <= 0.0:
            raise ContractValidationError("world_size_x must be finite and > 0")
        if not math.isfinite(self.world_size_z) or self.world_size_z <= 0.0:
            raise ContractValidationError("world_size_z must be finite and > 0")
        if not math.isfinite(self.amplitude_m) or self.amplitude_m <= 0.0:
            raise ContractValidationError("amplitude_m must be finite and > 0")
        if self.octaves < 1 or self.octaves > 12:
            raise ContractValidationError("octaves must be in [1, 12]")
        if self.lod_count < 1 or self.lod_count > 8:
            raise ContractValidationError("lod_count must be in [1, 8]")


@dataclass
class TerrainGenerationResult:
    """Outputs produced by :func:`generate_terrain_bundle`."""

    terrain_ir: dict[str, Any]
    heights: np.ndarray  # float32 (res_z, res_x)
    splatmap_rgba8: np.ndarray  # uint8 (res_z, res_x, 4)
    flst_bytes: bytes
    tile_payloads: dict[str, bytes] = field(default_factory=dict)
    flst_sha256: str = ""
    terrain_ir_path: Path | None = None
    flst_path: Path | None = None


def _prompt_to_seed_offset(prompt: str) -> int:
    digest = hashlib.sha256(prompt.strip().lower().encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def _synthesize_fbm_heightfield(
    res_x: int,
    res_z: int,
    *,
    amplitude_m: float,
    octaves: int,
    seed: int,
    prompt: str,
) -> np.ndarray:
    rng = np.random.default_rng((seed ^ _prompt_to_seed_offset(prompt)) & 0xFFFFFFFF)
    xs = np.linspace(0.0, 1.0, res_x, dtype=np.float64)
    zs = np.linspace(0.0, 1.0, res_z, dtype=np.float64)
    gx, gz = np.meshgrid(xs, zs)

    prompt_lower = prompt.lower()
    ridge_weight = (
        0.65 if any(k in prompt_lower for k in ("alpine", "ridge", "mountain", "cliff")) else 0.25
    )
    basin_weight = (
        0.45 if any(k in prompt_lower for k in ("valley", "canyon", "basin", "crater")) else 0.15
    )

    heights = np.zeros((res_z, res_x), dtype=np.float64)
    freq = 2.0
    amp = 0.55
    for _ in range(octaves):
        phase_x = float(rng.uniform(0.0, 2.0 * math.pi))
        phase_z = float(rng.uniform(0.0, 2.0 * math.pi))
        angle = float(rng.uniform(0.0, math.pi))
        rx = gx * math.cos(angle) - gz * math.sin(angle)
        rz = gx * math.sin(angle) + gz * math.cos(angle)
        wave = np.sin(rx * freq * 2.0 * math.pi + phase_x) * np.cos(
            rz * freq * 2.0 * math.pi + phase_z
        )
        ridged = 1.0 - np.abs(wave)
        heights += amp * ((1.0 - ridge_weight) * (0.5 * wave + 0.5) + ridge_weight * ridged)
        freq *= 2.02
        amp *= 0.5

    if basin_weight > 0.0:
        cx = gx - 0.5
        cz = gz - 0.5
        radial = np.sqrt(cx * cx + cz * cz)
        heights -= basin_weight * np.exp(-10.0 * radial * radial)

    h_min = float(np.min(heights))
    h_max = float(np.max(heights))
    span = max(h_max - h_min, 1e-6)
    normalized = (heights - h_min) / span
    return (normalized * amplitude_m).astype(np.float32)


def apply_thermal_erosion(
    heights: np.ndarray,
    *,
    cell_size_m: float,
    iterations: int = 12,
    talus_angle_deg: float = 38.0,
    rate: float = 0.35,
) -> np.ndarray:
    """Apply deterministic 4-neighbor thermal talus erosion on a float32 heightfield."""
    h = heights.astype(np.float32, copy=True)
    if iterations <= 0 or h.shape[0] < 3 or h.shape[1] < 3:
        return h

    talus = float(cell_size_m * math.tan(math.radians(max(5.0, min(80.0, talus_angle_deg)))))
    for _ in range(iterations):
        center = h[1:-1, 1:-1]
        d_up = center - h[:-2, 1:-1]
        d_dn = center - h[2:, 1:-1]
        d_lt = center - h[1:-1, :-2]
        d_rt = center - h[1:-1, 2:]

        excess = (
            np.maximum(0.0, d_up - talus)
            + np.maximum(0.0, d_dn - talus)
            + np.maximum(0.0, d_lt - talus)
            + np.maximum(0.0, d_rt - talus)
        )
        transfer = (rate * 0.25) * excess
        h[1:-1, 1:-1] = center - transfer
        h[:-2, 1:-1] += (rate * 0.25) * np.maximum(0.0, d_up - talus)
        h[2:, 1:-1] += (rate * 0.25) * np.maximum(0.0, d_dn - talus)
        h[1:-1, :-2] += (rate * 0.25) * np.maximum(0.0, d_lt - talus)
        h[1:-1, 2:] += (rate * 0.25) * np.maximum(0.0, d_rt - talus)
    return h


def apply_hydraulic_erosion(
    heights: np.ndarray,
    *,
    iterations: int = 24,
    rain_amount: float = 0.015,
    solubility: float = 0.12,
    evaporation: float = 0.45,
) -> np.ndarray:
    """Apply deterministic grid-based hydraulic rainfall/sediment erosion."""
    h = heights.astype(np.float32, copy=True)
    if iterations <= 0 or h.shape[0] < 3 or h.shape[1] < 3:
        return h

    water = np.zeros_like(h, dtype=np.float32)
    sediment = np.zeros_like(h, dtype=np.float32)

    for _ in range(iterations):
        water += rain_amount
        erode = np.minimum(h, solubility * water)
        h -= erode
        sediment += erode

        total = h + water
        avg_neighbors = 0.25 * (
            total[:-2, 1:-1] + total[2:, 1:-1] + total[1:-1, :-2] + total[1:-1, 2:]
        )
        diff = np.maximum(0.0, total[1:-1, 1:-1] - avg_neighbors)
        flow = np.minimum(water[1:-1, 1:-1], 0.5 * diff)
        sed_ratio = np.where(
            water[1:-1, 1:-1] > 1e-6, flow / np.maximum(water[1:-1, 1:-1], 1e-6), 0.0
        )
        sed_move = sediment[1:-1, 1:-1] * sed_ratio

        water[1:-1, 1:-1] -= flow
        sediment[1:-1, 1:-1] -= sed_move
        for sl in (
            (slice(None, -2), slice(1, -1)),
            (slice(2, None), slice(1, -1)),
            (slice(1, -1), slice(None, -2)),
            (slice(1, -1), slice(2, None)),
        ):
            water[sl] += 0.25 * flow
            sediment[sl] += 0.25 * sed_move

        deposit = evaporation * sediment
        h += deposit
        sediment -= deposit
        water *= 1.0 - evaporation

    h += sediment
    return h


def synthesize_splatmap_rgba8(
    heights: np.ndarray,
    *,
    cell_size_x: float,
    cell_size_z: float,
) -> np.ndarray:
    """Compute normalized 4-channel RGBA8 splatmap (grass, dirt, rock, snow) from slope & altitude."""
    grad_z, grad_x = np.gradient(heights.astype(np.float64), cell_size_z, cell_size_x)
    slope = np.sqrt(grad_x * grad_x + grad_z * grad_z)
    h_min = float(np.min(heights))
    h_max = float(np.max(heights))
    alt = (heights.astype(np.float64) - h_min) / max(h_max - h_min, 1e-5)

    w_rock = np.clip((slope - 0.35) * 1.8, 0.0, 1.0)
    w_snow = np.clip((alt - 0.68) * 3.2, 0.0, 1.0) * (1.0 - 0.65 * w_rock)
    w_grass = np.clip(1.0 - w_rock - w_snow - np.clip((alt - 0.45) * 1.4, 0.0, 0.6), 0.0, 1.0)
    w_dirt = np.maximum(0.0, 1.0 - (w_grass + w_rock + w_snow))

    total = np.maximum(w_grass + w_dirt + w_rock + w_snow, 1e-6)
    rgba = np.stack([w_grass / total, w_dirt / total, w_rock / total, w_snow / total], axis=-1)
    quantized = np.clip(np.rint(rgba * 255.0), 0.0, 255.0).astype(np.uint8)
    return quantized


def _downsample_tile_height(tile: np.ndarray, target_n: int) -> np.ndarray:
    src_h, src_w = tile.shape
    ys = np.linspace(0, src_h - 1, target_n)
    xs = np.linspace(0, src_w - 1, target_n)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    top = tile[np.ix_(y0, x0)] * (1.0 - wx) + tile[np.ix_(y0, x1)] * wx
    bot = tile[np.ix_(y1, x0)] * (1.0 - wx) + tile[np.ix_(y1, x1)] * wx
    return np.asarray(top * (1.0 - wy) + bot * wy, dtype=np.float32)


def _downsample_tile_splat(tile: np.ndarray, target_n: int) -> np.ndarray:
    src_h, src_w, _ = tile.shape
    ys = np.rint(np.linspace(0, src_h - 1, target_n)).astype(np.int64)
    xs = np.rint(np.linspace(0, src_w - 1, target_n)).astype(np.int64)
    return np.ascontiguousarray(tile[np.ix_(ys, xs)], dtype=np.uint8)


def export_flst_manifest_and_tiles(
    heights: np.ndarray,
    splatmap_rgba8: np.ndarray,
    *,
    tiles_per_axis: int,
    tile_cells: int,
    world_size_x: float,
    world_size_z: float,
    lod_count: int = 2,
) -> tuple[bytes, dict[str, bytes]]:
    """Slice ``(N+1) x (N+1)`` shared-Halo height/splat tiles and serialize canonical ``.flst`` v1 bytes."""
    res_z, res_x = heights.shape
    expected = tiles_per_axis * tile_cells + 1
    if res_x != expected or res_z != expected:
        raise ContractValidationError(
            f"heightfield shape ({res_z}, {res_x}) must equal ({expected}, {expected}) for (N+1) Halo slicing"
        )
    if splatmap_rgba8.shape != (res_z, res_x, 4):
        raise ContractValidationError("splatmap_rgba8 must have shape (res_z, res_x, 4)")

    entries: list[tuple[int, int, int, int, int, int, int, int, str]] = []
    payloads: dict[str, bytes] = {}

    for lod in range(lod_count):
        lod_cells = max(1, tile_cells >> lod)
        sample_n = lod_cells + 1
        for tz in range(tiles_per_axis):
            z0 = tz * tile_cells
            z1 = z0 + tile_cells + 1
            for tx in range(tiles_per_axis):
                x0 = tx * tile_cells
                x1 = x0 + tile_cells + 1

                h_tile = np.ascontiguousarray(heights[z0:z1, x0:x1], dtype=np.float32)
                s_tile = np.ascontiguousarray(splatmap_rgba8[z0:z1, x0:x1, :], dtype=np.uint8)
                if sample_n != tile_cells + 1:
                    h_tile = _downsample_tile_height(h_tile, sample_n)
                    s_tile = _downsample_tile_splat(s_tile, sample_n)

                h_path = f"tiles/lod{lod}/h_{tx}_{tz}.bin"
                h_bytes = h_tile.astype("<f4", copy=False).tobytes()
                payloads[h_path] = h_bytes
                entries.append(
                    (
                        tx,
                        tz,
                        lod,
                        TERRAIN_PAGE_LAYER_HEIGHT,
                        sample_n,
                        sample_n,
                        0,
                        len(h_bytes),
                        h_path,
                    )
                )

                s_path = f"tiles/lod{lod}/s_{tx}_{tz}.bin"
                s_bytes = s_tile.tobytes()
                payloads[s_path] = s_bytes
                entries.append(
                    (
                        tx,
                        tz,
                        lod,
                        TERRAIN_PAGE_LAYER_SPLAT,
                        sample_n,
                        sample_n,
                        0,
                        len(s_bytes),
                        s_path,
                    )
                )

    buf = bytearray()
    buf.extend(FLST_MAGIC)
    buf.extend(
        struct.pack(
            "<IIIIIffI",
            FLST_VERSION,
            tiles_per_axis,
            tile_cells,
            res_x,
            res_z,
            float(world_size_x),
            float(world_size_z),
            len(entries),
        )
    )
    for tx, tz, lod, layer, sx, sz, offset, length, path in entries:
        path_bytes = path.encode("utf-8")
        buf.extend(
            struct.pack(
                "<IIHHIIQII",
                tx,
                tz,
                lod,
                layer,
                sx,
                sz,
                offset,
                length,
                len(path_bytes),
            )
        )
        buf.extend(path_bytes)

    return bytes(buf), payloads


def build_terrain_ir_dict(
    config: TerrainGenerationConfig,
    heights: np.ndarray,
    splatmap_rgba8: np.ndarray,
    *,
    flst_manifest_uri: str,
    flpk_archive_uri: str,
    include_inline_arrays: bool = False,
) -> dict[str, Any]:
    """Build a canonical ``aether::asset_ir::TerrainIR`` JSON-compatible dictionary."""
    res_z, res_x = heights.shape
    h_min = float(np.min(heights))
    h_max = float(np.max(heights))
    ir: dict[str, Any] = {
        "schema_version": "synapse.terrain_ir.v1",
        "generator_backend": "procedural_fbm_baseline",
        "id": config.terrain_id,
        "name": config.name,
        "nodeIndex": -1,
        "sectorOriginMeters": [0.0, 0.0, 0.0],
        "worldSizeXz": [float(config.world_size_x), float(config.world_size_z)],
        "resolutionX": int(res_x),
        "resolutionZ": int(res_z),
        "tilesPerAxis": int(config.tiles_per_axis),
        "tileCells": int(config.tile_cells),
        "heightMinM": h_min,
        "heightMaxM": max(h_max, h_min + 1e-3),
        "heightScale": 1.0,
        "patchGridSize": 32,
        "skirtDepthM": 2.0,
        "lodDistances": [128.0, 320.0, 768.0, 1792.0, 4096.0],
        "flstManifestUri": flst_manifest_uri,
        "flpkArchiveUri": flpk_archive_uri,
        "blendMode": 1,
        "layers": [
            {
                "name": "MeadowGrass",
                "materialIndex": -1,
                "physicsMaterialIndex": -1,
                "surfaceTag": "grass",
                "uvScale": 24.0,
                "baseColor": [0.22, 0.41, 0.16],
                "roughness": 0.78,
                "metallic": 0.0,
                "normalStrength": 1.0,
                "detailUvScale": 96.0,
                "detailNormalStrength": 0.35,
                "detailRoughnessVariance": 0.12,
                "heightBlendContrast": 0.25,
                "slopeMinDeg": 0.0,
                "slopeMaxDeg": 35.0,
                "altitudeMinM": -1000.0,
                "altitudeMaxM": 10000.0,
                "enableStochasticTiling": True,
            },
            {
                "name": "SoilDirt",
                "materialIndex": -1,
                "physicsMaterialIndex": -1,
                "surfaceTag": "dirt",
                "uvScale": 20.0,
                "baseColor": [0.38, 0.31, 0.22],
                "roughness": 0.86,
                "metallic": 0.0,
                "normalStrength": 1.0,
                "detailUvScale": 80.0,
                "detailNormalStrength": 0.35,
                "detailRoughnessVariance": 0.15,
                "heightBlendContrast": 0.25,
                "slopeMinDeg": 0.0,
                "slopeMaxDeg": 50.0,
                "altitudeMinM": -1000.0,
                "altitudeMaxM": 10000.0,
                "enableStochasticTiling": True,
            },
            {
                "name": "AlpineRock",
                "materialIndex": -1,
                "physicsMaterialIndex": -1,
                "surfaceTag": "rock",
                "uvScale": 12.0,
                "baseColor": [0.42, 0.41, 0.39],
                "roughness": 0.88,
                "metallic": 0.0,
                "normalStrength": 1.15,
                "detailUvScale": 64.0,
                "detailNormalStrength": 0.45,
                "detailRoughnessVariance": 0.18,
                "heightBlendContrast": 0.3,
                "slopeMinDeg": 25.0,
                "slopeMaxDeg": 90.0,
                "altitudeMinM": -1000.0,
                "altitudeMaxM": 10000.0,
                "enableStochasticTiling": True,
            },
            {
                "name": "HighlandSnow",
                "materialIndex": -1,
                "physicsMaterialIndex": -1,
                "surfaceTag": "snow",
                "uvScale": 18.0,
                "baseColor": [0.88, 0.91, 0.95],
                "roughness": 0.42,
                "metallic": 0.0,
                "normalStrength": 0.65,
                "detailUvScale": 72.0,
                "detailNormalStrength": 0.2,
                "detailRoughnessVariance": 0.08,
                "heightBlendContrast": 0.2,
                "slopeMinDeg": 0.0,
                "slopeMaxDeg": 45.0,
                "altitudeMinM": 0.0,
                "altitudeMaxM": 10000.0,
                "enableStochasticTiling": True,
            },
        ],
        "physicalAtlasBudgetMb": 256,
        "enablePagedResidency": True,
        "useTileOnlyPhysics": True,
        "enableDynamicNavRebake": True,
        "enableVirtualAtlas": True,
        "castShadows": True,
    }
    if config.biome_env_ref:
        ir["biomeEnvRef"] = config.biome_env_ref
    if config.foliage_pcg_ref:
        ir["foliagePcgRef"] = config.foliage_pcg_ref
    if include_inline_arrays:
        ir["inlineHeights"] = heights.reshape(-1).astype(float).tolist()
        ir["inlineSplatmap"] = splatmap_rgba8.reshape(-1).astype(int).tolist()
    return ir


def generate_terrain_bundle(
    config: TerrainGenerationConfig,
    *,
    output_dir: Path | None = None,
    include_inline_arrays: bool = False,
) -> TerrainGenerationResult:
    """Run full deterministic prompt -> heightfield -> erosion -> splatmap -> TerrainIR/.flst pipeline."""
    config.validate()
    res = config.tiles_per_axis * config.tile_cells + 1
    cell_x = config.world_size_x / float(res - 1)
    cell_z = config.world_size_z / float(res - 1)

    heights = _synthesize_fbm_heightfield(
        res,
        res,
        amplitude_m=config.amplitude_m,
        octaves=config.octaves,
        seed=config.seed,
        prompt=config.prompt,
    )
    heights = apply_hydraulic_erosion(heights, iterations=config.hydraulic_iterations)
    heights = apply_thermal_erosion(
        heights,
        cell_size_m=0.5 * (cell_x + cell_z),
        iterations=config.thermal_iterations,
        talus_angle_deg=config.talus_angle_deg,
    )
    splatmap = synthesize_splatmap_rgba8(heights, cell_size_x=cell_x, cell_size_z=cell_z)

    flst_bytes, tile_payloads = export_flst_manifest_and_tiles(
        heights,
        splatmap,
        tiles_per_axis=config.tiles_per_axis,
        tile_cells=config.tile_cells,
        world_size_x=config.world_size_x,
        world_size_z=config.world_size_z,
        lod_count=config.lod_count,
    )
    flst_sha256 = hashlib.sha256(flst_bytes).hexdigest()

    flst_uri = f"{config.terrain_id}.flst"
    flpk_uri = f"{config.terrain_id}.flpk"
    terrain_ir = build_terrain_ir_dict(
        config,
        heights,
        splatmap,
        flst_manifest_uri=flst_uri,
        flpk_archive_uri=flpk_uri,
        include_inline_arrays=include_inline_arrays,
    )

    terrain_ir_path: Path | None = None
    flst_path: Path | None = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        terrain_ir_path = output_dir / f"{config.terrain_id}.terrain_ir.json"
        flst_path = output_dir / flst_uri
        terrain_ir_path.write_text(json.dumps(terrain_ir, indent=2), encoding="utf-8")
        flst_path.write_bytes(flst_bytes)
        for rel_path, blob in tile_payloads.items():
            tile_file = output_dir / rel_path
            tile_file.parent.mkdir(parents=True, exist_ok=True)
            tile_file.write_bytes(blob)

    return TerrainGenerationResult(
        terrain_ir=terrain_ir,
        heights=heights,
        splatmap_rgba8=splatmap,
        flst_bytes=flst_bytes,
        tile_payloads=tile_payloads,
        flst_sha256=flst_sha256,
        terrain_ir_path=terrain_ir_path,
        flst_path=flst_path,
    )
