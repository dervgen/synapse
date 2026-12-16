"""Tests for Synapse AI/procedural terrain generator and TerrainIR/.flst export (POS-266-10)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
from synapse.terrain import (
    FLST_MAGIC,
    FLST_VERSION,
    TerrainGenerationConfig,
    generate_terrain_bundle,
)


def test_pos_266_10_generate_terrain_bundle_and_halo_continuity(tmp_path: Path) -> None:
    cfg = TerrainGenerationConfig(
        terrain_id="alpine_valley_01",
        name="AlpineValley",
        prompt="alpine mountain ridge overlooking glacial valley",
        seed=2026,
        tiles_per_axis=2,
        tile_cells=16,
        world_size_x=1024.0,
        world_size_z=512.0,
        amplitude_m=220.0,
        hydraulic_iterations=16,
        thermal_iterations=8,
        lod_count=2,
    )
    res_a = generate_terrain_bundle(cfg, output_dir=tmp_path, include_inline_arrays=True)
    res_b = generate_terrain_bundle(cfg, include_inline_arrays=False)

    # Deterministic output across runs.
    assert res_a.flst_sha256 == res_b.flst_sha256
    assert np.array_equal(res_a.heights, res_b.heights)
    assert np.all(np.isfinite(res_a.heights))
    assert res_a.heights.shape == (33, 33)
    assert res_a.splatmap_rgba8.shape == (33, 33, 4)

    # Verify canonical .flst v1 binary header.
    assert res_a.flst_bytes[:4] == FLST_MAGIC
    ver, tpa, tc, rx, rz, wx, wz, count = struct.unpack("<IIIIIffI", res_a.flst_bytes[4:36])
    assert ver == FLST_VERSION
    assert tpa == 2
    assert tc == 16
    assert rx == 33 and rz == 33
    assert wx == pytest.approx(1024.0)
    assert wz == pytest.approx(512.0)
    # 2 LODs * 4 tiles * 2 layers (height + splat) = 16 entries.
    assert count == 16
    assert len(res_a.tile_payloads) == 16

    # Verify exact (N+1) shared Halo boundary seam equality between tile (0,0) right edge and (1,0) left edge.
    t00 = np.frombuffer(res_a.tile_payloads["tiles/lod0/h_0_0.bin"], dtype="<f4").reshape(17, 17)
    t10 = np.frombuffer(res_a.tile_payloads["tiles/lod0/h_1_0.bin"], dtype="<f4").reshape(17, 17)
    assert np.array_equal(t00[:, -1], t10[:, 0])

    # Verify TerrainIR JSON written cleanly to disk.
    assert res_a.terrain_ir_path is not None and res_a.terrain_ir_path.exists()
    assert res_a.flst_path is not None and res_a.flst_path.exists()
    ir_loaded = json.loads(res_a.terrain_ir_path.read_text(encoding="utf-8"))
    assert ir_loaded["id"] == "alpine_valley_01"
    assert ir_loaded["tilesPerAxis"] == 2
    assert ir_loaded["tileCells"] == 16
    assert len(ir_loaded["layers"]) == 4
    assert len(ir_loaded["inlineHeights"]) == 33 * 33


def test_neg_266_10_invalid_config_fails_closed() -> None:
    with pytest.raises(ValueError, match="tiles_per_axis"):
        generate_terrain_bundle(TerrainGenerationConfig(tiles_per_axis=0))
    with pytest.raises(ValueError, match="world_size_x"):
        generate_terrain_bundle(TerrainGenerationConfig(world_size_x=-10.0))
