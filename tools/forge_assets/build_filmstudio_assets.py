#!/usr/bin/env python3
"""
build_filmstudio_assets.py — Generates valid standard glTF 2.0 Binary (.glb)
models for all FilmStudio script cases (environments, characters, props) into
explicit ``--output-dir`` target directories (no hardcoded cross-repo write paths).
"""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Any

_SYNAPSE_PYTHON_DIR = Path(__file__).resolve().parents[2] / "python"
if _SYNAPSE_PYTHON_DIR.is_dir() and str(_SYNAPSE_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_SYNAPSE_PYTHON_DIR))

from synapse.io.glb import pack_glb_chunks  # noqa: E402


def build_box_glb(
    name: str,
    min_x: float,
    min_y: float,
    min_z: float,
    max_x: float,
    max_y: float,
    max_z: float,
    color: list[float] | tuple[float, ...],
    metallic: float = 0.1,
    roughness: float = 0.8,
) -> bytes:
    """Constructs a strictly compliant glTF 2.0 Binary (.glb) file for a 3D box."""
    # 6 faces * 4 vertices = 24 vertices
    vertices = []
    # Front (+Z)
    vertices.extend(
        [
            [min_x, min_y, max_z, 0, 0, 1, 0, 0],
            [max_x, min_y, max_z, 0, 0, 1, 1, 0],
            [max_x, max_y, max_z, 0, 0, 1, 1, 1],
            [min_x, max_y, max_z, 0, 0, 1, 0, 1],
        ]
    )
    # Back (-Z)
    vertices.extend(
        [
            [max_x, min_y, min_z, 0, 0, -1, 0, 0],
            [min_x, min_y, min_z, 0, 0, -1, 1, 0],
            [min_x, max_y, min_z, 0, 0, -1, 1, 1],
            [max_x, max_y, min_z, 0, 0, -1, 0, 1],
        ]
    )
    # Top (+Y)
    vertices.extend(
        [
            [min_x, max_y, max_z, 0, 1, 0, 0, 0],
            [max_x, max_y, max_z, 0, 1, 0, 1, 0],
            [max_x, max_y, min_z, 0, 1, 0, 1, 1],
            [min_x, max_y, min_z, 0, 1, 0, 0, 1],
        ]
    )
    # Bottom (-Y)
    vertices.extend(
        [
            [min_x, min_y, min_z, 0, -1, 0, 0, 0],
            [max_x, min_y, min_z, 0, -1, 0, 1, 0],
            [max_x, min_y, max_z, 0, -1, 0, 1, 1],
            [min_x, min_y, max_z, 0, -1, 0, 0, 1],
        ]
    )
    # Right (+X)
    vertices.extend(
        [
            [max_x, min_y, max_z, 1, 0, 0, 0, 0],
            [max_x, min_y, min_z, 1, 0, 0, 1, 0],
            [max_x, max_y, min_z, 1, 0, 0, 1, 1],
            [max_x, max_y, max_z, 1, 0, 0, 0, 1],
        ]
    )
    # Left (-X)
    vertices.extend(
        [
            [min_x, min_y, min_z, -1, 0, 0, 0, 0],
            [min_x, min_y, max_z, -1, 0, 0, 1, 0],
            [min_x, max_y, max_z, -1, 0, 0, 1, 1],
            [min_x, max_y, min_z, -1, 0, 0, 0, 1],
        ]
    )

    indices = []
    for face in range(6):
        base = face * 4
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    idx_bytes = struct.pack(f"<{len(indices)}H", *indices)
    pos_bytes = b"".join(struct.pack("<3f", v[0], v[1], v[2]) for v in vertices)
    norm_bytes = b"".join(struct.pack("<3f", v[3], v[4], v[5]) for v in vertices)
    uv_bytes = b"".join(struct.pack("<2f", v[6], v[7]) for v in vertices)

    bin_data = idx_bytes + pos_bytes + norm_bytes + uv_bytes
    bin_pad = (4 - (len(bin_data) % 4)) % 4
    bin_data += b"\x00" * bin_pad

    idx_len = len(idx_bytes)
    pos_len = len(pos_bytes)
    norm_len = len(norm_bytes)
    uv_len = len(uv_bytes)

    gltf = {
        "asset": {
            "version": "2.0",
            "generator": "FilmStudio Case Asset Builder",
            "copyright": "DervGen sautille-stroke",
        },
        "scene": 0,
        "scenes": [{"name": f"{name}_scene", "nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0}],
        "materials": [
            {
                "name": f"{name}_pbr_material",
                "pbrMetallicRoughness": {
                    "baseColorFactor": color,
                    "metallicFactor": metallic,
                    "roughnessFactor": roughness,
                },
            }
        ],
        "meshes": [
            {
                "name": f"{name}_mesh",
                "primitives": [
                    {
                        "attributes": {"POSITION": 1, "NORMAL": 2, "TEXCOORD_0": 3},
                        "indices": 0,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(bin_data)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": idx_len, "target": 34963},
            {"buffer": 0, "byteOffset": idx_len, "byteLength": pos_len, "target": 34962},
            {"buffer": 0, "byteOffset": idx_len + pos_len, "byteLength": norm_len, "target": 34962},
            {
                "buffer": 0,
                "byteOffset": idx_len + pos_len + norm_len,
                "byteLength": uv_len,
                "target": 34962,
            },
        ],
        "accessors": [
            {
                "bufferView": 0,
                "byteOffset": 0,
                "componentType": 5123,
                "count": len(indices),
                "type": "SCALAR",
            },
            {
                "bufferView": 1,
                "byteOffset": 0,
                "componentType": 5126,
                "count": len(vertices),
                "type": "VEC3",
                "min": [min_x, min_y, min_z],
                "max": [max_x, max_y, max_z],
            },
            {
                "bufferView": 2,
                "byteOffset": 0,
                "componentType": 5126,
                "count": len(vertices),
                "type": "VEC3",
            },
            {
                "bufferView": 3,
                "byteOffset": 0,
                "componentType": 5126,
                "count": len(vertices),
                "type": "VEC2",
            },
        ],
    }

    return pack_glb_chunks(gltf, bin_data)


# Models specification
MODELS_CATALOGUE = [
    # Environments (6)
    {
        "subpath": "environments/set_interrogation_room.glb",
        "name": "set_interrogation_room",
        "dims": (-2.5, 0.0, -2.0, 2.5, 3.0, 2.0),
        "color": [0.22, 0.24, 0.28, 1.0],
        "metallic": 0.1,
        "roughness": 0.9,
    },
    {
        "subpath": "environments/set_bistro_corner.glb",
        "name": "set_bistro_corner",
        "dims": (-4.0, 0.0, -4.0, 4.0, 4.0, 4.0),
        "color": [0.58, 0.52, 0.45, 1.0],
        "metallic": 0.05,
        "roughness": 0.85,
    },
    {
        "subpath": "environments/set_sponza_atrium_mini.glb",
        "name": "set_sponza_atrium_mini",
        "dims": (-6.0, 0.0, -3.0, 6.0, 8.0, 3.0),
        "color": [0.85, 0.82, 0.76, 1.0],
        "metallic": 0.0,
        "roughness": 0.6,
    },
    {
        "subpath": "environments/set_cyber_tang_chamber.glb",
        "name": "set_cyber_tang_chamber",
        "dims": (-3.0, 0.0, -2.5, 3.0, 3.5, 2.5),
        "color": [0.12, 0.38, 0.42, 1.0],
        "metallic": 0.5,
        "roughness": 0.35,
    },
    {
        "subpath": "environments/set_interrogation_room_police.glb",
        "name": "set_interrogation_room_police",
        "dims": (-2.8, 0.0, -2.2, 2.8, 3.0, 2.2),
        "color": [0.25, 0.28, 0.32, 1.0],
        "metallic": 0.15,
        "roughness": 0.88,
    },
    {
        "subpath": "environments/set_mansion_banquet_hall.glb",
        "name": "set_mansion_banquet_hall",
        "dims": (-7.5, 0.0, -5.0, 7.5, 6.0, 5.0),
        "color": [0.75, 0.62, 0.25, 1.0],
        "metallic": 0.3,
        "roughness": 0.4,
    },
    # Characters (2)
    {
        "subpath": "characters/mannequin_ybot.glb",
        "name": "mannequin_ybot",
        "dims": (-0.25, 0.0, -0.2, 0.25, 1.8, 0.2),
        "color": [0.35, 0.55, 0.90, 1.0],
        "metallic": 0.1,
        "roughness": 0.5,
    },
    {
        "subpath": "characters/mannequin_xbot.glb",
        "name": "mannequin_xbot",
        "dims": (-0.25, 0.0, -0.2, 0.25, 1.8, 0.2),
        "color": [0.85, 0.28, 0.35, 1.0],
        "metallic": 0.1,
        "roughness": 0.5,
    },
    # Props (10 + extras)
    {
        "subpath": "props/prop_table_metal.glb",
        "name": "prop_table_metal",
        "dims": (-0.8, 0.0, -0.4, 0.8, 0.75, 0.4),
        "color": [0.65, 0.68, 0.72, 1.0],
        "metallic": 0.7,
        "roughness": 0.3,
    },
    {
        "subpath": "props/prop_chair_folding.glb",
        "name": "prop_chair_folding",
        "dims": (-0.25, 0.0, -0.25, 0.25, 0.85, 0.25),
        "color": [0.28, 0.30, 0.32, 1.0],
        "metallic": 0.5,
        "roughness": 0.5,
    },
    {
        "subpath": "props/prop_weapon_pistol.glb",
        "name": "prop_weapon_pistol",
        "dims": (-0.02, 0.0, -0.11, 0.02, 0.14, 0.11),
        "color": [0.12, 0.12, 0.14, 1.0],
        "metallic": 0.8,
        "roughness": 0.25,
    },
    {
        "subpath": "props/prop_briefcase.glb",
        "name": "prop_briefcase",
        "dims": (-0.22, 0.0, -0.08, 0.22, 0.35, 0.08),
        "color": [0.42, 0.26, 0.16, 1.0],
        "metallic": 0.2,
        "roughness": 0.65,
    },
    {
        "subpath": "props/prop_case_files.glb",
        "name": "prop_case_files",
        "dims": (-0.16, 0.0, -0.12, 0.16, 0.05, 0.12),
        "color": [0.88, 0.82, 0.68, 1.0],
        "metallic": 0.0,
        "roughness": 0.95,
    },
    {
        "subpath": "props/prop_cyber_tang_blade.glb",
        "name": "prop_cyber_tang_blade",
        "dims": (-0.04, 0.0, -0.03, 0.04, 1.05, 0.03),
        "color": [0.15, 0.85, 0.92, 1.0],
        "metallic": 0.9,
        "roughness": 0.15,
    },
    {
        "subpath": "props/prop_dragon_king_card.glb",
        "name": "prop_dragon_king_card",
        "dims": (-0.043, 0.0, -0.027, 0.043, 0.002, 0.027),
        "color": [0.08, 0.08, 0.10, 1.0],
        "metallic": 0.6,
        "roughness": 0.2,
    },
    {
        "subpath": "props/prop_quantum_key.glb",
        "name": "prop_quantum_key",
        "dims": (-0.03, 0.0, -0.03, 0.03, 0.18, 0.03),
        "color": [0.72, 0.25, 0.88, 1.0],
        "metallic": 0.6,
        "roughness": 0.25,
    },
    {
        "subpath": "props/prop_usb_drive_encrypted.glb",
        "name": "prop_usb_drive_encrypted",
        "dims": (-0.01, 0.0, -0.03, 0.01, 0.015, 0.03),
        "color": [0.78, 0.80, 0.82, 1.0],
        "metallic": 0.85,
        "roughness": 0.2,
    },
    {
        "subpath": "props/prop_wine_glass.glb",
        "name": "prop_wine_glass",
        "dims": (-0.045, 0.0, -0.045, 0.045, 0.22, 0.045),
        "color": [0.88, 0.92, 0.95, 0.8],
        "metallic": 0.05,
        "roughness": 0.1,
    },
]


def build_assets_to_dirs(target_dirs: list[Path]) -> dict[str, Any]:
    """Generate all catalog GLB assets and models_manifest.json into *target_dirs*."""
    if not target_dirs:
        raise ValueError("At least one --output-dir is required.")
    resolved_dirs = [d.expanduser().resolve() for d in target_dirs]

    manifest_entries: list[dict[str, Any]] = []

    for entry in MODELS_CATALOGUE:
        dims_raw = entry["dims"]
        assert isinstance(dims_raw, (list, tuple))
        dims = [float(x) for x in dims_raw]
        color_raw = entry["color"]
        assert isinstance(color_raw, (list, tuple))
        color = [float(x) for x in color_raw]
        subpath = str(entry["subpath"])
        name = str(entry["name"])
        metallic_raw = entry["metallic"]
        roughness_raw = entry["roughness"]
        assert isinstance(metallic_raw, (int, float))
        assert isinstance(roughness_raw, (int, float))
        glb_bytes = build_box_glb(
            name,
            dims[0],
            dims[1],
            dims[2],
            dims[3],
            dims[4],
            dims[5],
            color,
            float(metallic_raw),
            float(roughness_raw),
        )
        sha256 = hashlib.sha256(glb_bytes).hexdigest()

        manifest_entries.append(
            {
                "assetPath": subpath,
                "name": name,
                "sizeBytes": len(glb_bytes),
                "sha256": sha256,
                "dimensions": list(dims),
                "color": color,
            }
        )

        for base_dir in resolved_dirs:
            file_path = base_dir / subpath
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_bytes(glb_bytes)

    models_manifest: dict[str, Any] = {
        "version": "1.0.0",
        "totalModels": len(manifest_entries),
        "models": manifest_entries,
    }
    for base_dir in resolved_dirs:
        m_file = base_dir / "models_manifest.json"
        m_file.write_text(json.dumps(models_manifest, indent=2) + "\n", encoding="utf-8")
    return models_manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate workshop-film placeholder GLB assets into explicit output directories."
    )
    parser.add_argument(
        "--output-dir",
        action="append",
        required=True,
        type=Path,
        help="Destination directory (repeatable). Cross-repo paths are never hardcoded.",
    )
    args = parser.parse_args(argv)
    manifest = build_assets_to_dirs(list(args.output_dir))
    print(f"Built {manifest['totalModels']} GLB assets into {len(args.output_dir)} target dir(s).")


if __name__ == "__main__":
    main()
