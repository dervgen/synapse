# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Shared Tier-1 I/O primitives for Synapse (hashing, glTF 2.0 GLB, Wavefront OBJ)."""

from __future__ import annotations

from synapse.io.glb import (
    CHUNK_BIN,
    CHUNK_JSON,
    GLB_MAGIC,
    GLB_MAGIC_BYTES,
    GLB_VERSION,
    pack_glb_chunks,
    parse_glb_chunks,
    parse_glb_chunks_bytes,
    read_glb_accessor,
    write_glb_chunks,
)
from synapse.io.hashing import sha256_bytes, sha256_file
from synapse.io.obj import parse_obj_text, read_obj_groups, read_obj_raw, write_obj_raw
from synapse.io.png import (
    PNG_MAGIC,
    RESOLUTION_TIER_MIN_PX,
    DecodedPngImage,
    decode_png_strict,
    encode_png_stdlib,
    write_png_stdlib,
)

__all__ = [
    "CHUNK_BIN",
    "CHUNK_JSON",
    "GLB_MAGIC",
    "GLB_MAGIC_BYTES",
    "GLB_VERSION",
    "PNG_MAGIC",
    "RESOLUTION_TIER_MIN_PX",
    "DecodedPngImage",
    "decode_png_strict",
    "encode_png_stdlib",
    "pack_glb_chunks",
    "parse_glb_chunks",
    "parse_glb_chunks_bytes",
    "parse_obj_text",
    "read_glb_accessor",
    "read_obj_groups",
    "read_obj_raw",
    "sha256_bytes",
    "sha256_file",
    "write_glb_chunks",
    "write_obj_raw",
    "write_png_stdlib",
]
