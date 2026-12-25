# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Niantic SPZ v2 wire codec & COLMAP/OpenCV <-> canonical glTF 3DGS conversions."""

from __future__ import annotations

import math
import struct
import zlib
from typing import Any

import numpy as np

from synapse.errors import ContractValidationError
from synapse.recon.gs_quantizer import GaussianSplatCloud
from synapse.render_core.coord_bridge import (
    CoordConvention,
    normalize_coord_convention,
    with_coord_system,
)

SPZ_MAGIC = 0x5053474E  # b"NGSP"
SPZ_VERSION = 2
SPZ_HEADER_FMT = "<IIIBBBB"
SPZ_COLOR_SCALE = 0.15
SPZ_SH_DIM_FOR_DEGREE: dict[int, int] = {0: 0, 1: 3, 2: 8, 3: 15}

# Exact spherical harmonic degree 1..3 sign flips under 180-deg X rotation
# (OpenCV/COLMAP RDF <-> Canonical glTF RUB: x'=x, y'=-y, z'=-z; matches Niantic SPZ).
_OPENCV_TO_CANONICAL_SH_SIGNS: np.ndarray = np.array(
    [
        -1.0,
        -1.0,
        1.0,  # degree 1 (3)
        -1.0,
        1.0,
        1.0,
        -1.0,
        1.0,  # degree 2 (5)
        -1.0,
        1.0,
        -1.0,
        -1.0,
        1.0,
        -1.0,
        1.0,  # degree 3 (7)
    ],
    dtype=np.float32,
)


def _infer_sh_degree(sh_band_count: int) -> int:
    if sh_band_count <= 0:
        return 0
    if sh_band_count <= 3:
        return 1
    if sh_band_count <= 8:
        return 2
    return 3


def _normalize_quats_wxyz(rots: np.ndarray) -> np.ndarray:
    arr = np.asarray(rots, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-8, norms, 1.0)
    out = np.where(norms > 1e-8, arr / safe, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    return np.asarray(out, dtype=np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid mapping logit opacity -> linear [0, 1]."""
    arr = np.asarray(x, dtype=np.float64)
    pos = arr >= 0.0
    out = np.empty_like(arr, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    ez = np.exp(arr[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out.astype(np.float32)


def _logit(p: np.ndarray) -> np.ndarray:
    """Numerically stable inverse sigmoid mapping linear opacity [0, 1] -> logit."""
    clamped = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(clamped / (1.0 - clamped)).astype(np.float32)


def _linear_to_log_scale(scales: np.ndarray) -> np.ndarray:
    """Convert positive linear Gaussian scales -> log-scale."""
    return np.log(np.maximum(np.asarray(scales, dtype=np.float64), 1e-8)).astype(np.float32)


def _log_to_linear_scale(log_scales: np.ndarray) -> np.ndarray:
    """Convert log-scale Gaussian scales -> positive linear scales."""
    return np.exp(np.clip(np.asarray(log_scales, dtype=np.float64), -20.0, 20.0)).astype(np.float32)


_SH_ROTATION_SUPPORTED_PRESETS: frozenset[CoordConvention] = frozenset(
    {CoordConvention.DERVGEN_CANONICAL, CoordConvention.OPENCV}
)


def convert_3dgs_cloud_convention(
    cloud: GaussianSplatCloud,
    source: CoordConvention | Any,
    target: CoordConvention | Any = CoordConvention.DERVGEN_CANONICAL,
) -> GaussianSplatCloud:
    """Convert a 3DGS cloud (positions, WXYZ rotations, anisotropic scales, SH) via ``aether.coord.with_coord_system``.

    Transforms Gaussian covariance ``Sigma = R diag(s^2) R^T`` consistently across
    axis permutations and unit scale ratios (``src_mpu / dst_mpu``). Higher-order SH
    (``sh_rest``) fails closed with :class:`ContractValidationError` outside
    ``{DERVGEN_CANONICAL, OPENCV}`` where exact Wigner-D rotation is not implemented.
    """
    src = normalize_coord_convention(source)
    dst = normalize_coord_convention(target)
    if src == dst or cloud.num_gaussians == 0:
        return cloud

    sh_rest = cloud.sh_rest.copy() if cloud.sh_rest is not None else None
    if (
        sh_rest is not None
        and int(sh_rest.shape[1]) > 0
        and (src not in _SH_ROTATION_SUPPORTED_PRESETS or dst not in _SH_ROTATION_SUPPORTED_PRESETS)
    ):
        raise ContractValidationError(
            f"convert_3dgs_cloud_convention cannot convert non-empty sh_rest "
            f"({int(sh_rest.shape[1])} bands) between {src.value} and {dst.value}: "
            f"full Wigner-D SH rotation is only implemented for DERVGEN_CANONICAL <-> OPENCV.",
            agent_fix_hint=(
                "Drop higher-order SH (set sh_rest=None / DC-only) when converting outside "
                "{DERVGEN_CANONICAL, OPENCV}, or keep higher-order SH in DERVGEN_CANONICAL / OPENCV."
            ),
        )

    xyz = np.asarray(cloud.xyz, dtype=np.float32)
    scales = np.asarray(cloud.scales, dtype=np.float64).copy()
    rots_wxyz = _normalize_quats_wxyz(cloud.rotations)
    rots_xyzw = np.concatenate([rots_wxyz[:, 1:4], rots_wxyz[:, 0:1]], axis=-1).astype(np.float32)

    if src != CoordConvention.DERVGEN_CANONICAL:
        with with_coord_system(src) as cf:
            xyz = np.asarray(cf.transform_points(xyz, to_canonical=True), dtype=np.float32)
            rots_xyzw = np.asarray(
                cf.transform_quats_xyzw(rots_xyzw, to_canonical=True), dtype=np.float32
            )
            src_basis_abs = np.abs(
                np.asarray(cf.convention.basis_rows, dtype=np.float64).reshape((3, 3))
            )
            src_mpu = float(cf.convention.meters_per_unit)
            scales = (scales @ src_basis_abs.T) * src_mpu
        if src == CoordConvention.OPENCV and sh_rest is not None and sh_rest.shape[1] > 0:
            k = min(int(sh_rest.shape[1]), len(_OPENCV_TO_CANONICAL_SH_SIGNS))
            sh_rest[:, :k, :] = sh_rest[:, :k, :] * _OPENCV_TO_CANONICAL_SH_SIGNS[:k][None, :, None]

    if dst != CoordConvention.DERVGEN_CANONICAL:
        with with_coord_system(dst) as cf:
            xyz = np.asarray(cf.transform_points(xyz, to_canonical=False), dtype=np.float32)
            rots_xyzw = np.asarray(
                cf.transform_quats_xyzw(rots_xyzw, to_canonical=False), dtype=np.float32
            )
            dst_basis_abs = np.abs(
                np.asarray(cf.convention.basis_rows, dtype=np.float64).reshape((3, 3))
            )
            dst_mpu = float(cf.convention.meters_per_unit)
            scales = (scales @ dst_basis_abs) / dst_mpu
        if dst == CoordConvention.OPENCV and sh_rest is not None and sh_rest.shape[1] > 0:
            k = min(int(sh_rest.shape[1]), len(_OPENCV_TO_CANONICAL_SH_SIGNS))
            sh_rest[:, :k, :] = sh_rest[:, :k, :] * _OPENCV_TO_CANONICAL_SH_SIGNS[:k][None, :, None]

    rots_out_wxyz = _normalize_quats_wxyz(
        np.concatenate([rots_xyzw[:, 3:4], rots_xyzw[:, 0:3]], axis=-1)
    )
    return GaussianSplatCloud(
        xyz=xyz,
        sh_dc=cloud.sh_dc.astype(np.float32).copy(),
        sh_rest=sh_rest.astype(np.float32) if sh_rest is not None else None,
        scales=scales.astype(np.float32),
        rotations=rots_out_wxyz,
        opacities=cloud.opacities.astype(np.float32).copy(),
    )


def _pack_spz_quats_3b(rots_wxyz: np.ndarray) -> np.ndarray:
    """Pack unit quaternions (WXYZ) into Niantic SPZ v2 3x uint8 biased XYZ (folding w >= 0)."""
    q = _normalize_quats_wxyz(rots_wxyz)
    flip = np.where(q[:, 0:1] < 0.0, -1.0, 1.0).astype(np.float32)
    q_pos = q * flip
    xyz_u8 = np.clip(np.rint(q_pos[:, 1:4] * 127.5 + 127.5), 0.0, 255.0)
    return np.asarray(xyz_u8, dtype=np.uint8)


def _unpack_spz_quats_3b(packed: np.ndarray) -> np.ndarray:
    """Reconstruct normalized WXYZ quaternions from Niantic SPZ v2 3x uint8 XYZ components."""
    xyz = (packed.astype(np.float32) / 127.5) - 1.0
    sq = np.sum(xyz * xyz, axis=-1, keepdims=True)
    over = sq > 1.0
    xyz = np.where(over, xyz / np.sqrt(np.maximum(sq, 1e-8)), xyz)
    w = np.sqrt(np.maximum(1.0 - np.sum(xyz * xyz, axis=-1, keepdims=True), 0.0))
    return _normalize_quats_wxyz(np.concatenate([w, xyz], axis=-1))


def _pack_int24_le(values_i32: np.ndarray) -> bytes:
    """Pack signed 24-bit integer array into 3-byte little-endian stream."""
    clamped = np.clip(values_i32, -(1 << 23), (1 << 23) - 1).astype(np.int32).reshape(-1)
    u32 = clamped.astype(np.uint32)
    out = np.empty((u32.size, 3), dtype=np.uint8)
    out[:, 0] = (u32 & 0xFF).astype(np.uint8)
    out[:, 1] = ((u32 >> 8) & 0xFF).astype(np.uint8)
    out[:, 2] = ((u32 >> 16) & 0xFF).astype(np.uint8)
    return out.tobytes()


def _unpack_int24_le(raw: bytes, offset: int, count: int) -> np.ndarray:
    """Decode *count* signed 24-bit little-endian integers starting at *offset*."""
    b = np.frombuffer(raw, dtype=np.uint8, count=count * 3, offset=offset).reshape(count, 3)
    val = (
        b[:, 0].astype(np.int32)
        | (b[:, 1].astype(np.int32) << 8)
        | (b[:, 2].astype(np.int32) << 16)
    )
    neg = (val & 0x800000) != 0
    val = np.where(neg, val - 0x1000000, val)
    return val.astype(np.int32)


def _quantize_spz_sh(sh_rest: np.ndarray, sh_deg: int) -> np.ndarray:
    """Quantize SH degrees 1..3 using Niantic SPZ v2 bucketed uint8 encoding."""
    n = sh_rest.shape[0]
    dim = SPZ_SH_DIM_FOR_DEGREE[sh_deg]
    padded = np.zeros((n, dim, 3), dtype=np.float32)
    k_copy = min(int(sh_rest.shape[1]), dim)
    if k_copy > 0:
        padded[:, :k_copy, :] = sh_rest[:, :k_copy, :]
    q_raw = np.clip(np.rint(padded * 128.0 + 128.0), 0.0, 255.0).astype(np.int32)
    if dim >= 3:
        q_raw[:, :3, :] = np.clip(((q_raw[:, :3, :] + 4) // 8) * 8, 0, 255)
    if dim > 3:
        q_raw[:, 3:, :] = np.clip(((q_raw[:, 3:, :] + 8) // 16) * 16, 0, 255)
    return q_raw.astype(np.uint8)


def encode_spz_payload(
    cloud: GaussianSplatCloud,
    *,
    fractional_bits: int | None = None,
    flags: int = 0,
) -> bytes:
    """Encode a :class:`GaussianSplatCloud` into Niantic SPZ v2 gzip-compressed bytes."""
    n = cloud.num_gaussians
    sh_deg = _infer_sh_degree(cloud.sh_band_count)

    if fractional_bits is None:
        max_abs = float(np.max(np.abs(cloud.xyz))) if n > 0 else 1.0
        if max_abs <= 120.0:
            frac_bits = 16  # 1/65536 m step (7.6e-6 m max err, fits +/-128 m in int24)
        elif max_abs <= 1000.0:
            frac_bits = 13  # 1/8192 m step (< 1e-4 m max err, fits +/-1024 m in int24)
        else:
            frac_bits = max(0, min(12, math.floor(math.log2(8_388_607.0 / max_abs))))
    else:
        frac_bits = int(np.clip(fractional_bits, 0, 20))

    pos_i32 = np.rint(np.asarray(cloud.xyz, dtype=np.float64) * float(1 << frac_bits)).astype(
        np.int32
    )
    pos_bytes = _pack_int24_le(pos_i32)
    alpha_u8 = np.clip(
        np.rint(np.asarray(cloud.opacities, dtype=np.float32) * 255.0), 0.0, 255.0
    ).astype(np.uint8)
    color_u8 = np.clip(
        np.rint((np.asarray(cloud.sh_dc, dtype=np.float32) * SPZ_COLOR_SCALE + 0.5) * 255.0),
        0.0,
        255.0,
    ).astype(np.uint8)
    scale_u8 = np.clip(
        np.rint((_linear_to_log_scale(cloud.scales) + 10.0) * 16.0), 0.0, 255.0
    ).astype(np.uint8)
    rot_u8 = _pack_spz_quats_3b(cloud.rotations)

    sh_dim = SPZ_SH_DIM_FOR_DEGREE[sh_deg]
    sh_bytes = (
        np.ascontiguousarray(_quantize_spz_sh(cloud.sh_rest, sh_deg)).tobytes()
        if (cloud.sh_rest is not None and sh_dim > 0)
        else b""
    )

    header = struct.pack(
        SPZ_HEADER_FMT, SPZ_MAGIC, SPZ_VERSION, n, sh_deg, frac_bits, int(flags) & 0xFF, 0
    )
    sections = [
        header,
        pos_bytes,
        np.ascontiguousarray(alpha_u8).tobytes(),
        np.ascontiguousarray(color_u8).tobytes(),
        np.ascontiguousarray(scale_u8).tobytes(),
        np.ascontiguousarray(rot_u8).tobytes(),
        sh_bytes,
    ]
    # Standard RFC 1952 gzip with per-section DEFLATE Huffman blocks (Z_BLOCK) so
    # narrow-range streams (colors, log-scales, bucketed SH) get optimal Huffman trees.
    compressor = zlib.compressobj(level=9, method=zlib.DEFLATED, wbits=16 + zlib.MAX_WBITS)
    gz_parts: list[bytes] = []
    for sec in sections:
        if sec:
            gz_parts.append(compressor.compress(sec))
            gz_parts.append(compressor.flush(zlib.Z_BLOCK))
    gz_parts.append(compressor.flush(zlib.Z_FINISH))
    return b"".join(gz_parts)


def decode_spz_payload(payload: bytes) -> GaussianSplatCloud:
    """Decode Niantic SPZ v2 gzip bytes back into a :class:`GaussianSplatCloud`."""
    if len(payload) < 2:
        raise ContractValidationError(
            "Truncated SPZ payload",
            agent_fix_hint="Re-export the glTF .glb with valid Niantic SPZ v2 payload.",
        )

    max_spz_bytes = 512 * 1024 * 1024
    try:
        decomp = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)
        raw = decomp.decompress(payload, max_spz_bytes + 1)
        if len(raw) > max_spz_bytes or decomp.unconsumed_tail:
            raise ContractValidationError(
                f"SPZ decompressed payload exceeds ceiling ({max_spz_bytes} bytes).",
                agent_fix_hint="Reject oversized or zip-bomb SPZ payloads.",
            )
        raw += decomp.flush()
    except zlib.error as exc:
        raise ContractValidationError(
            f"Corrupt Niantic SPZ v2 gzip payload: {exc}",
            agent_fix_hint="Re-generate the .glb asset with valid gzip-wrapped SPZ v2.",
        ) from exc

    hdr_size = struct.calcsize(SPZ_HEADER_FMT)
    if len(raw) < hdr_size:
        raise ContractValidationError(
            "Truncated Niantic SPZ v2 header",
            agent_fix_hint="Re-export the glTF .glb with valid Niantic SPZ v2 payload.",
        )
    magic, version, n, sh_deg, frac_bits, _flags, _reserved = struct.unpack_from(
        SPZ_HEADER_FMT, raw, 0
    )
    if magic != SPZ_MAGIC or version != SPZ_VERSION:
        raise ContractValidationError(
            f"Unsupported SPZ header magic={magic:#x} version={version}",
            agent_fix_hint="Expected Niantic SPZ v2 NGSP container.",
        )
    if sh_deg not in SPZ_SH_DIM_FOR_DEGREE:
        raise ContractValidationError(
            f"Unsupported SPZ v2 shDegree={sh_deg} (expected 0..3).",
            agent_fix_hint="Use SH degree 0, 1, 2, or 3.",
        )

    sh_dim = SPZ_SH_DIM_FOR_DEGREE[sh_deg]
    n_pos, n_alpha, n_color, n_scale, n_rot, n_sh = n * 9, n, n * 3, n * 3, n * 3, n * sh_dim * 3
    expected_total = hdr_size + n_pos + n_alpha + n_color + n_scale + n_rot + n_sh
    if len(raw) != expected_total:
        raise ContractValidationError(
            f"SPZ v2 byte length mismatch: expected {expected_total}, got {len(raw)}",
            agent_fix_hint="Re-export the SPZ v2 glTF file.",
        )

    offset = hdr_size
    pos_i32 = _unpack_int24_le(raw, offset, n * 3).reshape(n, 3)
    xyz = (pos_i32.astype(np.float32) / float(1 << frac_bits)).astype(np.float32)
    offset += n_pos
    opacities = (
        np.frombuffer(raw, dtype=np.uint8, count=n, offset=offset).astype(np.float32) / 255.0
    ).astype(np.float32)
    offset += n_alpha
    color_u8 = np.frombuffer(raw, dtype=np.uint8, count=n * 3, offset=offset).reshape(n, 3)
    sh_dc = (((color_u8.astype(np.float32) / 255.0) - 0.5) / SPZ_COLOR_SCALE).astype(np.float32)
    offset += n_color
    scale_u8 = np.frombuffer(raw, dtype=np.uint8, count=n * 3, offset=offset).reshape(n, 3)
    scales = _log_to_linear_scale((scale_u8.astype(np.float32) / 16.0) - 10.0)
    offset += n_scale
    rot_u8 = np.frombuffer(raw, dtype=np.uint8, count=n * 3, offset=offset).reshape(n, 3)
    rotations = _unpack_spz_quats_3b(rot_u8)
    offset += n_rot

    sh_rest: np.ndarray | None = None
    if sh_dim > 0:
        sh_u8 = np.frombuffer(raw, dtype=np.uint8, count=n * sh_dim * 3, offset=offset).reshape(
            n, sh_dim, 3
        )
        sh_rest = ((sh_u8.astype(np.float32) - 128.0) / 128.0).astype(np.float32)

    return GaussianSplatCloud(
        xyz=xyz,
        sh_dc=sh_dc,
        sh_rest=sh_rest,
        scales=scales,
        rotations=rotations,
        opacities=opacities,
    )
