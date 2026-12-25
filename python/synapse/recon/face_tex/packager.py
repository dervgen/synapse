# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Facial PBR UV gutter dilation, validation, MaterialIR v2/EXR/GLB packaging & transfer (PR-FT10)."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import AssetNotFoundError, QualityGateError
from synapse.recon._human_glb_io import (
    _write_png_stdlib,
)
from synapse.recon._human_glb_io import (
    export_gnm_head_glb as export_gnm_head_glb,
)
from synapse.recon.face_tex.schemas import (
    NORMAL_UNIT_TOLERANCE,
    CanonicalUVSpace,
    DynamicWrinkleBank,
    FaceTexQualityReport,
    FacialPBRPack,
    NormalConvention,
)
from synapse.recon.face_tex.topology import (
    UVTransferLUT,
    build_anatomical_region_masks,
    build_canonical_head_template,
    build_uv_transfer_lut,
    transfer_scalar_or_color_map,
    transfer_tangent_normal_map,
)
from synapse.style.aces_color import linear_to_srgb


def _sha256_file(path: Path) -> str:
    from synapse.io.hashing import sha256_file

    return sha256_file(path)


def dilate_uv_gutter(
    img: np.ndarray,
    valid_mask: np.ndarray,
    *,
    gutter_px: int = 16,
) -> np.ndarray:
    """Vectorized 4-neighbor iterative UV gutter dilation to prevent mipmap black seams (G-FT04)."""
    if gutter_px <= 0:
        return np.asarray(img, dtype=np.float32)

    arr = np.asarray(img, dtype=np.float64)
    is_2d = arr.ndim == 2
    if is_2d:
        arr = arr[..., None]
    mask = np.asarray(valid_mask, dtype=np.bool_).copy()
    if np.all(mask) or not np.any(mask):
        out = arr[..., 0] if is_2d else arr
        return np.asarray(out, dtype=np.float32)

    work = arr.copy()
    for _ in range(int(gutter_px)):
        if np.all(mask):
            break
        acc = np.zeros_like(work)
        cnt = np.zeros(mask.shape, dtype=np.float64)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sm = np.roll(mask, (dy, dx), axis=(0, 1))
            sv = np.roll(work, (dy, dx), axis=(0, 1))
            # Avoid wrap-around bleed across top/bottom borders
            if dy == 1:
                sm[0, :] = False
            elif dy == -1:
                sm[-1, :] = False
            if dx == 1:
                sm[:, 0] = False
            elif dx == -1:
                sm[:, -1] = False
            acc += np.where(sm[..., None], sv, 0.0)
            cnt += sm.astype(np.float64)
        fill = (~mask) & (cnt > 0.0)
        if not np.any(fill):
            break
        avg = acc / np.maximum(cnt[..., None], 1.0)
        work = np.where(fill[..., None], avg, work)
        mask |= fill

    out = work[..., 0] if is_2d else work
    return np.asarray(out, dtype=np.float32)


def validate_facial_pbr_pack(
    pack: FacialPBRPack,
    *,
    raise_on_failure: bool = True,
    visible_protect_delta_e00: float = 0.0,
) -> FaceTexQualityReport:
    """Enforce physical skin health gate on FacialPBRPack (NEG-FT04, ExitCode 40)."""
    from synapse.metrics.face_texture import (
        compute_skin_physical_plausibility,
        compute_uv_seam_discontinuity,
    )

    violations: list[str] = []

    arrays: dict[str, np.ndarray] = {
        "albedo": pack.albedo,
        "normal": pack.normal,
        "micro_normal": pack.micro_normal,
        "roughness": pack.roughness,
        "specular": pack.specular,
        "ao_cavity": pack.ao_cavity,
        "displacement": pack.displacement,
        "thickness": pack.thickness,
        "fuzz_mask": pack.fuzz_mask,
    }
    for name, arr in arrays.items():
        if not np.all(np.isfinite(arr)):
            violations.append(f"non_finite_values:{name}")

    # Physical range & unit-normal checks
    regions = build_anatomical_region_masks(pack.uv_space, pack.resolution)
    tzone = np.clip(regions["forehead_tzone"] + regions["nose_tzone"], 0.0, 1.0)
    cheeks = np.clip(regions["left_cheek"] + regions["right_cheek"], 0.0, 1.0)

    phys = compute_skin_physical_plausibility(
        pack.albedo,
        pack.normal,
        pack.roughness,
        micro_normal=pack.micro_normal,
        tzone_mask=tzone,
        cheek_mask=cheeks,
        eye_iris=pack.eye_subpack.iris_detail if pack.eye_subpack is not None else None,
    )

    alb_f = np.asarray(pack.albedo, dtype=np.float64)
    lum = 0.2126 * alb_f[..., 0] + 0.7152 * alb_f[..., 1] + 0.0722 * alb_f[..., 2]
    extreme_frac = float(np.mean((lum < 0.02) | (lum > 0.95)))
    if extreme_frac > 0.05:
        violations.append(f"albedo_out_of_physical_bounds (extreme_frac={extreme_frac:.3f} > 0.05)")

    if phys["normal_unit_err"] > NORMAL_UNIT_TOLERANCE:
        violations.append(
            f"non_unit_normal (max_err={phys['normal_unit_err']:.4f} > {NORMAL_UNIT_TOLERANCE})"
        )

    micro_norms = np.linalg.norm(np.asarray(pack.micro_normal, dtype=np.float64), axis=-1)
    micro_err = float(np.max(np.abs(micro_norms - 1.0))) if micro_norms.size > 0 else 0.0
    if micro_err > NORMAL_UNIT_TOLERANCE:
        violations.append(
            f"non_unit_micro_normal (max_err={micro_err:.4f} > {NORMAL_UNIT_TOLERANCE})"
        )

    seam_disc = compute_uv_seam_discontinuity(pack.albedo)
    coverage = float(np.mean(lum > 0.02))

    report = FaceTexQualityReport(
        passed=len(violations) == 0,
        albedo_phys_range_pass=float(phys["albedo_phys_range_pass"]),
        normal_unit_err=float(max(phys["normal_unit_err"], micro_err)),
        uv_valid_coverage=coverage,
        visible_protect_delta_e00=float(visible_protect_delta_e00),
        uv_seam_discontinuity_ratio=float(seam_disc),
        tzone_roughness_contrast=float(phys["tzone_roughness_contrast"]),
        violations=violations,
    )

    if violations and raise_on_failure:
        raise QualityGateError(
            "FacialPBRPack failed physical health validation (NEG-FT04): " + "; ".join(violations),
            agent_fix_hint=(
                "Check lighting delighting bounds and normal renormalization before packaging."
            ),
        )
    return report


def transfer_facial_pbr_pack(
    pack: FacialPBRPack,
    target_uv_space: CanonicalUVSpace,
    *,
    lut: UVTransferLUT | None = None,
    gnm_weights_path: str | Path | None = None,
) -> FacialPBRPack:
    """Remap all 10+1 FacialPBRPack channels across topologies using tangent-rotating UVTransferLUT."""
    if pack.uv_space == target_uv_space and lut is None:
        return pack

    if lut is None:
        src_tpl = build_canonical_head_template(
            pack.uv_space, lat_steps=32, lon_steps=44, gnm_weights_path=gnm_weights_path
        )
        dst_tpl = build_canonical_head_template(
            target_uv_space, lat_steps=32, lon_steps=44, gnm_weights_path=gnm_weights_path
        )
        lut = build_uv_transfer_lut(src_tpl, dst_tpl, resolution=pack.resolution)

    new_wrinkles = DynamicWrinkleBank(
        source=pack.wrinkle_bank.source,
        normal_deltas={
            k: transfer_tangent_normal_map(v, lut)
            for k, v in pack.wrinkle_bank.normal_deltas.items()
        },
        cavity_deltas={
            k: transfer_scalar_or_color_map(v, lut, fill_value=0.0)
            for k, v in pack.wrinkle_bank.cavity_deltas.items()
        },
        arkit_bindings=dict(pack.wrinkle_bank.arkit_bindings),
        tension_weights=dict(pack.wrinkle_bank.tension_weights),
    )

    gpx = pack.gutter_px
    vmask = lut.valid_mask
    return FacialPBRPack(
        uv_space=target_uv_space,
        resolution=lut.resolution,
        albedo=dilate_uv_gutter(
            transfer_scalar_or_color_map(pack.albedo, lut), vmask, gutter_px=gpx
        ),
        normal=dilate_uv_gutter(
            transfer_tangent_normal_map(pack.normal, lut), vmask, gutter_px=gpx
        ),
        micro_normal=dilate_uv_gutter(
            transfer_tangent_normal_map(pack.micro_normal, lut), vmask, gutter_px=gpx
        ),
        roughness=dilate_uv_gutter(
            transfer_scalar_or_color_map(pack.roughness, lut, fill_value=0.45), vmask, gutter_px=gpx
        ),
        specular=dilate_uv_gutter(
            transfer_scalar_or_color_map(pack.specular, lut, fill_value=0.45), vmask, gutter_px=gpx
        ),
        ao_cavity=dilate_uv_gutter(
            transfer_scalar_or_color_map(pack.ao_cavity, lut, fill_value=1.0), vmask, gutter_px=gpx
        ),
        displacement=dilate_uv_gutter(
            transfer_scalar_or_color_map(pack.displacement, lut, fill_value=0.5),
            vmask,
            gutter_px=gpx,
        ),
        thickness=dilate_uv_gutter(
            transfer_scalar_or_color_map(pack.thickness, lut, fill_value=0.35), vmask, gutter_px=gpx
        ),
        fuzz_mask=dilate_uv_gutter(
            transfer_scalar_or_color_map(pack.fuzz_mask, lut, fill_value=0.0), vmask, gutter_px=gpx
        ),
        visibility_mask=transfer_scalar_or_color_map(pack.visibility_mask, lut, fill_value=0.0),
        wrinkle_bank=new_wrinkles,
        eye_subpack=pack.eye_subpack,
        normal_convention=pack.normal_convention,
        toksvig_variance=pack.toksvig_variance,
        wrinkle_tension_weight=pack.wrinkle_tension_weight,
        displacement_scale_m=pack.displacement_scale_m,
        gutter_px=gpx,
        lip_micro_normal=(
            dilate_uv_gutter(
                transfer_tangent_normal_map(pack.lip_micro_normal, lut), vmask, gutter_px=gpx
            )
            if pack.lip_micro_normal is not None
            else None
        ),
        lip_displacement=(
            dilate_uv_gutter(
                transfer_scalar_or_color_map(pack.lip_displacement, lut, fill_value=0.0),
                vmask,
                gutter_px=gpx,
            )
            if pack.lip_displacement is not None
            else None
        ),
        lip_wetness_mask=(
            dilate_uv_gutter(
                transfer_scalar_or_color_map(pack.lip_wetness_mask, lut, fill_value=0.0),
                vmask,
                gutter_px=gpx,
            )
            if pack.lip_wetness_mask is not None
            else None
        ),
        facs12_tension_weights=(
            dict(pack.facs12_tension_weights) if pack.facs12_tension_weights is not None else None
        ),
        oral_subpack=pack.oral_subpack,
    )


def _encode_normal_uint8(normal_map: np.ndarray, convention: NormalConvention) -> np.ndarray:
    """Encode tangent-space normal ``[-1, 1]`` to uint8 RGB, flipping Y for DirectX if requested."""
    n = np.asarray(normal_map, dtype=np.float32).copy()
    if convention == "directx_minus_y":
        n[..., 1] = -n[..., 1]
    encoded = np.clip(n * 0.5 + 0.5, 0.0, 1.0)
    return np.asarray(np.round(encoded * 255.0), dtype=np.uint8)


def _write_rgb_png(path: Path, arr_u8: np.ndarray) -> None:
    """Write ``(H, W, 3)`` or ``(H, W)`` uint8 image via stdlib zero-dependency PNG writer."""
    rgb = np.repeat(arr_u8[..., None], 3, axis=-1) if arr_u8.ndim == 2 else arr_u8[..., :3]
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_png_stdlib(path, np.asarray(rgb, dtype=np.uint8))


def _write_optional_exr(path: Path, img_f32: np.ndarray) -> str:
    """Write linear float16/float32 OpenEXR when OpenEXR is installed, else ``.npy`` float16."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(img_f32, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    try:
        import OpenEXR

        channels = {"RGB": arr.astype(np.float16)}
        header: dict[str, Any] = {
            "compression": OpenEXR.ZIP_COMPRESSION,
            "type": OpenEXR.scanlineimage,
        }
        with OpenEXR.File(header, channels) as exr_f:
            exr_f.write(str(path))
        return str(path)
    except Exception:
        # Clean deterministic linear float16 archival fallback when OpenEXR is unavailable.
        npy_path = path.with_suffix(".f16.npy")
        np.save(npy_path, arr.astype(np.float16))
        return str(npy_path)


def export_facial_pbr_pack(
    pack: FacialPBRPack,
    output_dir: str | Path,
    *,
    export_exr: bool = False,
    normal_convention: NormalConvention | None = None,
    material_name: str = "face_skin_reconstructed",
    flip_png_v: bool = True,
) -> dict[str, str]:
    """Export FacialPBRPack PNGs, optional EXRs, MaterialIR v2 JSON, and SHA256 manifest.

    ``FacialPBRPack`` stores UV arrays bottom-up (row 0 = ``v = 0`` chin/neck,
    row ``H - 1`` = ``v = 1`` forehead/crown). With ``flip_png_v=True`` (default),
    exported PNGs/EXRs are flipped vertically to canonical top-down image layout
    (row 0 = forehead/top, row ``H - 1`` = chin/bottom).
    """
    out_root = Path(output_dir)
    tex_dir = out_root / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    conv = normal_convention or pack.normal_convention

    rel_paths: dict[str, str] = {}
    abs_paths: dict[str, str] = {}

    def _save_png(key: str, data_u8: np.ndarray) -> None:
        fname = f"face_{key}.png"
        fpath = tex_dir / fname
        out_u8 = np.ascontiguousarray(data_u8[::-1]) if flip_png_v else data_u8
        _write_rgb_png(fpath, out_u8)
        rel_paths[key] = f"textures/{fname}"
        abs_paths[key] = str(fpath)

    # 1. Albedo (sRGB PNG + optional linear ACEScg EXR)
    albedo_srgb_u8 = np.clip(np.round(linear_to_srgb(pack.albedo) * 255.0), 0.0, 255.0).astype(
        np.uint8
    )
    _save_png("albedo", albedo_srgb_u8)

    # 2. Normals (Macro + Micro Pore + Combined Dynamic Wrinkle)
    _save_png("normal", _encode_normal_uint8(pack.normal, conv))
    _save_png("micro_normal", _encode_normal_uint8(pack.micro_normal, conv))
    combined_wrinkle = pack.wrinkle_bank.combined_wrinkle_normal(resolution=pack.resolution)
    _save_png("wrinkle_map", _encode_normal_uint8(combined_wrinkle, conv))

    # 3. Packed metallic-roughness (glTF 2.0 convention: R=AO, G=Roughness, B=Metallic=0)
    orm = np.stack(
        [
            np.clip(np.round(pack.ao_cavity * 255.0), 0.0, 255.0),
            np.clip(np.round(pack.roughness * 255.0), 0.0, 255.0),
            np.zeros_like(pack.roughness),
        ],
        axis=-1,
    ).astype(np.uint8)
    _save_png("roughness", orm)

    # 4. Scalar maps
    for key, arr in (
        ("specular", pack.specular),
        ("ao_cavity", pack.ao_cavity),
        ("displacement", pack.displacement),
        ("thickness", pack.thickness),
        ("fuzz_mask", pack.fuzz_mask),
    ):
        _save_png(key, np.clip(np.round(arr * 255.0), 0.0, 255.0).astype(np.uint8))

    # 5. Per-region ARKit52 wrinkle normal deltas
    for reg_key, reg_nrm in pack.wrinkle_bank.normal_deltas.items():
        _save_png(f"wrinkle_{reg_key}", _encode_normal_uint8(reg_nrm, conv))

    # 6. Eye iris sub-pack
    if pack.eye_subpack is not None:
        iris_u8 = np.clip(
            np.round(linear_to_srgb(pack.eye_subpack.iris_detail) * 255.0), 0.0, 255.0
        ).astype(np.uint8)
        _save_png("iris_detail", iris_u8)

    # 6b. Optional SYN-RFC-0082 lip micro-detail & oral sub-pack maps
    if pack.lip_micro_normal is not None:
        _save_png("lip_micro_normal", _encode_normal_uint8(pack.lip_micro_normal, conv))
    if pack.lip_displacement is not None:
        # Encode physical lip displacement ([-0.6mm, +0.6mm]) around 0.5 midpoint
        lip_disp_norm = np.clip(0.5 + 0.5 * (pack.lip_displacement / 0.0006), 0.0, 1.0)
        _save_png("lip_displacement", np.round(lip_disp_norm * 255.0).astype(np.uint8))
    if pack.lip_wetness_mask is not None:
        _save_png(
            "lip_wetness_mask",
            np.clip(np.round(pack.lip_wetness_mask * 255.0), 0.0, 255.0).astype(np.uint8),
        )
    if pack.oral_subpack is not None and hasattr(
        pack.oral_subpack, "udim_1006_tooth_enamel_albedo"
    ):
        oral = pack.oral_subpack
        _save_png(
            "oral_tooth_enamel_albedo",
            np.clip(
                np.round(linear_to_srgb(oral.udim_1006_tooth_enamel_albedo) * 255.0), 0.0, 255.0
            ).astype(np.uint8),
        )
        _save_png(
            "oral_gum_mucosa_albedo",
            np.clip(
                np.round(linear_to_srgb(oral.udim_1006_gum_mucosa_albedo) * 255.0), 0.0, 255.0
            ).astype(np.uint8),
        )
        _save_png(
            "oral_tongue_albedo",
            np.clip(
                np.round(linear_to_srgb(oral.udim_1007_tongue_albedo) * 255.0), 0.0, 255.0
            ).astype(np.uint8),
        )
        _save_png(
            "oral_tongue_normal",
            _encode_normal_uint8(oral.udim_1007_tongue_normal, conv),
        )

    # 7. Optional linear 16F OpenEXR export for offline caelum-core lookdev
    if export_exr:
        exr_dir = out_root / "exr"
        albedo_exr = np.ascontiguousarray(pack.albedo[::-1]) if flip_png_v else pack.albedo
        disp_exr = (
            np.ascontiguousarray(pack.displacement[::-1]) if flip_png_v else pack.displacement
        )
        abs_paths["albedo_exr"] = _write_optional_exr(exr_dir / "face_albedo.exr", albedo_exr)
        abs_paths["displacement_exr"] = _write_optional_exr(
            exr_dir / "face_displacement.exr", disp_exr
        )

    # 8. MaterialIR v2 JSON sidecar (aligned 1:1 with aether/asset_ir/material_ir.h)
    mat_ir = pack.to_material_ir_v2_dict(rel_paths, material_name=material_name)
    mat_ir_path = out_root / "material_ir_v2.json"
    mat_ir_path.write_text(json.dumps(mat_ir, indent=2), encoding="utf-8")
    abs_paths["material_ir_v2"] = str(mat_ir_path)

    # 9. SHA256 artifact manifest
    sha256_map = {k: _sha256_file(Path(p)) for k, p in abs_paths.items() if Path(p).is_file()}
    manifest = {
        "schema_version": "face_tex_manifest.v1",
        "uv_space": pack.uv_space,
        "resolution": pack.resolution,
        "normal_convention": conv,
        "gutter_px": pack.gutter_px,
        "toksvig_variance": pack.toksvig_variance,
        "wrinkle_source": pack.wrinkle_bank.source,
        "has_eye_subpack": pack.eye_subpack is not None,
        "has_oral_subpack": pack.oral_subpack is not None,
        "has_lip_micro_detail": pack.lip_micro_normal is not None,
        "artifacts": rel_paths,
        "sha256": sha256_map,
    }
    manifest_path = out_root / "face_tex_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    abs_paths["manifest"] = str(manifest_path)

    return abs_paths


def attach_facial_pbr_to_human_glb(
    pack: FacialPBRPack,
    src_glb_path: str | Path,
    dst_glb_path: str | Path,
    *,
    texture_rel_paths: dict[str, str] | None = None,
) -> Path:
    """Attach reconstructed facial PBR MaterialIR v2 metadata onto a ComposableHuman ``.glb``."""
    src = Path(src_glb_path)
    if not src.is_file():
        raise AssetNotFoundError(
            f"Target ComposableHuman .glb not found: {src}",
            agent_fix_hint="Provide a valid .glb path via '--attach-glb <path>'.",
        )

    from synapse.io.glb import CHUNK_JSON, GLB_MAGIC_BYTES

    raw = src.read_bytes()
    if len(raw) < 20 or raw[:4] != GLB_MAGIC_BYTES:
        raise AssetNotFoundError(f"Invalid GLB header in {src}")

    _magic, version, _total_len = struct.unpack_from("<4sII", raw, 0)
    json_len, json_type = struct.unpack_from("<II", raw, 12)
    if json_type != CHUNK_JSON:
        raise AssetNotFoundError(f"Missing JSON chunk in GLB {src}")

    json_start = 20
    json_end = json_start + json_len
    gltf = json.loads(raw[json_start:json_end].decode("utf-8").rstrip("\x00 "))
    rest_chunks = raw[json_end:]

    mat_ir = pack.to_material_ir_v2_dict(texture_rel_paths or {})
    asset = gltf.setdefault("asset", {})
    extras = asset.setdefault("extras", {})
    extras["facial_pbr_manifest"] = mat_ir

    # Update body_skin material slot if present, else append facial skin material
    materials = gltf.setdefault("materials", [])
    updated = False
    for mat in materials:
        if isinstance(mat, dict) and str(mat.get("name", "")).lower() in {
            "body_skin",
            "face_skin",
            "head_skin",
        }:
            mat_extras = mat.setdefault("extras", {})
            mat_extras["material_ir_v2"] = mat_ir["skin_material"]
            mat_extras["uv_space"] = pack.uv_space
            mat_extras["toksvig_variance"] = float(pack.toksvig_variance)
            mat_extras["wrinkle_tension_weight"] = float(pack.wrinkle_tension_weight)
            updated = True
            break
    if not updated:
        materials.append(
            {
                "name": "face_skin_reconstructed",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": float(mat_ir["skin_material"]["roughness_factor"]),
                },
                "extras": {
                    "material_ir_v2": mat_ir["skin_material"],
                    "uv_space": pack.uv_space,
                },
            }
        )

    new_json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    pad = (4 - (len(new_json_bytes) % 4)) % 4
    new_json_padded = new_json_bytes + (b" " * pad)
    new_total_len = 12 + 8 + len(new_json_padded) + len(rest_chunks)

    header = struct.pack("<4sII", GLB_MAGIC_BYTES, version, new_total_len)
    json_hdr = struct.pack("<II", len(new_json_padded), CHUNK_JSON)

    dst = Path(dst_glb_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(header + json_hdr + new_json_padded + rest_chunks)
    return dst
