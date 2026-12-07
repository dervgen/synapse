# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""End-to-end tests for FaceTexturePipeline, MaterialIR v2 packager & GLB attach (PR-FT10, G-FT01, NEG-FT04)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
from synapse.errors import ExitCode, QualityGateError
from synapse.recon.face_tex.ingest import FrameHint
from synapse.recon.face_tex.packager import (
    attach_facial_pbr_to_human_glb,
    dilate_uv_gutter,
    validate_facial_pbr_pack,
)
from synapse.recon.face_tex.pipeline import FaceTexturePipeline
from synapse.recon.face_tex.schemas import FaceTexConfig


def _make_portrait(h: int = 128, w: int = 128) -> np.ndarray:
    img = np.full((h, w, 3), 0.01, dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    ell = ((xx - w * 0.5) / (0.32 * w)) ** 2 + ((yy - h * 0.5) / (0.38 * h)) ** 2 <= 1.0
    tex = 0.025 * np.sin(xx * 0.5) * np.cos(yy * 0.5)
    for c, base in enumerate((0.58, 0.41, 0.31)):
        img[..., c] = np.where(ell, np.clip(base + tex, 0.05, 0.85), 0.01)
    return img


def _write_minimal_human_glb(path: Path) -> Path:
    gltf = {
        "asset": {"version": "2.0", "generator": "synapse-test"},
        "materials": [
            {
                "name": "body_skin",
                "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.6, 0.5, 1.0]},
            }
        ],
    }
    jb = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    jb += b" " * ((4 - len(jb) % 4) % 4)
    hdr = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb))
    jhdr = struct.pack("<II", len(jb), 0x4E4F534A)
    path.write_bytes(hdr + jhdr + jb)
    return path


def test_face_texture_pipeline_e2e_single_multiview_video_and_glb_g_ft01(tmp_path: Path) -> None:
    src_glb = _write_minimal_human_glb(tmp_path / "actor.glb")

    # 1. Single-image end-to-end with export & GLB attachment + EXR fallback
    cfg_single = FaceTexConfig(
        modality="single_image",
        recipe="cpu_classical",
        uv_space="dervgen_head_v1",
        resolution=128,
        export_exr=True,
    )
    res_single = FaceTexturePipeline(cfg_single).run(
        _make_portrait(),
        output_dir=tmp_path / "out_single",
        attach_glb=src_glb,
    )
    assert res_single.quality_report is not None and res_single.quality_report.passed
    assert res_single.pbr_pack.albedo.shape == (128, 128, 3)
    assert res_single.pbr_pack.wrinkle_bank.source == "prior"
    assert res_single.pbr_pack.eye_subpack is not None

    mat_ir_path = Path(res_single.output_paths["material_ir_v2"])
    assert mat_ir_path.is_file()
    mat_ir = json.loads(mat_ir_path.read_text(encoding="utf-8"))
    assert mat_ir["schema_version"] == 2
    assert mat_ir["skin_material"]["material_category"] == 1
    assert mat_ir["eye_material"]["material_category"] == 2

    manifest = json.loads(Path(res_single.output_paths["manifest"]).read_text(encoding="utf-8"))
    assert len(manifest["sha256"]) >= 10

    attached_glb = Path(res_single.output_paths["attached_glb"])
    assert attached_glb.is_file()
    raw_glb = attached_glb.read_bytes()
    assert raw_glb[:4] == b"glTF"
    jlen, _ = struct.unpack_from("<II", raw_glb, 12)
    gltf_out = json.loads(raw_glb[20 : 20 + jlen].decode("utf-8").rstrip("\x00 "))
    assert "facial_pbr_manifest" in gltf_out["asset"]["extras"]
    assert "material_ir_v2" in gltf_out["materials"][0]["extras"]

    # 2. Video end-to-end with cross-topology transfer to mpfb2_head & dynamic wrinkles
    vid_frames = [_make_portrait() for _ in range(5)]
    vid_hints = [
        FrameHint(yaw_deg=-15.0, arkit_weights={"browInnerUp": 0.05}),
        FrameHint(yaw_deg=0.0, arkit_weights={"browInnerUp": 0.05}),
        FrameHint(yaw_deg=15.0, arkit_weights={"browInnerUp": 0.05}),
        FrameHint(yaw_deg=0.0, arkit_weights={"browInnerUp": 0.90}),
        FrameHint(yaw_deg=5.0, arkit_weights={"mouthSmileLeft": 0.85}),
    ]
    cfg_vid = FaceTexConfig(
        modality="video",
        recipe="cpu_classical",
        uv_space="mpfb2_head",
        resolution=64,
    )
    res_vid = FaceTexturePipeline(cfg_vid).run(vid_frames, frame_hints=vid_hints)
    assert res_vid.pbr_pack.uv_space == "mpfb2_head"
    assert res_vid.neutral_keyframe_count == 3
    assert res_vid.expr_keyframe_count == 2
    assert res_vid.pbr_pack.wrinkle_bank.source == "video_differential"


def test_gutter_dilation_and_physical_health_gate_neg_ft04(tmp_path: Path) -> None:
    # Gutter dilation fills outer ring with interior skin color (no black seams)
    img = np.zeros((64, 64, 3), dtype=np.float32)
    valid = np.zeros((64, 64), dtype=np.bool_)
    valid[16:48, 16:48] = True
    img[valid] = np.array([0.55, 0.38, 0.28], dtype=np.float32)
    dilated = dilate_uv_gutter(img, valid, gutter_px=16)
    assert np.allclose(dilated[4, 32], [0.55, 0.38, 0.28], atol=1e-4)

    # NEG-FT04: NaN albedo or non-unit normal triggers QualityGateError (40)
    res = FaceTexturePipeline(FaceTexConfig(resolution=64)).run(_make_portrait())
    bad_pack = res.pbr_pack
    bad_pack.normal[10, 10] = np.array([3.0, 0.0, 0.0], dtype=np.float32)
    with pytest.raises(QualityGateError) as exc_nrm:
        validate_facial_pbr_pack(bad_pack, raise_on_failure=True)
    assert exc_nrm.value.exit_code == ExitCode.CIRCUIT_BREAKER

    # Verify standalone attach_facial_pbr_to_human_glb on valid pack
    bad_pack.normal[10, 10] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    glb_src = _write_minimal_human_glb(tmp_path / "h.glb")
    glb_dst = attach_facial_pbr_to_human_glb(bad_pack, glb_src, tmp_path / "h_out.glb")
    assert glb_dst.is_file()
