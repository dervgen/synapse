# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Comprehensive Tier-1 tests for PR-241-06: SceneLayerNb3Bridge, RGBA hard-mask lock & ExitCode 42/43."""

from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.adapters.nano_banana3 import (
    NB3_HARD_MASK_THRESHOLD,
    NB3_MODEL_ID,
    MockNanoBanana3Transport,
    NanoBanana3Adapter,
    NB3ReferenceImage,
    NB3RequestSpec,
)
from synapse.adapters.scene_layer_nb3_bridge import (
    SceneLayerNb3Bridge,
    SceneLayerNb3Request,
    quantize_nb3_aspect_ratio,
    verify_unmasked_zero_drift,
)
from synapse.errors import (
    AntiDistillationViolationError,
    ContractValidationError,
    ExitCode,
    UnanchoredMovingCameraEditError,
)
from synapse.io.png import decode_png_strict, encode_png_stdlib
from synapse.models.spdx import (
    assert_anti_distillation_policy,
    assert_sidecar_training_allowed,
)


def _make_rgba_layer_and_mask(
    h: int = 32,
    w: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic RGBA base layer (with transparent & opaque pixels), 3D Cryptomatte mask, and drifted NB3 edit."""
    base_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    # Left half: transparent background (alpha = 0) with distinctive RGB
    base_rgba[:, : w // 2] = [20, 40, 60, 0]
    # Right half: opaque foreground with varying alpha (180 & 255)
    base_rgba[:, w // 2 :] = [120, 95, 80, 255]
    base_rgba[0:4, w // 2 :] = [110, 85, 70, 180]

    # Exact 3D Cryptomatte binary mask covering a centered patch
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[8:24, 10:26] = 255

    # Simulate NB3 returning global color + alpha drift outside the mask AND genuine edit inside mask
    drifted_edit = base_rgba.copy()
    drifted_edit[..., 0] = np.clip(drifted_edit[..., 0].astype(np.int16) + 25, 0, 255).astype(
        np.uint8
    )
    drifted_edit[..., 3] = 255  # NB3 overwrote transparent alpha outside mask
    drifted_edit[8:24, 10:26] = [45, 200, 110, 240]
    return base_rgba, mask, drifted_edit


def test_nb3_adapter_hard_mask_preserves_rgba_alpha_and_reports_post_lock_zero_drift(
    tmp_path: Path,
) -> None:
    """R241-F06: _apply_hard_mask_visible_lock preserves 4-channel RGBA and reports post-lock ΔE00 === 0.0."""
    base_rgba, mask, drifted_edit = _make_rgba_layer_and_mask()
    base_png = encode_png_stdlib(base_rgba)
    mask_png = encode_png_stdlib(mask)
    edit_png = encode_png_stdlib(drifted_edit)

    transport = MockNanoBanana3Transport(response_images=[edit_png])
    adapter = NanoBanana3Adapter(transport=transport, sleep_fn=lambda _: None)

    art_locked = adapter.invoke(
        NB3RequestSpec(
            task_mode="hard_mask",
            prompt="retexture weathered bronze facade",
            references=(
                NB3ReferenceImage(png_bytes=base_png, reference_type="base_image"),
                NB3ReferenceImage(png_bytes=mask_png, reference_type="mask"),
            ),
            enforce_visible_pixel_lock=True,
        )
    )
    assert art_locked.visible_locked_applied is True
    assert art_locked.unmasked_drift_delta_e00 == 0.0
    assert art_locked.pre_lock_unmasked_drift_delta_e00 is not None
    assert art_locked.pre_lock_unmasked_drift_delta_e00 > 2.0

    locked_path = tmp_path / "adapter_locked_rgba.png"
    locked_path.write_bytes(art_locked.images_png[0])
    dec = decode_png_strict(locked_path, enforce_min_resolution=False)
    assert dec.color_type == 6  # RGBA preserved!
    assert dec.pixels.shape == (32, 32, 4)
    # Unmasked transparent pixel retains alpha=0 and exact RGB
    assert tuple(int(c) for c in dec.pixels[0, 0]) == (20, 40, 60, 0)
    # Unmasked semi-transparent pixel retains alpha=180
    assert tuple(int(c) for c in dec.pixels[1, 20]) == (110, 85, 70, 180)
    # Masked region takes edited RGBA (including edited alpha=240)
    assert tuple(int(c) for c in dec.pixels[12, 16]) == (45, 200, 110, 240)

    # Unlocked mode reports non-zero drift honestly
    art_unlocked = adapter.invoke(
        NB3RequestSpec(
            task_mode="hard_mask",
            prompt="retexture weathered bronze facade",
            references=(
                NB3ReferenceImage(png_bytes=base_png, reference_type="base_image"),
                NB3ReferenceImage(png_bytes=mask_png, reference_type="mask"),
            ),
            enforce_visible_pixel_lock=False,
        )
    )
    assert art_unlocked.visible_locked_applied is False
    assert art_unlocked.unmasked_drift_delta_e00 is not None
    assert art_unlocked.unmasked_drift_delta_e00 > 2.0


def test_forward_cryptomatte_hard_mask_preserves_rgba_zero_drift_and_sidecar(
    tmp_path: Path,
) -> None:
    """G241-08: Forward 3D Cryptomatte edit preserves RGBA, achieves max_abs_diff==0 / ΔE00==0.0, and writes blocked sidecar."""
    base_rgba, mask, drifted_edit = _make_rgba_layer_and_mask()
    base_path = tmp_path / "layer_clocktower.png"
    mask_path = tmp_path / "layer_clocktower_crypto.png"
    out_dir = tmp_path / "out"
    base_path.write_bytes(encode_png_stdlib(base_rgba))
    mask_path.write_bytes(encode_png_stdlib(mask))

    transport = MockNanoBanana3Transport(response_images=[encode_png_stdlib(drifted_edit)])
    adapter = NanoBanana3Adapter(transport=transport, sleep_fn=lambda _: None)
    bridge = SceneLayerNb3Bridge(adapter=adapter)

    res = bridge.execute(
        SceneLayerNb3Request(
            stack_id="clocktower_static_01",
            edit_mode="hard_mask_recomposite_2d",
            prompt="Add mossy ivy onto brick wall",
            target_layer_rgba_path=str(base_path),
            cryptomatte_mask_png_path=str(mask_path),
            camera_view_proj=None,
            camera_is_moving=False,
            frame_count=1,
            output_resolution="4K",
            output_dir=str(out_dir),
        )
    )

    assert res.unmasked_drift_delta_e00 == 0.0
    assert res.max_abs_unmasked_diff == 0
    assert res.gpu_slots_allocated == 0
    assert res.training_allowed is False
    assert res.upscale_applied is True
    assert res.projective_decal_ir_json is None
    assert res.multiplane_cards_manifest_json is None
    # Two NB3 calls: hard_mask + 4K upscale
    assert len(transport.received_payloads) == 2
    assert (
        transport.received_payloads[1].request_body["generation_config"]["image_config"].get("task")
        == "upscale"
    )

    # Verify bit-exact unmasked RGBA pixels on disk
    out_dec = decode_png_strict(Path(res.edited_rgba_png_path), enforce_min_resolution=False)
    assert out_dec.pixels.shape == (32, 32, 4)
    unmasked = mask == 0
    assert int(np.max(np.abs(out_dec.pixels[unmasked].astype(np.int16) - base_rgba[unmasked]))) == 0
    assert tuple(int(c) for c in out_dec.pixels[0, 0]) == (20, 40, 60, 0)
    assert tuple(int(c) for c in out_dec.pixels[12, 16]) == (45, 200, 110, 240)

    # Verify .meta.json sidecar exists and is mechanically rejected by spdx.assert_sidecar_training_allowed (ExitCode 42)
    sidecar_path = Path(res.sidecar_meta_path)
    assert sidecar_path.is_file()
    meta = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert meta["source_provider"] == NB3_MODEL_ID
    assert meta["training_allowed"] is False
    assert meta["commercial_allowed"] is True
    assert meta["gpu_slots_allocated"] == 0

    with pytest.raises(AntiDistillationViolationError) as exc_sidecar:
        assert_sidecar_training_allowed(meta, context="topic08_tar_zst_packer")
    assert exc_sidecar.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION
    assert int(exc_sidecar.value.exit_code) == 42

    # Also verify assert_anti_distillation_policy rejects when sidecar_meta is supplied
    with pytest.raises(AntiDistillationViolationError) as exc_wired:
        assert_anti_distillation_policy(context="topic08_trainer", sidecar_meta=meta)
    assert exc_wired.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION
    assert int(exc_wired.value.exit_code) == 42


def test_neg_241_08_skipping_hard_mask_lock_fails_closed_before_disk_write(tmp_path: Path) -> None:
    """NEG-241-08: Skipping np.where pixel lock with drifting NB3 output raises ContractValidationError and writes nothing."""
    base_rgba, mask, drifted_edit = _make_rgba_layer_and_mask()
    base_path = tmp_path / "base.png"
    mask_path = tmp_path / "mask.png"
    out_dir = tmp_path / "should_remain_empty"
    base_path.write_bytes(encode_png_stdlib(base_rgba))
    mask_path.write_bytes(encode_png_stdlib(mask))

    # Direct helper verification
    with pytest.raises(ContractValidationError) as exc_direct:
        verify_unmasked_zero_drift(base_rgba, drifted_edit, mask > 0)
    assert exc_direct.value.exit_code == ExitCode.CONTRACT_ERROR
    assert exc_direct.value.details["max_abs_diff"] > 0

    # End-to-end bridge verification with enforce_visible_pixel_lock=False
    transport = MockNanoBanana3Transport(response_images=[encode_png_stdlib(drifted_edit)])
    bridge = SceneLayerNb3Bridge(
        adapter=NanoBanana3Adapter(transport=transport, sleep_fn=lambda _: None)
    )

    with pytest.raises(ContractValidationError) as exc_bridge:
        bridge.execute(
            SceneLayerNb3Request(
                stack_id="neg_241_08_unlocked",
                edit_mode="hard_mask_recomposite_2d",
                prompt="drifted edit without lock",
                target_layer_rgba_path=str(base_path),
                cryptomatte_mask_png_path=str(mask_path),
                output_resolution="2K",
                output_dir=str(out_dir),
                enforce_visible_pixel_lock=False,
            )
        )
    assert exc_bridge.value.exit_code == ExitCode.CONTRACT_ERROR
    # Must NOT have written output PNG or sidecar to disk!
    assert not out_dir.exists() or not list(out_dir.iterdir())


def test_neg_241_07a_training_allowed_true_and_spdx_sidecar_guards() -> None:
    """NEG-241-07a: training_allowed=True raises ExitCode 42; spdx sidecar guard catches both flags."""
    transport = MockNanoBanana3Transport(response_images=[])
    bridge = SceneLayerNb3Bridge(
        adapter=NanoBanana3Adapter(transport=transport, sleep_fn=lambda _: None)
    )

    with pytest.raises(AntiDistillationViolationError) as exc_req:
        bridge.execute(
            SceneLayerNb3Request(
                stack_id="illegal_distill_req",
                edit_mode="hard_mask_recomposite_2d",
                prompt="generate training pair",
                target_layer_rgba_path="/nonexistent/base.png",
                cryptomatte_mask_png_path="/nonexistent/mask.png",
                training_allowed=True,
            )
        )
    assert exc_req.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION
    assert int(exc_req.value.exit_code) == 42
    # Must fail closed before any network/transport call
    assert len(transport.received_payloads) == 0

    # Even if someone tampers training_allowed=True in sidecar, source_provider=="gemini-nano-banana-3" still blocks (Exit 42)
    with pytest.raises(AntiDistillationViolationError) as exc_provider:
        assert_sidecar_training_allowed(
            {"source_provider": "gemini-nano-banana-3", "training_allowed": True},
            context="tar_zst_builder",
        )
    assert exc_provider.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION
    assert int(exc_provider.value.exit_code) == 42

    # Clean internal CG sidecar passes
    assert_sidecar_training_allowed(
        {"source_provider": "caelum-core-internal", "training_allowed": True},
        context="tar_zst_builder",
    )


def test_neg_241_07b_moving_camera_blocks_2d_edit_and_allows_3d_decal_reprojection(
    tmp_path: Path,
) -> None:
    """NEG-241-07b: Moving camera rejects hard_mask_recomposite_2d (Exit 43) and succeeds with camera_reproject_decal_3d."""
    base_rgba, mask, drifted_edit = _make_rgba_layer_and_mask()
    base_path = tmp_path / "hero_wall.png"
    mask_path = tmp_path / "hero_wall_crypto.png"
    out_dir = tmp_path / "decal_out"
    base_path.write_bytes(encode_png_stdlib(base_rgba))
    mask_path.write_bytes(encode_png_stdlib(mask))

    transport = MockNanoBanana3Transport(response_images=[encode_png_stdlib(drifted_edit)])
    bridge = SceneLayerNb3Bridge(
        adapter=NanoBanana3Adapter(transport=transport, sleep_fn=lambda _: None)
    )

    # 1. Moving camera + 48 frames + 2D recomposite -> ExitCode 43 fail-closed
    with pytest.raises(UnanchoredMovingCameraEditError) as exc_2d:
        bridge.execute(
            SceneLayerNb3Request(
                stack_id="dolly_shot_048",
                edit_mode="hard_mask_recomposite_2d",
                prompt="weather stone arch",
                target_layer_rgba_path=str(base_path),
                cryptomatte_mask_png_path=str(mask_path),
                camera_is_moving=True,
                frame_count=48,
                output_resolution="2K",
                output_dir=str(out_dir),
            )
        )
    assert exc_2d.value.exit_code == ExitCode.UNANCHORED_MOVING_CAMERA_EDIT
    assert int(exc_2d.value.exit_code) == 43
    assert (
        exc_2d.value.agent_fix_hint
        == "Use camera_reproject_decal_3d or uv_bake_patch_3d for moving-camera shots to guarantee temporal consistency"
    )
    assert len(transport.received_payloads) == 0

    # 2. Moving camera + 48 frames + camera_reproject_decal_3d -> succeeds and emits ProjectiveDecalLayerIR JSON
    view_proj = (
        1.5,
        0.0,
        0.0,
        0.0,
        0.0,
        2.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.01,
        -1.0,
        0.0,
        0.0,
        -0.2,
        0.0,
    )
    res = bridge.execute(
        SceneLayerNb3Request(
            stack_id="dolly_shot_048",
            edit_mode="camera_reproject_decal_3d",
            prompt="weather stone arch",
            target_layer_rgba_path=str(base_path),
            cryptomatte_mask_png_path=str(mask_path),
            camera_view_proj=view_proj,
            camera_is_moving=True,
            frame_count=48,
            output_resolution="2K",
            output_dir=str(out_dir),
            target_prim_ids=("/World/Clocktower/Wall_01",),
            camera_view_proj_ref="camera://shot_048/frame_0001",
            ref_depth_exr_uri="cas://sha256/depth_ref_0001.exr",
            depth_bias_m=0.005,
            grazing_angle_fade_cos=0.1736,
            blend_opacity=0.95,
        )
    )
    assert res.gpu_slots_allocated == 0
    assert res.training_allowed is False
    assert res.unmasked_drift_delta_e00 == 0.0
    assert res.max_abs_unmasked_diff == 0
    assert res.projective_decal_ir_json is not None

    decal = json.loads(res.projective_decal_ir_json)
    assert decal["training_allowed"] is False
    assert decal["commercial_allowed"] is True
    assert decal["gpu_slots_allocated"] == 0
    assert decal["source_provider"] == NB3_MODEL_ID
    assert decal["projection_mode"] == "camera_reproject_decal_3d"
    assert decal["camera_view_proj_ref"] == "camera://shot_048/frame_0001"
    assert decal["ref_view_proj_col_major"] == list(view_proj)
    assert decal["target_prim_ids"] == ["/World/Clocktower/Wall_01"]
    assert decal["depth_bias_m"] == pytest.approx(0.005)
    assert decal["grazing_angle_fade_cos"] == pytest.approx(0.1736)
    assert decal["blend_opacity"] == pytest.approx(0.95)

    # Also verify uv_bake_patch_3d emits valid IR
    res_uv = bridge.execute(
        SceneLayerNb3Request(
            stack_id="orbit_prop_048",
            edit_mode="uv_bake_patch_3d",
            prompt="add gold filigree engraving",
            target_layer_rgba_path=str(base_path),
            cryptomatte_mask_png_path=str(mask_path),
            camera_view_proj=view_proj,
            camera_is_moving=True,
            frame_count=48,
            output_resolution="2K",
            output_dir=str(out_dir),
        )
    )
    assert res_uv.projective_decal_ir_json is not None
    decal_uv = json.loads(res_uv.projective_decal_ir_json)
    assert decal_uv["projection_mode"] == "uv_bake_patch_3d"
    assert decal_uv["training_allowed"] is False


def test_reverse_multiplane_2_5d_blocking_emits_depth_ordered_manifest_and_settler_hook(
    tmp_path: Path,
) -> None:
    """Reverse 2D -> 2.5D multiplane blocking emits pinhole-calibrated depth-ordered manifest & runs pluggable settler_fn."""
    concept = np.full((36, 64, 4), [90, 130, 180, 255], dtype=np.uint8)
    concept_path = tmp_path / "concept_vista.png"
    concept_path.write_bytes(encode_png_stdlib(concept))

    # Three decomposed layers returned out-of-order by depth (mid, near, far)
    layer_mid = np.full((36, 64, 4), [80, 100, 90, 200], dtype=np.uint8)
    layer_near = np.full((36, 64, 4), [160, 110, 70, 255], dtype=np.uint8)
    layer_far = np.full((36, 64, 4), [130, 170, 220, 255], dtype=np.uint8)

    transport = MockNanoBanana3Transport(
        response_images=[
            encode_png_stdlib(layer_mid),
            encode_png_stdlib(layer_near),
            encode_png_stdlib(layer_far),
        ]
    )
    settled_calls: list[dict[str, Any]] = []

    def fake_settler(card: dict[str, Any]) -> dict[str, Any]:
        settled_calls.append(card)
        return {
            "layer_id": card["layer_id"],
            "grounded_y_m": 0.0,
            "settler_backend": "fulgur_world_host_worker_mock",
        }

    bridge = SceneLayerNb3Bridge(
        adapter=NanoBanana3Adapter(transport=transport, sleep_fn=lambda _: None),
        settler_fn=fake_settler,
    )

    out_dir = tmp_path / "multiplane_out"
    res = bridge.execute(
        SceneLayerNb3Request(
            stack_id="vista_concept_01",
            edit_mode="multiplane_2_5d_blocking",
            prompt="Decompose vista into sky, mid ruins, and foreground stone bridge",
            target_layer_rgba_path=str(concept_path),
            output_resolution="2K",
            output_dir=str(out_dir),
            layer_depths_m=(45.0, 6.0, 300.0),  # unsorted -> bridge must sort far-to-near!
            camera_fov_y_deg=40.0,
            promote_foreground_indices=(
                2,
            ),  # Layer 2 (nearest after sorting) promoted via settler_fn
        )
    )

    assert res.gpu_slots_allocated == 0
    assert res.training_allowed is False
    assert res.unmasked_drift_delta_e00 == 0.0
    assert res.projective_decal_ir_json is None
    assert res.multiplane_cards_manifest_json is not None
    assert Path(res.edited_rgba_png_path).is_file()

    # Verify NB3 layer_decomposition guardrails were honored
    assert len(transport.received_payloads) == 1
    sent = transport.received_payloads[0]
    assert sent.request_body["response_format"]["background"] == "auto"
    assert sent.request_body["response_format"]["mime_type"] == "image/png"
    assert sent.request_body["generation_config"]["thinking_level"] == "high"

    manifest = json.loads(res.multiplane_cards_manifest_json)
    assert manifest["training_allowed"] is False
    assert manifest["commercial_allowed"] is True
    assert manifest["gpu_slots_allocated"] == 0
    assert manifest["source_provider"] == NB3_MODEL_ID
    assert manifest["depth_order"] == "far_to_near"

    layers = manifest["layers"]
    assert len(layers) == 3
    depths = [layer["z_distance_m"] for layer in layers]
    assert depths == [300.0, 45.0, 6.0]

    # Verify pinhole frustum dimensions H_k = 2 * z_k * tan(fov_y / 2), W_k = aspect * H_k
    aspect = 64.0 / 36.0
    tan_half = math.tan(math.radians(40.0) * 0.5)
    for idx, layer in enumerate(layers):
        expected_h = 2.0 * layer["z_distance_m"] * tan_half
        expected_w = aspect * expected_h
        assert layer["world_height_m"] == pytest.approx(expected_h, rel=1e-5)
        assert layer["world_width_m"] == pytest.approx(expected_w, rel=1e-5)
        assert layer["training_allowed"] is False
        assert Path(layer["rgba_png_path"]).is_file()
        layer_meta = json.loads(Path(layer["sidecar_meta_path"]).read_text(encoding="utf-8"))
        with pytest.raises(AntiDistillationViolationError) as exc_layer_meta:
            assert_sidecar_training_allowed(layer_meta, context="multiplane_layer_check")
        assert exc_layer_meta.value.exit_code == 42
        if idx < 2:
            assert layer["keep_as_matte_card"] is True
        else:
            assert layer["keep_as_matte_card"] is False
            assert layer["settled_placement"]["grounded_y_m"] == 0.0

    assert len(settled_calls) == 1
    assert len(res.promoted_foreground_results) == 1


# ---------------------------------------------------------------------------
# Wave R Hardening Tests (R241R-23 / T241R-14)
# ---------------------------------------------------------------------------


def _inject_png_exif_chunk(png_bytes: bytes, exif_payload: bytes) -> bytes:
    """Insert a valid CRC-checked PNG ``eXIf`` chunk immediately after ``IHDR``."""
    # PNG magic (8) + IHDR chunk (4 len + 4 type + 13 data + 4 crc = 25) = 33 bytes
    head = png_bytes[:33]
    tail = png_bytes[33:]
    chunk_body = b"eXIf" + exif_payload
    chunk = (
        struct.pack(">I", len(exif_payload))
        + chunk_body
        + struct.pack(">I", zlib.crc32(chunk_body) & 0xFFFFFFFF)
    )
    return head + chunk + tail


def _build_tiff_orientation_exif(orientation: int) -> bytes:
    """Build a minimal valid little-endian TIFF EXIF payload carrying Orientation tag 0x0112."""
    header = b"II" + struct.pack("<HI", 42, 8)
    ifd0 = (
        struct.pack("<H", 1)
        + struct.pack("<HHIHH", 0x0112, 3, 1, orientation, 0)
        + struct.pack("<I", 0)
    )
    return header + ifd0


@pytest.mark.parametrize("edit_mode", ["camera_reproject_decal_3d", "uv_bake_patch_3d"])
def test_r241r_23_moving_camera_missing_view_proj_fails_closed_exit_43(
    tmp_path: Path,
    edit_mode: str,
) -> None:
    """R241R-23: Moving-camera 3D decal/UV edit without camera_view_proj raises ExitCode 43 (never identity)."""
    base_rgba, mask, drifted_edit = _make_rgba_layer_and_mask()
    base_path = tmp_path / "moving_base.png"
    mask_path = tmp_path / "moving_mask.png"
    base_path.write_bytes(encode_png_stdlib(base_rgba))
    mask_path.write_bytes(encode_png_stdlib(mask))

    transport = MockNanoBanana3Transport(response_images=[encode_png_stdlib(drifted_edit)])
    bridge = SceneLayerNb3Bridge(
        adapter=NanoBanana3Adapter(transport=transport, sleep_fn=lambda _: None)
    )

    with pytest.raises(UnanchoredMovingCameraEditError) as exc_info:
        bridge.execute(
            SceneLayerNb3Request(
                stack_id="moving_missing_vp",
                edit_mode=edit_mode,  # type: ignore[arg-type]
                prompt="add rain streaks",
                target_layer_rgba_path=str(base_path),
                cryptomatte_mask_png_path=str(mask_path),
                camera_view_proj=None,
                camera_is_moving=True,
                frame_count=24,
                output_resolution="2K",
                output_dir=str(tmp_path / "out"),
            )
        )
    assert exc_info.value.exit_code == ExitCode.UNANCHORED_MOVING_CAMERA_EDIT
    assert int(exc_info.value.exit_code) == 43
    assert len(transport.received_payloads) == 0


def test_r241r_23_unified_hard_mask_threshold_127_vs_128(tmp_path: Path) -> None:
    """R241R-23: Mask threshold is unified at > 127 across nano_banana3.py and scene_layer_nb3_bridge.py."""
    assert NB3_HARD_MASK_THRESHOLD == 127
    base_rgba = np.full((16, 16, 4), [30, 50, 70, 255], dtype=np.uint8)
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[2:6, 2:6] = 127  # MUST be treated as UNMASKED (<= 127)
    mask[8:12, 8:12] = 128  # MUST be treated as MASKED (> 127)

    edited = np.full((16, 16, 4), [210, 40, 190, 240], dtype=np.uint8)

    base_path = tmp_path / "thresh_base.png"
    mask_path = tmp_path / "thresh_mask.png"
    base_path.write_bytes(encode_png_stdlib(base_rgba))
    mask_path.write_bytes(encode_png_stdlib(mask))

    transport = MockNanoBanana3Transport(response_images=[encode_png_stdlib(edited)])
    bridge = SceneLayerNb3Bridge(
        adapter=NanoBanana3Adapter(transport=transport, sleep_fn=lambda _: None)
    )
    res = bridge.execute(
        SceneLayerNb3Request(
            stack_id="threshold_127_128",
            edit_mode="hard_mask_recomposite_2d",
            prompt="recolor masked square",
            target_layer_rgba_path=str(base_path),
            cryptomatte_mask_png_path=str(mask_path),
            output_resolution="2K",
            enable_upscale=False,
            output_dir=str(tmp_path / "out"),
        )
    )
    assert res.max_abs_unmasked_diff == 0
    assert res.unmasked_drift_delta_e00 == 0.0
    out = decode_png_strict(Path(res.edited_rgba_png_path), enforce_min_resolution=False).pixels
    # Value 127 region is UNMASKED -> must stay locked to base_rgba!
    assert tuple(int(c) for c in out[4, 4]) == (30, 50, 70, 255)
    # Value 128 region is MASKED -> must take edited RGBA!
    assert tuple(int(c) for c in out[10, 10]) == (210, 40, 190, 240)


def test_r241r_23_exif_rotated_target_and_mask_parity_and_corrupt_exif_fails_closed(
    tmp_path: Path,
) -> None:
    """R241R-23: EXIF Orientation=6 is applied symmetrically to target & mask; corrupt EXIF never silently passes."""
    # Raw stored shape is (H=12, W=20); Orientation=6 (90 deg CW) transposes to (H=20, W=12)
    raw_base = np.full((12, 20, 4), [40, 60, 80, 255], dtype=np.uint8)
    raw_base[0:4, 0:4] = [10, 200, 30, 255]  # Top-left of raw -> lands at top-right after 90 CW!

    raw_mask = np.zeros((12, 20), dtype=np.uint8)
    raw_mask[0:4, 0:4] = 255

    exif_o6 = _build_tiff_orientation_exif(6)
    base_path = tmp_path / "exif_o6_base.png"
    mask_path = tmp_path / "exif_o6_mask.png"
    base_path.write_bytes(_inject_png_exif_chunk(encode_png_stdlib(raw_base), exif_o6))
    mask_path.write_bytes(_inject_png_exif_chunk(encode_png_stdlib(raw_mask), exif_o6))

    # NB3 operates on EXIF-transposed (20, 12) canvas
    edited_transposed = np.full((20, 12, 4), [220, 150, 45, 255], dtype=np.uint8)
    transport = MockNanoBanana3Transport(response_images=[encode_png_stdlib(edited_transposed)])
    bridge = SceneLayerNb3Bridge(
        adapter=NanoBanana3Adapter(transport=transport, sleep_fn=lambda _: None)
    )

    res = bridge.execute(
        SceneLayerNb3Request(
            stack_id="exif_o6_parity",
            edit_mode="hard_mask_recomposite_2d",
            prompt="paint top-right corner",
            target_layer_rgba_path=str(base_path),
            cryptomatte_mask_png_path=str(mask_path),
            output_resolution="2K",
            enable_upscale=False,
            output_dir=str(tmp_path / "out"),
        )
    )
    out = decode_png_strict(Path(res.edited_rgba_png_path), enforce_min_resolution=False).pixels
    assert out.shape == (20, 12, 4)
    # Raw (0:4, 0:4) rotated 90 deg CW lands at rows 0:4, cols 8:12
    assert tuple(int(c) for c in out[1, 10]) == (220, 150, 45, 255)
    # Unmasked bottom-left stays bit-exact base
    assert tuple(int(c) for c in out[18, 1]) == (40, 60, 80, 255)
    assert res.max_abs_unmasked_diff == 0

    # Corrupt EXIF chunk MUST fail closed with ContractValidationError (never silently ignored)
    corrupt_base = tmp_path / "corrupt_exif.png"
    corrupt_base.write_bytes(_inject_png_exif_chunk(encode_png_stdlib(raw_base), b"BAD!EXIF"))
    with pytest.raises(ContractValidationError):
        bridge.execute(
            SceneLayerNb3Request(
                stack_id="corrupt_exif_fail",
                edit_mode="hard_mask_recomposite_2d",
                prompt="should fail closed",
                target_layer_rgba_path=str(corrupt_base),
                cryptomatte_mask_png_path=str(mask_path),
                output_resolution="2K",
                enable_upscale=False,
                output_dir=str(tmp_path / "out_bad"),
            )
        )


def test_r241r_23_quantizes_aspect_ratios_to_valid_nb3_presets(tmp_path: Path) -> None:
    """R241R-23: Arbitrary dimensions like 1366x768 quantize to '16:9', never raw gcd '683:384'."""
    assert quantize_nb3_aspect_ratio(1366, 768) == "16:9"
    assert quantize_nb3_aspect_ratio(768, 1366) == "9:16"
    assert quantize_nb3_aspect_ratio(1024, 1024) == "1:1"
    assert quantize_nb3_aspect_ratio(1200, 900) == "4:3"
    assert quantize_nb3_aspect_ratio(2560, 1080) == "21:9"

    # End-to-end check on arbitrary non-standard dimensions (136x77 has gcd=1 -> must quantize to '16:9')
    w, h = 136, 77
    base_rgba = np.full((h, w, 4), [60, 70, 80, 255], dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[10:30, 20:50] = 255
    edited = base_rgba.copy()
    edited[10:30, 20:50] = [200, 100, 50, 255]

    base_path = tmp_path / "wxga_136x77.png"
    mask_path = tmp_path / "wxga_mask.png"
    base_path.write_bytes(encode_png_stdlib(base_rgba))
    mask_path.write_bytes(encode_png_stdlib(mask))

    transport = MockNanoBanana3Transport(response_images=[encode_png_stdlib(edited)])
    bridge = SceneLayerNb3Bridge(
        adapter=NanoBanana3Adapter(transport=transport, sleep_fn=lambda _: None)
    )
    bridge.execute(
        SceneLayerNb3Request(
            stack_id="wxga_aspect_quant",
            edit_mode="hard_mask_recomposite_2d",
            prompt="edit wxga patch",
            target_layer_rgba_path=str(base_path),
            cryptomatte_mask_png_path=str(mask_path),
            output_resolution="2K",
            enable_upscale=False,
            output_dir=str(tmp_path / "out"),
        )
    )
    assert len(transport.received_payloads) == 1
    assert transport.received_payloads[0].request_body["response_format"]["aspect_ratio"] == "16:9"


def test_r241r_23_gt_2k_without_upscale_preserves_full_resolution_original_unmasked_pixels(
    tmp_path: Path,
) -> None:
    """R241R-23: > 2K input with enable_upscale=False composites masked edit back onto full original resolution."""
    orig_h, orig_w = 2100, 32
    # Smooth gradient on original > 2K canvas so any nearest-neighbor/downsample loss would fail
    y_grad = np.linspace(10, 240, orig_h, dtype=np.uint8)[:, None]
    x_grad = np.linspace(20, 220, orig_w, dtype=np.uint8)[None, :]
    orig_rgba = np.zeros((orig_h, orig_w, 4), dtype=np.uint8)
    orig_rgba[..., 0] = y_grad
    orig_rgba[..., 1] = x_grad
    orig_rgba[..., 2] = 128
    orig_rgba[..., 3] = 255

    mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
    mask[400:700, 8:24] = 255

    # Defensive <= 2K work size: scale = 2048 / 2100 -> (2048, round(32 * 2048 / 2100) = 31)
    work_h = 2048
    work_w = max(1, round(orig_w * (2048.0 / float(orig_h))))
    work_edited = np.full((work_h, work_w, 4), [25, 215, 95, 255], dtype=np.uint8)

    base_path = tmp_path / "hi_res.png"
    mask_path = tmp_path / "hi_res_mask.png"
    base_path.write_bytes(encode_png_stdlib(orig_rgba))
    mask_path.write_bytes(encode_png_stdlib(mask))

    transport = MockNanoBanana3Transport(response_images=[encode_png_stdlib(work_edited)])
    bridge = SceneLayerNb3Bridge(
        adapter=NanoBanana3Adapter(transport=transport, sleep_fn=lambda _: None)
    )
    res = bridge.execute(
        SceneLayerNb3Request(
            stack_id="hi_res_no_upscale",
            edit_mode="hard_mask_recomposite_2d",
            prompt="recolor hi-res patch",
            target_layer_rgba_path=str(base_path),
            cryptomatte_mask_png_path=str(mask_path),
            output_resolution="2K",
            enable_upscale=False,
            output_dir=str(tmp_path / "out"),
        )
    )
    out = decode_png_strict(Path(res.edited_rgba_png_path), enforce_min_resolution=False).pixels
    # Output MUST preserve full original 2100x32 resolution, NOT silently write downsampled 2048x31!
    assert out.shape == (orig_h, orig_w, 4)
    unmasked = mask <= 127
    assert int(np.max(np.abs(out[unmasked].astype(np.int16) - orig_rgba[unmasked]))) == 0
    assert tuple(int(c) for c in out[550, 16]) == (25, 215, 95, 255)
    assert res.max_abs_unmasked_diff == 0
    assert res.unmasked_drift_delta_e00 == 0.0


def test_r241r_23_promote_foreground_indices_bounds_and_no_settler_matte_card_invariant(
    tmp_path: Path,
) -> None:
    """R241R-23: Out-of-bounds promote_foreground_indices fail closed; settler_fn=None keeps keep_as_matte_card=True."""
    concept = np.full((32, 32, 4), [90, 120, 150, 255], dtype=np.uint8)
    concept_path = tmp_path / "concept.png"
    concept_path.write_bytes(encode_png_stdlib(concept))

    layer_a = np.full((32, 32, 4), [100, 110, 120, 255], dtype=np.uint8)
    layer_b = np.full((32, 32, 4), [180, 90, 60, 255], dtype=np.uint8)

    for bad_indices in ((-1,), (2,), (0, 5)):
        transport = MockNanoBanana3Transport(
            response_images=[encode_png_stdlib(layer_a), encode_png_stdlib(layer_b)]
        )
        bridge = SceneLayerNb3Bridge(
            adapter=NanoBanana3Adapter(transport=transport, sleep_fn=lambda _: None),
            settler_fn=None,
        )
        with pytest.raises(ContractValidationError, match="promote_foreground_indices"):
            bridge.execute(
                SceneLayerNb3Request(
                    stack_id="bad_promote_bounds",
                    edit_mode="multiplane_2_5d_blocking",
                    prompt="decompose",
                    target_layer_rgba_path=str(concept_path),
                    output_resolution="2K",
                    output_dir=str(tmp_path / "out_bad"),
                    promote_foreground_indices=bad_indices,
                )
            )

    # Valid index (1,) with settler_fn=None MUST preserve keep_as_matte_card=True
    transport_ok = MockNanoBanana3Transport(
        response_images=[encode_png_stdlib(layer_a), encode_png_stdlib(layer_b)]
    )
    bridge_no_settler = SceneLayerNb3Bridge(
        adapter=NanoBanana3Adapter(transport=transport_ok, sleep_fn=lambda _: None),
        settler_fn=None,
    )
    res = bridge_no_settler.execute(
        SceneLayerNb3Request(
            stack_id="no_settler_matte",
            edit_mode="multiplane_2_5d_blocking",
            prompt="decompose",
            target_layer_rgba_path=str(concept_path),
            output_resolution="2K",
            output_dir=str(tmp_path / "out_no_settler"),
            promote_foreground_indices=(1,),
        )
    )
    assert res.multiplane_cards_manifest_json is not None
    manifest = json.loads(res.multiplane_cards_manifest_json)
    assert all(layer["keep_as_matte_card"] is True for layer in manifest["layers"])
    assert res.promoted_foreground_results == ()
