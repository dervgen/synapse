"""Golden FGPP dataset verification helpers for ``scripts/prepare_datasets.py --verify``."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from synapse.errors import ExitCode
from synapse.fgpp import import_fgpp
from synapse.fgpp.frame import FGPPSequence
from synapse.fgpp.schema import (
    FGPP_BYTES_PER_PIXEL,
    FGPP_CHANNEL_SPECS,
    FGPP_NUM_CHANNELS,
    PixelType,
)

from scripts._prepare_fulgur import _sha256_file


def _exr_pixel_hash(exr_path: Path) -> str:
    """Compute a SHA-256 digest over decoded channel byte payloads of *exr_path*."""
    import OpenEXR

    exr_in = OpenEXR.InputFile(str(exr_path))
    try:
        channels = exr_in.header()["channels"]
        h = hashlib.sha256()
        for ch_name in sorted(channels.keys()):
            h.update(ch_name.encode("ascii"))
            h.update(b"\x00")
            h.update(exr_in.channel(ch_name))
        return h.hexdigest()
    finally:
        exr_in.close()


def _verify_fgpp_exr_header(exr_path: Path) -> list[str]:
    """Verify exact 15-channel 34 B/px FGPP OpenEXR header and PixelTypes."""
    import Imath
    import OpenEXR

    pt_to_imath = {
        PixelType.UINT32: (Imath.PixelType(Imath.PixelType.UINT), 4),
        PixelType.FLOAT: (Imath.PixelType(Imath.PixelType.FLOAT), 4),
        PixelType.HALF: (Imath.PixelType(Imath.PixelType.HALF), 2),
    }
    expected_map = {name: pt_to_imath[pt] for name, pt, _ in FGPP_CHANNEL_SPECS}

    errors: list[str] = []
    exr_in = OpenEXR.InputFile(str(exr_path))
    try:
        channels = exr_in.header().get("channels", {})
    finally:
        exr_in.close()

    actual_names = set(channels.keys())
    expected_names = set(expected_map.keys())
    if len(channels) != FGPP_NUM_CHANNELS or actual_names != expected_names:
        missing = sorted(expected_names - actual_names)
        extra = sorted(actual_names - expected_names)
        errors.append(
            f"{exr_path.name}: expected {FGPP_NUM_CHANNELS} FGPP channels, got {len(channels)} "
            f"(missing={missing}, extra={extra})"
        )
        return errors

    total_bpp = 0
    for ch_name, (exp_type, byte_size) in expected_map.items():
        actual_type = channels[ch_name].type
        if actual_type != exp_type:
            errors.append(
                f"{exr_path.name}: channel '{ch_name}' PixelType mismatch "
                f"(expected={exp_type}, got={actual_type})"
            )
        else:
            total_bpp += byte_size

    if not errors and total_bpp != FGPP_BYTES_PER_PIXEL:
        errors.append(
            f"{exr_path.name}: computed bytes/pixel={total_bpp}, expected {FGPP_BYTES_PER_PIXEL}"
        )
    return errors


def _verify_beauty_exr_header(exr_path: Path) -> list[str]:
    """Verify paired ``beauty_XXXXXX.exr`` has HALF R, G, B channels."""
    import Imath
    import OpenEXR

    half_pt = Imath.PixelType(Imath.PixelType.HALF)
    exr_in = OpenEXR.InputFile(str(exr_path))
    try:
        channels = exr_in.header().get("channels", {})
    finally:
        exr_in.close()

    errors: list[str] = []
    if set(channels.keys()) != {"R", "G", "B"}:
        errors.append(
            f"{exr_path.name}: expected RGB channels {{'R','G','B'}}, got {sorted(channels.keys())}"
        )
        return errors
    for ch in ("R", "G", "B"):
        if channels[ch].type != half_pt:
            errors.append(
                f"{exr_path.name}: beauty channel '{ch}' expected HALF, got {channels[ch].type}"
            )
    return errors


def _read_depth_channel(exr_path: Path, width: int, height: int) -> np.ndarray:
    """Read float32 ``CameraLinearDepth.Z`` channel from *exr_path*."""
    import Imath
    import OpenEXR

    exr_in = OpenEXR.InputFile(str(exr_path))
    try:
        raw = exr_in.channel("CameraLinearDepth.Z", Imath.PixelType(Imath.PixelType.FLOAT))
    finally:
        exr_in.close()
    return np.frombuffer(raw, dtype=np.float32).reshape((height, width))


def _check_depth_reprojection_pair(
    seq_dir: Path,
    seq_meta: FGPPSequence,
    idx_a: int,
    idx_b: int,
) -> list[str]:
    """Verify cross-frame camera-depth reprojection consistency between two frames."""
    cam_a = seq_meta.frames[idx_a].camera
    cam_b = seq_meta.frames[idx_b].camera
    w, h = cam_a.width, cam_a.height
    if w <= 0 or h <= 0 or cam_a.fx <= 0 or cam_a.fy <= 0:
        return []

    depth_a = _read_depth_channel(seq_dir / f"frame_{idx_a:06d}.exr", w, h)
    depth_b = _read_depth_channel(seq_dir / f"frame_{idx_b:06d}.exr", w, h)

    valid = np.isfinite(depth_a) & (depth_a > max(cam_a.z_near, 0.05)) & (depth_a < 45.0)
    ys, xs = np.where(valid)
    if xs.size < 16:
        return []
    step = max(1, xs.size // 2048)
    xs = xs[::step]
    ys = ys[::step]
    za = depth_a[ys, xs].astype(np.float64)

    xc = (xs.astype(np.float64) + 0.5 - cam_a.cx) / cam_a.fx
    yc = -(ys.astype(np.float64) + 0.5 - cam_a.cy) / cam_a.fy
    pts_c = np.stack([xc * za, yc * za, -za], axis=-1)
    pts_w = (pts_c @ cam_a.world_matrix[:3, :3].T) + cam_a.world_matrix[:3, 3]
    pts_b = (pts_w @ cam_b.view_matrix[:3, :3].T) + cam_b.view_matrix[:3, 3]
    zb_pred = -pts_b[:, 2]
    in_front = zb_pred > max(cam_b.z_near, 0.05)
    if not np.any(in_front):
        return []

    ub = np.rint(cam_b.fx * (pts_b[in_front, 0] / zb_pred[in_front]) + cam_b.cx - 0.5).astype(
        np.int64
    )
    vb = np.rint(cam_b.cy - cam_b.fy * (pts_b[in_front, 1] / zb_pred[in_front]) - 0.5).astype(
        np.int64
    )
    in_bounds = (ub >= 0) & (ub < w) & (vb >= 0) & (vb < h)
    if int(np.sum(in_bounds)) < 16:
        return []

    zb_gt = depth_b[vb[in_bounds], ub[in_bounds]].astype(np.float64)
    zb_p = zb_pred[in_front][in_bounds]
    rel_err = np.abs(zb_p - zb_gt) / np.maximum(zb_p, 1e-3)
    q25_err = float(np.percentile(rel_err, 25))
    if q25_err > 0.35:
        return [
            f"camera-depth reprojection mismatch between frame {idx_a} and {idx_b}: "
            f"q25 relative depth error={q25_err:.3f} (> 0.35)"
        ]
    return []


def _resolve_sequence_dir(output_root: Path, ds_key: str, rel_path: str) -> Path | None:
    """Resolve sequence directory under *output_root* supporting both nested and flat relpaths."""
    candidates = [output_root / rel_path]
    if ds_key.startswith("track_b"):
        candidates.append(output_root / "track_b_fulgur" / rel_path)
    elif ds_key.startswith("track_a"):
        candidates.append(output_root / "track_a_caelum" / rel_path)
    else:
        candidates.append(output_root / "track_b_fulgur" / rel_path)
        candidates.append(output_root / "track_a_caelum" / rel_path)
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def verify_golden_datasets(
    output_root: Path,
    manifest_path: Path,
) -> tuple[int, dict[str, Any]]:
    """Verify all golden sequences declared in *manifest_path* under *output_root*.

    Returns ``(exit_code, report_dict)``.
    """
    if not manifest_path.is_file():
        return int(ExitCode.RESOURCE_MISSING), {
            "ok": False,
            "exit_code": int(ExitCode.RESOURCE_MISSING),
            "errors": [f"Manifest file not found: {manifest_path}"],
        }

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return int(ExitCode.CONTRACT_ERROR), {
            "ok": False,
            "exit_code": int(ExitCode.CONTRACT_ERROR),
            "errors": [f"Failed to parse manifest '{manifest_path}': {exc}"],
        }

    datasets = manifest.get("datasets")
    if not isinstance(datasets, dict) or not datasets:
        return int(ExitCode.CONTRACT_ERROR), {
            "ok": False,
            "exit_code": int(ExitCode.CONTRACT_ERROR),
            "errors": ["Manifest missing non-empty 'datasets' mapping."],
        }

    try:
        import Imath  # noqa: F401
        import OpenEXR  # noqa: F401
    except ImportError as exc:
        return int(ExitCode.BACKEND_UNAVAILABLE), {
            "ok": False,
            "exit_code": int(ExitCode.BACKEND_UNAVAILABLE),
            "errors": [f"OpenEXR/Imath required for --verify: {exc}"],
        }

    resource_errors: list[str] = []
    contract_errors: list[str] = []
    checked: dict[str, Any] = {}

    for ds_key, rec in datasets.items():
        if not isinstance(rec, dict):
            contract_errors.append(f"{ds_key}: manifest entry is not an object")
            continue
        rel_path = str(rec.get("relative_path", ""))
        seq_dir = _resolve_sequence_dir(output_root, ds_key, rel_path)
        if seq_dir is None:
            resource_errors.append(
                f"{ds_key}: sequence directory not found under '{output_root}' (rel='{rel_path}')"
            )
            continue

        meta_path = seq_dir / "metadata.json"
        frame0_path = seq_dir / "frame_000000.exr"
        if not meta_path.is_file():
            resource_errors.append(f"{ds_key}: missing metadata.json at {meta_path}")
            continue
        if not frame0_path.is_file():
            resource_errors.append(f"{ds_key}: missing frame_000000.exr at {frame0_path}")
            continue

        # 1. Exact SHA-256 checks for metadata.json and frame_000000.exr (exit 20 on mismatch)
        actual_meta_sha = _sha256_file(meta_path)
        expected_meta_sha = rec.get("metadata_sha256")
        if expected_meta_sha and actual_meta_sha != expected_meta_sha:
            resource_errors.append(
                f"{ds_key}: metadata_sha256 mismatch "
                f"(expected={expected_meta_sha}, actual={actual_meta_sha})"
            )
        actual_f0_sha = _sha256_file(frame0_path)
        expected_f0_sha = rec.get("frame_000000_sha256")
        if expected_f0_sha and actual_f0_sha != expected_f0_sha:
            resource_errors.append(
                f"{ds_key}: frame_000000_sha256 mismatch "
                f"(expected={expected_f0_sha}, actual={actual_f0_sha})"
            )

        # 2. T = 4k + 1 frame count contract
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        manifest_n = int(rec.get("num_frames", 0))
        meta_frames = meta.get("frames", [])
        if manifest_n < 1 or (manifest_n - 1) % 4 != 0:
            contract_errors.append(
                f"{ds_key}: num_frames={manifest_n} violates T = 4k + 1 (k >= 0)"
            )
        if len(meta_frames) != manifest_n:
            contract_errors.append(
                f"{ds_key}: metadata.json frame count ({len(meta_frames)}) != manifest num_frames ({manifest_n})"
            )

        # 3. 15-channel 34 B/px OpenEXR exact PixelType & frame presence
        for idx in range(manifest_n):
            fpath = seq_dir / f"frame_{idx:06d}.exr"
            if not fpath.is_file():
                resource_errors.append(f"{ds_key}: missing EXR frame {fpath.name}")
                continue
            if idx in (0, manifest_n - 1, 3, 17, 20):
                for err in _verify_fgpp_exr_header(fpath):
                    contract_errors.append(f"{ds_key}: {err}")

        # 4. Paired beauty_XXXXXX.exr presence & HALF RGB header (Track A & Track B)
        if rec.get("has_beauty_gt") is not True:
            contract_errors.append(
                f"{ds_key}: manifest must declare has_beauty_gt=true for Track A & Track B"
            )
        missing_beauty = 0
        for idx in range(manifest_n):
            bpath = seq_dir / f"beauty_{idx:06d}.exr"
            if not bpath.is_file():
                missing_beauty += 1
        if missing_beauty > 0:
            resource_errors.append(
                f"{ds_key}: missing {missing_beauty}/{manifest_n} paired beauty_XXXXXX.exr files"
            )
        else:
            for b_idx in sorted({0, manifest_n - 1}):
                for err in _verify_beauty_exr_header(seq_dir / f"beauty_{b_idx:06d}.exr"):
                    contract_errors.append(f"{ds_key}: {err}")

        # 5. Anti-tiling & camera-frame consistency on long sequences (num_frames > 17)
        non_tiled_ok = True
        if manifest_n > 17:
            f3 = seq_dir / "frame_000003.exr"
            f20 = seq_dir / "frame_000020.exr"
            f17 = seq_dir / "frame_000017.exr"
            if f3.is_file() and f20.is_file():
                h3 = _exr_pixel_hash(f3)
                h20 = _exr_pixel_hash(f20)
                if h20 == h3:
                    non_tiled_ok = False
                    contract_errors.append(
                        f"{ds_key}: anti-tiling violation — frame_000020.exr pixel hash equals "
                        f"frame_000003.exr ({h20[:12]}), indicating idx % 17 tiling bug"
                    )
            if frame0_path.is_file() and f17.is_file():
                h0 = _exr_pixel_hash(frame0_path)
                h17 = _exr_pixel_hash(f17)
                if h17 == h0:
                    non_tiled_ok = False
                    contract_errors.append(
                        f"{ds_key}: anti-tiling violation — frame_000017.exr pixel hash equals "
                        f"frame_000000.exr ({h17[:12]})"
                    )
            b3 = seq_dir / "beauty_000003.exr"
            b20 = seq_dir / "beauty_000020.exr"
            if b3.is_file() and b20.is_file() and _exr_pixel_hash(b20) == _exr_pixel_hash(b3):
                non_tiled_ok = False
                contract_errors.append(
                    f"{ds_key}: anti-tiling violation — beauty_000020.exr pixel hash equals beauty_000003.exr"
                )
            if (
                f3.is_file()
                and f20.is_file()
                and (seq_dir / "frame_000001.exr").is_file()
                and len(meta_frames) >= 21
            ):
                seq_meta = FGPPSequence.load_metadata(seq_dir)
                if np.allclose(
                    seq_meta.frames[20].camera.view_matrix,
                    seq_meta.frames[3].camera.view_matrix,
                    atol=1e-6,
                ):
                    contract_errors.append(
                        f"{ds_key}: camera extrinsics identical between frame 3 and frame 20"
                    )
                for err in _check_depth_reprojection_pair(seq_dir, seq_meta, 0, 1):
                    contract_errors.append(f"{ds_key}: {err}")
                for err in _check_depth_reprojection_pair(seq_dir, seq_meta, 16, 17):
                    contract_errors.append(f"{ds_key}: {err}")

        checked[ds_key] = {
            "path": str(seq_dir),
            "num_frames": manifest_n,
            "has_beauty_gt": missing_beauty == 0 and rec.get("has_beauty_gt") is True,
            "verified_non_tiled": non_tiled_ok,
        }

    all_errors = resource_errors + contract_errors
    if resource_errors:
        exit_code = int(ExitCode.RESOURCE_MISSING)
    elif contract_errors:
        exit_code = int(ExitCode.CONTRACT_ERROR)
    else:
        exit_code = int(ExitCode.OK)

    return exit_code, {
        "ok": exit_code == 0,
        "exit_code": exit_code,
        "checked_datasets": checked,
        "errors": all_errors,
    }


def _summarize_sequence(seq_dir: Path, output_root: Path | None = None) -> dict[str, Any]:
    """Validate an exported FGPP directory and return its manifest record."""
    seq = import_fgpp(seq_dir, lazy=False)
    f0 = seq.frames[0]  # type: ignore[union-attr]
    assert f0.cryptomatte_id is not None
    unique_ids = [int(x) for x in np.unique(f0.cryptomatte_id)]
    meta_path = seq_dir / "metadata.json"
    frame0_path = seq_dir / "frame_000000.exr"
    beauty_files = sorted(seq_dir.glob("beauty_*.exr"))
    num_frames = int(seq.num_frames)  # type: ignore[union-attr]

    verified_non_tiled = True
    if num_frames > 17:
        f3, f20, f17 = (
            seq_dir / "frame_000003.exr",
            seq_dir / "frame_000020.exr",
            seq_dir / "frame_000017.exr",
        )
        verified_non_tiled = (
            f3.is_file()
            and f20.is_file()
            and f17.is_file()
            and _exr_pixel_hash(f20) != _exr_pixel_hash(f3)
            and _exr_pixel_hash(f17) != _exr_pixel_hash(frame0_path)
        )

    rel_path = seq_dir.name
    if output_root is not None:
        try:
            rel_path = seq_dir.resolve().relative_to(output_root.resolve()).as_posix()
        except ValueError:
            rel_path = seq_dir.name

    return {
        "scene_id": seq.scene_id,  # type: ignore[union-attr]
        "relative_path": rel_path,
        "num_frames": num_frames,
        "fps": seq.fps,  # type: ignore[union-attr]
        "resolution": [f0.width, f0.height],
        "unique_cryptomatte_ids_frame0": len(unique_ids),
        "has_beauty_gt": len(beauty_files) == num_frames,
        "verified_non_tiled": verified_non_tiled,
        "metadata_sha256": _sha256_file(meta_path),
        "frame_000000_sha256": _sha256_file(frame0_path),
    }
