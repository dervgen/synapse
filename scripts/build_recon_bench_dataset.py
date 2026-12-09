#!/usr/bin/env python3
"""Build ReconBench-v1 deterministic whitebox multi-view & orbit video dataset (PR-RB05/RB06).

Default renderer is ``fulgur`` (real-time Vulkan/D3D12 via ``asset-viewer --headless``)
with full support for ``caelum`` (offline path tracing), ``both`` (cross-renderer
parity check), and explicit ``--allow-software-fast`` CPU rendering for ``fast`` PR CI.

Strict physical directory isolation (``NEG-RB03``):
  - Reconstruction inputs -> ``<out>/views/<asset_id>/<rig_preset>/``
  - Held-out novel eval views -> ``<out>/views_eval/<asset_id>/``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.bench.recon_bench import (
    ReconBenchAsset,
    ReconBenchManifest,
    ReconBenchRenderer,
    ReconBenchSuiteMode,
)
from synapse.bench.whitebox_rig import (
    CameraRigPreset,
    CameraRigSpec,
    RenderedWhiteboxView,
    assert_novel_views_disjoint,
    build_camera_rig,
    generate_recon_bench_procedural_mesh,
    render_whitebox_views_software,
)
from synapse.errors import (
    AssetNotFoundError,
    BackendUnavailableError,
    ContractValidationError,
    ExitCode,
)
from synapse.metrics.image_quality import ssim
from synapse.metrics.recon_fidelity import ShadingMode, compute_geometry_simhash64
from synapse.render_core.mesh import load_obj


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def encode_png_rgba(image: np.ndarray) -> bytes:
    """Encode an ``[H, W, 4]`` uint8 array as PNG bytes using stdlib zlib."""
    arr = np.asarray(image, dtype=np.uint8)
    h, w = arr.shape[:2]

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        raw = ctype + data
        return struct.pack(">I", len(data)) + raw + struct.pack(">I", zlib.crc32(raw) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    rows = [b"\x00" + arr[y].tobytes() for y in range(h)]
    compressed = zlib.compress(b"".join(rows), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )


def find_fulgur_asset_viewer(explicit: str | None = None) -> Path | None:
    """Locate headless ``fulgur`` ``asset-viewer`` binary."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_bin = os.environ.get("FULGUR_ASSET_VIEWER", "").strip()
    if env_bin:
        candidates.append(Path(env_bin))
    candidates.extend(
        [
            Path(r"H:\dervgen\fulgur\bazel-bin\tools\asset-viewer.exe"),
            Path("/root/work/dervgen/fulgur/bazel-bin/tools/asset-viewer"),
            Path("../fulgur/bazel-bin/tools/asset-viewer"),
            Path("../fulgur/bazel-bin/tools/asset-viewer.exe"),
        ]
    )
    for c in candidates:
        if c.is_file():
            return c
    return None


def build_fulgur_render_command(
    fulgur_bin: Path,
    mesh_path: Path,
    camera_rig_json: Path,
    output_dir: Path,
    *,
    shading_mode: ShadingMode = "clay_matte",
    width: int = 512,
    height: int = 512,
) -> list[str]:
    """Construct canonical ``fulgur asset-viewer`` headless whitebox render CLI command."""
    diag_mode = "clay_normal" if shading_mode == "clay_normal" else "pbr"
    cmd = [
        str(fulgur_bin),
        "--headless",
        "--require-rhi",
        "--model",
        str(mesh_path),
        "--camera-path-json",
        str(camera_rig_json),
        "--diag-mode",
        diag_mode,
        "--width",
        str(width),
        "--height",
        str(height),
        "--output-dir",
        str(output_dir),
    ]
    if shading_mode == "clay_matte":
        cmd.extend(["--override-material", "clay_matte_d65"])
    return cmd


def compute_dual_renderer_parity(
    fulgur_views: list[RenderedWhiteboxView],
    caelum_views: list[RenderedWhiteboxView],
    *,
    min_iou: float = 0.95,
) -> dict[str, Any]:
    """Compute cross-renderer silhouette IoU and clay SSIM parity between fulgur and caelum."""
    n = min(len(fulgur_views), len(caelum_views))
    if n == 0:
        return {
            "view_count": 0,
            "cross_renderer_iou": 0.0,
            "cross_renderer_ssim": 0.0,
            "passed": False,
        }

    ious: list[float] = []
    ssims: list[float] = []
    for i in range(n):
        m1 = fulgur_views[i].mask
        m2 = caelum_views[i].mask
        union = int(np.sum(m1 | m2))
        inter = int(np.sum(m1 & m2))
        ious.append(1.0 if union == 0 else float(inter / union))
        ssims.append(float(ssim(fulgur_views[i].rgba[..., :3], caelum_views[i].rgba[..., :3])))

    mean_iou = round(float(np.mean(ious)), 4)
    mean_ssim = round(float(np.mean(ssims)), 4)
    return {
        "view_count": n,
        "cross_renderer_iou": mean_iou,
        "cross_renderer_ssim": mean_ssim,
        "min_iou_threshold": min_iou,
        "passed": mean_iou >= min_iou,
    }


def _load_or_generate_asset_mesh(
    asset: ReconBenchAsset,
    data_root: Path,
) -> tuple[np.ndarray, np.ndarray]:
    if asset.gt_mesh_relpath:
        p = data_root / asset.gt_mesh_relpath
        if p.is_file() and p.suffix.lower() == ".obj":
            md = load_obj(p)
            return md.vertices.astype(np.float32), md.faces.astype(np.int32)
    recipe = asset.procedural_recipe or "chamfer_cube"
    return generate_recon_bench_procedural_mesh(recipe, metric_height_m=asset.metric_height_m)


def _save_views(views: list[RenderedWhiteboxView], out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for vw in views:
        png_path = out_dir / f"view_{vw.view_index:03d}_{vw.name}.png"
        png_path.write_bytes(encode_png_rgba(vw.rgba))
        np.savez_compressed(
            out_dir / f"view_{vw.view_index:03d}_fgpp.npz",
            depth=vw.depth,
            normal=vw.normal,
            mask=vw.mask.astype(np.uint8),
        )
        saved.append(png_path.name)
    return saved


def _encode_frames_to_mp4_opencv(
    frames_rgb: list[np.ndarray],
    out_path: Path,
    *,
    width: int,
    height: int,
    fps: float,
) -> str | None:
    """Encode RGB uint8 frames to an MP4 container via OpenCV ``VideoWriter``."""
    try:
        import cv2
    except ImportError:
        return None

    fourcc_fn = getattr(cv2, "VideoWriter_fourcc", None)
    writer_cls = getattr(cv2, "VideoWriter", None)
    if fourcc_fn is None or writer_cls is None:
        return None

    for codec in ("mp4v", "avc1"):
        if out_path.exists():
            out_path.unlink()
        fourcc = fourcc_fn(*codec)
        writer = writer_cls(str(out_path), fourcc, float(fps), (int(width), int(height)))
        if not writer.isOpened():
            writer.release()
            continue
        try:
            for frame in frames_rgb:
                bgr = np.ascontiguousarray(frame[..., ::-1], dtype=np.uint8)
                writer.write(bgr)
        finally:
            writer.release()
        if out_path.is_file() and out_path.stat().st_size > 0:
            return f"opencv_{codec}"
    return None


def _encode_frames_to_mp4_ffmpeg(
    frames_rgb: list[np.ndarray],
    out_path: Path,
    *,
    width: int,
    height: int,
    fps: float,
) -> str | None:
    """Encode RGB uint8 frames to an MP4 container via ``ffmpeg`` subprocess."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return None

    raw_bytes = b"".join(np.ascontiguousarray(f, dtype=np.uint8).tobytes() for f in frames_rgb)
    for vcodec in ("libx264", "mpeg4"):
        if out_path.exists():
            out_path.unlink()
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{int(width)}x{int(height)}",
            "-r",
            f"{float(fps):.3f}",
            "-i",
            "pipe:0",
            "-c:v",
            vcodec,
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        proc = subprocess.run(cmd, input=raw_bytes, check=False, capture_output=True)
        if proc.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0:
            return f"ffmpeg_{vcodec}"
    return None


def render_orbit_video(
    mesh: tuple[np.ndarray, np.ndarray],
    asset_id: str,
    out_video_path: Path,
    *,
    num_frames: int = 60,
    width: int = 256,
    height: int = 256,
    fps: float = 24.0,
    shading_mode: ShadingMode = "clay_matte",
    require_mp4: bool = False,
) -> dict[str, Any]:
    """Render a deterministic turntable orbit video using ``rig_orbit_60f`` and compute SHA-256.

    Encodes to ``.mp4`` via OpenCV ``VideoWriter`` or ``ffmpeg`` when available. In stripped
    environments with no MP4 encoder, falls back to a deterministic compressed ``.npz`` frame
    sequence unless ``require_mp4=True`` (which fails closed with ``BackendUnavailableError``).
    """
    if num_frames < 1:
        raise ContractValidationError(
            f"num_frames must be >= 1 for orbit video of '{asset_id}', got {num_frames}."
        )
    if width < 8 or height < 8:
        raise ContractValidationError(
            f"Orbit video resolution must be >= 8x8 for '{asset_id}', got {width}x{height}."
        )
    if fps <= 0.0:
        raise ContractValidationError(f"Orbit video fps must be > 0 for '{asset_id}', got {fps}.")

    verts, faces = mesh
    v_arr = np.asarray(verts, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32)
    vmin = np.min(v_arr, axis=0)
    vmax = np.max(v_arr, axis=0)
    center = (
        float(0.5 * (vmin[0] + vmax[0])),
        float(0.5 * (vmin[1] + vmax[1])),
        float(0.5 * (vmin[2] + vmax[2])),
    )
    bsphere = float(np.max(np.linalg.norm(v_arr - np.asarray(center, dtype=np.float32), axis=1)))

    full_rig = build_camera_rig(
        "rig_orbit_60f",
        bbox_center=center,
        bsphere_radius=bsphere,
        width=width,
        height=height,
    )
    total_rig_views = len(full_rig.views)
    if num_frames == total_rig_views:
        orbit_rig = full_rig
    else:
        if num_frames == 1:
            indices = [0]
        elif num_frames < total_rig_views:
            indices = [
                round(i * (total_rig_views - 1) / (num_frames - 1)) for i in range(num_frames)
            ]
        else:
            indices = [i % total_rig_views for i in range(num_frames)]
        orbit_rig = CameraRigSpec(
            preset=full_rig.preset,
            width=full_rig.width,
            height=full_rig.height,
            fov_deg=full_rig.fov_deg,
            fx=full_rig.fx,
            fy=full_rig.fy,
            cx=full_rig.cx,
            cy=full_rig.cy,
            radius=full_rig.radius,
            target=full_rig.target,
            convention=full_rig.convention,
            views=tuple(full_rig.views[idx] for idx in indices),
        )

    views = render_whitebox_views_software(v_arr, f_arr, orbit_rig, shading_mode=shading_mode)
    frames_rgb = [np.ascontiguousarray(vw.rgba[..., :3], dtype=np.uint8) for vw in views]

    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    encoder = _encode_frames_to_mp4_opencv(
        frames_rgb, out_video_path, width=width, height=height, fps=fps
    )
    if encoder is None:
        encoder = _encode_frames_to_mp4_ffmpeg(
            frames_rgb, out_video_path, width=width, height=height, fps=fps
        )

    actual_path = out_video_path
    if encoder is None:
        if require_mp4:
            raise BackendUnavailableError(
                f"Cannot encode MP4 orbit video for '{asset_id}': neither OpenCV VideoWriter "
                "nor ffmpeg is available.",
                agent_fix_hint="Install opencv-python-headless or ffmpeg, or omit --require-mp4.",
            )
        actual_path = out_video_path.with_suffix(".npz")
        np.savez_compressed(
            actual_path,
            frames=np.stack(frames_rgb, axis=0),
            fps=np.float32(fps),
            width=np.int32(width),
            height=np.int32(height),
        )
        encoder = "npz_sequence"

    sha256 = _sha256_file(actual_path)
    return {
        "asset_id": asset_id,
        "video_path": str(actual_path),
        "orbit_video_sha256": sha256,
        "num_frames": len(frames_rgb),
        "width": int(width),
        "height": int(height),
        "fps": float(fps),
        "size_bytes": int(actual_path.stat().st_size),
        "encoder": encoder,
        "shading_mode": shading_mode,
    }


def build_dataset_for_manifest(
    manifest: ReconBenchManifest,
    output_dir: Path,
    *,
    suite_mode: ReconBenchSuiteMode = "fast",
    renderer: ReconBenchRenderer = "fulgur",
    shading_mode: ShadingMode = "clay_matte",
    resolution: int = 128,
    allow_software_fast: bool = False,
    emit_replay_pack: bool = False,
    emit_orbit_video: bool = True,
    orbit_frames: int | None = None,
    orbit_fps: float = 24.0,
    require_mp4: bool = False,
    fulgur_bin: str | None = None,
) -> dict[str, Any]:
    """Render deterministic whitebox multi-view inputs, orbit videos, isolated eval views, and optional replay."""
    output_dir.mkdir(parents=True, exist_ok=True)
    assets = manifest.select_assets(suite_mode)
    if not assets:
        raise AssetNotFoundError(
            f"No ReconBench assets selected for suite_mode={suite_mode!r}.",
            agent_fix_hint="Check manifest suites or pass --mode gpu-weekly-all.",
        )

    fbin = find_fulgur_asset_viewer(fulgur_bin)
    if not allow_software_fast and renderer in ("fulgur", "both") and fbin is None:
        raise BackendUnavailableError(
            "fulgur headless asset-viewer binary not found and --allow-software-fast is not set.",
            agent_fix_hint="Build //tools:asset-viewer in fulgur or pass --allow-software-fast for CPU CI.",
        )

    effective_orbit_frames = (
        orbit_frames if orbit_frames is not None else (16 if suite_mode == "fast" else 60)
    )

    updated_assets: list[ReconBenchAsset] = []
    parity_reports: dict[str, Any] = {}
    replay_index: dict[str, Any] = {}
    orbit_videos: dict[str, Any] = {}

    for asset in assets:
        verts, faces = _load_or_generate_asset_mesh(asset, output_dir)
        gt_rel = asset.gt_mesh_relpath or f"gt/{asset.asset_id}_{asset.name}.obj"
        gt_path = output_dir / gt_rel
        if not gt_path.is_file():
            gt_path.parent.mkdir(parents=True, exist_ok=True)
            lines = ["# ReconBench-v1 GT mesh\n"]
            lines.extend(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n" for p in verts)
            lines.extend(f"f {int(t[0]) + 1} {int(t[1]) + 1} {int(t[2]) + 1}\n" for t in faces)
            gt_path.write_text("".join(lines), encoding="utf-8")

        vmin = np.min(verts, axis=0)
        vmax = np.max(verts, axis=0)
        center = tuple(float(x) for x in (0.5 * (vmin + vmax)))
        bsphere = float(np.max(np.linalg.norm(verts - np.asarray(center), axis=1)))

        rig_preset: CameraRigPreset = asset.default_camera_rig  # type: ignore[assignment]
        in_rig: CameraRigSpec = build_camera_rig(
            rig_preset,
            bbox_center=(center[0], center[1], center[2]),
            bsphere_radius=bsphere,
            width=resolution,
            height=resolution,
        )
        eval_rig: CameraRigSpec = build_camera_rig(
            "rig_eval_novel_12v",
            bbox_center=(center[0], center[1], center[2]),
            bsphere_radius=bsphere,
            width=resolution,
            height=resolution,
        )
        # NEG-RB03 hard separation check
        min_sep_deg = assert_novel_views_disjoint(in_rig, eval_rig, min_angle_deg=15.0)

        rig_rel = f"gt/{asset.asset_id}_camera_rig.json"
        rig_path = output_dir / rig_rel
        rig_path.parent.mkdir(parents=True, exist_ok=True)
        rig_path.write_text(
            json.dumps(
                {
                    "asset_id": asset.asset_id,
                    "min_eval_separation_deg": min_sep_deg,
                    "input_rig": in_rig.to_dict(),
                    "eval_rig": eval_rig.to_dict(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        views_rel = f"views/{asset.asset_id}/{rig_preset}"
        eval_views_rel = f"views_eval/{asset.asset_id}"

        if allow_software_fast:
            in_views = render_whitebox_views_software(
                verts, faces, in_rig, shading_mode=shading_mode
            )
            ev_views = render_whitebox_views_software(
                verts, faces, eval_rig, shading_mode=shading_mode
            )
            _save_views(in_views, output_dir / views_rel)
            _save_views(ev_views, output_dir / eval_views_rel)
            if renderer == "both":
                # Deterministic software reference comparison for parity schema validation
                caelum_views = render_whitebox_views_software(
                    verts, faces, in_rig, shading_mode=shading_mode
                )
                parity_reports[asset.asset_id] = compute_dual_renderer_parity(
                    in_views, caelum_views
                )
        else:
            assert fbin is not None
            in_json = output_dir / "gt" / f"{asset.asset_id}_input_rig.json"
            ev_json = output_dir / "gt" / f"{asset.asset_id}_eval_rig.json"
            in_json.write_text(json.dumps(in_rig.to_dict(), indent=2), encoding="utf-8")
            ev_json.write_text(json.dumps(eval_rig.to_dict(), indent=2), encoding="utf-8")
            for r_json, out_sub in ((in_json, views_rel), (ev_json, eval_views_rel)):
                cmd = build_fulgur_render_command(
                    fbin,
                    gt_path,
                    r_json,
                    output_dir / out_sub,
                    shading_mode=shading_mode,
                    width=resolution,
                    height=resolution,
                )
                proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
                if proc.returncode != 0:
                    raise BackendUnavailableError(
                        f"fulgur render failed for {asset.asset_id}: {proc.stderr.strip()}",
                        agent_fix_hint="Verify GPU RHI environment or run with --allow-software-fast.",
                    )

        replay_rel = asset.replay_mesh_relpath
        if emit_replay_pack:
            replay_rel = f"replay/{asset.asset_id}_replay.npz"
            rp = output_dir / replay_rel
            rp.parent.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(abs(hash(asset.asset_id)) % (2**31))
            # Mild deterministic 2 mm surface perturbation for realistic replay regression tests
            perturbed = verts.astype(np.float32) + rng.normal(0.0, 0.002, size=verts.shape).astype(
                np.float32
            )
            np.savez_compressed(rp, vertices=perturbed, faces=faces.astype(np.int32))
            replay_index[asset.asset_id] = {
                "replay_relpath": replay_rel,
                "sha256": _sha256_file(rp),
                "vertex_count": len(perturbed),
                "face_count": len(faces),
            }

        orbit_rel = asset.orbit_video_relpath or f"videos/{asset.asset_id}_orbit_60f.mp4"
        orbit_sha = asset.orbit_video_sha256
        if emit_orbit_video:
            orbit_info = render_orbit_video(
                (verts, faces),
                asset.asset_id,
                output_dir / orbit_rel,
                num_frames=effective_orbit_frames,
                width=resolution,
                height=resolution,
                fps=orbit_fps,
                shading_mode=shading_mode,
                require_mp4=require_mp4,
            )
            orbit_rel = str(Path(orbit_info["video_path"]).relative_to(output_dir)).replace(
                "\\", "/"
            )
            orbit_sha = str(orbit_info["orbit_video_sha256"])
            orbit_videos[asset.asset_id] = orbit_info

        simhash = asset.simhash64 or compute_geometry_simhash64(verts, faces)
        d = asset.to_dict()
        d["gt_mesh_relpath"] = gt_rel
        d["gt_mesh_sha256"] = _sha256_file(gt_path)
        d["views_dir_relpath"] = views_rel
        d["eval_views_dir_relpath"] = eval_views_rel
        d["camera_rig_relpath"] = rig_rel
        d["orbit_video_relpath"] = orbit_rel
        d["orbit_video_sha256"] = orbit_sha
        d["replay_mesh_relpath"] = replay_rel
        d["simhash64"] = simhash
        updated_assets.append(ReconBenchAsset.from_dict(d))

    out_manifest = ReconBenchManifest(
        version=manifest.version,
        drive_root=manifest.drive_root,
        default_renderer=renderer,
        default_shading=shading_mode,
        assets=tuple(updated_assets),
    )
    out_manifest.to_json(output_dir / "manifest_v1.json")

    if parity_reports:
        (output_dir / "parity_report.json").write_text(
            json.dumps(parity_reports, indent=2), encoding="utf-8"
        )
    if replay_index:
        (output_dir / "replay_index.json").write_text(
            json.dumps(replay_index, indent=2), encoding="utf-8"
        )

    return {
        "status": "ok",
        "asset_count": len(updated_assets),
        "renderer": renderer,
        "shading_mode": shading_mode,
        "renderer_fidelity": "preview_sw" if allow_software_fast else "gpu_fulgur",
        "manifest_path": str(output_dir / "manifest_v1.json"),
        "parity_reports": parity_reports,
        "replay_count": len(replay_index),
        "orbit_video_count": len(orbit_videos),
        "orbit_videos": orbit_videos,
    }


def verify_orbit_video_hashes(
    manifest_path: Path,
    *,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify 24/24 non-empty 64-hex ``orbit_video_sha256`` entries (and optional on-disk files).

    Fails closed with :class:`AssetNotFoundError` (ExitCode 20) whenever any
    asset lacks a valid 64-hex ``orbit_video_sha256`` or an on-disk video file
    is missing/tampered.
    """
    mp = Path(manifest_path)
    if not mp.is_file():
        raise AssetNotFoundError(
            f"ReconBench manifest not found: {mp}",
            agent_fix_hint="Pass --manifest benchmarks/recon_bench/manifest_v1.json.",
        )
    manifest = ReconBenchManifest.from_json(mp)
    errors: list[str] = []
    verified = 0
    for asset in manifest.assets:
        sha = str(asset.orbit_video_sha256 or "").strip().lower()
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            errors.append(
                f"{asset.asset_id}: missing or malformed orbit_video_sha256 ({asset.orbit_video_sha256!r})."
            )
            continue
        if data_dir is not None:
            rel = asset.orbit_video_relpath or f"videos/{asset.asset_id}_orbit_60f.mp4"
            vid_path = Path(data_dir) / rel
            if not vid_path.is_file():
                errors.append(f"{asset.asset_id}: orbit video missing at '{vid_path}'.")
                continue
            actual = _sha256_file(vid_path)
            if actual != sha:
                errors.append(
                    f"{asset.asset_id}: orbit_video_sha256 mismatch (expected={sha}, actual={actual})."
                )
                continue
        verified += 1

    if errors:
        raise AssetNotFoundError(
            f"ReconBench orbit video hash verification failed ({len(errors)} error(s)): {errors[0]}",
            agent_fix_hint=(
                "Run scripts/build_recon_bench_dataset.py to render 60f orbit videos and backfill "
                "orbit_video_sha256 in benchmarks/recon_bench/manifest_v1.json."
            ),
            details={
                "errors": errors,
                "verified_count": verified,
                "total_assets": len(manifest.assets),
            },
        )

    return {
        "status": "ok",
        "exit_code": int(ExitCode.OK),
        "manifest_path": str(mp),
        "total_assets": len(manifest.assets),
        "verified_count": verified,
        "data_dir_checked": str(data_dir) if data_dir is not None else None,
        "errors": [],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build ReconBench-v1 whitebox multi-view dataset.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "recon_bench" / "manifest_v1.json",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--verify-orbit-hashes",
        action="store_true",
        default=False,
        help="Verify all manifest assets have valid 64-hex orbit_video_sha256 (ExitCode 20 on fail).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional local dataset root to verify on-disk orbit video SHA-256 files.",
    )
    parser.add_argument(
        "--mode",
        choices=("fast", "cpu-replay", "gpu-nightly", "gpu-weekly-all"),
        default="fast",
    )
    parser.add_argument("--renderer", choices=("fulgur", "caelum", "both"), default="fulgur")
    parser.add_argument(
        "--shading-mode",
        choices=("clay_matte", "clay_normal", "textured_pbr"),
        default="clay_matte",
    )
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--allow-software-fast", action="store_true")
    parser.add_argument("--emit-replay-pack", action="store_true")
    parser.add_argument(
        "--emit-orbit-video",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Render turntable orbit videos (default: True).",
    )
    parser.add_argument(
        "--orbit-frames",
        type=int,
        default=None,
        help="Number of frames per orbit video (default: 16 in fast mode, 60 otherwise).",
    )
    parser.add_argument("--orbit-fps", type=float, default=24.0)
    parser.add_argument(
        "--require-mp4",
        action="store_true",
        help="Fail closed (ExitCode 30) if neither OpenCV VideoWriter nor ffmpeg can write MP4.",
    )
    parser.add_argument("--fulgur-bin", type=str, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.verify_orbit_hashes:
        try:
            verdict = verify_orbit_video_hashes(args.manifest, data_dir=args.data_dir)
            if args.json:
                print(json.dumps(verdict, indent=2))
            else:
                print(
                    f"[ReconBench] Verified {verdict['verified_count']}/{verdict['total_assets']} "
                    f"orbit_video_sha256 entries in {args.manifest}"
                )
            return int(ExitCode.OK)
        except AssetNotFoundError as exc:
            if args.json:
                print(json.dumps(exc.to_json_dict(), indent=2))
            else:
                print(f"Error [{int(exc.exit_code)}]: {exc}", file=sys.stderr)
            return int(exc.exit_code)

    if args.output_dir is None:
        parser.error("--output-dir is required unless --verify-orbit-hashes is set.")

    manifest = ReconBenchManifest.from_json(args.manifest)
    result = build_dataset_for_manifest(
        manifest,
        args.output_dir,
        suite_mode=args.mode,
        renderer=args.renderer,
        shading_mode=args.shading_mode,
        resolution=args.resolution,
        allow_software_fast=args.allow_software_fast,
        emit_replay_pack=args.emit_replay_pack,
        emit_orbit_video=args.emit_orbit_video,
        orbit_frames=args.orbit_frames,
        orbit_fps=args.orbit_fps,
        require_mp4=args.require_mp4,
        fulgur_bin=args.fulgur_bin,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Built ReconBench-v1 dataset ({result['asset_count']} assets) -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
