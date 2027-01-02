"""Track-B Fulgur & SoftwareRasterizer FGPP export helpers for prepare_datasets."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from synapse.errors import ContractValidationError, ExitCode

from scripts._prepare_fulgur_helpers import (
    _build_box_mesh_arrays,
    _compute_lookat_view_and_vulkan_proj,
    _ensure_track_b_beauty_gt,
    _export_software_rasterizer_fallback,
    _inject_frame_sha256s,
    _run_subprocess_with_pgkill,
    _sha256_file,
    _track_b_camera_pose,
    _write_beauty_exr,
)

__all__ = [
    "_build_box_mesh_arrays",
    "_build_long_horizon_97f_from_base",
    "_compute_lookat_view_and_vulkan_proj",
    "_ensure_track_b_beauty_gt",
    "_export_fulgur_course102",
    "_export_software_rasterizer_fallback",
    "_inject_frame_sha256s",
    "_run_subprocess_with_pgkill",
    "_sha256_file",
    "_track_b_camera_pose",
    "_try_export_fulgur_in_process",
    "_write_beauty_exr",
]

logger = logging.getLogger(__name__)


def _try_export_fulgur_in_process(
    out_dir: Path,
    num_frames: int,
    width: int,
    height: int,
    *,
    long_horizon: bool = False,
) -> bool:
    """Retired RFC 0168 hook (PLAN-0448 D4-06).

    The in-process `fulgur` Python bindings (`fulgur.render_graph` / `fulgur.scene`) were
    physically retired in RFC 0168 (`fulgur#1484`). Callers fall through to the isolated
    C++/Go `asset-viewer` / course CLI track.
    """
    _ = (out_dir, num_frames, width, height, long_horizon)
    logger.info(
        "Skipping retired in-process fulgur Python bindings (RFC 0168 / PLAN-0448 D4-06); "
        "falling through to C++/Go CLI export track."
    )
    return False

def _export_fulgur_course102(
    fulgur_repo: Path,
    out_dir: Path,
    num_frames: int = 17,
    width: int = 832,
    height: int = 480,
    *,
    build_fulgur: bool = False,
    require_real_fulgur: bool = False,
) -> None:
    """Export 15-ch FGPP + paired Beauty GT via in-process ``fulgur``, binary, or CPU fallback."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    if _try_export_fulgur_in_process(out_dir, num_frames, width, height):
        meta_path = out_dir / "metadata.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["generator"] = "fulgur.RenderGraph+FgppPackager"
            meta["provenance"] = "fulgur_render_graph_c_abi"
            meta["has_beauty_gt"] = True
            meta["verified_non_tiled"] = True
            _inject_frame_sha256s(out_dir, meta)
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return

    if not fulgur_repo.is_dir():
        if require_real_fulgur:
            print(
                f"ERROR: --require-real-fulgur requested, but fulgur GPU RenderGraph "
                f"and repo ({fulgur_repo}) are unavailable.",
                file=sys.stderr,
            )
            raise SystemExit(int(ExitCode.BACKEND_UNAVAILABLE))
        logger.warning(
            "fulgur repo not found at %s; falling back to SoftwareRasterizer.", fulgur_repo
        )
        _export_software_rasterizer_fallback(out_dir, num_frames, width, height)
        return

    bin_path = fulgur_repo / "bazel-bin" / "course" / "102-pbr-direct"
    if not bin_path.is_file() and os.name == "nt":
        win_bin = fulgur_repo / "bazel-bin" / "course" / "102-pbr-direct.exe"
        if win_bin.is_file():
            bin_path = win_bin
    if not bin_path.is_file():
        if not build_fulgur:
            if require_real_fulgur:
                print(
                    f"ERROR: --require-real-fulgur requested, but '{bin_path}' was not built "
                    "and in-process GPU export was unavailable.",
                    file=sys.stderr,
                )
                raise SystemExit(int(ExitCode.BACKEND_UNAVAILABLE))
            logger.warning(
                "Prebuilt fulgur binary not found at %s; falling back to SoftwareRasterizer.",
                bin_path,
            )
            _export_software_rasterizer_fallback(out_dir, num_frames, width, height)
            return
        try:
            bazel_env = dict(os.environ)
            bazel_env.setdefault("USE_BAZEL_VERSION", "9.4.0")
            build_res = _run_subprocess_with_pgkill(
                ["bazel", "build", "//course:102-pbr-direct"],
                cwd=fulgur_repo,
                env=bazel_env,
                timeout=600,
            )
            if build_res.returncode != 0:
                raise subprocess.CalledProcessError(build_res.returncode, build_res.args)
        except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("bazel build //course:102-pbr-direct failed (%s); using fallback.", exc)
            _export_software_rasterizer_fallback(out_dir, num_frames, width, height)
            return

    cmd = [
        str(bin_path),
        "--headless",
        f"--width={width}",
        f"--height={height}",
        f"--export-fgpp={out_dir}",
        f"--fgpp-frames={num_frames}",
    ]
    env = dict(os.environ)
    env["SDL_VIDEODRIVER"] = "dummy"
    if "VK_ICD_FILENAMES" not in env:
        for icd_path in (
            "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
            "/usr/share/vulkan/icd.d/lvp_icd.json",
            "/usr/lib/x86_64-linux-gnu/vulkan/icd.d/lvp_icd.json",
            "/usr/local/share/vulkan/icd.d/lvp_icd.x86_64.json",
        ):
            if Path(icd_path).is_file():
                env["VK_ICD_FILENAMES"] = icd_path
                break
    try:
        result = _run_subprocess_with_pgkill(
            cmd, cwd=fulgur_repo, env=env, capture_output=True, timeout=300
        )
        if result.returncode != 0:
            sig = -result.returncode if result.returncode < 0 else result.returncode
            if require_real_fulgur:
                print(
                    f"ERROR: --require-real-fulgur requested, and fulgur course_102 exited "
                    f"with code {result.returncode} (signal {sig}).",
                    file=sys.stderr,
                )
                raise SystemExit(int(ExitCode.BACKEND_UNAVAILABLE))
            logger.warning(
                "fulgur course_102 exited with code %d (signal %d); falling back to SoftwareRasterizer.",
                result.returncode,
                sig,
            )
            _export_software_rasterizer_fallback(out_dir, num_frames, width, height)
            return
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        logger.warning("fulgur binary failed (%s); falling back to SoftwareRasterizer.", exc)
        _export_software_rasterizer_fallback(out_dir, num_frames, width, height)
        return

    _ensure_track_b_beauty_gt(out_dir)
    meta_path = out_dir / "metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["fps"] = 24.0
        meta["has_beauty_gt"] = True
        meta["verified_non_tiled"] = True
        for f in meta.get("frames", []):
            if "frame_index" in f:
                f["timestamp_sec"] = f["frame_index"] / 24.0
        _inject_frame_sha256s(out_dir, meta)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _build_long_horizon_97f_from_base(
    base_17f_dir: Path,
    out_97f_dir: Path,
    *,
    num_frames: int = 97,
    width: int | None = None,
    height: int | None = None,
    require_real_fulgur: bool = False,
) -> None:
    """Render a genuine long-horizon 97f (4*24+1) sequence with paired Beauty GT.

    Renders every single frame along the true long-horizon camera trajectory
    (smooth orbit 0..63, genuine shot cut at t=64, physical anchors at t=0, 48, 96)
    instead of tiling 17f frames via ``idx % 17``.
    """
    if num_frames < 1 or (num_frames - 1) % 4 != 0:
        raise ContractValidationError(
            f"Long-horizon Track-B sequence requires T = 4k + 1 frames, got {num_frames}.",
            agent_fix_hint="Pass num_frames=97 (or another 4k+1 value such as 21).",
        )

    base_meta_path = base_17f_dir / "metadata.json"
    base_meta: dict[str, Any] = (
        json.loads(base_meta_path.read_text(encoding="utf-8")) if base_meta_path.is_file() else {}
    )
    res = base_meta.get("resolution", [832, 480])
    w = int(width if width is not None else (res[0] if len(res) == 2 else 832))
    h = int(height if height is not None else (res[1] if len(res) == 2 else 480))
    base_prov = str(base_meta.get("provenance", ""))

    if out_97f_dir.exists():
        shutil.rmtree(out_97f_dir)
    out_97f_dir.mkdir(parents=True, exist_ok=True)

    if base_prov != "software_rasterizer_fallback" and _try_export_fulgur_in_process(
        out_97f_dir, num_frames, w, h, long_horizon=True
    ):
        meta_path = out_97f_dir / "metadata.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["scene_id"] = "fulgur_course102_97f"
            meta["generator"] = "fulgur.RenderGraph+FgppPackager"
            meta["provenance"] = "fulgur_render_graph_c_abi"
            meta["has_beauty_gt"] = True
            meta["verified_non_tiled"] = True
            for f_dict in meta.get("frames", []):
                f_idx = int(f_dict.get("frame_index", 0))
                f_dict["is_physical_anchor"] = f_idx % 48 == 0
                f_dict["shot_id"] = 0 if f_idx < 64 else 1
            _inject_frame_sha256s(out_97f_dir, meta)
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return

    if require_real_fulgur:
        print(
            "ERROR: --require-real-fulgur requested, but in-process fulgur GPU export "
            "is unavailable for long-horizon 97f sequence.",
            file=sys.stderr,
        )
        raise SystemExit(int(ExitCode.BACKEND_UNAVAILABLE))

    _export_software_rasterizer_fallback(
        out_97f_dir,
        num_frames=num_frames,
        width=w,
        height=h,
        long_horizon=True,
        scene_id="fulgur_course102_97f",
    )
