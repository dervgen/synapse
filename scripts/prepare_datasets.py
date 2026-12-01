#!/usr/bin/env python3
"""Prepare standardized FGPP v1.0 Golden Datasets and Colab bundle on ubuntu24.

Generates:
1. ``track_b_fulgur/course_102_pbr_17f`` (17 frames, 832x480, real fulgur Vulkan
   export with GPU PickingPass Cryptomatte.ID).
2. ``track_b_fulgur/course_102_pbr_97f`` (97 frames, 832x480, long-horizon
   sequence with physical anchors at t=0, 48, 96 and a shot-cut at t=64 for E3).
3. ``track_a_caelum/cornell_spheres_17f`` (17 frames, 832x480, paired Track-A
   path-traced 15-channel FGPP + ``beauty_XXXXXX.exr`` Ground Truth via
   ``caelum`` ``FGPPBatchSession`` / ``Engine``).
4. ``data/manifests/golden_dataset_manifest.json`` (SHA256 manifest committed to Git).
5. ``synapse_colab_bundle_v1.tar.gz`` (portable archive for Google Colab GPU runs).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synapse.fgpp import import_fgpp
from synapse.fgpp.schema import FGPP_BYTES_PER_PIXEL, FGPP_NUM_CHANNELS, FGPP_SCHEMA_VERSION

from scripts._prepare_caelum import (
    _export_caelum_track_a_17f as _impl_export_caelum_track_a_17f,
)
from scripts._prepare_caelum import (
    _probe_caelum_backend as _probe_caelum_backend,
)
from scripts._prepare_caelum import (
    _write_beauty_exr as _write_beauty_exr,
)
from scripts._prepare_fulgur import (
    _build_box_mesh_arrays as _build_box_mesh_arrays,
)
from scripts._prepare_fulgur import (
    _build_long_horizon_97f_from_base as _build_long_horizon_97f_from_base,
)
from scripts._prepare_fulgur import (
    _compute_lookat_view_and_vulkan_proj as _compute_lookat_view_and_vulkan_proj,
)
from scripts._prepare_fulgur import (
    _export_fulgur_course102 as _export_fulgur_course102,
)
from scripts._prepare_fulgur import (
    _export_software_rasterizer_fallback as _export_software_rasterizer_fallback,
)
from scripts._prepare_fulgur import (
    _inject_frame_sha256s as _inject_frame_sha256s,
)
from scripts._prepare_fulgur import (
    _run_subprocess_with_pgkill as _run_subprocess_with_pgkill,
)
from scripts._prepare_fulgur import (
    _sha256_file as _sha256_file,
)
from scripts._prepare_fulgur import (
    _try_export_fulgur_in_process as _try_export_fulgur_in_process,
)


def _export_caelum_track_a_17f(
    caelum_repo: Path,
    out_dir: Path,
    num_frames: int = 17,
    width: int = 832,
    height: int = 480,
    *,
    require_real_caelum: bool = False,
    require_full_caelum_fgpp: bool = False,
) -> dict[str, Any]:
    """Delegate Track-A export while keeping ``_probe_caelum_backend`` monkeypatchable."""
    return _impl_export_caelum_track_a_17f(
        caelum_repo,
        out_dir,
        num_frames=num_frames,
        width=width,
        height=height,
        require_real_caelum=require_real_caelum,
        require_full_caelum_fgpp=require_full_caelum_fgpp,
        probe_fn=_probe_caelum_backend,
    )


def _summarize_sequence(seq_dir: Path) -> dict[str, Any]:
    """Validate an exported FGPP directory and return its manifest record."""
    seq = import_fgpp(seq_dir, lazy=False)
    f0 = seq.frames[0]  # type: ignore[union-attr]
    assert f0.cryptomatte_id is not None
    unique_ids = [int(x) for x in np.unique(f0.cryptomatte_id)]
    meta_path = seq_dir / "metadata.json"
    frame0_path = seq_dir / "frame_000000.exr"
    beauty_files = sorted(seq_dir.glob("beauty_*.exr"))

    return {
        "scene_id": seq.scene_id,  # type: ignore[union-attr]
        "relative_path": seq_dir.name,
        "num_frames": seq.num_frames,  # type: ignore[union-attr]
        "fps": seq.fps,  # type: ignore[union-attr]
        "resolution": [f0.width, f0.height],
        "unique_cryptomatte_ids_frame0": len(unique_ids),
        "has_beauty_gt": len(beauty_files) == seq.num_frames,  # type: ignore[union-attr]
        "metadata_sha256": _sha256_file(meta_path),
        "frame_000000_sha256": _sha256_file(frame0_path),
    }


def _safe_exists(path_str: str) -> bool:
    """Safely check directory existence without raising PermissionError."""
    try:
        return Path(path_str).exists()
    except OSError:
        return False


DEFAULT_OUTPUT_ROOT = Path(
    os.environ.get(
        "SYNAPSE_DATASET_ROOT",
        os.environ.get(
            "DERVGEN_DATASETS",
            "/root/work/datasets/synapse"
            if _safe_exists("/root/work/datasets/synapse")
            else str(REPO_ROOT / "data" / "golden_datasets"),
        ),
    )
)
DEFAULT_FULGUR_REPO = Path(
    os.environ.get(
        "FULGUR_REPO",
        str(REPO_ROOT.parent / "fulgur")
        if _safe_exists(str(REPO_ROOT.parent / "fulgur"))
        else "/root/work/dervgen/fulgur",
    )
)
DEFAULT_CAELUM_REPO = Path(
    os.environ.get(
        "CAELUM_REPO",
        str(REPO_ROOT.parent / "caelum-core")
        if _safe_exists(str(REPO_ROOT.parent / "caelum-core"))
        else "/root/work/dervgen/caelum-core",
    )
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        dest="output_root",
        help="Root directory for exported Golden EXR sequences.",
    )
    parser.add_argument(
        "--fulgur-repo",
        type=Path,
        default=DEFAULT_FULGUR_REPO,
        help="Path to fulgur repository.",
    )
    parser.add_argument(
        "--caelum-repo",
        type=Path,
        default=DEFAULT_CAELUM_REPO,
        help="Path to caelum-core repository.",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=Path("data/manifests/golden_dataset_manifest.json"),
        help="Path to output JSON manifest file.",
    )
    parser.add_argument(
        "--bundle-out",
        type=Path,
        default=None,
        help="Path to portable Colab tar.gz archive (defaults to {output_root}/synapse_colab_bundle_v1.tar.gz).",
    )
    parser.add_argument(
        "--build-fulgur",
        action="store_true",
        default=os.environ.get("SYNAPSE_BUILD_FULGUR", "").strip().lower() in ("1", "true", "yes"),
        help="Build fulgur //course:102-pbr-direct via Bazel if binary is not already present.",
    )
    parser.add_argument(
        "--require-real-caelum",
        action="store_true",
        help="Fail closed (exit 30) if native caelum-core Engine is unavailable.",
    )
    parser.add_argument(
        "--require-full-caelum-fgpp",
        action="store_true",
        help="Fail closed (exit 50) if caelum FGPPBatchSession is unavailable.",
    )
    parser.add_argument(
        "--require-real-fulgur",
        action="store_true",
        help="Fail closed (exit 30) if live fulgur Track-B export (RenderGraph or 102-pbr-direct) is unavailable.",
    )
    args = parser.parse_args()

    out_root: Path = args.output_root
    bundle_out_path = (
        args.bundle_out
        if args.bundle_out is not None
        else (out_root / "synapse_colab_bundle_v1.tar.gz")
    )
    dir_102_17f = out_root / "track_b_fulgur" / "course_102_pbr_17f"
    dir_102_97f = out_root / "track_b_fulgur" / "course_102_pbr_97f"
    dir_caelum_17f = out_root / "track_a_caelum" / "cornell_spheres_17f"

    print(f"[1/4] Exporting Track-B fulgur course_102_pbr_17f -> {dir_102_17f} ...")
    _export_fulgur_course102(
        args.fulgur_repo,
        dir_102_17f,
        num_frames=17,
        build_fulgur=bool(args.build_fulgur),
        require_real_fulgur=bool(args.require_real_fulgur),
    )

    print(f"[2/4] Building Track-B long-horizon course_102_pbr_97f -> {dir_102_97f} ...")
    _build_long_horizon_97f_from_base(dir_102_17f, dir_102_97f)

    print(f"[3/4] Exporting Track-A caelum cornell_spheres_17f -> {dir_caelum_17f} ...")
    _export_caelum_track_a_17f(
        args.caelum_repo,
        dir_caelum_17f,
        num_frames=17,
        require_real_caelum=args.require_real_caelum,
        require_full_caelum_fgpp=args.require_full_caelum_fgpp,
    )

    manifest = {
        "schema_version": FGPP_SCHEMA_VERSION,
        "channels_per_frame": FGPP_NUM_CHANNELS,
        "bytes_per_pixel": FGPP_BYTES_PER_PIXEL,
        "datasets": {
            "track_b_course_102_pbr_17f": _summarize_sequence(dir_102_17f),
            "track_b_course_102_pbr_97f": _summarize_sequence(dir_102_97f),
            "track_a_cornell_spheres_17f": _summarize_sequence(dir_caelum_17f),
        },
    }

    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[4/4] Wrote dataset manifest -> {args.manifest_out}")

    bundle_out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_out_path, "w:gz") as tar:
        tar.add(dir_102_17f, arcname="track_b_fulgur/course_102_pbr_17f")
        tar.add(dir_102_97f, arcname="track_b_fulgur/course_102_pbr_97f")
        tar.add(dir_caelum_17f, arcname="track_a_caelum/cornell_spheres_17f")
        tar.add(args.manifest_out, arcname="golden_dataset_manifest.json")

    bundle_mb = bundle_out_path.stat().st_size / (1024 * 1024)
    print(f"Packaged Colab bundle -> {bundle_out_path} ({bundle_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
