#!/usr/bin/env python3
"""Stage open-source motion GT datasets (EMDB, AIST++, AMASS, BEDLAM, 3DPW) for MotionBench.

Converts raw academic/open-source sequences (``.pkl`` / ``.npz``) into pickle-free
canonical Y-up metric SMPL-22 ``gt/*.npz`` + ``gt/*_camera.json`` assets, matches
optional paired ``.mp4`` videos with SHA256 digests, and emits a Tier G
(``tier_g_open_real_gt``) :class:`MotionBenchManifest` JSON.

License isolation guard:
  Refuses to stage non-commercial academic datasets into paths containing
  ``commercial`` or ``training_prod`` segments unless explicitly overridden,
  keeping evaluation-only corpora strictly separated from commercial training data.

Deterministic exit codes:
  0  : Staging completed and manifest written
  10 : Invalid arguments or license-isolation policy violation
  20 : Input directory or matching dataset sequences not found
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.bench.motion_bench import MotionBenchClip, MotionBenchManifest
from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.recon.open_motion_datasets import (
    OPEN_MOTION_DATASET_CATALOG,
    OpenMotionFormat,
    load_open_motion_gt,
)

_FORBIDDEN_COMMERCIAL_TOKENS: tuple[str, ...] = ("commercial", "training_prod", "release_weights")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _discover_annotation_files(input_dir: Path, dataset_format: OpenMotionFormat) -> list[Path]:
    """Find candidate annotation files under *input_dir* deterministically."""
    if not input_dir.is_dir():
        raise AssetNotFoundError(
            f"Input dataset directory not found: {input_dir}",
            agent_fix_hint="Pass --input-dir pointing to extracted EMDB/AIST++/AMASS/BEDLAM/3DPW files.",
        )
    exts = (".npz", ".pkl", ".pickle") if dataset_format != "amass" else (".npz",)
    found = sorted(
        p
        for p in input_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in exts
        and not p.name.startswith(".")
        and "camera" not in p.stem.lower()
    )
    if not found:
        raise AssetNotFoundError(
            f"No {dataset_format} annotation files ({', '.join(exts)}) found in '{input_dir}'.",
            agent_fix_hint="Verify dataset extraction layout and --dataset format.",
        )
    return found


def _find_paired_video(ann_path: Path, input_dir: Path) -> Path | None:
    """Locate a paired ``.mp4``/``.mov`` video beside *ann_path* or by matching stem."""
    stem_base = ann_path.stem.removesuffix("_data")
    for ext in (".mp4", ".mov", ".avi"):
        for cand in (
            ann_path.with_suffix(ext),
            ann_path.parent / f"{stem_base}{ext}",
            ann_path.parent / "video.mp4",
        ):
            if cand.is_file():
                return cand
    for cand in sorted(input_dir.rglob(f"*{stem_base}*.mp4")):
        if cand.is_file():
            return cand
    return None


def _find_camera_json(ann_path: Path) -> Path | None:
    """Locate optional sibling AIST++ camera calibration JSON if present."""
    for cand in sorted(ann_path.parent.glob("*.json")):
        if "cam" in cand.stem.lower() or "setting" in cand.stem.lower():
            return cand
    return None


def stage_open_motion_benchmark(
    *,
    dataset_format: OpenMotionFormat,
    input_dir: Path,
    output_dir: Path,
    manifest_out: Path | None = None,
    target_fps: float = 30.0,
    max_frames: int | None = 150,
    max_clips: int = 20,
    copy_videos: bool = False,
    allow_pickle: bool = False,
) -> tuple[MotionBenchManifest, Path, list[dict[str, Any]]]:
    """Convert and stage open-source GT clips into a pickle-free Tier G MotionBench bundle."""
    info = OPEN_MOTION_DATASET_CATALOG.get(dataset_format)
    out_lower = str(output_dir.resolve()).lower()
    if info is not None and not info.commercial_allowed:
        for tok in _FORBIDDEN_COMMERCIAL_TOKENS:
            if tok in out_lower:
                raise ContractValidationError(
                    f"Refusing to stage non-commercial dataset '{dataset_format}' ({info.license}) "
                    f"into restricted path '{output_dir}'.",
                    agent_fix_hint="Stage research evaluation datasets under a dedicated eval/benchmark directory.",
                )

    ann_files = _discover_annotation_files(input_dir, dataset_format)[: max(1, int(max_clips))]
    gt_dir = output_dir / "gt"
    replay_dir = output_dir / "replay"
    clips_dir = output_dir / "clips"
    gt_dir.mkdir(parents=True, exist_ok=True)
    replay_dir.mkdir(parents=True, exist_ok=True)

    staged_clips: list[MotionBenchClip] = []
    staged_records: list[dict[str, Any]] = []

    for idx, ann_path in enumerate(ann_files, start=1):
        clip_id = f"G{idx:02d}"
        cam_json = _find_camera_json(ann_path) if dataset_format == "aistpp" else None
        sample = load_open_motion_gt(
            ann_path,
            dataset_format=dataset_format,
            camera_json_path=cam_json,
            target_fps=target_fps,
            max_frames=max_frames,
            allow_pickle=allow_pickle,
        )
        kin = sample.kinematics
        safe_name = f"{dataset_format}_{ann_path.stem.removesuffix('_data')}"

        gt_rel = f"gt/{clip_id}_gt_skeleton_22.npz"
        replay_rel = f"replay/{clip_id}_replay_motion.npz"
        kin.to_npz(output_dir / gt_rel)
        kin.to_npz(output_dir / replay_rel)

        cam_rel = ""
        if sample.camera is not None:
            cam_rel = f"gt/{clip_id}_gt_camera.json"
            (output_dir / cam_rel).write_text(
                json.dumps(sample.camera.to_dict(), indent=2), encoding="utf-8"
            )

        vid_rel = ""
        vid_sha = ""
        paired_vid = _find_paired_video(ann_path, input_dir)
        if paired_vid is not None:
            clips_dir.mkdir(parents=True, exist_ok=True)
            vid_rel = f"clips/{clip_id}_{safe_name}{paired_vid.suffix.lower()}"
            dst_vid = output_dir / vid_rel
            if copy_videos:
                shutil.copy2(paired_vid, dst_vid)
            else:
                if not dst_vid.exists():
                    shutil.copy2(paired_vid, dst_vid)
            vid_sha = _sha256_file(dst_vid)

        ds_info = sample.dataset_info
        has_world = ds_info.has_world_translation_gt if ds_info is not None else True
        license_str = ds_info.license if ds_info is not None else "Research-Only"
        cam_mode: Literal["static", "moving", "auto"] = (
            "moving" if dataset_format in ("emdb", "3dpw") else "static"
        )

        clip = MotionBenchClip(
            clip_id=clip_id,
            name=safe_name,
            tier="tier_g_open_real_gt",
            source_type="open_benchmark_gt",
            character_rig="smpl22",
            camera_mode=cam_mode,
            frame_count=kin.frame_count,
            fps=kin.fps,
            video_relpath=vid_rel,
            video_sha256=vid_sha,
            gt_skeleton_relpath=gt_rel,
            gt_camera_relpath=cam_rel,
            replay_npz_relpath=replay_rel,
            gt_format="synapse_npz",
            camera_convention=sample.camera_convention,
            person_count=1,
            has_3d_gt=True,
            has_world_translation=has_world,
            is_walking_gait=("walk" in safe_name.lower()),
            suites=("cpu-replay", "gpu-weekly-all"),
            tags=(dataset_format, "open_benchmark", "non_commercial_eval"),
            license=license_str,
        )
        staged_clips.append(clip)
        staged_records.append(
            {
                "clip_id": clip_id,
                "source": str(ann_path),
                "frame_count": kin.frame_count,
                "fps": kin.fps,
                "has_camera": bool(cam_rel),
                "has_video": bool(vid_rel),
                "commercial_allowed": ds_info.commercial_allowed if ds_info else False,
            }
        )

    manifest = MotionBenchManifest(
        version="1.1.0",
        drive_root=f"gdrive:dervgen/data/benchmarks/motion_bench_open/{dataset_format}",
        default_renderer="fulgur",
        clips=tuple(staged_clips),
    )
    out_manifest = manifest_out or (output_dir / f"manifest_{dataset_format}.json")
    manifest.to_json(out_manifest)
    return manifest, out_manifest, staged_records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage open-source motion GT datasets (EMDB/AIST++/AMASS/BEDLAM/3DPW) for MotionBench."
    )
    parser.add_argument(
        "--dataset",
        choices=("auto", "emdb", "aistpp", "amass", "bedlam", "3dpw"),
        required=True,
        help="Source open-source motion dataset format.",
    )
    parser.add_argument("--input-dir", required=True, help="Directory with raw dataset files.")
    parser.add_argument(
        "--output-dir", required=True, help="Output directory for canonical pickle-free GT bundle."
    )
    parser.add_argument(
        "--manifest-out",
        default="",
        help="Optional custom output path for generated MotionBenchManifest JSON.",
    )
    parser.add_argument("--target-fps", type=float, default=30.0, help="Target sample rate (Hz).")
    parser.add_argument(
        "--max-frames", type=int, default=150, help="Max frames per clip (0 = unlimited)."
    )
    parser.add_argument("--max-clips", type=int, default=20, help="Max sequences to stage.")
    parser.add_argument(
        "--allow-pickle", action="store_true", default=False, help="Allow restricted .pkl loading."
    )
    parser.add_argument("--no-pickle", action="store_true", help="Reject .pkl files (default).")
    parser.add_argument("--json", action="store_true", help="Emit pure JSON summary to stdout.")
    args = parser.parse_args(argv)

    try:
        manifest, manifest_path, records = stage_open_motion_benchmark(
            dataset_format=args.dataset,
            input_dir=Path(args.input_dir),
            output_dir=Path(args.output_dir),
            manifest_out=Path(args.manifest_out) if args.manifest_out else None,
            target_fps=float(args.target_fps),
            max_frames=int(args.max_frames) if int(args.max_frames) > 0 else None,
            max_clips=int(args.max_clips),
            allow_pickle=bool(args.allow_pickle) and not bool(args.no_pickle),
        )
        payload = {
            "status": "ok",
            "exit_code": 0,
            "dataset": args.dataset,
            "clip_count": len(manifest.clips),
            "manifest_path": str(manifest_path),
            "clips": records,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Staged {len(manifest.clips)} {args.dataset} clips -> {manifest_path}")
        return 0
    except ContractValidationError as exc:
        err = {
            "status": "error",
            "exit_code": 10,
            "error": str(exc),
            "agent_fix_hint": exc.agent_fix_hint,
        }
        print(json.dumps(err, indent=2) if args.json else f"ERROR [10]: {exc}")
        return 10
    except AssetNotFoundError as exc:
        err = {
            "status": "error",
            "exit_code": 20,
            "error": str(exc),
            "agent_fix_hint": exc.agent_fix_hint,
        }
        print(json.dumps(err, indent=2) if args.json else f"ERROR [20]: {exc}")
        return 20


if __name__ == "__main__":
    raise SystemExit(main())
