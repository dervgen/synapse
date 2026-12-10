"""Build, shard & upload the large-scale Google Drive Optical Mocap Library.

Supports both legacy unsharded BVH optical sources:
  - Bandai Namco Research Motion Dataset 1 & 2 (~3,077 BVH)
  - SFU Motion Capture Database (~43 BVH)
  - Ubisoft LAFAN1 (~74 BVH)

And large-scale sharded open-access single-person & two-person sources (stored as
``.zip`` shards under ``shards/<source>/`` to avoid Google Drive per-file API limits):
  - ``cmu``: Carnegie Mellon Univ. Graphics Lab Mocap (~2,548 BVH + text index)
  - ``aistpp``: Google AIST++ Street Dance SMPL (~411 clips, Y-up)
  - ``style100``: 100STYLE Locomotion Styles SMPL-X (~810 clips across 100 styles, Z-up->Y-up)
  - ``motionx``: Motion-X++ smplx322 (kungfu, humman, perform, animation, haa500, music, idea400)
  - ``interhuman``: InterHuman 2-Person Interactions + captions (~7,810 2P clips, Z-up->Y-up)
  - ``interx``: Inter-X 2-Person Interactions + captions (~11,388 2P clips, Y-up)
  - ``beat2``: BEAT2 Multi-Language Conversational & Expressive Gestures (~2,048 clips, Y-up)
  - ``amass``: AMASS Raw 22-dataset Optical MoSh++ SMPL-H (~14,919 clips, Z-up->Y-up)

Converts every clip into canonical Y-up metric SMPL-22 ``MocapKinematics`` (``.npz``) with
T-pose-relative local rotations, enforces upright standing span & finite checks, merges cleanly
with existing remote ``library_index.json`` when ``--merge-existing`` is set, and uploads
directly to ``gdrive:dervgen/data/datasets/mocap_library_v1/``.
"""

from __future__ import annotations

import importlib
import io
import logging
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from synapse.mocap._gdrive.bvh_sources import (
    _run_cpu_jobs_and_shard,
)
from synapse.mocap._gdrive.kinematics import (
    INTERHUMAN_ANNOTS_URL,
    INTERHUMAN_MOTIONS_URL,
    INTERX_TRAIN_H5_URL,
    INTERX_ZIP_URL,
    MOTIONX_BASE_URL,
    _download_file,
    _resample_indices,
    _safe_clip_id,
    _Smpl22FastFK,
)
from synapse.mocap.mocap_library import (
    MocapLibraryEntry,
    MocapLibraryIndex,
)

logger = logging.getLogger(__name__)


def _ingest_motionx_subset(
    subset: str,
    work_dir: Path,
    lib_dir: Path,
    fk: _Smpl22FastFK,
    *,
    max_frames: int,
    workers: int,
    shard_size: int,
) -> tuple[list[MocapLibraryEntry], list[dict[str, str]]]:
    url = f"{MOTIONX_BASE_URL}/{subset}.zip"
    zpath = _download_file(
        url, work_dir / f"motionx_{subset}.zip", min_bytes=1_000_000, timeout=600
    )
    src_name = f"motionx_{subset}"
    jobs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with zipfile.ZipFile(zpath, "r") as zf:
        npys = sorted(
            n for n in zf.namelist() if n.endswith(".npy") and not n.startswith("__MACOSX")
        )
        logger.info("%s", f"[STAGE {src_name}] FK evaluating {len(npys)} SMPLX-322 clips...")
        for idx_clip, mem in enumerate(npys):
            arr = np.load(io.BytesIO(zf.read(mem)), allow_pickle=False)
            if arr.ndim != 2 or arr.shape[1] < 312 or arr.shape[0] < 10:
                continue
            idx = _resample_indices(arr.shape[0], 30.0, 30.0, max_frames)
            if idx.shape[0] < 10:
                continue
            sub_arr = arr[idx].astype(np.float32)
            pos = fk.eval_joints(sub_arr[:, 0:3], sub_arr[:, 3:66], sub_arr[:, 309:312])
            parts = [p for p in Path(mem).with_suffix("").parts if p not in (subset, "smplx322")]
            human_desc = " ".join(parts).replace("_", " ").replace("-", " ").strip()
            clip_id = _safe_clip_id(f"{src_name}_{'_'.join(parts)}")
            if clip_id in seen_ids:
                clip_id = f"{clip_id}_{idx_clip}"
            seen_ids.add(clip_id)
            jobs.append(
                {
                    "clip_id": clip_id,
                    "source": src_name,
                    "license": "CC-BY-NC-SA-4.0",
                    "npz_path": str(lib_dir / src_name / "smpl22" / f"{clip_id}.npz"),
                    "smpl22_npz_relpath": f"{src_name}/smpl22/{clip_id}.npz",
                    "positions_list": [pos],
                    "fps": 30.0,
                    "up_axis": "z",
                    "source_format": "smplx322_npy",
                    "stem": f"{subset} {' '.join(parts)}",
                    "caption": f"Motion-X++ {subset}: {human_desc}",
                    "extra_tags": ["motionx", subset],
                }
            )
    return _run_cpu_jobs_and_shard(jobs, lib_dir, workers=workers, shard_size=shard_size)


def _ingest_interhuman(
    work_dir: Path,
    lib_dir: Path,
    fk: _Smpl22FastFK,
    *,
    max_frames: int,
    workers: int,
    shard_size: int,
    limit: int = 0,
) -> tuple[list[MocapLibraryEntry], list[dict[str, str]]]:
    mzip = _download_file(
        INTERHUMAN_MOTIONS_URL,
        work_dir / "interhuman_motions.zip",
        min_bytes=50_000_000,
        timeout=600,
    )
    azip = _download_file(
        INTERHUMAN_ANNOTS_URL, work_dir / "interhuman_annots.zip", min_bytes=500_000, timeout=180
    )
    captions: dict[str, str] = {}
    with zipfile.ZipFile(azip, "r") as za:
        for name in za.namelist():
            if name.endswith(".txt") and not name.startswith("__MACOSX"):
                lines = [
                    ln.strip()
                    for ln in za.read(name).decode("utf-8", errors="ignore").splitlines()
                    if ln.strip()
                ]
                if lines:
                    captions[Path(name).stem] = lines[0][:280]

    jobs: list[dict[str, Any]] = []
    all_entries: list[MocapLibraryEntry] = []
    all_failures: list[dict[str, str]] = []
    offsets: dict[str, int] = {}
    seen_ids: set[str] = set()
    with zipfile.ZipFile(mzip, "r") as zm:
        pkls = sorted(
            n for n in zm.namelist() if n.endswith(".pkl") and not n.startswith("__MACOSX")
        )
        if limit > 0:
            pkls = pkls[:limit]
        npzs = sorted(
            n for n in zm.namelist() if n.endswith(".npz") and not n.startswith("__MACOSX")
        )
        pkls = sorted(
            n for n in zm.namelist() if n.endswith(".pkl") and not n.startswith("__MACOSX")
        )
        if not npzs and pkls:
            from synapse.errors import ContractValidationError

            raise ContractValidationError(
                f"ERR_UNSAFE_PICKLE_FORBIDDEN: Refusing to execute pickle.loads() on {len(pkls)} "
                "remote InterHuman .pkl members; pre-convert archive to .npz in an offline sandbox.",
                agent_fix_hint="Convert InterHuman motion .pkl files to .npz before staging.",
            )
        if limit > 0:
            npzs = npzs[:limit]
        logger.info(
            "%s",
            f"[STAGE interhuman] FK evaluating {len(npzs)} 2-person pairs ({len(captions)} captions)...",
        )
        for mem in npzs:
            with np.load(io.BytesIO(zm.read(mem)), allow_pickle=False) as d:
                fps_raw = float(d["mocap_framerate"]) if "mocap_framerate" in d else 30.0
                p1 = {
                    "trans": np.asarray(d["p1_trans"], dtype=np.float32),
                    "root_orient": np.asarray(d["p1_root_orient"], dtype=np.float32),
                    "pose_body": np.asarray(d["p1_pose_body"], dtype=np.float32),
                }
                p2 = {
                    "trans": np.asarray(d["p2_trans"], dtype=np.float32),
                    "root_orient": np.asarray(d["p2_root_orient"], dtype=np.float32),
                    "pose_body": np.asarray(d["p2_pose_body"], dtype=np.float32),
                }
            t_raw = int(min(len(p1["trans"]), len(p2["trans"])))
            idx = _resample_indices(t_raw, fps_raw, 30.0, max_frames)
            if idx.shape[0] < 10:
                continue
            pos1 = fk.eval_joints(
                np.asarray(p1["root_orient"], dtype=np.float32)[idx],
                np.asarray(p1["pose_body"], dtype=np.float32)[idx, :63],
                np.asarray(p1["trans"], dtype=np.float32)[idx],
            )
            pos2 = fk.eval_joints(
                np.asarray(p2["root_orient"], dtype=np.float32)[idx],
                np.asarray(p2["pose_body"], dtype=np.float32)[idx, :63],
                np.asarray(p2["trans"], dtype=np.float32)[idx],
            )
            stem = Path(mem).stem
            cap = captions.get(stem, "")
            clip_id = _safe_clip_id(f"interhuman_{stem}")
            if clip_id in seen_ids:
                continue
            seen_ids.add(clip_id)
            jobs.append(
                {
                    "clip_id": clip_id,
                    "source": "interhuman",
                    "license": "InterHuman-Research",
                    "npz_path": str(lib_dir / "interhuman" / "smpl22" / f"{clip_id}.npz"),
                    "smpl22_npz_relpath": f"interhuman/smpl22/{clip_id}.npz",
                    "positions_list": [pos1, pos2],
                    "fps": 30.0,
                    "up_axis": "z",
                    "source_format": "smpl_pkl",
                    "stem": stem,
                    "caption": cap,
                    "extra_tags": ["interhuman", "two_person", "interaction"],
                }
            )
            if len(jobs) >= max(1, shard_size) * 5:
                ents, fails = _run_cpu_jobs_and_shard(
                    jobs,
                    lib_dir,
                    workers=workers,
                    shard_size=shard_size,
                    shard_offset_by_source=offsets,
                )
                all_entries.extend(ents)
                all_failures.extend(fails)
                jobs.clear()
    if jobs:
        ents, fails = _run_cpu_jobs_and_shard(
            jobs,
            lib_dir,
            workers=workers,
            shard_size=shard_size,
            shard_offset_by_source=offsets,
        )
        all_entries.extend(ents)
        all_failures.extend(fails)
    return all_entries, all_failures


def _ingest_interx(
    work_dir: Path,
    lib_dir: Path,
    fk: _Smpl22FastFK,
    *,
    max_frames: int,
    workers: int,
    shard_size: int,
    include_train: bool = True,
    limit: int = 0,
) -> tuple[list[MocapLibraryEntry], list[dict[str, str]]]:
    h5py = importlib.import_module("h5py")

    izip = _download_file(
        INTERX_ZIP_URL, work_dir / "interx.zip", min_bytes=100_000_000, timeout=600
    )
    captions: dict[str, str] = {}
    h5_paths: list[tuple[str, Path]] = []
    with zipfile.ZipFile(izip, "r") as zf:
        for name in zf.namelist():
            if name.startswith("interx/texts_processed/") and name.endswith(".txt"):
                lines = [
                    ln.strip()
                    for ln in zf.read(name).decode("utf-8", errors="ignore").splitlines()
                    if ln.strip()
                ]
                if lines:
                    captions[Path(name).stem] = lines[0][:280]
        for split in ("val", "test"):
            out_h5 = work_dir / f"interx_{split}.h5"
            if not out_h5.is_file():
                with zf.open(f"interx/motions/{split}.h5") as src, out_h5.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            h5_paths.append((split, out_h5))

    if include_train:
        train_h5 = _download_file(
            INTERX_TRAIN_H5_URL, work_dir / "interx_train.h5", min_bytes=500_000_000, timeout=900
        )
        h5_paths.append(("train", train_h5))

    jobs: list[dict[str, Any]] = []
    all_entries: list[MocapLibraryEntry] = []
    all_failures: list[dict[str, str]] = []
    offsets: dict[str, int] = {}
    seen_ids: set[str] = set()
    for split, h5p in h5_paths:
        with h5py.File(str(h5p), "r") as hf:
            keys = sorted(hf.keys())
            if limit > 0:
                keys = keys[:limit]
            logger.info(
                "%s", f"[STAGE interx/{split}] FK evaluating {len(keys)} 2-person SMPL-X clips..."
            )
            for k in keys:
                arr = np.asarray(hf[k][:], dtype=np.float32)
                if arr.ndim != 3 or arr.shape[1] < 56 or arr.shape[2] != 6:
                    continue
                idx = _resample_indices(arr.shape[0], 30.0, 30.0, max_frames)
                if idx.shape[0] < 10:
                    continue
                sub = arr[idx]
                pos1 = fk.eval_joints(
                    sub[:, 0, :3], sub[:, 1:22, :3].reshape(-1, 63), sub[:, 55, :3]
                )
                pos2 = fk.eval_joints(
                    sub[:, 0, 3:], sub[:, 1:22, 3:].reshape(-1, 63), sub[:, 55, 3:]
                )
                cap = captions.get(k, "")
                clip_id = _safe_clip_id(f"interx_{k}")
                if clip_id in seen_ids:
                    continue
                seen_ids.add(clip_id)
                jobs.append(
                    {
                        "clip_id": clip_id,
                        "source": "interx",
                        "license": "InterX-Research",
                        "npz_path": str(lib_dir / "interx" / "smpl22" / f"{clip_id}.npz"),
                        "smpl22_npz_relpath": f"interx/smpl22/{clip_id}.npz",
                        "positions_list": [pos1, pos2],
                        "fps": 30.0,
                        "up_axis": "y",
                        "source_format": "interx_h5",
                        "stem": k,
                        "caption": cap,
                        "extra_tags": ["interx", split, "two_person", "interaction"],
                    }
                )
                if len(jobs) >= max(1, shard_size) * 5:
                    ents, fails = _run_cpu_jobs_and_shard(
                        jobs,
                        lib_dir,
                        workers=workers,
                        shard_size=shard_size,
                        shard_offset_by_source=offsets,
                    )
                    all_entries.extend(ents)
                    all_failures.extend(fails)
                    jobs.clear()
    if jobs:
        ents, fails = _run_cpu_jobs_and_shard(
            jobs,
            lib_dir,
            workers=workers,
            shard_size=shard_size,
            shard_offset_by_source=offsets,
        )
        all_entries.extend(ents)
        all_failures.extend(fails)
    return all_entries, all_failures


def _ingest_beat2(
    work_dir: Path,
    lib_dir: Path,
    fk: _Smpl22FastFK,
    *,
    max_frames: int,
    workers: int,
    shard_size: int,
    limit: int = 0,
) -> tuple[list[MocapLibraryEntry], list[dict[str, str]]]:
    hf_hub = importlib.import_module("huggingface_hub")

    beat_dir = work_dir / "beat2_raw"
    logger.info("%s", "[STAGE beat2] Downloading 4-language smplxflame_30 via huggingface_hub...")
    hf_hub.snapshot_download(
        repo_id="haiyangliu0/BEAT2",
        repo_type="dataset",
        allow_patterns=["*/smplxflame_30/*.npz"],
        local_dir=str(beat_dir),
        max_workers=12,
    )
    npzs = sorted(beat_dir.glob("*/smplxflame_30/*.npz"))
    if limit > 0:
        npzs = npzs[:limit]
    logger.info("%s", f"[STAGE beat2] FK evaluating {len(npzs)} gesture clips...")
    jobs: list[dict[str, Any]] = []
    for p in npzs:
        with np.load(str(p), allow_pickle=False) as d:
            poses = np.asarray(d["poses"], dtype=np.float32)
            trans = np.asarray(d["trans"], dtype=np.float32)
            src_fps = float(d["mocap_frame_rate"]) if "mocap_frame_rate" in d else 30.0
        idx = _resample_indices(poses.shape[0], src_fps, 30.0, max_frames)
        if idx.shape[0] < 10:
            continue
        pos = fk.eval_joints(poses[idx, 0:3], poses[idx, 3:66], trans[idx])
        lang_dir = p.parent.parent.name
        lang = lang_dir.replace("beat_", "").replace("_v2.0.0", "")
        clip_id = _safe_clip_id(f"beat2_{lang}_{p.stem}")
        jobs.append(
            {
                "clip_id": clip_id,
                "source": "beat2",
                "license": "BEAT2-Research",
                "npz_path": str(lib_dir / "beat2" / "smpl22" / f"{clip_id}.npz"),
                "smpl22_npz_relpath": f"beat2/smpl22/{clip_id}.npz",
                "positions_list": [pos],
                "fps": 30.0,
                "up_axis": "y",
                "source_format": "smplx_npz",
                "stem": f"{lang} {p.stem}",
                "caption": f"BEAT2 {lang} conversational speech gesture ({p.stem})",
                "extra_tags": ["beat2", lang, "speech_gesture"],
            }
        )
    return _run_cpu_jobs_and_shard(jobs, lib_dir, workers=workers, shard_size=shard_size)


def _ingest_amass(
    work_dir: Path,
    lib_dir: Path,
    fk: _Smpl22FastFK,
    *,
    max_frames: int,
    workers: int,
    shard_size: int,
    subsets: list[str] | None = None,
) -> tuple[list[MocapLibraryEntry], list[dict[str, str]]]:
    hf_hub = importlib.import_module("huggingface_hub")

    api = hf_hub.HfApi()
    raw_dirs = [
        Path(getattr(x, "path", "") or getattr(x, "rfilename", "")).name
        for x in api.list_repo_tree("realdream-ai/AMASS", repo_type="dataset", path_in_repo="raw")
        if (getattr(x, "path", "") or getattr(x, "rfilename", ""))
    ]
    if subsets:
        want = {s.lower() for s in subsets}
        raw_dirs = [d for d in raw_dirs if d.lower() in want]

    all_entries: list[MocapLibraryEntry] = []
    all_failures: list[dict[str, str]] = []
    for sub in sorted(raw_dirs):
        logger.info("%s", f"[STAGE amass/{sub}] Downloading raw/{sub}/**.npz...")
        hf_hub.snapshot_download(
            repo_id="realdream-ai/AMASS",
            repo_type="dataset",
            allow_patterns=[f"raw/{sub}/**/*.npz"],
            local_dir=str(work_dir / "amass_dl"),
            max_workers=12,
        )
        npzs = sorted((work_dir / "amass_dl" / "raw" / sub).rglob("*.npz"))
        logger.info("%s", f"[STAGE amass/{sub}] FK evaluating {len(npzs)} sequences...")
        src_name = f"amass_{sub.lower()}"
        jobs: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for p in npzs:
            try:
                with np.load(str(p), allow_pickle=False) as d:
                    if "poses" not in d or "trans" not in d:
                        continue
                    poses = np.asarray(d["poses"], dtype=np.float32)
                    trans = np.asarray(d["trans"], dtype=np.float32)
                    src_fps = float(d["mocap_framerate"]) if "mocap_framerate" in d else 120.0
            except Exception:
                continue
            if poses.ndim != 2 or poses.shape[1] < 66:
                continue
            idx = _resample_indices(poses.shape[0], src_fps, 30.0, max_frames)
            if idx.shape[0] < 10:
                continue
            pos = fk.eval_joints(poses[idx, 0:3], poses[idx, 3:66], trans[idx])
            rel_parts = p.relative_to(work_dir / "amass_dl" / "raw" / sub).with_suffix("").parts
            base_id = _safe_clip_id(f"{src_name}_{'_'.join(rel_parts)}")
            if base_id in seen_ids:
                base_id = f"{base_id}_{len(seen_ids)}"
            seen_ids.add(base_id)
            desc = (
                " ".join(rel_parts)
                .replace("_", " ")
                .replace("- poses", "")
                .replace("poses", "")
                .strip()
            )
            jobs.append(
                {
                    "clip_id": base_id,
                    "source": src_name,
                    "license": "AMASS-Academic",
                    "npz_path": str(lib_dir / src_name / "smpl22" / f"{base_id}.npz"),
                    "smpl22_npz_relpath": f"{src_name}/smpl22/{base_id}.npz",
                    "positions_list": [pos],
                    "fps": 30.0,
                    "up_axis": "z",
                    "source_format": "smplh_npz",
                    "stem": f"{sub} {desc}",
                    "caption": f"AMASS {sub}: {desc}",
                    "extra_tags": ["amass", sub.lower()],
                }
            )
        ents, fails = _run_cpu_jobs_and_shard(jobs, lib_dir, workers=workers, shard_size=shard_size)
        all_entries.extend(ents)
        all_failures.extend(fails)
        # Clean sub raw folder after sharding to conserve local disk
        shutil.rmtree(work_dir / "amass_dl" / "raw" / sub, ignore_errors=True)
    return all_entries, all_failures


def _pull_existing_index(
    remote_uri: str, dst: Path, rclone_config: str
) -> MocapLibraryIndex | None:
    local_dir = Path(remote_uri)
    if local_dir.is_dir():
        for name in ("library_index.json.gz", "library_index.json"):
            idx = local_dir / name
            if idx.is_file():
                return MocapLibraryIndex.from_json(idx)
        return None
    for name in ("library_index.json.gz", "library_index.json"):
        target = dst.with_suffix(".json.gz") if name.endswith(".gz") else dst
        cmd = ["rclone"]
        if rclone_config:
            cmd.extend(["--config", rclone_config])
        cmd.extend(["copyto", "--stats", "0", f"{remote_uri.rstrip('/')}/{name}", str(target)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
        if proc.returncode == 0 and target.is_file():
            return MocapLibraryIndex.from_json(target)
    return None
