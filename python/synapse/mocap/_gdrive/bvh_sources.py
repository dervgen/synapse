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

import io
import logging
import re
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from synapse.bridge.http_security import safe_urlopen
from synapse.mocap._gdrive.kinematics import (
    AISTPP_GENRE_MAP,
    AISTPP_MOTIONS_URL,
    BANDAI_REPO_URL,
    CMU_REPO_URL,
    LAFAN1_ZIP_URL,
    SFU_BASE_URL,
    SFU_INDEX_URL,
    STYLE100_TAR_URL,
    USER_AGENT,
    _classify_clip,
    _download_file,
    _finalize_positions_job,
    _resample_indices,
    _safe_clip_id,
    _sha256_file,
    _Smpl22FastFK,
)
from synapse.mocap.bvh_loader import (
    load_bvh_as_kinematics,
)
from synapse.mocap.mocap_library import (
    MocapLibraryEntry,
)

logger = logging.getLogger(__name__)


def _convert_single_bvh_task(task: dict[str, Any]) -> dict[str, Any]:
    """Worker-pool function converting one raw ``.bvh`` into canonical SMPL-22 ``.npz``."""
    bvh_path = Path(task["bvh_path"])
    npz_path = Path(task["npz_path"])
    clip_id = str(task["clip_id"])
    source = str(task["source"])
    license_str = str(task["license"])
    raw_rel = str(task.get("raw_bvh_relpath", ""))
    npz_rel = str(task["smpl22_npz_relpath"])
    max_frames = int(task["max_frames"])
    caption = str(task.get("caption", ""))
    extra_tags: tuple[str, ...] = tuple(str(t) for t in task.get("extra_tags", ()))

    try:
        kin = load_bvh_as_kinematics(
            bvh_path,
            target_fps=30.0,
            start_frame=0,
            max_frames=max_frames,
            map_to_smpl22=True,
            canonicalize_rotations=True,
        )
        pos = np.asarray(kin.joint_positions, dtype=np.float64)
        if pos.shape[0] < 10 or pos.shape[1] != 22 or not bool(np.all(np.isfinite(pos))):
            return {
                "ok": False,
                "clip_id": clip_id,
                "error": f"invalid shape/non-finite {pos.shape}",
            }

        head_foot_h = float(np.median(pos[:, 15, 1] - np.minimum(pos[:, 10, 1], pos[:, 11, 1])))
        pelvis_y = float(np.median(pos[:, 0, 1]))
        wrist_vel = float(
            np.max(np.linalg.norm(np.diff(pos[:, [20, 21], :], axis=0), axis=-1) * kin.fps)
        )
        ankle_vel = float(
            np.max(np.linalg.norm(np.diff(pos[:, [7, 8], :], axis=0), axis=-1) * kin.fps)
        )
        if not (0.35 <= head_foot_h <= 2.45):
            return {
                "ok": False,
                "clip_id": clip_id,
                "error": f"bad standing span {head_foot_h:.3f}m",
            }

        npz_path.parent.mkdir(parents=True, exist_ok=True)
        kin.to_npz(npz_path)
        cat, style, prof, tags = _classify_clip(source, bvh_path.stem, caption=caption)
        if extra_tags:
            tags = tuple(sorted(set(tags) | set(extra_tags)))
        entry = MocapLibraryEntry(
            clip_id=clip_id,
            source=source,
            category=cat,
            style=style,
            retarget_profile=prof,
            license=license_str,
            raw_bvh_relpath=raw_rel,
            smpl22_npz_relpath=npz_rel,
            smpl22_npz_sha256=_sha256_file(npz_path),
            frame_count=int(kin.frame_count),
            fps=float(kin.fps),
            duration_s=float(kin.frame_count) / max(float(kin.fps), 1.0),
            head_foot_height_m=head_foot_h,
            pelvis_median_y_m=pelvis_y,
            peak_wrist_speed_mps=wrist_vel,
            peak_ankle_speed_mps=ankle_vel,
            tags=tags,
            person_count=1,
            shard_relpath="",
            caption=caption,
            source_format="bvh",
        )
        return {"ok": True, "entry": entry.to_dict()}
    except Exception as exc:
        return {"ok": False, "clip_id": clip_id, "error": str(exc)}


def _pack_entries_into_shards(
    entries: list[MocapLibraryEntry],
    lib_dir: Path,
    *,
    shard_size: int,
    remove_loose_npz: bool = True,
    shard_offset_by_source: dict[str, int] | None = None,
) -> list[MocapLibraryEntry]:
    """Group newly converted ``entries`` by source into ``ZIP_STORED`` shards of ``shard_size``."""
    by_source: dict[str, list[MocapLibraryEntry]] = {}
    for e in sorted(entries, key=lambda x: x.clip_id):
        by_source.setdefault(e.source, []).append(e)

    updated: list[MocapLibraryEntry] = []
    offsets = shard_offset_by_source if shard_offset_by_source is not None else {}
    for src, group in sorted(by_source.items()):
        base_idx = offsets.get(src, 0)
        for s_idx in range(0, len(group), max(1, shard_size)):
            chunk = group[s_idx : s_idx + max(1, shard_size)]
            shard_num = base_idx + (s_idx // max(1, shard_size))
            shard_rel = f"shards/{src}/{src}_{shard_num:04d}.zip"
            shard_path = lib_dir / shard_rel
            shard_path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(shard_path, "w", compression=zipfile.ZIP_STORED) as zf:
                for ent in chunk:
                    npz_file = lib_dir / ent.smpl22_npz_relpath
                    if npz_file.is_file():
                        zf.write(npz_file, arcname=ent.smpl22_npz_relpath)
            for ent in chunk:
                if remove_loose_npz:
                    npz_file = lib_dir / ent.smpl22_npz_relpath
                    if npz_file.is_file():
                        npz_file.unlink()
                updated.append(
                    MocapLibraryEntry(
                        clip_id=ent.clip_id,
                        source=ent.source,
                        category=ent.category,
                        style=ent.style,
                        retarget_profile=ent.retarget_profile,
                        license=ent.license,
                        raw_bvh_relpath=ent.raw_bvh_relpath,
                        smpl22_npz_relpath=ent.smpl22_npz_relpath,
                        smpl22_npz_sha256=ent.smpl22_npz_sha256,
                        frame_count=ent.frame_count,
                        fps=ent.fps,
                        duration_s=ent.duration_s,
                        head_foot_height_m=ent.head_foot_height_m,
                        pelvis_median_y_m=ent.pelvis_median_y_m,
                        peak_wrist_speed_mps=ent.peak_wrist_speed_mps,
                        peak_ankle_speed_mps=ent.peak_ankle_speed_mps,
                        tags=ent.tags,
                        person_count=ent.person_count,
                        shard_relpath=shard_rel,
                        caption=ent.caption,
                        source_format=ent.source_format,
                    )
                )
        offsets[src] = base_idx + (len(group) + max(1, shard_size) - 1) // max(1, shard_size)
        if remove_loose_npz:
            shutil.rmtree(lib_dir / src, ignore_errors=True)
    return updated


def _run_cpu_jobs_and_shard(
    jobs: list[dict[str, Any]],
    lib_dir: Path,
    *,
    workers: int,
    shard_size: int,
    is_bvh: bool = False,
    shard_offset_by_source: dict[str, int] | None = None,
) -> tuple[list[MocapLibraryEntry], list[dict[str, str]]]:
    entries: list[MocapLibraryEntry] = []
    failures: list[dict[str, str]] = []
    if not jobs:
        return entries, failures

    fn = _convert_single_bvh_task if is_bvh else _finalize_positions_job
    chunk_cap = max(1, shard_size) * 5
    done = 0
    offsets = shard_offset_by_source if shard_offset_by_source is not None else {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for c0 in range(0, len(jobs), chunk_cap):
            sub_jobs = jobs[c0 : c0 + chunk_cap]
            chunk_entries: list[MocapLibraryEntry] = []
            futs = [pool.submit(fn, j) for j in sub_jobs]
            for fut in as_completed(futs):
                res = fut.result()
                done += 1
                if res.get("ok"):
                    chunk_entries.append(MocapLibraryEntry.from_dict(res["entry"]))
                else:
                    failures.append(
                        {"clip_id": str(res.get("clip_id")), "error": str(res.get("error"))}
                    )
                if done % 250 == 0 or done == len(jobs):
                    logger.info(
                        "%s",
                        f"  progress: {done}/{len(jobs)} (ok={len(entries) + len(chunk_entries)}, failed={len(failures)})",
                    )
            sharded = _pack_entries_into_shards(
                chunk_entries,
                lib_dir,
                shard_size=shard_size,
                remove_loose_npz=True,
                shard_offset_by_source=offsets,
            )
            entries.extend(sharded)

    return entries, failures


def _stage_bandai(work_dir: Path, lib_dir: Path, max_frames: int) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    repo_dir = work_dir / "bandai_repo"
    if not repo_dir.is_dir():
        logger.info("%s", f"[STAGE] Cloning {BANDAI_REPO_URL} (depth=1)...")
        subprocess.run(["git", "clone", "--depth", "1", BANDAI_REPO_URL, str(repo_dir)], check=True)  # noqa: S603
    for ds_key, sub_name in (
        ("bandai_1", "Bandai-Namco-Research-Motiondataset-1"),
        ("bandai_2", "Bandai-Namco-Research-Motiondataset-2"),
    ):
        src_data = repo_dir / "dataset" / sub_name / "data"
        if not src_data.is_dir():
            continue
        dst_raw = lib_dir / ds_key / "raw"
        dst_raw.mkdir(parents=True, exist_ok=True)
        for src_bvh in sorted(src_data.glob("*.bvh")):
            dst_bvh = dst_raw / src_bvh.name
            if not dst_bvh.is_file():
                shutil.copy2(src_bvh, dst_bvh)
            clean_stem = re.sub(r"^dataset-[12]_", "", src_bvh.stem)
            clip_id = f"{ds_key}_{clean_stem}"
            tasks.append(
                {
                    "clip_id": clip_id,
                    "source": ds_key,
                    "license": "CC-BY-NC-ND-4.0",
                    "bvh_path": str(dst_bvh),
                    "npz_path": str(lib_dir / ds_key / "smpl22" / f"{clip_id}.npz"),
                    "raw_bvh_relpath": f"{ds_key}/raw/{src_bvh.name}",
                    "smpl22_npz_relpath": f"{ds_key}/smpl22/{clip_id}.npz",
                    "max_frames": max_frames,
                }
            )
    return tasks


def _download_one_sfu(fname: str, dst_raw: Path) -> Path | None:
    dst = dst_raw / fname
    if dst.is_file() and dst.stat().st_size > 1000:
        return dst
    url = f"{SFU_BASE_URL}{fname}"
    for _ in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310
            with safe_urlopen(req, timeout=35) as resp:
                dst.write_bytes(resp.read())
            return dst
        except Exception:
            continue
    return None


def _stage_sfu(lib_dir: Path, max_frames: int) -> list[dict[str, Any]]:
    logger.info("%s", f"[STAGE] Indexing {SFU_INDEX_URL}...")
    req = urllib.request.Request(SFU_INDEX_URL, headers={"User-Agent": USER_AGENT})  # noqa: S310
    with safe_urlopen(req, timeout=30) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    fnames = sorted({m.split("/")[-1] for m in re.findall(r"nusmocap/[\w.-]+\.bvh", html, re.I)})
    dst_raw = lib_dir / "sfu" / "raw"
    dst_raw.mkdir(parents=True, exist_ok=True)
    ok_paths: list[Path] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(lambda fn: _download_one_sfu(fn, dst_raw), fnames):
            if res is not None:
                ok_paths.append(res)
    return [
        {
            "clip_id": f"sfu_{p.stem}",
            "source": "sfu",
            "license": "SFU-Academic",
            "bvh_path": str(p),
            "npz_path": str(lib_dir / "sfu" / "smpl22" / f"sfu_{p.stem}.npz"),
            "raw_bvh_relpath": f"sfu/raw/{p.name}",
            "smpl22_npz_relpath": f"sfu/smpl22/sfu_{p.stem}.npz",
            "max_frames": max_frames,
        }
        for p in sorted(ok_paths)
    ]


def _stage_lafan1(work_dir: Path, lib_dir: Path, max_frames: int) -> list[dict[str, Any]]:
    zip_path = _download_file(
        LAFAN1_ZIP_URL, work_dir / "lafan1.zip", min_bytes=100_000_000, timeout=180
    )
    dst_raw = lib_dir / "lafan1" / "raw"
    dst_raw.mkdir(parents=True, exist_ok=True)
    tasks: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for mem in sorted(m for m in zf.namelist() if m.lower().endswith(".bvh")):
            fname = Path(mem).name
            dst_bvh = dst_raw / fname
            if not dst_bvh.is_file():
                dst_bvh.write_bytes(zf.read(mem))
            clip_id = f"lafan1_{dst_bvh.stem}"
            tasks.append(
                {
                    "clip_id": clip_id,
                    "source": "lafan1",
                    "license": "CC-BY-NC-ND-4.0",
                    "bvh_path": str(dst_bvh),
                    "npz_path": str(lib_dir / "lafan1" / "smpl22" / f"{clip_id}.npz"),
                    "raw_bvh_relpath": f"lafan1/raw/{fname}",
                    "smpl22_npz_relpath": f"lafan1/smpl22/{clip_id}.npz",
                    "max_frames": max_frames,
                }
            )
    return tasks


def _ingest_cmu(
    work_dir: Path,
    lib_dir: Path,
    *,
    max_frames: int,
    workers: int,
    shard_size: int,
) -> tuple[list[MocapLibraryEntry], list[dict[str, str]]]:
    repo_dir = work_dir / "cmu_mocap_repo"
    if not repo_dir.is_dir():
        logger.info("%s", f"[STAGE cmu] Cloning {CMU_REPO_URL} (depth=1)...")
        subprocess.run(["git", "clone", "--depth", "1", CMU_REPO_URL, str(repo_dir)], check=True)  # noqa: S603

    captions: dict[str, str] = {}
    idx_txt = repo_dir / "cmu-mocap-index-text.txt"
    if idx_txt.is_file():
        for line in idx_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = re.match(r"^\s*(\d+_\d+)\s+(.+)$", line)
            if m:
                captions[m.group(1)] = m.group(2).strip()

    bvhs = sorted(repo_dir.glob("data/**/*.bvh"))
    logger.info("%s", f"[STAGE cmu] Found {len(bvhs)} BVH files ({len(captions)} captions)")
    jobs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for p in bvhs:
        clip_id = _safe_clip_id(f"cmu_{p.stem}")
        if clip_id in seen_ids:
            clip_id = f"{clip_id}_{len(seen_ids)}"
        seen_ids.add(clip_id)
        cap = captions.get(p.stem, "")
        jobs.append(
            {
                "clip_id": clip_id,
                "source": "cmu",
                "license": "CMU-Mocap-Open",
                "bvh_path": str(p),
                "npz_path": str(lib_dir / "cmu" / "smpl22" / f"{clip_id}.npz"),
                "raw_bvh_relpath": "",
                "smpl22_npz_relpath": f"cmu/smpl22/{clip_id}.npz",
                "max_frames": max_frames,
                "caption": cap,
            }
        )
    return _run_cpu_jobs_and_shard(
        jobs, lib_dir, workers=workers, shard_size=shard_size, is_bvh=True
    )


def _ingest_aistpp(
    work_dir: Path,
    lib_dir: Path,
    fk: _Smpl22FastFK,
    *,
    max_frames: int,
    workers: int,
    shard_size: int,
) -> tuple[list[MocapLibraryEntry], list[dict[str, str]]]:
    zpath = _download_file(
        AISTPP_MOTIONS_URL, work_dir / "aistpp_motions.zip", min_bytes=50_000_000, timeout=300
    )
    jobs: list[dict[str, Any]] = []
    with zipfile.ZipFile(zpath, "r") as zf:
        npzs = sorted(
            n for n in zf.namelist() if n.endswith(".npz") and not n.startswith("__MACOSX")
        )
        pkls = sorted(
            n for n in zf.namelist() if n.endswith(".pkl") and not n.startswith("__MACOSX")
        )
        if not npzs and pkls:
            from synapse.errors import ContractValidationError

            raise ContractValidationError(
                f"ERR_UNSAFE_PICKLE_FORBIDDEN: Refusing to execute pickle.loads() on {len(pkls)} "
                "remote AIST++ .pkl members; pre-convert archive to .npz in an offline sandbox.",
                agent_fix_hint="Convert AIST++ motion .pkl files to .npz (smpl_poses/smpl_trans/smpl_scaling) before staging.",
            )
        logger.info("%s", f"[STAGE aistpp] FK evaluating {len(npzs)} dance sequences...")
        for mem in npzs:
            with np.load(io.BytesIO(zf.read(mem)), allow_pickle=False) as d:
                poses = np.asarray(d["smpl_poses"], dtype=np.float32)
                trans = np.asarray(d["smpl_trans"], dtype=np.float32)
                scale = float(np.asarray(d["smpl_scaling"]).reshape(-1)[0])
            if scale > 1e-3:
                trans = trans / scale
            idx = _resample_indices(poses.shape[0], 60.0, 30.0, max_frames)
            if idx.shape[0] < 10:
                continue
            pos = fk.eval_joints(poses[idx, :3], poses[idx, 3:66], trans[idx])
            stem = Path(mem).stem
            genre = AISTPP_GENRE_MAP.get(stem.split("_")[0].lower(), ("dance", "dance"))[1]
            clip_id = _safe_clip_id(f"aistpp_{stem}")
            jobs.append(
                {
                    "clip_id": clip_id,
                    "source": "aistpp",
                    "license": "CC-BY-4.0",
                    "npz_path": str(lib_dir / "aistpp" / "smpl22" / f"{clip_id}.npz"),
                    "smpl22_npz_relpath": f"aistpp/smpl22/{clip_id}.npz",
                    "positions_list": [pos],
                    "fps": 30.0,
                    "up_axis": "y",
                    "source_format": "smpl_pkl",
                    "stem": stem,
                    "caption": f"AIST++ {genre} dance choreography ({stem})",
                    "extra_tags": ["aistpp", "dance", genre],
                }
            )
    return _run_cpu_jobs_and_shard(jobs, lib_dir, workers=workers, shard_size=shard_size)


def _ingest_style100(
    work_dir: Path,
    lib_dir: Path,
    fk: _Smpl22FastFK,
    *,
    max_frames: int,
    workers: int,
    shard_size: int,
) -> tuple[list[MocapLibraryEntry], list[dict[str, str]]]:
    tpath = _download_file(
        STYLE100_TAR_URL, work_dir / "100style_smplx.tar", min_bytes=500_000_000, timeout=600
    )
    jobs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with tarfile.open(tpath, "r:") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".npz")]
        logger.info(
            "%s", f"[STAGE style100] FK evaluating {len(members)} stylized locomotion clips..."
        )
        for m in members:
            fh = tf.extractfile(m)
            if fh is None:
                continue
            with np.load(io.BytesIO(fh.read()), allow_pickle=False) as d:
                bp = np.asarray(d["body_pose"], dtype=np.float32)
                if bp.ndim == 3:
                    bp = bp.reshape(bp.shape[0], -1)
                n_tot = int(bp.shape[0])
                go = np.asarray(d["global_orient"], dtype=np.float32).reshape(n_tot, 3)
                tr = np.asarray(d["transl"], dtype=np.float32).reshape(n_tot, 3)
                src_fps = float(d["fps"]) if "fps" in d else 30.0
            idx = _resample_indices(n_tot, src_fps, 30.0, max_frames)
            if idx.shape[0] < 10:
                continue
            pos = fk.eval_joints(go[idx], bp[idx, :63], tr[idx])
            stem = Path(m.name).stem
            style_name = Path(m.name).parent.name or stem.split("_")[0]
            clip_id = _safe_clip_id(f"style100_{stem}")
            if clip_id in seen_ids:
                clip_id = f"{clip_id}_{len(seen_ids)}"
            seen_ids.add(clip_id)
            jobs.append(
                {
                    "clip_id": clip_id,
                    "source": "style100",
                    "license": "CC-BY-4.0",
                    "npz_path": str(lib_dir / "style100" / "smpl22" / f"{clip_id}.npz"),
                    "smpl22_npz_relpath": f"style100/smpl22/{clip_id}.npz",
                    "positions_list": [pos],
                    "fps": 30.0,
                    "up_axis": "z",
                    "source_format": "smplx_npz",
                    "stem": stem,
                    "caption": f"100STYLE stylized locomotion in {style_name} style ({stem})",
                    "extra_tags": ["style100", style_name.lower()],
                }
            )
    return _run_cpu_jobs_and_shard(jobs, lib_dir, workers=workers, shard_size=shard_size)
