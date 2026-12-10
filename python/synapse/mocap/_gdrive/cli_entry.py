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

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from synapse.mocap._gdrive.bvh_sources import (
    _convert_single_bvh_task,
    _ingest_aistpp,
    _ingest_cmu,
    _ingest_style100,
    _stage_bandai,
    _stage_lafan1,
    _stage_sfu,
)
from synapse.mocap._gdrive.kinematics import (
    ALL_SOURCE_META,
    _sha256_file,
    _Smpl22FastFK,
)
from synapse.mocap._gdrive.smpl_sources import (
    _ingest_amass,
    _ingest_beat2,
    _ingest_interhuman,
    _ingest_interx,
    _ingest_motionx_subset,
    _pull_existing_index,
)
from synapse.mocap.mocap_library import (
    DEFAULT_GDRIVE_MOCAP_LIBRARY_URI,
    MocapLibraryEntry,
    MocapLibraryIndex,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build, shard & upload the large-scale Google Drive Optical Mocap Library."
    )
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/mocap_library_build"))  # noqa: S108
    parser.add_argument("--remote-uri", default=DEFAULT_GDRIVE_MOCAP_LIBRARY_URI)
    parser.add_argument(
        "--sources",
        default="bandai,sfu,lafan1",
        help=(
            "Comma-separated sources or 'all': bandai, sfu, lafan1, cmu, aistpp, "
            "style100, motionx, interhuman, interx, beat2, amass"
        ),
    )
    parser.add_argument(
        "--motionx-subsets",
        default="kungfu,humman,perform,animation,haa500,music,idea400",
        help="Comma-separated Motion-X++ smplx322 zips.",
    )
    parser.add_argument(
        "--amass-subsets",
        default="",
        help="Optional comma-separated AMASS raw sub-datasets (default: all 22).",
    )
    parser.add_argument(
        "--smplx-model-path",
        type=Path,
        default=Path("/tmp/body_models/smplx/SMPLX_NEUTRAL.npz"),  # noqa: S108
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=1800,
        help="Max 30fps frames per clip (default 1800 = 60s).",
    )
    parser.add_argument("--shard-size", type=int, default=300, help="Clips per .zip shard.")
    parser.add_argument(
        "--limit-per-source", type=int, default=0, help="Optional cap for quick smoke runs."
    )
    parser.add_argument(
        "--skip-interx-train", action="store_true", help="Skip 2.2GB Inter-X train.h5."
    )
    parser.add_argument("--workers", type=int, default=max(2, min(os.cpu_count() or 4, 8)))
    parser.add_argument("--rclone-config", default="")
    parser.add_argument(
        "--merge-existing", action="store_true", help="Pull existing library_index.json and merge."
    )
    parser.add_argument("--skip-upload", action="store_true")
    parser.add_argument("--ref-output", type=Path, default=None)
    args = parser.parse_args()

    work_dir = args.work_dir
    lib_dir = work_dir / "mocap_library_v1"
    work_dir.mkdir(parents=True, exist_ok=True)
    lib_dir.mkdir(parents=True, exist_ok=True)

    enabled = {s.strip().lower() for s in args.sources.split(",") if s.strip()}
    if "all" in enabled:
        enabled = {
            "bandai",
            "sfu",
            "lafan1",
            "cmu",
            "aistpp",
            "style100",
            "motionx",
            "interhuman",
            "interx",
            "beat2",
            "amass",
        }

    merged_by_id: dict[str, MocapLibraryEntry] = {}
    if args.merge_existing:
        existing = _pull_existing_index(
            args.remote_uri, work_dir / "existing_library_index.json", args.rclone_config
        )
        if existing is not None:
            for c in existing.clips:
                merged_by_id[c.clip_id] = c
            sys.stdout.write(
                (f"[MERGE] Loaded {len(merged_by_id)} existing clips from remote index.") + "\n"
            )
            sys.stdout.flush()

    new_entries: list[MocapLibraryEntry] = []
    failures: list[dict[str, str]] = []

    # Legacy BVH sources (keep individual BVH/NPZ relpaths when run standalone)
    legacy_bvh_tasks: list[dict[str, Any]] = []
    if "bandai" in enabled:
        legacy_bvh_tasks.extend(_stage_bandai(work_dir, lib_dir, args.max_frames))
    if "sfu" in enabled:
        legacy_bvh_tasks.extend(_stage_sfu(lib_dir, args.max_frames))
    if "lafan1" in enabled:
        legacy_bvh_tasks.extend(_stage_lafan1(work_dir, lib_dir, args.max_frames))
    if legacy_bvh_tasks:
        sys.stdout.write(
            (f"[CONVERT legacy BVH] Converting {len(legacy_bvh_tasks)} clips...") + "\n"
        )
        sys.stdout.flush()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for res in pool.map(_convert_single_bvh_task, legacy_bvh_tasks):
                if res.get("ok"):
                    new_entries.append(MocapLibraryEntry.from_dict(res["entry"]))
                else:
                    failures.append(
                        {"clip_id": str(res.get("clip_id")), "error": str(res.get("error"))}
                    )

    # CMU BVH (sharded)
    if "cmu" in enabled:
        ents, fails = _ingest_cmu(
            work_dir,
            lib_dir,
            max_frames=args.max_frames,
            workers=args.workers,
            shard_size=args.shard_size,
        )
        new_entries.extend(ents)
        failures.extend(fails)

    # SMPL / SMPL-H / SMPL-X sources (need SMPLX_NEUTRAL.npz once)
    need_smpl = any(
        s in enabled
        for s in ("aistpp", "style100", "motionx", "interhuman", "interx", "beat2", "amass")
    )
    if need_smpl:
        fk = _Smpl22FastFK(args.smplx_model_path)
        if "aistpp" in enabled:
            ents, fails = _ingest_aistpp(
                work_dir,
                lib_dir,
                fk,
                max_frames=args.max_frames,
                workers=args.workers,
                shard_size=args.shard_size,
            )
            new_entries.extend(ents)
            failures.extend(fails)
        if "style100" in enabled:
            ents, fails = _ingest_style100(
                work_dir,
                lib_dir,
                fk,
                max_frames=args.max_frames,
                workers=args.workers,
                shard_size=args.shard_size,
            )
            new_entries.extend(ents)
            failures.extend(fails)
        if "motionx" in enabled:
            for sub in [s.strip() for s in args.motionx_subsets.split(",") if s.strip()]:
                ents, fails = _ingest_motionx_subset(
                    sub,
                    work_dir,
                    lib_dir,
                    fk,
                    max_frames=args.max_frames,
                    workers=args.workers,
                    shard_size=args.shard_size,
                )
                new_entries.extend(ents)
                failures.extend(fails)
        if "interhuman" in enabled:
            ents, fails = _ingest_interhuman(
                work_dir,
                lib_dir,
                fk,
                max_frames=args.max_frames,
                workers=args.workers,
                shard_size=args.shard_size,
                limit=args.limit_per_source,
            )
            new_entries.extend(ents)
            failures.extend(fails)
        if "interx" in enabled:
            ents, fails = _ingest_interx(
                work_dir,
                lib_dir,
                fk,
                max_frames=args.max_frames,
                workers=args.workers,
                shard_size=args.shard_size,
                include_train=not args.skip_interx_train,
                limit=args.limit_per_source,
            )
            new_entries.extend(ents)
            failures.extend(fails)
        if "beat2" in enabled:
            ents, fails = _ingest_beat2(
                work_dir,
                lib_dir,
                fk,
                max_frames=args.max_frames,
                workers=args.workers,
                shard_size=args.shard_size,
                limit=args.limit_per_source,
            )
            new_entries.extend(ents)
            failures.extend(fails)
        if "amass" in enabled:
            amass_subs = [s.strip() for s in args.amass_subsets.split(",") if s.strip()] or None
            ents, fails = _ingest_amass(
                work_dir,
                lib_dir,
                fk,
                max_frames=args.max_frames,
                workers=args.workers,
                shard_size=args.shard_size,
                subsets=amass_subs,
            )
            new_entries.extend(ents)
            failures.extend(fails)

    for e in new_entries:
        merged_by_id[e.clip_id] = e

    entries = sorted(merged_by_id.values(), key=lambda e: e.clip_id)
    index = MocapLibraryIndex(
        schema_version="2.0",
        remote_uri=args.remote_uri.rstrip("/"),
        clips=entries,
        metadata={
            "max_frames_per_clip": int(args.max_frames),
            "target_fps": 30.0,
            "canonical_tpose_rotations": True,
            "shard_size": int(args.shard_size),
            "failed_count": len(failures),
            "failures_sample": failures[:15],
        },
    )
    index_path = index.to_json(lib_dir / "library_index.json")
    index_gz_path = index.to_json_gz(lib_dir / "library_index.json.gz")
    index_sha = _sha256_file(index_path)
    index_gz_sha = _sha256_file(index_gz_path)
    stats = index.stats()
    sys.stdout.write((" ".join(["\n[INDEX STATS]", str(json.dumps(stats, indent=2))])) + "\n")
    sys.stdout.flush()

    active_sources: dict[str, dict[str, str]] = {}
    present_src = set(stats["by_source"].keys())
    for k, meta in ALL_SOURCE_META.items():
        if k in present_src or any(ps.startswith(k) for ps in present_src):
            active_sources[k] = meta

    ref_payload = {
        "schema_version": "2.0",
        "library_name": "Synapse Optical Mocap Library v1",
        "remote_uri": args.remote_uri.rstrip("/"),
        "index_relpath": "library_index.json",
        "index_sha256": index_sha,
        "index_gz_relpath": "library_index.json.gz",
        "index_gz_sha256": index_gz_sha,
        "stats": stats,
        "sources": active_sources,
    }
    ref_dst = args.ref_output or (lib_dir / "gdrive_mocap_library_ref.json")
    ref_dst.parent.mkdir(parents=True, exist_ok=True)
    ref_dst.write_text(json.dumps(ref_payload, indent=2) + "\n", encoding="utf-8")
    # Also write inside lib_dir so remote stays in sync
    if ref_dst.resolve() != (lib_dir / "gdrive_mocap_library_ref.json").resolve():
        (lib_dir / "gdrive_mocap_library_ref.json").write_text(
            json.dumps(ref_payload, indent=2) + "\n", encoding="utf-8"
        )

    if not args.skip_upload:
        sys.stdout.write(
            (f"\n[UPLOAD] Syncing {lib_dir} -> {args.remote_uri} via rclone...") + "\n"
        )
        sys.stdout.flush()
        cmd = ["rclone"]
        if args.rclone_config:
            cmd.extend(["--config", args.rclone_config])
        cmd.extend(
            [
                "copy",
                "--transfers",
                "16",
                "--checkers",
                "16",
                "--drive-chunk-size",
                "64M",
                "--stats",
                "15s",
                str(lib_dir),
                args.remote_uri.rstrip("/"),
            ]
        )
        subprocess.run(cmd, check=True)  # noqa: S603
        sys.stdout.write((f"[UPLOAD DONE] Library live at {args.remote_uri}") + "\n")
        sys.stdout.flush()

    return 0
