#!/usr/bin/env python3
"""Build & upload the large-scale (796-clip) Google Drive Optical Mocap Library.

Ingests ALL open-access optical motion capture BVH sequences from:
  - Bandai Namco Research Motion Dataset-1 (175 BVH, 30fps, CC BY-NC-ND 4.0)
  - Bandai Namco Research Motion Dataset-2 (500 BVH, 30fps, CC BY-NC-ND 4.0)
  - SFU Motion Capture Database (44 BVH, 120fps -> 30fps, SFU Academic)
  - Ubisoft LAFAN1 (77 long BVH sequences, 30fps, CC BY-NC-ND 4.0)

Converts every clip in parallel into canonical, retarget-ready Y-up metric SMPL-22
``MocapKinematics`` (``.npz``) with T-pose-relative local rotations, builds a unified
searchable ``library_index.json`` + lightweight Git pointer ``gdrive_mocap_library_ref.json``,
and uploads the complete library directly to ``gdrive:dervgen/data/datasets/mocap_library_v1/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.recon.bvh_loader import load_bvh_as_kinematics
from synapse.recon.mocap_library import (
    DEFAULT_GDRIVE_MOCAP_LIBRARY_URI,
    MocapLibraryEntry,
    MocapLibraryIndex,
)
from synapse.recon.retargeting import RetargetProfileName

BANDAI_REPO_URL = (
    "https://github.com/BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset.git"
)
LAFAN1_ZIP_URL = (
    "https://media.githubusercontent.com/media/ubisoft/ubisoft-laforge-animation-dataset/"
    "master/lafan1/lafan1.zip"
)
SFU_INDEX_URL = "https://mocap.cs.sfu.ca/nusmocap.html"
SFU_BASE_URL = "https://mocap.cs.sfu.ca/nusmocap/"
USER_AGENT = "synapse-mocap-library/1.0"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _classify_clip(source: str, stem: str) -> tuple[str, str, RetargetProfileName, tuple[str, ...]]:
    """Infer ``(category, style, retarget_profile, tags)`` from source & canonical filename."""
    low = stem.lower()
    tags: set[str] = {source, "optical_mocap"}

    # Extract Bandai Namco style token when present (e.g. dataset-1_walk_angry_001)
    style = "normal"
    if source in ("bandai_1", "bandai_2"):
        parts = stem.split("_")
        if len(parts) >= 3:
            style = parts[2].lower()
            tags.add(style)

    if any(k in low for k in ("punch", "boxing", "fight")):
        cat = "boxing"
        prof: RetargetProfileName = "boxing"
    elif any(k in low for k in ("wushu", "kick", "kendo", "slash", "kirikaeshi", "sword")):
        cat = "martial_arts"
        prof = "martial_arts"
    elif any(k in low for k in ("cartwheel", "vault", "parkour", "roll", "bridge", "fall", "jump")):
        cat = "acrobatics"
        prof = "martial_arts"
    elif any(k in low for k in ("taichi", "tai_chi", "yoga", "balance", "chinese", "tiptoe")):
        cat = "taichi"
        prof = "taichi"
    elif any(k in low for k in ("dance", "chacha", "xinjiang", "moonwalk", "catwalk")):
        cat = "dance"
        prof = "standard"
    elif any(
        k in low for k in ("dash", "sprint", "run", "jog", "trot", "walk", "skip", "crawl", "obst")
    ):
        cat = "locomotion"
        prof = "standard"
    else:
        cat = "expressive"
        prof = "standard"

    tags.add(cat)
    for kw in (
        "punch",
        "kick",
        "slash",
        "wushu",
        "kendo",
        "dance",
        "sprint",
        "run",
        "walk",
        "jump",
        "fight",
        "roll",
        "vault",
        "yoga",
        "balance",
    ):
        if kw in low:
            tags.add(kw)
    return cat, style, prof, tuple(sorted(tags))


def _convert_single_bvh_task(task: dict[str, Any]) -> dict[str, Any]:
    """Worker-pool function converting one raw ``.bvh`` into canonical SMPL-22 ``.npz``."""
    bvh_path = Path(task["bvh_path"])
    npz_path = Path(task["npz_path"])
    clip_id = str(task["clip_id"])
    source = str(task["source"])
    license_str = str(task["license"])
    raw_rel = str(task["raw_bvh_relpath"])
    npz_rel = str(task["smpl22_npz_relpath"])
    max_frames = int(task["max_frames"])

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
        if pos.shape[0] < 5 or pos.shape[1] != 22 or not bool(np.all(np.isfinite(pos))):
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
        if not (0.40 <= head_foot_h <= 2.40):
            return {
                "ok": False,
                "clip_id": clip_id,
                "error": f"bad standing span {head_foot_h:.3f}m",
            }

        npz_path.parent.mkdir(parents=True, exist_ok=True)
        kin.to_npz(npz_path)
        cat, style, prof, tags = _classify_clip(source, bvh_path.stem)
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
        )
        return {"ok": True, "entry": entry.to_dict()}
    except Exception as exc:
        return {"ok": False, "clip_id": clip_id, "error": str(exc)}


def _stage_bandai(
    work_dir: Path, lib_dir: Path, tasks: list[dict[str, Any]], max_frames: int
) -> None:
    repo_dir = work_dir / "bandai_repo"
    if not repo_dir.is_dir():
        print(f"[STAGE] Cloning {BANDAI_REPO_URL} (depth=1)...", flush=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", BANDAI_REPO_URL, str(repo_dir)],
            check=True,
        )
    for ds_key, sub_name in (
        ("bandai_1", "Bandai-Namco-Research-Motiondataset-1"),
        ("bandai_2", "Bandai-Namco-Research-Motiondataset-2"),
    ):
        src_data = repo_dir / "dataset" / sub_name / "data"
        if not src_data.is_dir():
            continue
        dst_raw = lib_dir / ds_key / "raw"
        dst_raw.mkdir(parents=True, exist_ok=True)
        bvhs = sorted(src_data.glob("*.bvh"))
        print(f"[STAGE] {ds_key}: {len(bvhs)} BVH files", flush=True)
        for src_bvh in bvhs:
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


def _download_one_sfu(fname: str, dst_raw: Path) -> Path | None:
    dst = dst_raw / fname
    if dst.is_file() and dst.stat().st_size > 1000:
        return dst
    url = f"{SFU_BASE_URL}{fname}"
    for _ in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310
            with urllib.request.urlopen(req, timeout=35) as resp:  # noqa: S310
                dst.write_bytes(resp.read())
            return dst
        except Exception:
            continue
    return None


def _stage_sfu(lib_dir: Path, tasks: list[dict[str, Any]], max_frames: int) -> None:
    print(f"[STAGE] Indexing {SFU_INDEX_URL}...", flush=True)
    req = urllib.request.Request(SFU_INDEX_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
        html = resp.read().decode("utf-8", errors="ignore")
    fnames = sorted({m.split("/")[-1] for m in re.findall(r"nusmocap/[\w.-]+\.bvh", html, re.I)})
    dst_raw = lib_dir / "sfu" / "raw"
    dst_raw.mkdir(parents=True, exist_ok=True)
    print(f"[STAGE] SFU: downloading {len(fnames)} optical BVH files...", flush=True)
    ok_paths: list[Path] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(_download_one_sfu, fn, dst_raw): fn for fn in fnames}
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                ok_paths.append(res)
    for dst_bvh in sorted(ok_paths):
        clip_id = f"sfu_{dst_bvh.stem}"
        tasks.append(
            {
                "clip_id": clip_id,
                "source": "sfu",
                "license": "SFU-Academic",
                "bvh_path": str(dst_bvh),
                "npz_path": str(lib_dir / "sfu" / "smpl22" / f"{clip_id}.npz"),
                "raw_bvh_relpath": f"sfu/raw/{dst_bvh.name}",
                "smpl22_npz_relpath": f"sfu/smpl22/{clip_id}.npz",
                "max_frames": max_frames,
            }
        )


def _stage_lafan1(
    work_dir: Path, lib_dir: Path, tasks: list[dict[str, Any]], max_frames: int
) -> None:
    zip_path = work_dir / "lafan1.zip"
    if not zip_path.is_file() or zip_path.stat().st_size < 100_000_000:
        print(f"[STAGE] Downloading LAFAN1 archive ({LAFAN1_ZIP_URL})...", flush=True)
        req = urllib.request.Request(LAFAN1_ZIP_URL, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=180) as resp, zip_path.open("wb") as fh:  # noqa: S310
            shutil.copyfileobj(resp, fh, length=1 << 20)
    dst_raw = lib_dir / "lafan1" / "raw"
    dst_raw.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = sorted(m for m in zf.namelist() if m.lower().endswith(".bvh"))
        print(f"[STAGE] LAFAN1: extracting {len(members)} long BVH sequences...", flush=True)
        for mem in members:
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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build & upload the complete 796-clip Google Drive Optical Mocap Library."
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/tmp/mocap_library_build"),  # noqa: S108
        help="Temporary staging workspace.",
    )
    parser.add_argument(
        "--remote-uri",
        default=DEFAULT_GDRIVE_MOCAP_LIBRARY_URI,
        help="Destination Google Drive rclone URI.",
    )
    parser.add_argument(
        "--sources",
        default="bandai,sfu,lafan1",
        help="Comma-separated sources to include: bandai, sfu, lafan1",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=1800,
        help="Max 30fps frames per clip (default 1800 = 60s).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(2, min(os.cpu_count() or 4, 8)),
        help="Parallel conversion worker processes.",
    )
    parser.add_argument("--rclone-config", default="", help="Path to rclone.conf")
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Skip rclone upload (local build only).",
    )
    parser.add_argument(
        "--ref-output",
        type=Path,
        default=None,
        help="Optional path to write lightweight gdrive_mocap_library_ref.json pointer.",
    )
    args = parser.parse_args()

    work_dir = args.work_dir
    lib_dir = work_dir / "mocap_library_v1"
    work_dir.mkdir(parents=True, exist_ok=True)
    lib_dir.mkdir(parents=True, exist_ok=True)

    enabled = {s.strip().lower() for s in args.sources.split(",") if s.strip()}
    tasks: list[dict[str, Any]] = []
    if "bandai" in enabled:
        _stage_bandai(work_dir, lib_dir, tasks, args.max_frames)
    if "sfu" in enabled:
        _stage_sfu(lib_dir, tasks, args.max_frames)
    if "lafan1" in enabled:
        _stage_lafan1(work_dir, lib_dir, tasks, args.max_frames)

    print(
        f"\n[CONVERT] Converting {len(tasks)} optical BVH clips using {args.workers} workers...",
        flush=True,
    )
    entries: list[MocapLibraryEntry] = []
    failures: list[dict[str, str]] = []
    done_n = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_convert_single_bvh_task, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            done_n += 1
            if res.get("ok"):
                entries.append(MocapLibraryEntry.from_dict(res["entry"]))
            else:
                failures.append(
                    {"clip_id": str(res.get("clip_id")), "error": str(res.get("error"))}
                )
            if done_n % 100 == 0 or done_n == len(tasks):
                print(
                    f"  progress: {done_n}/{len(tasks)} (ok={len(entries)}, failed={len(failures)})",
                    flush=True,
                )

    entries.sort(key=lambda e: e.clip_id)
    index = MocapLibraryIndex(
        schema_version="1.0",
        remote_uri=args.remote_uri.rstrip("/"),
        clips=entries,
        metadata={
            "max_frames_per_clip": int(args.max_frames),
            "target_fps": 30.0,
            "canonical_tpose_rotations": True,
            "failed_count": len(failures),
            "failures_sample": failures[:15],
        },
    )
    index_path = index.to_json(lib_dir / "library_index.json")
    index_sha = _sha256_file(index_path)
    stats = index.stats()
    print("\n[INDEX STATS]", json.dumps(stats, indent=2), flush=True)

    ref_payload = {
        "schema_version": "1.0",
        "library_name": "Synapse Optical Mocap Library v1",
        "remote_uri": args.remote_uri.rstrip("/"),
        "index_relpath": "library_index.json",
        "index_sha256": index_sha,
        "stats": stats,
        "sources": {
            "bandai_1": {
                "repo": "https://github.com/BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset",
                "license": "CC-BY-NC-ND-4.0",
            },
            "bandai_2": {
                "repo": "https://github.com/BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset",
                "license": "CC-BY-NC-ND-4.0",
            },
            "sfu": {
                "repo": "https://mocap.cs.sfu.ca/",
                "license": "SFU-Academic",
            },
            "lafan1": {
                "repo": "https://github.com/ubisoft/ubisoft-laforge-animation-dataset",
                "license": "CC-BY-NC-ND-4.0",
            },
        },
    }
    ref_dst = args.ref_output or (lib_dir / "gdrive_mocap_library_ref.json")
    ref_dst.parent.mkdir(parents=True, exist_ok=True)
    ref_dst.write_text(json.dumps(ref_payload, indent=2) + "\n", encoding="utf-8")

    if not args.skip_upload:
        print(f"\n[UPLOAD] Syncing {lib_dir} -> {args.remote_uri} via rclone...", flush=True)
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
        subprocess.run(cmd, check=True)
        print(f"[UPLOAD DONE] Library live at {args.remote_uri}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
