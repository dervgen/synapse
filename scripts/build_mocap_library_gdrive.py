#!/usr/bin/env python3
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
import hashlib
import importlib
import io
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.recon.bvh_loader import (
    canonicalize_smpl22_rotations_from_positions,
    load_bvh_as_kinematics,
)
from synapse.recon.mocap_library import (
    DEFAULT_GDRIVE_MOCAP_LIBRARY_URI,
    MocapLibraryEntry,
    MocapLibraryIndex,
    save_multi_person_npz,
)
from synapse.recon.motion_extract import (
    SMPL22_JOINT_NAMES,
    SMPL22_PARENTS,
    SMPL22_REST_LOCAL_POSITIONS_M,
)
from synapse.recon.retargeting import RetargetProfileName
from synapse.recon.types import MocapKinematics

BANDAI_REPO_URL = (
    "https://github.com/BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset.git"
)
LAFAN1_ZIP_URL = (
    "https://media.githubusercontent.com/media/ubisoft/ubisoft-laforge-animation-dataset/"
    "master/lafan1/lafan1.zip"
)
SFU_INDEX_URL = "https://mocap.cs.sfu.ca/nusmocap.html"
SFU_BASE_URL = "https://mocap.cs.sfu.ca/nusmocap/"
CMU_REPO_URL = "https://github.com/una-dinosauria/cmu-mocap.git"
AISTPP_MOTIONS_URL = (
    "https://github.com/google/aistplusplus_dataset/releases/download/v1.0/motions.zip"
)
STYLE100_TAR_URL = (
    "https://huggingface.co/datasets/WenjiaWang/100style_smplx/resolve/main/100style_smplx.tar"
)
MOTIONX_BASE_URL = (
    "https://huggingface.co/datasets/YuhongZhang/Motion-Xplusplus/resolve/main/"
    "motion/motion_generation/smplx322"
)
INTERHUMAN_MOTIONS_URL = (
    "https://huggingface.co/datasets/Hang19/Interhuman/resolve/main/motions.zip"
)
INTERHUMAN_ANNOTS_URL = "https://huggingface.co/datasets/Hang19/Interhuman/resolve/main/annots.zip"
INTERX_ZIP_URL = "https://huggingface.co/datasets/Hang19/interx/resolve/main/interx.zip"
INTERX_TRAIN_H5_URL = "https://huggingface.co/datasets/Hang19/interx/resolve/main/train.h5"

USER_AGENT = "synapse-mocap-library/2.0"

# Rotation matrix mapping Z-up right-handed (x, y, z) -> Y-up right-handed (x, z, -y) (det = +1).
R_ZUP_TO_YUP = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

AISTPP_GENRE_MAP = {
    "gbr": ("dance", "break"),
    "gpo": ("dance", "pop"),
    "glo": ("dance", "lock"),
    "gmh": ("dance", "middle_hiphop"),
    "glh": ("dance", "la_hiphop"),
    "gho": ("dance", "house"),
    "gwa": ("dance", "waack"),
    "gkr": ("dance", "krump"),
    "gjs": ("dance", "street_jazz"),
    "gjb": ("dance", "ballet_jazz"),
}

ALL_SOURCE_META: dict[str, dict[str, str]] = {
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
    "cmu": {
        "repo": "https://github.com/una-dinosauria/cmu-mocap",
        "license": "CMU-Mocap-Open",
    },
    "aistpp": {
        "repo": "https://github.com/google/aistplusplus_dataset",
        "license": "CC-BY-4.0",
    },
    "style100": {
        "repo": "https://huggingface.co/datasets/WenjiaWang/100style_smplx",
        "license": "CC-BY-4.0",
    },
    "motionx": {
        "repo": "https://huggingface.co/datasets/YuhongZhang/Motion-Xplusplus",
        "license": "CC-BY-NC-SA-4.0",
    },
    "interhuman": {
        "repo": "https://huggingface.co/datasets/Hang19/Interhuman",
        "license": "InterHuman-Research",
    },
    "interx": {
        "repo": "https://huggingface.co/datasets/Hang19/interx",
        "license": "InterX-Research",
    },
    "beat2": {
        "repo": "https://huggingface.co/datasets/haiyangliu0/BEAT2",
        "license": "BEAT2-Research",
    },
    "amass": {
        "repo": "https://huggingface.co/datasets/realdream-ai/AMASS",
        "license": "AMASS-Academic",
    },
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dst: Path, *, min_bytes: int = 1024, timeout: int = 300) -> Path:
    if dst.is_file() and dst.stat().st_size >= min_bytes:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as fh:  # noqa: S310
        shutil.copyfileobj(resp, fh, length=1 << 20)
    os.replace(tmp, dst)
    return dst


def _safe_clip_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_")
    return cleaned[:160] or "clip"


def _classify_clip(
    source: str,
    stem: str,
    *,
    caption: str = "",
) -> tuple[str, str, RetargetProfileName, tuple[str, ...]]:
    """Infer ``(category, style, retarget_profile, tags)`` from source, stem & caption."""
    low = f"{stem} {caption}".lower()
    tags: set[str] = {source, "mocap"}

    style = "normal"
    if source in ("bandai_1", "bandai_2"):
        parts = stem.split("_")
        if len(parts) >= 3:
            style = parts[2].lower()
            tags.add(style)
    elif source == "style100":
        parts = stem.split("_")
        if parts:
            style = parts[0].lower()
            tags.add(style)
    elif source == "aistpp":
        prefix = stem.split("_")[0].lower()
        if prefix in AISTPP_GENRE_MAP:
            style = AISTPP_GENRE_MAP[prefix][1]
            tags.add(style)

    if any(k in low for k in ("punch", "boxing", "fight", "spar", "uppercut", "jab")):
        cat = "boxing"
        prof: RetargetProfileName = "boxing"
    elif any(
        k in low
        for k in (
            "wushu",
            "kungfu",
            "kung fu",
            "martial",
            "karate",
            "kick",
            "kendo",
            "slash",
            "kirikaeshi",
            "sword",
            "fencing",
        )
    ):
        cat = "martial_arts"
        prof = "martial_arts"
    elif any(
        k in low
        for k in (
            "cartwheel",
            "vault",
            "parkour",
            "roll",
            "bridge",
            "backflip",
            "somersault",
            "jump",
        )
    ):
        cat = "acrobatics"
        prof = "martial_arts"
    elif any(
        k in low
        for k in ("taichi", "tai chi", "tai_chi", "taiji", "yoga", "balance", "chinese", "tiptoe")
    ):
        cat = "taichi"
        prof = "taichi"
    elif (
        any(
            k in low
            for k in (
                "dance",
                "chacha",
                "salsa",
                "ballet",
                "waltz",
                "hiphop",
                "breakdance",
                "moonwalk",
                "catwalk",
                "krump",
                "waack",
            )
        )
        or source == "aistpp"
    ):
        cat = "dance"
        prof = "standard"
    elif any(
        k in low
        for k in ("dash", "sprint", "run", "jog", "trot", "walk", "skip", "crawl", "obst", "march")
    ):
        cat = "locomotion"
        prof = "standard"
    elif source in ("interhuman", "interx"):
        cat = "interaction"
        prof = "standard"
    elif source.startswith("beat2"):
        cat = "speech_gesture"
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
        "kungfu",
        "kendo",
        "taichi",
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
        "hug",
        "handshake",
        "push",
        "pass",
        "clap",
    ):
        if kw in low:
            tags.add(kw)
    return cat, style, prof, tuple(sorted(tags))


class _Smpl22FastFK:
    """Sub-micron accurate, zero-chumpy 22-joint PyTorch/NumPy SMPL-X forward kinematics solver."""

    def __init__(self, smplx_npz_path: Path) -> None:
        raw = np.load(str(smplx_npz_path), allow_pickle=True)
        j_reg = np.asarray(raw["J_regressor"][:22], dtype=np.float64)
        v_tmpl = np.asarray(raw["v_template"], dtype=np.float64)
        parents = np.asarray(raw["kintree_table"][0, :22], dtype=np.int64)
        parents[0] = -1
        j0 = j_reg @ v_tmpl
        offsets = np.zeros_like(j0)
        offsets[0] = j0[0]
        for i in range(1, 22):
            offsets[i] = j0[i] - j0[parents[i]]
        self.parents = parents
        self.offsets_np = offsets.astype(np.float32)

        self._torch: Any = None
        self._device = "cpu"
        try:
            torch_mod = importlib.import_module("torch")

            self._torch = torch_mod
            self._device = "cuda" if torch_mod.cuda.is_available() else "cpu"
            self._offsets_t = torch_mod.tensor(self.offsets_np, device=self._device)
        except Exception:
            self._torch = None

    def eval_joints(
        self,
        root_aa: np.ndarray,
        body_aa: np.ndarray,
        transl: np.ndarray,
    ) -> np.ndarray:
        """Compute ``(T, 22, 3)`` joint positions directly from axis-angle root + 21 body joints."""
        n = int(root_aa.shape[0])
        if self._torch is not None:
            torch = self._torch
            with torch.no_grad():
                r_t = torch.tensor(
                    np.asarray(root_aa, dtype=np.float32).reshape(n, 1, 3), device=self._device
                )
                b_t = torch.tensor(
                    np.asarray(body_aa, dtype=np.float32).reshape(n, 21, 3), device=self._device
                )
                tr_t = torch.tensor(
                    np.asarray(transl, dtype=np.float32).reshape(n, 3), device=self._device
                )
                pose_aa = torch.cat([r_t, b_t], dim=1)  # (N, 22, 3)
                theta = torch.linalg.norm(pose_aa, dim=-1, keepdim=True)
                small = theta < 1e-6
                default_axis = torch.tensor(
                    [1.0, 0.0, 0.0], device=self._device, dtype=torch.float32
                )
                axis = torch.where(small, default_axis, pose_aa / theta.clamp(min=1e-8))
                x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
                zero = torch.zeros_like(x)
                k_mat = torch.stack(
                    [
                        torch.stack([zero, -z, y], dim=-1),
                        torch.stack([z, zero, -x], dim=-1),
                        torch.stack([-y, x, zero], dim=-1),
                    ],
                    dim=-2,
                )
                eye = torch.eye(3, device=self._device, dtype=torch.float32).expand(k_mat.shape)
                r_mats = (
                    eye
                    + torch.sin(theta)[..., None] * k_mat
                    + (1.0 - torch.cos(theta)[..., None]) * (k_mat @ k_mat)
                )

                positions: list[Any] = [None] * 22
                rot_mats: list[Any] = [None] * 22
                positions[0] = self._offsets_t[0].unsqueeze(0).expand(n, 3) + tr_t
                rot_mats[0] = r_mats[:, 0]
                for i in range(1, 22):
                    p = int(self.parents[i])
                    rot_mats[i] = rot_mats[p] @ r_mats[:, i]
                    positions[i] = positions[p] + (
                        rot_mats[p] @ self._offsets_t[i].view(3, 1)
                    ).squeeze(-1)
                return np.asarray(torch.stack(positions, dim=1).cpu().numpy(), dtype=np.float32)

        # Pure NumPy fallback (CPU)
        scipy_rot = importlib.import_module("scipy.spatial.transform")

        pose = np.concatenate(
            [root_aa.reshape(n, 1, 3), body_aa.reshape(n, 21, 3)], axis=1
        ).reshape(-1, 3)
        r_mats = scipy_rot.Rotation.from_rotvec(pose).as_matrix().reshape(n, 22, 3, 3)
        positions_np = np.zeros((n, 22, 3), dtype=np.float32)
        rot_np = np.zeros((n, 22, 3, 3), dtype=np.float32)
        positions_np[:, 0, :] = self.offsets_np[0][None, :] + transl.reshape(n, 3)
        rot_np[:, 0] = r_mats[:, 0]
        for i in range(1, 22):
            p = int(self.parents[i])
            rot_np[:, i] = rot_np[:, p] @ r_mats[:, i]
            positions_np[:, i] = positions_np[:, p] + np.einsum(
                "nij,j->ni", rot_np[:, p], self.offsets_np[i]
            )
        return positions_np


def _resample_indices(
    total_frames: int, src_fps: float, target_fps: float, max_frames: int
) -> np.ndarray:
    if total_frames <= 0:
        return np.zeros((0,), dtype=np.int64)
    if src_fps <= 1.0:
        src_fps = target_fps
    step = src_fps / target_fps
    if abs(step - 1.0) < 0.05:
        idx = np.arange(0, total_frames, dtype=np.int64)
    else:
        idx = np.unique(np.round(np.arange(0.0, total_frames - 0.5, step)).astype(np.int64))
        idx = idx[idx < total_frames]
    if max_frames > 0 and idx.shape[0] > max_frames:
        idx = idx[:max_frames]
    return idx


def _kinematics_from_yup_positions(pos_22: np.ndarray, *, fps: float = 30.0) -> MocapKinematics:
    """Convert already-Y-up, floor-aligned ``(T, 22, 3)`` positions into ``MocapKinematics``."""

    pos = np.asarray(pos_22, dtype=np.float32)
    t_len = int(pos.shape[0])
    rots = canonicalize_smpl22_rotations_from_positions(pos.astype(np.float64)).astype(np.float32)

    # Estimate foot ground contacts from ankle speed & height
    contacts = np.zeros((t_len, 2), dtype=np.float32)
    if t_len >= 2:
        for c_idx, j_idx in enumerate((10, 11)):
            spd = np.zeros((t_len,), dtype=np.float32)
            spd[1:] = np.linalg.norm(pos[1:, j_idx, :] - pos[:-1, j_idx, :], axis=-1) * float(fps)
            spd[0] = spd[1]
            y_floor = float(np.percentile(pos[:, j_idx, 1], 5.0))
            contacts[:, c_idx] = ((spd < 0.25) & (pos[:, j_idx, 1] < y_floor + 0.14)).astype(
                np.float32
            )

    # Rest bone lengths projected along canonical T-pose rest vectors
    rest_local = np.asarray(SMPL22_REST_LOCAL_POSITIONS_M, dtype=np.float32).copy()
    for j in range(1, 22):
        p = int(SMPL22_PARENTS[j])
        bone_len = float(np.median(np.linalg.norm(pos[:, j, :] - pos[:, p, :], axis=-1)))
        ref_norm = float(np.linalg.norm(rest_local[j]))
        if ref_norm > 1e-6 and bone_len > 1e-4:
            rest_local[j] = rest_local[j] * (bone_len / ref_norm)

    return MocapKinematics(
        frame_count=t_len,
        joint_names=list(SMPL22_JOINT_NAMES),
        joint_positions=pos,
        foot_contacts=contacts,
        joint_rotations_xyzw=rots,
        root_translations=pos[:, 0, :].copy(),
        parent_indices=list(SMPL22_PARENTS),
        rest_local_positions=rest_local,
        fps=float(fps),
        skeleton_convention="smpl22",
    )


def _apply_up_axis_and_floor(
    pos_list: list[np.ndarray],
    *,
    up_axis: str,
) -> list[np.ndarray]:
    """Rotate Z-up -> Y-up if needed, then shift shared world ground percentile Y=0."""
    out = []
    for p in pos_list:
        arr = np.asarray(p, dtype=np.float64)
        if up_axis == "z":
            arr = arr @ R_ZUP_TO_YUP.T
        elif up_axis == "auto":
            diff = np.median(arr[:, 15, :] - 0.5 * (arr[:, 10, :] + arr[:, 11, :]), axis=0)
            if abs(float(diff[2])) > abs(float(diff[1])) * 1.25 and float(diff[2]) > 0.3:
                arr = arr @ R_ZUP_TO_YUP.T
        out.append(arr)

    min_feet_y = np.min(
        np.concatenate([np.minimum(a[:, 10:11, 1], a[:, 11:12, 1]) for a in out], axis=1),
        axis=1,
    )
    floor_y = float(np.percentile(min_feet_y, 5.0))
    return [(a - np.array([0.0, floor_y, 0.0], dtype=np.float64)).astype(np.float32) for a in out]


def _finalize_positions_job(job: dict[str, Any]) -> dict[str, Any]:
    """CPU worker job: validate upright kinematics, compute canonical rotations, save `.npz`."""
    clip_id = str(job["clip_id"])
    source = str(job["source"])
    license_str = str(job["license"])
    npz_path = Path(job["npz_path"])
    npz_rel = str(job["smpl22_npz_relpath"])
    caption = str(job.get("caption", ""))
    stem = str(job.get("stem", clip_id))
    fps = float(job.get("fps", 30.0))
    up_axis = str(job.get("up_axis", "y"))
    source_format = str(job.get("source_format", "smpl_npz"))
    extra_tags: tuple[str, ...] = tuple(str(t) for t in job.get("extra_tags", ()))
    raw_positions: list[np.ndarray] = job["positions_list"]

    try:
        for arr in raw_positions:
            if (
                arr.ndim != 3
                or arr.shape[0] < 10
                or arr.shape[1] != 22
                or not bool(np.all(np.isfinite(arr)))
            ):
                return {
                    "ok": False,
                    "clip_id": clip_id,
                    "error": f"bad shape/non-finite {arr.shape}",
                }

        aligned = _apply_up_axis_and_floor(raw_positions, up_axis=up_axis)
        heights: list[float] = []
        pelvis_ys: list[float] = []
        wrist_vels: list[float] = []
        ankle_vels: list[float] = []
        kins = []
        for pos in aligned:
            h_span = float(np.median(pos[:, 15, 1] - np.minimum(pos[:, 10, 1], pos[:, 11, 1])))
            if not (0.35 <= h_span <= 2.45):
                return {
                    "ok": False,
                    "clip_id": clip_id,
                    "error": f"bad standing span {h_span:.3f}m",
                }
            heights.append(h_span)
            pelvis_ys.append(float(np.median(pos[:, 0, 1])))
            wrist_vels.append(
                float(np.max(np.linalg.norm(np.diff(pos[:, [20, 21], :], axis=0), axis=-1) * fps))
            )
            ankle_vels.append(
                float(np.max(np.linalg.norm(np.diff(pos[:, [7, 8], :], axis=0), axis=-1) * fps))
            )
            kins.append(_kinematics_from_yup_positions(pos, fps=fps))

        npz_path.parent.mkdir(parents=True, exist_ok=True)
        if len(kins) == 1:
            kins[0].to_npz(npz_path)
        else:
            save_multi_person_npz(npz_path, kins, caption=caption)

        cat, style, prof, tags = _classify_clip(source, stem, caption=caption)
        if extra_tags:
            tags = tuple(sorted(set(tags) | set(extra_tags)))
        entry = MocapLibraryEntry(
            clip_id=clip_id,
            source=source,
            category=cat,
            style=style,
            retarget_profile=prof,
            license=license_str,
            raw_bvh_relpath="",
            smpl22_npz_relpath=npz_rel,
            smpl22_npz_sha256=_sha256_file(npz_path),
            frame_count=int(kins[0].frame_count),
            fps=float(fps),
            duration_s=float(kins[0].frame_count) / max(float(fps), 1.0),
            head_foot_height_m=float(np.mean(heights)),
            pelvis_median_y_m=float(np.mean(pelvis_ys)),
            peak_wrist_speed_mps=float(np.max(wrist_vels)),
            peak_ankle_speed_mps=float(np.max(ankle_vels)),
            tags=tags,
            person_count=len(kins),
            shard_relpath="",
            caption=caption,
            source_format=source_format,
        )
        return {"ok": True, "entry": entry.to_dict()}
    except Exception as exc:
        return {"ok": False, "clip_id": clip_id, "error": str(exc)}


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
                    print(
                        f"  progress: {done}/{len(jobs)} (ok={len(entries) + len(chunk_entries)}, failed={len(failures)})",
                        flush=True,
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
        print(f"[STAGE] Cloning {BANDAI_REPO_URL} (depth=1)...", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", BANDAI_REPO_URL, str(repo_dir)], check=True)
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
            with urllib.request.urlopen(req, timeout=35) as resp:  # noqa: S310
                dst.write_bytes(resp.read())
            return dst
        except Exception:
            continue
    return None


def _stage_sfu(lib_dir: Path, max_frames: int) -> list[dict[str, Any]]:
    print(f"[STAGE] Indexing {SFU_INDEX_URL}...", flush=True)
    req = urllib.request.Request(SFU_INDEX_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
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
        print(f"[STAGE cmu] Cloning {CMU_REPO_URL} (depth=1)...", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", CMU_REPO_URL, str(repo_dir)], check=True)

    captions: dict[str, str] = {}
    idx_txt = repo_dir / "cmu-mocap-index-text.txt"
    if idx_txt.is_file():
        for line in idx_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = re.match(r"^\s*(\d+_\d+)\s+(.+)$", line)
            if m:
                captions[m.group(1)] = m.group(2).strip()

    bvhs = sorted(repo_dir.glob("data/**/*.bvh"))
    print(f"[STAGE cmu] Found {len(bvhs)} BVH files ({len(captions)} captions)", flush=True)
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
        pkls = sorted(
            n for n in zf.namelist() if n.endswith(".pkl") and not n.startswith("__MACOSX")
        )
        print(f"[STAGE aistpp] FK evaluating {len(pkls)} dance sequences...", flush=True)
        for mem in pkls:
            d = pickle.loads(zf.read(mem))  # noqa: S301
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
        print(
            f"[STAGE style100] FK evaluating {len(members)} stylized locomotion clips...",
            flush=True,
        )
        for m in members:
            fh = tf.extractfile(m)
            if fh is None:
                continue
            with np.load(io.BytesIO(fh.read()), allow_pickle=True) as d:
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
        print(f"[STAGE {src_name}] FK evaluating {len(npys)} SMPLX-322 clips...", flush=True)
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
        print(
            f"[STAGE interhuman] FK evaluating {len(pkls)} 2-person pairs ({len(captions)} captions)...",
            flush=True,
        )
        for mem in pkls:
            d = pickle.loads(zm.read(mem))  # noqa: S301
            fps_raw = float(d.get("mocap_framerate", 30.0))
            p1, p2 = d["person1"], d["person2"]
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
            print(
                f"[STAGE interx/{split}] FK evaluating {len(keys)} 2-person SMPL-X clips...",
                flush=True,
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
    print("[STAGE beat2] Downloading 4-language smplxflame_30 via huggingface_hub...", flush=True)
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
    print(f"[STAGE beat2] FK evaluating {len(npzs)} gesture clips...", flush=True)
    jobs: list[dict[str, Any]] = []
    for p in npzs:
        with np.load(str(p), allow_pickle=True) as d:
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
        print(f"[STAGE amass/{sub}] Downloading raw/{sub}/**.npz...", flush=True)
        hf_hub.snapshot_download(
            repo_id="realdream-ai/AMASS",
            repo_type="dataset",
            allow_patterns=[f"raw/{sub}/**/*.npz"],
            local_dir=str(work_dir / "amass_dl"),
            max_workers=12,
        )
        npzs = sorted((work_dir / "amass_dl" / "raw" / sub).rglob("*.npz"))
        print(f"[STAGE amass/{sub}] FK evaluating {len(npzs)} sequences...", flush=True)
        src_name = f"amass_{sub.lower()}"
        jobs: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for p in npzs:
            try:
                with np.load(str(p), allow_pickle=True) as d:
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
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and target.is_file():
            return MocapLibraryIndex.from_json(target)
    return None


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
            print(
                f"[MERGE] Loaded {len(merged_by_id)} existing clips from remote index.", flush=True
            )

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
        print(f"[CONVERT legacy BVH] Converting {len(legacy_bvh_tasks)} clips...", flush=True)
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
    print("\n[INDEX STATS]", json.dumps(stats, indent=2), flush=True)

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
