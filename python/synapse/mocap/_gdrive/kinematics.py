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

import hashlib
import importlib
import os
import re
import shutil
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from synapse.bridge.http_security import safe_urlopen
from synapse.mocap.bvh_loader import (
    canonicalize_smpl22_rotations_from_positions,
)
from synapse.mocap.mocap_library import (
    MocapLibraryEntry,
    save_multi_person_npz,
)
from synapse.mocap.motion_extract import (
    SMPL22_JOINT_NAMES,
    SMPL22_PARENTS,
    SMPL22_REST_LOCAL_POSITIONS_M,
)
from synapse.mocap.retargeting import RetargetProfileName
from synapse.mocap.types import MocapKinematics

REPO_ROOT = Path(__file__).resolve().parents[4]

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


def __getattr__(name: str) -> Any:
    if name == "R_ZUP_TO_YUP":
        from synapse.render_core.coord_bridge import get_blender_zup_to_canonical_basis

        return get_blender_zup_to_canonical_basis()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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
    with safe_urlopen(req, timeout=timeout) as resp, tmp.open("wb") as fh:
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
        raw = np.load(str(smplx_npz_path), allow_pickle=False)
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
    """Rotate Z-up -> Y-up via ``coord_bridge`` if needed, then shift shared ground Y=0."""
    from synapse.render_core.coord_bridge import blender_zup_to_canonical

    out = []
    for p in pos_list:
        arr = np.asarray(p, dtype=np.float64)
        if up_axis == "z":
            arr = blender_zup_to_canonical(arr)
        elif up_axis == "auto":
            diff = np.median(arr[:, 15, :] - 0.5 * (arr[:, 10, :] + arr[:, 11, :]), axis=0)
            if abs(float(diff[2])) > abs(float(diff[1])) * 1.25 and float(diff[2]) > 0.3:
                arr = blender_zup_to_canonical(arr)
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
