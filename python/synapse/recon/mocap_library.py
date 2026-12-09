"""Google Drive-backed Large-Scale Optical Mocap Library Client & Searchable Index.

Keeps Git completely free of binary motion assets while giving Synapse, MotionBench-v1,
and Colab GPU experiments transparent, SHA256-verified on-demand access to hundreds of
real optical mocap sequences stored under ``gdrive:dervgen/data/datasets/mocap_library_v1/``.

Usage::

    from synapse.recon.mocap_library import MocapLibraryClient

    lib = MocapLibraryClient()  # defaults to gdrive:dervgen/data/datasets/mocap_library_v1
    kicks = lib.search(category="martial_arts", min_ankle_speed=5.0)
    kin = lib.load_clip(kicks[0].clip_id, max_frames=90, peak_window=True)
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import subprocess
import tempfile
import zipfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from synapse.errors import AssetNotFoundError
from synapse.recon.retargeting import RetargetProfileName
from synapse.recon.types import CameraExtrinsics, CameraTrajectory, MocapKinematics

if TYPE_CHECKING:
    from synapse.recon.multi_person import MultiPersonMotionResult

DEFAULT_GDRIVE_MOCAP_LIBRARY_URI = "gdrive:dervgen/data/datasets/mocap_library_v1"
DEFAULT_LOCAL_CACHE_DIR = Path.home() / ".cache" / "synapse" / "mocap_library_v1"

# Default curated 40-clip stratified benchmark quotas across all 11 dataset families (1P + 2P)
DEFAULT_EVAL_SUBSET_QUOTAS_V1: dict[str, int] = {
    "motionx": 7,  # KungFu, HuMMaN, Perform, HAA500, Animation, Music, IDEA400
    "amass": 6,  # Multi-dataset MoSh++ optical ground truth (ACCAD, KIT, GRAB, BMLmovi, etc.)
    "interhuman": 4,  # 2-person interactive SMPL ground truth + captions
    "interx": 4,  # 2-person interactive SMPL-X ground truth + captions
    "cmu": 4,  # Classic optical BVH + human descriptions
    "style100": 4,  # 100STYLE stylized locomotion
    "aistpp": 3,  # Complex street dance choreography (60->30fps)
    "beat2": 3,  # Conversational expressive gestures (multi-language)
    "bandai": 2,  # Bandai Namco expressive combat / locomotion
    "sfu": 2,  # SFU Wushu / Yoga / Parkour
    "lafan1": 1,  # LAFAN1 long parkour / obstacle sequences
}


COMMERCIAL_MOCAP_LICENSES: frozenset[str] = frozenset(
    {
        "cc-by-4.0",
        "cc0-1.0",
        "apache-2.0",
        "mit",
        "bsd-2-clause",
        "bsd-3-clause",
    }
)


def is_commercial_license(license_str: str) -> bool:
    """Return True strictly for permissive licenses without non-commercial / academic limits."""
    low = license_str.strip().lower()
    if not low or any(tok in low for tok in ("-nc", "academic", "research", "non-commercial")):
        return False
    return low in COMMERCIAL_MOCAP_LICENSES


def mocap_source_family(source: str) -> str:
    """Collapse fine-grained source names (``amass_*``, ``motionx_*``, ``bandai_*``) to family."""
    low = source.strip().lower()
    if low.startswith("amass_"):
        return "amass"
    if low.startswith("motionx_"):
        return "motionx"
    if low.startswith("bandai_"):
        return "bandai"
    return low


def _dynamics_regime(entry: MocapLibraryEntry) -> str:
    spd = float(entry.peak_wrist_speed_mps) + float(entry.peak_ankle_speed_mps)
    if spd < 3.0:
        return "low"
    if spd < 7.0:
        return "medium"
    return "high"


def _pick_diverse_round_robin(
    pool: list[MocapLibraryEntry],
    quota: int,
    *,
    rng: random.Random,
    chosen_ids: set[str],
    used_sources: Counter[str],
    used_cats: Counter[str],
) -> list[MocapLibraryEntry]:
    """Select up to ``quota`` entries while balancing sub-source, category, and speed tier."""
    if quota <= 0 or not pool:
        return []
    # Deterministically shuffle inside (category, dynamics_regime) buckets
    buckets: dict[tuple[str, str], list[MocapLibraryEntry]] = {}
    for c in sorted(pool, key=lambda x: x.clip_id):
        if c.clip_id in chosen_ids:
            continue
        key = (c.category, _dynamics_regime(c))
        buckets.setdefault(key, []).append(c)
    for lst in buckets.values():
        rng.shuffle(lst)

    picked: list[MocapLibraryEntry] = []
    bucket_keys = sorted(buckets.keys())
    while len(picked) < quota and bucket_keys:
        # Prioritize underrepresented categories & spread across speed regimes
        bucket_keys.sort(key=lambda k: (used_cats[k[0]], k[1], k[0]))
        progressed = False
        next_keys: list[tuple[str, str]] = []
        for k in bucket_keys:
            if len(picked) >= quota:
                next_keys.append(k)
                continue
            lst = buckets[k]
            # Prefer a clip whose fine-grained source hasn't been used yet
            lst_sorted_idx = sorted(
                range(len(lst)),
                key=lambda i: (used_sources[lst[i].source], i),
            )
            chosen_idx = lst_sorted_idx[0]
            item = lst.pop(chosen_idx)
            if item.clip_id not in chosen_ids:
                chosen_ids.add(item.clip_id)
                used_sources[item.source] += 1
                used_cats[item.category] += 1
                picked.append(item)
                progressed = True
            if lst:
                next_keys.append(k)
        bucket_keys = next_keys
        if not progressed:
            break
    return picked


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_rclone_config(explicit: str | Path | None = None) -> Path | None:
    """Locate ``rclone.conf`` from explicit arg, env var, Colab secret, or OS default path."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_cfg = os.environ.get("SYNAPSE_RCLONE_CONFIG") or os.environ.get("RCLONE_CONFIG")
    if env_cfg:
        candidates.append(Path(env_cfg))
    candidates.extend(
        [
            Path("/content/.rclone_drive.conf"),
            Path.home() / ".config" / "rclone" / "rclone.conf",
        ]
    )
    appdata = os.environ.get("APPDATA")
    if appdata:
        candidates.append(Path(appdata) / "rclone" / "rclone.conf")
    for p in candidates:
        if p.is_file():
            return p
    return None


@dataclass(frozen=True)
class MocapLibraryEntry:
    """Metadata and Google Drive relative pointers for a single real optical mocap clip."""

    clip_id: str
    source: str
    category: str
    style: str
    retarget_profile: RetargetProfileName
    license: str
    raw_bvh_relpath: str
    smpl22_npz_relpath: str
    smpl22_npz_sha256: str
    frame_count: int
    fps: float
    duration_s: float
    head_foot_height_m: float
    pelvis_median_y_m: float
    peak_wrist_speed_mps: float
    peak_ankle_speed_mps: float
    tags: tuple[str, ...] = field(default_factory=tuple)
    person_count: int = 1
    shard_relpath: str = ""
    caption: str = ""
    source_format: str = "bvh"

    @property
    def commercial_allowed(self) -> bool:
        """Whether this clip's dataset license allows unrestricted commercial evaluation/use."""
        return is_commercial_license(self.license)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "clip_id": self.clip_id,
            "source": self.source,
            "category": self.category,
            "style": self.style,
            "retarget_profile": self.retarget_profile,
            "license": self.license,
            "raw_bvh_relpath": self.raw_bvh_relpath,
            "smpl22_npz_relpath": self.smpl22_npz_relpath,
            "smpl22_npz_sha256": self.smpl22_npz_sha256,
            "frame_count": int(self.frame_count),
            "fps": round(float(self.fps), 3),
            "duration_s": round(float(self.duration_s), 2),
            "head_foot_height_m": round(float(self.head_foot_height_m), 3),
            "pelvis_median_y_m": round(float(self.pelvis_median_y_m), 3),
            "peak_wrist_speed_mps": round(float(self.peak_wrist_speed_mps), 2),
            "peak_ankle_speed_mps": round(float(self.peak_ankle_speed_mps), 2),
            "person_count": int(self.person_count),
            "source_format": self.source_format,
            "tags": list(self.tags),
        }
        if self.shard_relpath:
            payload["shard_relpath"] = self.shard_relpath
        if self.caption:
            payload["caption"] = self.caption
        return payload

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MocapLibraryEntry:
        prof = str(raw.get("retarget_profile", "standard"))
        profile: RetargetProfileName = (
            prof  # type: ignore[assignment]
            if prof in ("standard", "boxing", "martial_arts", "taichi")
            else "standard"
        )
        return cls(
            clip_id=str(raw["clip_id"]),
            source=str(raw["source"]),
            category=str(raw.get("category", "locomotion")),
            style=str(raw.get("style", "normal")),
            retarget_profile=profile,
            license=str(raw.get("license", "non-commercial")),
            raw_bvh_relpath=str(raw.get("raw_bvh_relpath", "")),
            smpl22_npz_relpath=str(raw["smpl22_npz_relpath"]),
            smpl22_npz_sha256=str(raw.get("smpl22_npz_sha256", "")),
            frame_count=int(raw.get("frame_count", 0)),
            fps=float(raw.get("fps", 30.0)),
            duration_s=float(raw.get("duration_s", 0.0)),
            head_foot_height_m=float(raw.get("head_foot_height_m", 1.4)),
            pelvis_median_y_m=float(raw.get("pelvis_median_y_m", 0.9)),
            peak_wrist_speed_mps=float(raw.get("peak_wrist_speed_mps", 0.0)),
            peak_ankle_speed_mps=float(raw.get("peak_ankle_speed_mps", 0.0)),
            tags=tuple(str(t) for t in raw.get("tags", ())),
            person_count=max(1, int(raw.get("person_count", 1))),
            shard_relpath=str(raw.get("shard_relpath", "")),
            caption=str(raw.get("caption", "")),
            source_format=str(raw.get("source_format", "bvh")),
        )


@dataclass
class MocapLibraryIndex:
    """Searchable master catalog for the Google Drive optical mocap library."""

    schema_version: str
    remote_uri: str
    clips: list[MocapLibraryEntry]
    metadata: dict[str, Any] = field(default_factory=dict)

    def by_id(self, clip_id: str) -> MocapLibraryEntry | None:
        for c in self.clips:
            if c.clip_id == clip_id:
                return c
        return None

    def search(
        self,
        *,
        source: str | None = None,
        source_prefix: str | None = None,
        category: str | None = None,
        style: str | None = None,
        profile: RetargetProfileName | None = None,
        tag: str | None = None,
        query: str | None = None,
        person_count: int | None = None,
        min_persons: int = 1,
        min_frames: int = 0,
        min_wrist_speed: float = 0.0,
        min_ankle_speed: float = 0.0,
        commercial_only: bool = False,
        limit: int | None = None,
    ) -> list[MocapLibraryEntry]:
        """Filter library clips by source, category, style, person count, license, or text query."""
        q_low = query.strip().lower() if query else ""
        src_low = source.strip().lower() if source else ""
        pref_low = source_prefix.strip().lower() if source_prefix else ""
        cat_low = category.strip().lower() if category else ""
        sty_low = style.strip().lower() if style else ""
        tag_low = tag.strip().lower() if tag else ""

        matches: list[MocapLibraryEntry] = []
        for c in self.clips:
            if commercial_only and not c.commercial_allowed:
                continue
            if src_low and c.source.lower() != src_low:
                continue
            if pref_low and not c.source.lower().startswith(pref_low):
                continue
            if cat_low and c.category.lower() != cat_low:
                continue
            if sty_low and c.style.lower() != sty_low:
                continue
            if profile and c.retarget_profile != profile:
                continue
            if person_count is not None and c.person_count != person_count:
                continue
            if c.person_count < min_persons:
                continue
            if tag_low and tag_low not in {t.lower() for t in c.tags}:
                continue
            if c.frame_count < min_frames:
                continue
            if c.peak_wrist_speed_mps < min_wrist_speed:
                continue
            if c.peak_ankle_speed_mps < min_ankle_speed:
                continue
            if q_low:
                hay = (
                    f"{c.clip_id} {c.source} {c.category} {c.style} {c.caption} {' '.join(c.tags)}"
                ).lower()
                if q_low not in hay:
                    continue
            matches.append(c)

        matches.sort(
            key=lambda x: x.peak_wrist_speed_mps + x.peak_ankle_speed_mps,
            reverse=True,
        )
        return matches[:limit] if limit is not None and limit > 0 else matches

    def stats(self) -> dict[str, Any]:
        """Compute summary counts and total motion duration across sources & categories."""
        total_frames = sum(c.frame_count for c in self.clips)
        total_sec = sum(c.duration_s for c in self.clips)
        by_person = dict(
            sorted((f"{k}p", v) for k, v in Counter(c.person_count for c in self.clips).items())
        )
        shard_count = len({c.shard_relpath for c in self.clips if c.shard_relpath})
        return {
            "remote_uri": self.remote_uri,
            "clip_count": len(self.clips),
            "total_frames": int(total_frames),
            "total_duration_minutes": round(total_sec / 60.0, 2),
            "shard_count": int(shard_count),
            "by_person_count": by_person,
            "by_source": dict(sorted(Counter(c.source for c in self.clips).items())),
            "by_category": dict(sorted(Counter(c.category for c in self.clips).items())),
            "by_profile": dict(sorted(Counter(c.retarget_profile for c in self.clips).items())),
        }

    def sample_stratified(
        self,
        *,
        total: int = 40,
        seed: int = 20261209,
        sources: Sequence[str] | None = None,
        categories: Sequence[str] | None = None,
        person_counts: Sequence[int] | None = None,
        min_frames: int = 45,
        max_frames: int = 1800,
        min_head_foot_height_m: float = 0.95,
        max_head_foot_height_m: float = 2.20,
        quotas: dict[str, int] | None = None,
        min_ratio_2p: float = 0.20,
        commercial_only: bool = False,
    ) -> list[MocapLibraryEntry]:
        """Deterministically draw a balanced, quality-gated evaluation subset from the full catalog.

        Guarantees multi-source, multi-category, and speed-regime diversity (plus 1P/2P coverage)
        while enforcing upright standing span & minimum duration bounds so evaluation suites stay
        representative without downloading or iterating tens of thousands of clips.
        """
        if total <= 0:
            return []

        src_filter = {s.strip().lower() for s in sources} if sources else None
        cat_filter = {c.strip().lower() for c in categories} if categories else None
        pc_filter = {int(p) for p in person_counts} if person_counts else None

        eligible: list[MocapLibraryEntry] = []
        for c in sorted(self.clips, key=lambda x: x.clip_id):
            if commercial_only and not c.commercial_allowed:
                continue
            if not (min_frames <= c.frame_count <= max_frames):
                continue
            if not (min_head_foot_height_m <= c.head_foot_height_m <= max_head_foot_height_m):
                continue
            if src_filter is not None and (
                c.source.lower() not in src_filter
                and mocap_source_family(c.source) not in src_filter
            ):
                continue
            if cat_filter is not None and c.category.lower() not in cat_filter:
                continue
            if pc_filter is not None and c.person_count not in pc_filter:
                continue
            eligible.append(c)

        if not eligible:
            return []

        rng = random.Random(seed)
        chosen: list[MocapLibraryEntry] = []
        chosen_ids: set[str] = set()
        used_sources: Counter[str] = Counter()
        used_cats: Counter[str] = Counter()

        if quotas:
            for key in sorted(quotas.keys()):
                q = min(int(quotas[key]), max(0, total - len(chosen)))
                if q <= 0:
                    continue
                k_low = key.strip().lower()
                pool = [
                    c
                    for c in eligible
                    if c.clip_id not in chosen_ids
                    and (
                        c.source.lower() == k_low
                        or mocap_source_family(c.source) == k_low
                        or c.category.lower() == k_low
                    )
                ]
                chosen.extend(
                    _pick_diverse_round_robin(
                        pool,
                        q,
                        rng=rng,
                        chosen_ids=chosen_ids,
                        used_sources=used_sources,
                        used_cats=used_cats,
                    )
                )

        # Fill remaining budget (or full budget when quotas is None) with balanced 1P/2P allocation
        remaining = total - len(chosen)
        if remaining > 0:
            rem_pool = [c for c in eligible if c.clip_id not in chosen_ids]
            pool_2p = [c for c in rem_pool if c.person_count >= 2]
            pool_1p = [c for c in rem_pool if c.person_count == 1]
            already_2p = sum(1 for c in chosen if c.person_count >= 2)
            target_2p_total = round(total * max(0.0, min(1.0, min_ratio_2p)))
            need_2p = max(0, min(len(pool_2p), target_2p_total - already_2p, remaining))
            if need_2p > 0:
                picked_2p = _pick_diverse_round_robin(
                    pool_2p,
                    need_2p,
                    rng=rng,
                    chosen_ids=chosen_ids,
                    used_sources=used_sources,
                    used_cats=used_cats,
                )
                chosen.extend(picked_2p)
            left = total - len(chosen)
            if left > 0 and pool_1p:
                chosen.extend(
                    _pick_diverse_round_robin(
                        [c for c in pool_1p if c.clip_id not in chosen_ids],
                        left,
                        rng=rng,
                        chosen_ids=chosen_ids,
                        used_sources=used_sources,
                        used_cats=used_cats,
                    )
                )
            # Final fallback if 1P ran out and 2P still has items
            left = total - len(chosen)
            if left > 0:
                chosen.extend(
                    _pick_diverse_round_robin(
                        [c for c in eligible if c.clip_id not in chosen_ids],
                        left,
                        rng=rng,
                        chosen_ids=chosen_ids,
                        used_sources=used_sources,
                        used_cats=used_cats,
                    )
                )

        return chosen[:total]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "remote_uri": self.remote_uri,
            "stats": self.stats(),
            "clips": [c.to_dict() for c in self.clips],
            "metadata": self.metadata,
        }

    def to_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        if p.name.endswith(".gz"):
            with gzip.open(p, "wt", encoding="utf-8", compresslevel=6) as gz:
                gz.write(json.dumps(payload, separators=(",", ":")))
        else:
            p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return p

    def to_json_gz(self, path: str | Path) -> Path:
        """Write compact gzip-compressed JSON index (typically >10x smaller than pretty JSON)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(p, "wt", encoding="utf-8", compresslevel=6) as gz:
            gz.write(json.dumps(self.to_dict(), separators=(",", ":")))
        return p

    @classmethod
    def from_json(cls, path: str | Path) -> MocapLibraryIndex:
        p = Path(path)
        if p.name.endswith(".gz") or p.read_bytes()[:2] == b"\x1f\x8b":
            with gzip.open(p, "rt", encoding="utf-8") as gz:
                raw = json.load(gz)
        else:
            raw = json.loads(p.read_text(encoding="utf-8"))
        return cls(
            schema_version=str(raw.get("schema_version", "1.0")),
            remote_uri=str(raw.get("remote_uri", DEFAULT_GDRIVE_MOCAP_LIBRARY_URI)),
            clips=[MocapLibraryEntry.from_dict(c) for c in raw.get("clips", [])],
            metadata=dict(raw.get("metadata", {})),
        )


def slice_peak_motion_window(
    kin: MocapKinematics,
    *,
    max_frames: int,
    start_frame: int | None = None,
) -> MocapKinematics:
    """Slice a contiguous ``max_frames`` clip window (either explicit or centered on peak limb velocity)."""
    t_tot = kin.frame_count
    if max_frames <= 0 or t_tot <= max_frames:
        return kin

    if start_frame is not None:
        s0 = max(0, min(int(start_frame), t_tot - max_frames))
    else:
        pos = np.asarray(kin.joint_positions, dtype=np.float64)
        limb_idx = [j for j in (7, 8, 20, 21) if j < pos.shape[1]]
        if limb_idx and t_tot > 2:
            vel = np.linalg.norm(np.diff(pos[:, limb_idx, :], axis=0), axis=-1).max(axis=-1)
            peak_f = int(np.argmax(vel))
            s0 = max(0, min(peak_f - max_frames // 2, t_tot - max_frames))
        else:
            s0 = 0
    s1 = s0 + max_frames
    return MocapKinematics(
        frame_count=max_frames,
        joint_names=list(kin.joint_names),
        joint_positions=kin.joint_positions[s0:s1].copy(),
        foot_contacts=kin.foot_contacts[s0:s1].copy(),
        raw_foot_slip_cm_s=kin.raw_foot_slip_cm_s,
        clamped_foot_slip_cm_s=kin.clamped_foot_slip_cm_s,
        max_foot_slip_cm_s=kin.max_foot_slip_cm_s,
        joint_rotations_xyzw=(
            kin.joint_rotations_xyzw[s0:s1].copy() if kin.joint_rotations_xyzw is not None else None
        ),
        root_translations=(
            kin.root_translations[s0:s1].copy() if kin.root_translations is not None else None
        ),
        parent_indices=list(kin.parent_indices),
        rest_local_positions=(
            kin.rest_local_positions.copy() if kin.rest_local_positions is not None else None
        ),
        fps=float(kin.fps),
        skeleton_convention=kin.skeleton_convention,
        smpl_betas=kin.smpl_betas.copy() if kin.smpl_betas is not None else None,
    )


def save_multi_person_npz(
    path: str | Path,
    persons: Sequence[MocapKinematics],
    *,
    caption: str = "",
    labels: Sequence[str] | None = None,
) -> Path:
    """Persist 1..N synchronized :class:`MocapKinematics` trajectories to a pickle-free ``.npz``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not persons:
        raise ValueError("persons must be non-empty")
    ref = persons[0]
    person_labels = (
        list(labels) if labels is not None else [f"person_{i}" for i in range(len(persons))]
    )
    meta: dict[str, Any] = {
        "person_count": len(persons),
        "frame_count": int(ref.frame_count),
        "fps": float(ref.fps),
        "skeleton_convention": str(ref.skeleton_convention),
        "joint_names": list(ref.joint_names),
        "parent_indices": [int(p) for p in ref.parent_indices],
        "person_labels": person_labels,
        "caption": caption,
    }
    payload: dict[str, np.ndarray] = {
        "meta_json": np.array(json.dumps(meta), dtype=np.str_),
    }
    for i, pkin in enumerate(persons):
        prefix = f"p{i}_"
        payload[f"{prefix}joint_positions"] = np.asarray(pkin.joint_positions, dtype=np.float32)
        payload[f"{prefix}foot_contacts"] = np.asarray(pkin.foot_contacts, dtype=np.float32)
        if pkin.joint_rotations_xyzw is not None:
            payload[f"{prefix}joint_rotations_xyzw"] = np.asarray(
                pkin.joint_rotations_xyzw, dtype=np.float32
            )
        if pkin.root_translations is not None:
            payload[f"{prefix}root_translations"] = np.asarray(
                pkin.root_translations, dtype=np.float32
            )
        if pkin.rest_local_positions is not None:
            payload[f"{prefix}rest_local_positions"] = np.asarray(
                pkin.rest_local_positions, dtype=np.float32
            )
    cast(Any, np.savez_compressed)(str(out), **payload)
    return out


def _load_person_from_multi_npz(npz_path: Path, person_idx: int = 0) -> MocapKinematics:
    """Read person ``person_idx`` from a multi-person ``.npz`` (or single-person fallback)."""
    with np.load(str(npz_path), allow_pickle=False) as data:
        if "joint_positions" in data:
            return MocapKinematics.from_npz(npz_path)
        meta = json.loads(str(data["meta_json"].item()))
        prefix = f"p{person_idx}_"
        jp = np.asarray(data[f"{prefix}joint_positions"], dtype=np.float32)
        fc = np.asarray(data[f"{prefix}foot_contacts"], dtype=np.float32)
        rot_k = f"{prefix}joint_rotations_xyzw"
        rt_k = f"{prefix}root_translations"
        rest_k = f"{prefix}rest_local_positions"
        return MocapKinematics(
            frame_count=int(meta.get("frame_count", jp.shape[0])),
            joint_names=[str(n) for n in meta.get("joint_names", [])],
            joint_positions=jp,
            foot_contacts=fc,
            joint_rotations_xyzw=np.asarray(data[rot_k], dtype=np.float32)
            if rot_k in data
            else None,
            root_translations=np.asarray(data[rt_k], dtype=np.float32) if rt_k in data else None,
            parent_indices=[int(i) for i in meta.get("parent_indices", [])],
            rest_local_positions=(
                np.asarray(data[rest_k], dtype=np.float32) if rest_k in data else None
            ),
            fps=float(meta.get("fps", 30.0)),
            skeleton_convention=str(meta.get("skeleton_convention", "smpl22")),
        )


def _atomic_write_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), prefix=f".{dst.name}.")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_name, dst)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


class MocapLibraryClient:
    """Lazy on-demand client referencing ``gdrive:dervgen/data/datasets/mocap_library_v1``."""

    def __init__(
        self,
        *,
        remote_uri: str | None = None,
        cache_dir: str | Path | None = None,
        rclone_config: str | Path | None = None,
        verify_sha256: bool = True,
    ) -> None:
        self.remote_uri = (
            remote_uri
            or os.environ.get("SYNAPSE_GDRIVE_MOCAP_LIBRARY")
            or DEFAULT_GDRIVE_MOCAP_LIBRARY_URI
        ).rstrip("/")
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_LOCAL_CACHE_DIR
        self.rclone_config = _resolve_rclone_config(rclone_config)
        self.verify_sha256 = bool(verify_sha256)
        self._index: MocapLibraryIndex | None = None

    @property
    def index_cache_path(self) -> Path:
        return self.cache_dir / "library_index.json"

    @property
    def index_gz_cache_path(self) -> Path:
        return self.cache_dir / "library_index.json.gz"

    def _rclone_copyto(self, remote_relpath: str, local_dst: Path) -> Path:
        local_dst.parent.mkdir(parents=True, exist_ok=True)
        remote_src = f"{self.remote_uri}/{remote_relpath.lstrip('/')}"
        # Support local filesystem remote_uri directly (great for tests and mounted drives)
        local_remote = Path(self.remote_uri)
        if local_remote.is_dir():
            src_file = local_remote / remote_relpath.lstrip("/")
            if not src_file.is_file():
                raise AssetNotFoundError(
                    f"Clip artifact missing in local library: {src_file}",
                    agent_fix_hint="Verify library_index.json matches local library directory.",
                )
            local_dst.write_bytes(src_file.read_bytes())
            return local_dst

        cmd = ["rclone"]
        if self.rclone_config is not None:
            cmd.extend(["--config", str(self.rclone_config)])
        cmd.extend(["copyto", "--stats", "0", remote_src, str(local_dst)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
        if proc.returncode != 0 or not local_dst.is_file():
            raise AssetNotFoundError(
                f"Failed to pull '{remote_src}' via rclone (rc={proc.returncode}): "
                f"{proc.stderr.strip()[-400:]}",
                agent_fix_hint=(
                    "Ensure rclone is installed and authenticated for 'gdrive:', or pass "
                    "rclone_config=/path/to/rclone.conf (or SYNAPSE_RCLONE_CONFIG)."
                ),
            )
        return local_dst

    def sync_index(self, *, force: bool = False) -> MocapLibraryIndex:
        """Load cached ``library_index.json[.gz]`` or pull from Google Drive (prefers ``.json.gz``)."""
        if not force:
            if self.index_gz_cache_path.is_file():
                self._index = MocapLibraryIndex.from_json(self.index_gz_cache_path)
                return self._index
            if self.index_cache_path.is_file():
                self._index = MocapLibraryIndex.from_json(self.index_cache_path)
                return self._index

        try:
            self._rclone_copyto("library_index.json.gz", self.index_gz_cache_path)
            self._index = MocapLibraryIndex.from_json(self.index_gz_cache_path)
            return self._index
        except AssetNotFoundError:
            self._rclone_copyto("library_index.json", self.index_cache_path)
            self._index = MocapLibraryIndex.from_json(self.index_cache_path)
            return self._index

    @property
    def index(self) -> MocapLibraryIndex:
        if self._index is None:
            return self.sync_index(force=False)
        return self._index

    def search(self, **kwargs: Any) -> list[MocapLibraryEntry]:
        """Delegate query filtering to ``MocapLibraryIndex.search``."""
        return self.index.search(**kwargs)

    def sample_stratified(self, **kwargs: Any) -> list[MocapLibraryEntry]:
        """Delegate deterministic stratified subset sampling to ``MocapLibraryIndex.sample_stratified``."""
        return self.index.sample_stratified(**kwargs)

    def resolve_eval_subset(
        self,
        subset_manifest_path: str | Path,
        *,
        eval_tier: str | None = None,
        commercial_only: bool = False,
    ) -> list[MocapLibraryEntry]:
        """Read a committed eval subset manifest JSON and return ``MocapLibraryEntry`` items."""
        return load_eval_subset_entries(
            subset_manifest_path,
            eval_tier=eval_tier,
            commercial_only=commercial_only,
        )

    def stats(self) -> dict[str, Any]:
        """Return summary counts and total hours across the remote Google Drive library."""
        return self.index.stats()

    def ensure_clip_npz(
        self,
        clip_id: str,
        *,
        force: bool = False,
        entry: MocapLibraryEntry | None = None,
    ) -> Path:
        """Ensure the canonical SMPL-22 ``.npz`` for ``clip_id`` is cached locally and SHA256-verified."""
        resolved = entry if entry is not None else self.index.by_id(clip_id)
        if resolved is None:
            raise AssetNotFoundError(
                f"Clip '{clip_id}' not found in mocap library ({self.remote_uri}).",
                agent_fix_hint="Call MocapLibraryClient().search(...) to list valid clip_ids.",
            )
        local_npz = self.cache_dir / resolved.smpl22_npz_relpath
        need_fetch = force or not local_npz.is_file() or local_npz.stat().st_size == 0
        if (
            not need_fetch
            and self.verify_sha256
            and resolved.smpl22_npz_sha256
            and _sha256_file(local_npz) != resolved.smpl22_npz_sha256
        ):
            need_fetch = True
        if need_fetch:
            if resolved.shard_relpath:
                local_shard = self.cache_dir / resolved.shard_relpath
                if force or not local_shard.is_file() or local_shard.stat().st_size == 0:
                    self._rclone_copyto(resolved.shard_relpath, local_shard)
                with zipfile.ZipFile(local_shard, "r") as zf:
                    names = zf.namelist()
                    target_member = resolved.smpl22_npz_relpath.lstrip("/")
                    if target_member not in names:
                        base = Path(target_member).name
                        matches = [n for n in names if Path(n).name == base]
                        if not matches:
                            raise AssetNotFoundError(
                                f"Member '{target_member}' missing from shard '{resolved.shard_relpath}'",
                                agent_fix_hint="Re-build shard or re-run sync_index(force=True).",
                            )
                        target_member = matches[0]
                    _atomic_write_bytes(local_npz, zf.read(target_member))
            else:
                self._rclone_copyto(resolved.smpl22_npz_relpath, local_npz)

            if self.verify_sha256 and resolved.smpl22_npz_sha256:
                actual = _sha256_file(local_npz)
                if actual != resolved.smpl22_npz_sha256:
                    raise AssetNotFoundError(
                        f"SHA256 mismatch for '{clip_id}': expected {resolved.smpl22_npz_sha256}, got {actual}",
                        agent_fix_hint="Re-run sync_index(force=True) or re-upload clip to Google Drive.",
                    )
        return local_npz

    def ensure_clip_bvh(self, clip_id: str, *, force: bool = False) -> Path:
        """Ensure the raw ``.bvh`` for ``clip_id`` is cached locally from Google Drive."""
        entry = self.index.by_id(clip_id)
        if entry is None or not entry.raw_bvh_relpath:
            raise AssetNotFoundError(
                f"Raw BVH for '{clip_id}' not found in mocap library ({self.remote_uri}).",
                agent_fix_hint="Check library_index.json for valid clip_id.",
            )
        local_bvh = self.cache_dir / entry.raw_bvh_relpath
        if force or not local_bvh.is_file() or local_bvh.stat().st_size == 0:
            self._rclone_copyto(entry.raw_bvh_relpath, local_bvh)
        return local_bvh

    def load_clip(
        self,
        clip_id: str,
        *,
        max_frames: int | None = None,
        start_frame: int | None = None,
        peak_window: bool = False,
        person_index: int = 0,
        force: bool = False,
        entry: MocapLibraryEntry | None = None,
    ) -> MocapKinematics:
        """Load a retarget-ready canonical SMPL-22 ``MocapKinematics`` clip on demand from Google Drive."""
        npz_path = self.ensure_clip_npz(clip_id, force=force, entry=entry)
        kin = _load_person_from_multi_npz(npz_path, person_idx=person_index)
        if max_frames is not None and max_frames > 0:
            return slice_peak_motion_window(
                kin,
                max_frames=max_frames,
                start_frame=(None if peak_window else (start_frame or 0)),
            )
        return kin

    def load_multi_person_clip(
        self,
        clip_id: str,
        *,
        max_frames: int | None = None,
        start_frame: int | None = None,
        peak_window: bool = False,
        force: bool = False,
        entry: MocapLibraryEntry | None = None,
    ) -> MultiPersonMotionResult:
        """Load a synchronized multi-person (1P or 2P) SMPL-22 ``MultiPersonMotionResult`` clip."""
        from synapse.recon.multi_person import MultiPersonMotionResult, TrackedPersonMotion

        resolved = entry if entry is not None else self.index.by_id(clip_id)
        if resolved is None:
            raise AssetNotFoundError(
                f"Clip '{clip_id}' not found in mocap library ({self.remote_uri}).",
                agent_fix_hint="Call MocapLibraryClient().search(...) to list valid clip_ids.",
            )
        npz_path = self.ensure_clip_npz(clip_id, force=force, entry=resolved)
        n_persons = max(1, resolved.person_count)
        kin_list = [_load_person_from_multi_npz(npz_path, person_idx=i) for i in range(n_persons)]

        # Synchronize shared window across all persons
        t_tot = kin_list[0].frame_count
        if max_frames is not None and max_frames > 0 and t_tot > max_frames:
            if peak_window and start_frame is None:
                best_peak = 0
                best_v = -1.0
                for k in kin_list:
                    pos = np.asarray(k.joint_positions, dtype=np.float64)
                    limb_idx = [j for j in (7, 8, 20, 21) if j < pos.shape[1]]
                    if limb_idx and t_tot > 2:
                        vel = np.linalg.norm(np.diff(pos[:, limb_idx, :], axis=0), axis=-1).max(
                            axis=-1
                        )
                        pk_v = float(np.max(vel))
                        if pk_v > best_v:
                            best_v = pk_v
                            best_peak = int(np.argmax(vel))
                s0 = max(0, min(best_peak - max_frames // 2, t_tot - max_frames))
            else:
                s0 = max(0, min(int(start_frame or 0), t_tot - max_frames))
            kin_list = [
                slice_peak_motion_window(k, max_frames=max_frames, start_frame=s0) for k in kin_list
            ]

        t_out = kin_list[0].frame_count
        tracked: list[TrackedPersonMotion] = []
        for idx, pkin in enumerate(kin_list):
            tracked.append(
                TrackedPersonMotion(
                    track_id=idx,
                    label=f"person_{idx}",
                    motion=pkin,
                    bbox_xyxy=np.zeros((t_out, 4), dtype=np.float32),
                    present_mask=np.ones((t_out,), dtype=bool),
                    retarget_profile=resolved.retarget_profile,
                    confidence=1.0,
                )
            )
        cam_tf = np.eye(4, dtype=np.float32)
        cam_rot = np.eye(3, dtype=np.float32)
        cam_pos = np.zeros(3, dtype=np.float32)
        camera = CameraTrajectory(
            frame_count=t_out,
            intrinsics={"fx": 1000.0, "fy": 1000.0, "cx": 640.0, "cy": 360.0},
            extrinsics=[
                CameraExtrinsics(
                    frame=f, transform=cam_tf, position=cam_pos, rotation_matrix=cam_rot
                )
                for f in range(t_out)
            ],
        )
        return MultiPersonMotionResult(
            persons=tracked,
            camera=camera,
            frame_count=t_out,
            fps=float(kin_list[0].fps),
            width=1280,
            height=720,
            backend=f"gdrive_mocap_library:{resolved.source}",
            is_mock=False,
            world_aligned=True,
            metadata={
                "clip_id": resolved.clip_id,
                "source": resolved.source,
                "caption": resolved.caption,
            },
        )


def export_eval_subset_manifest(
    entries: Sequence[MocapLibraryEntry],
    output_path: str | Path,
    *,
    subset_name: str = "mocap_eval_subset_v1",
    remote_uri: str = DEFAULT_GDRIVE_MOCAP_LIBRARY_URI,
    nightly_count: int = 8,
    selection_policy: dict[str, Any] | None = None,
) -> Path:
    """Serialize a curated fixed evaluation subset JSON (with ``nightly-8`` + full ``eval-N`` tiers)."""
    entries_list = list(entries)
    # Choose nightly tier spanning unique categories & at least two 2P entries first
    nightly_ids: list[str] = []
    seen_fams: set[str] = set()
    two_p = [e for e in entries_list if e.person_count >= 2]
    for e in two_p[: max(1, min(2, nightly_count // 4))]:
        nightly_ids.append(e.clip_id)
        seen_fams.add(mocap_source_family(e.source))
    for e in entries_list:
        if len(nightly_ids) >= nightly_count:
            break
        fam = mocap_source_family(e.source)
        if fam not in seen_fams and e.clip_id not in nightly_ids:
            nightly_ids.append(e.clip_id)
            seen_fams.add(fam)
    for e in entries_list:
        if len(nightly_ids) >= nightly_count:
            break
        if e.clip_id not in nightly_ids:
            nightly_ids.append(e.clip_id)
    nightly_set = set(nightly_ids)

    clips_payload: list[dict[str, Any]] = []
    for e in entries_list:
        d = e.to_dict()
        d["source_family"] = mocap_source_family(e.source)
        d["commercial_allowed"] = e.commercial_allowed
        d["dynamics_regime"] = _dynamics_regime(e)
        d["eval_tiers"] = (
            [f"nightly-{nightly_count}", f"eval-{len(entries_list)}"]
            if e.clip_id in nightly_set
            else [f"eval-{len(entries_list)}"]
        )
        clips_payload.append(d)

    sub_idx = MocapLibraryIndex(
        schema_version="2.0",
        remote_uri=remote_uri.rstrip("/"),
        clips=entries_list,
    )
    stats = sub_idx.stats()
    stats["by_source_family"] = dict(
        sorted(Counter(mocap_source_family(c.source) for c in entries_list).items())
    )
    stats["by_commercial_allowed"] = {
        "commercial": sum(1 for c in entries_list if c.commercial_allowed),
        "non_commercial": sum(1 for c in entries_list if not c.commercial_allowed),
    }
    stats["by_dynamics_regime"] = dict(
        sorted(Counter(_dynamics_regime(c) for c in entries_list).items())
    )
    stats[f"nightly_{nightly_count}_ids"] = nightly_ids

    payload = {
        "schema_version": "1.0",
        "subset_name": subset_name,
        "remote_uri": remote_uri.rstrip("/"),
        "selection_policy": selection_policy or {},
        "stats": stats,
        "clips": clips_payload,
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def load_eval_subset_entries(
    manifest_path: str | Path,
    *,
    eval_tier: str | None = None,
    commercial_only: bool = False,
) -> list[MocapLibraryEntry]:
    """Load curated ``MocapLibraryEntry`` records from a committed subset manifest JSON."""
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    tier_low = eval_tier.strip().lower() if eval_tier else ""
    out: list[MocapLibraryEntry] = []
    for item in raw.get("clips", []):
        if tier_low:
            tiers = [str(t).lower() for t in item.get("eval_tiers", ())]
            if tier_low not in tiers:
                continue
        entry = MocapLibraryEntry.from_dict(item)
        if commercial_only and not entry.commercial_allowed:
            continue
        out.append(entry)
    return out


__all__ = [
    "COMMERCIAL_MOCAP_LICENSES",
    "DEFAULT_EVAL_SUBSET_QUOTAS_V1",
    "DEFAULT_GDRIVE_MOCAP_LIBRARY_URI",
    "DEFAULT_LOCAL_CACHE_DIR",
    "MocapLibraryClient",
    "MocapLibraryEntry",
    "MocapLibraryIndex",
    "export_eval_subset_manifest",
    "is_commercial_license",
    "load_eval_subset_entries",
    "mocap_source_family",
    "save_multi_person_npz",
    "slice_peak_motion_window",
]
