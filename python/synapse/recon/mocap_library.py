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

import hashlib
import json
import os
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import AssetNotFoundError
from synapse.recon.retargeting import RetargetProfileName
from synapse.recon.types import MocapKinematics

DEFAULT_GDRIVE_MOCAP_LIBRARY_URI = "gdrive:dervgen/data/datasets/mocap_library_v1"
DEFAULT_LOCAL_CACHE_DIR = Path.home() / ".cache" / "synapse" / "mocap_library_v1"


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

    def to_dict(self) -> dict[str, Any]:
        return {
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
            "tags": list(self.tags),
        }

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
        category: str | None = None,
        style: str | None = None,
        profile: RetargetProfileName | None = None,
        tag: str | None = None,
        query: str | None = None,
        min_frames: int = 0,
        min_wrist_speed: float = 0.0,
        min_ankle_speed: float = 0.0,
        limit: int | None = None,
    ) -> list[MocapLibraryEntry]:
        """Filter library clips by source, category, style, dynamics, or substring query."""
        q_low = query.strip().lower() if query else ""
        src_low = source.strip().lower() if source else ""
        cat_low = category.strip().lower() if category else ""
        sty_low = style.strip().lower() if style else ""
        tag_low = tag.strip().lower() if tag else ""

        matches: list[MocapLibraryEntry] = []
        for c in self.clips:
            if src_low and c.source.lower() != src_low:
                continue
            if cat_low and c.category.lower() != cat_low:
                continue
            if sty_low and c.style.lower() != sty_low:
                continue
            if profile and c.retarget_profile != profile:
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
                hay = f"{c.clip_id} {c.category} {c.style} {' '.join(c.tags)}".lower()
                if q_low not in hay:
                    continue
            matches.append(c)

        matches.sort(
            key=lambda x: (x.peak_wrist_speed_mps + x.peak_ankle_speed_mps),
            reverse=True,
        )
        return matches[:limit] if limit is not None and limit > 0 else matches

    def stats(self) -> dict[str, Any]:
        """Compute summary counts and total motion duration across sources & categories."""
        total_frames = sum(c.frame_count for c in self.clips)
        total_sec = sum(c.duration_s for c in self.clips)
        return {
            "remote_uri": self.remote_uri,
            "clip_count": len(self.clips),
            "total_frames": int(total_frames),
            "total_duration_minutes": round(total_sec / 60.0, 2),
            "by_source": dict(sorted(Counter(c.source for c in self.clips).items())),
            "by_category": dict(sorted(Counter(c.category for c in self.clips).items())),
            "by_profile": dict(sorted(Counter(c.retarget_profile for c in self.clips).items())),
        }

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
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def from_json(cls, path: str | Path) -> MocapLibraryIndex:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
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
        """Load cached ``library_index.json`` or pull it from Google Drive."""
        if force or not self.index_cache_path.is_file():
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

    def stats(self) -> dict[str, Any]:
        """Return summary counts and total hours across the remote Google Drive library."""
        return self.index.stats()

    def ensure_clip_npz(self, clip_id: str, *, force: bool = False) -> Path:
        """Ensure the canonical SMPL-22 ``.npz`` for ``clip_id`` is cached locally and SHA256-verified."""
        entry = self.index.by_id(clip_id)
        if entry is None:
            raise AssetNotFoundError(
                f"Clip '{clip_id}' not found in mocap library ({self.remote_uri}).",
                agent_fix_hint="Call MocapLibraryClient().search(...) to list valid clip_ids.",
            )
        local_npz = self.cache_dir / entry.smpl22_npz_relpath
        need_fetch = force or not local_npz.is_file() or local_npz.stat().st_size == 0
        if (
            not need_fetch
            and self.verify_sha256
            and entry.smpl22_npz_sha256
            and _sha256_file(local_npz) != entry.smpl22_npz_sha256
        ):
            need_fetch = True
        if need_fetch:
            self._rclone_copyto(entry.smpl22_npz_relpath, local_npz)
            if self.verify_sha256 and entry.smpl22_npz_sha256:
                actual = _sha256_file(local_npz)
                if actual != entry.smpl22_npz_sha256:
                    raise AssetNotFoundError(
                        f"SHA256 mismatch for '{clip_id}': expected {entry.smpl22_npz_sha256}, got {actual}",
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
        force: bool = False,
    ) -> MocapKinematics:
        """Load a retarget-ready canonical SMPL-22 ``MocapKinematics`` clip on demand from Google Drive."""
        npz_path = self.ensure_clip_npz(clip_id, force=force)
        kin = MocapKinematics.from_npz(npz_path)
        if max_frames is not None and max_frames > 0:
            return slice_peak_motion_window(
                kin,
                max_frames=max_frames,
                start_frame=(None if peak_window else (start_frame or 0)),
            )
        return kin


__all__ = [
    "DEFAULT_GDRIVE_MOCAP_LIBRARY_URI",
    "DEFAULT_LOCAL_CACHE_DIR",
    "MocapLibraryClient",
    "MocapLibraryEntry",
    "MocapLibraryIndex",
    "slice_peak_motion_window",
]
