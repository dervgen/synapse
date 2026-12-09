"""Offline latent pre-encoding and WebDataset-compatible shard builder.

Provides Protocol classes for pluggable latent/text encoders,
deterministic test implementations, a ``FeatureStoreBuilder`` that
pre-encodes video+caption samples into ``.tar`` shards, and a streaming
iterator ``iter_feature_shards()`` for reading them back.

Heavy dependencies are lazy-imported inside methods.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import (
    AssetNotFoundError,
    ContractValidationError,
)
from synapse.training._feature_encoders import logger

# -------------------------------------------------------------------
# Shard staging & FUSE direct-read guard (PLAN-0151 PR-151-05)
# -------------------------------------------------------------------


_STAGE_LOCKS_GUARD = threading.Lock()
_STAGE_TARGET_LOCKS: dict[str, threading.Lock] = {}


def _get_stage_lock(target: Path) -> threading.Lock:
    """Return per-target singleflight lock keyed by canonical destination path."""
    key = os.path.realpath(str(target))
    with _STAGE_LOCKS_GUARD:
        lock = _STAGE_TARGET_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _STAGE_TARGET_LOCKS[key] = lock
        return lock


def _compute_sha256(path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest of ``path`` using 1 MiB chunked reads."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _lookup_expected_sha256(
    expected_sha256: Mapping[str, str] | None,
    src: Path,
    dst: Path,
) -> str | None:
    if not expected_sha256:
        return None
    for candidate in (str(src), src.as_posix(), src.name, str(dst), dst.name):
        if candidate in expected_sha256:
            return expected_sha256[candidate].strip().lower()
    return None


def _is_under_drive_fuse(candidate: str) -> bool:
    normalized = candidate.replace("\\", "/")
    return normalized == "/content/drive" or normalized.startswith("/content/drive/")


def is_drive_fuse_path(path: Path | str) -> bool:
    """Return True if path (or its resolved symlink target) resides inside Google Drive FUSE mount."""
    raw = str(path)
    if _is_under_drive_fuse(raw):
        return True
    try:
        resolved = os.path.realpath(raw)
    except OSError:
        return False
    return _is_under_drive_fuse(resolved)


def stage_feature_shards_to_nvme(
    shard_paths: Sequence[Path | str],
    cache_dir: Path | str,
    *,
    drive_remote: str = "",
    rclone_conf: str = "",
    drive_prefix: str = "dervgen",
    chunk_size_mb: int = 64,
    transfers: int = 4,
    expected_sha256: Mapping[str, str] | None = None,
) -> list[Path]:
    """Copy DriveFS shards onto local NVMe using single-stream singleflight pull before iteration."""
    if chunk_size_mb <= 0 or transfers <= 0:
        raise ContractValidationError(
            "chunk_size_mb and transfers must be positive integers",
            agent_fix_hint="Pass positive chunk_size_mb (e.g. 64) and transfers (e.g. 4).",
        )

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    rclone_bin = shutil.which("rclone")
    conf_valid = bool(rclone_conf) and Path(rclone_conf).is_file()
    staged: list[Path] = []

    for raw in shard_paths:
        src = Path(raw)
        if not is_drive_fuse_path(src):
            staged.append(src)
            continue

        dst = cache_root / src.name
        want_sha = _lookup_expected_sha256(expected_sha256, src, dst)

        with _get_stage_lock(dst):
            if dst.is_file() and dst.stat().st_size > 0:
                if want_sha is None:
                    staged.append(dst)
                    continue
                if _compute_sha256(dst) == want_sha:
                    staged.append(dst)
                    continue
                logger.warning("Corrupt cached shard %s (SHA-256 mismatch); re-staging", dst)
                dst.unlink(missing_ok=True)

            tmp_part = cache_root / f".{src.name}.{os.getpid()}.{threading.get_ident()}.part"
            tmp_part.unlink(missing_ok=True)
            pulled = False

            try:
                if drive_remote and rclone_bin:
                    norm = (
                        src.as_posix()
                        if _is_under_drive_fuse(str(src))
                        else os.path.realpath(str(src)).replace("\\", "/")
                    )
                    marker = "/content/drive/MyDrive/"
                    rel = norm[len(marker) :] if norm.startswith(marker) else src.name
                    remote_spec = (
                        f"{drive_remote}:{rel}"
                        if rel.startswith(f"{drive_prefix}/")
                        else f"{drive_remote}:{drive_prefix}/{rel}"
                    )
                    cmd = [
                        rclone_bin,
                        "copyto",
                        remote_spec,
                        str(tmp_part),
                        "--multi-thread-streams",
                        "4",
                        "--multi-thread-cutoff",
                        "8M",
                        "--transfers",
                        str(transfers),
                    ]
                    if conf_valid:
                        cmd.extend(["--config", rclone_conf])
                    fs_mod = sys.modules.get("synapse.training.feature_store")
                    sub_mod = getattr(fs_mod, "subprocess", subprocess) if fs_mod else subprocess
                    proc = sub_mod.run(cmd, capture_output=True, text=True, check=False)
                    if proc.returncode == 0 and tmp_part.is_file() and tmp_part.stat().st_size > 0:
                        pulled = True
                    else:
                        tmp_part.unlink(missing_ok=True)

                if not pulled:
                    if not src.is_file():
                        raise AssetNotFoundError(
                            f"Shard file not found for staging: {src}",
                            agent_fix_hint=f"Ensure shard exists at '{src}' or provide drive_remote.",
                        )
                    shutil.copyfile(src, tmp_part)

                if want_sha is not None:
                    actual_sha = _compute_sha256(tmp_part)
                    if actual_sha != want_sha:
                        raise ContractValidationError(
                            f"SHA-256 verification failed for staged shard '{dst.name}': "
                            f"expected {want_sha}, got {actual_sha} (NEG-153-09).",
                            agent_fix_hint=(
                                "Re-upload shard to Google Drive or invalidate corrupted staged cache."
                            ),
                        )

                os.replace(tmp_part, dst)
            except Exception:
                tmp_part.unlink(missing_ok=True)
                raise
        staged.append(dst)

    return staged


# -------------------------------------------------------------------
# Shard reader / iterator
# -------------------------------------------------------------------


def iter_feature_shards(
    shard_paths: Sequence[Path],
    *,
    stage_dir: Path | str | None = None,
    allow_drive_fuse: bool = False,
    drive_remote: str = "",
    rclone_conf: str = "",
    expected_sha256: Mapping[str, str] | None = None,
    respect_worker_info: bool = True,
) -> Iterator[dict[str, Any]]:
    """Stream samples from WebDataset-compatible ``.tar`` shards.

    Yields dicts with keys:

    - ``"sample_id"``: str
    - ``"latent"``: np.ndarray
    - ``"prompt"``: np.ndarray
    - ``"fgpp_cond"``: np.ndarray or None
    - ``"meta"``: dict

    Args:
        shard_paths: List of ``.tar`` shard file paths to read.
        stage_dir: Optional local NVMe directory for prefetching DriveFS shards before reading.
        allow_drive_fuse: Unsafe opt-out bypassing the DriveFS direct-read guard (testing only).
        drive_remote: Optional rclone remote name for single-stream DriveFS pull.
        rclone_conf: Optional rclone config file path.
        expected_sha256: Optional SHA-256 hex digest map (by path or filename) checked after staging.
        respect_worker_info: Partition shards/samples deterministically across PyTorch DataLoader workers.

    Yields:
        One dict per sample across all shards assigned to this worker.

    Raises:
        ContractValidationError: If any shard resides under ``/content/drive/`` without
            ``stage_dir`` prefetch (``NEG-151-05``) or fails SHA-256 check (``NEG-153-09``).
        AssetNotFoundError: If any shard file does not exist.
    """

    _SID_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
    _MAX_MEMBER_BYTES = 512 * 1024 * 1024  # 512 MiB per-member limit

    if stage_dir is None and not allow_drive_fuse:
        for p in shard_paths:
            if is_drive_fuse_path(p):
                raise ContractValidationError(
                    f"Refusing direct streaming read on Google Drive FUSE shard '{p}' "
                    "without local NVMe staging (NEG-151-05).",
                    agent_fix_hint=(
                        "Pass stage_dir=<local_nvme_dir> to iter_feature_shards() so shards are "
                        "staged once via single-stream transfer before tar streaming."
                    ),
                )

    worker_shards = list(shard_paths)
    sample_modulo: tuple[int, int] | None = None
    if respect_worker_info and worker_shards:
        worker_info: Any = None
        try:
            from torch.utils.data import get_worker_info

            worker_info = get_worker_info()
        except ImportError:
            worker_info = None
        if worker_info is not None:
            num_workers = int(getattr(worker_info, "num_workers", 1))
            worker_id = int(getattr(worker_info, "id", 0))
            if num_workers > 1 and 0 <= worker_id < num_workers:
                if len(worker_shards) >= num_workers:
                    worker_shards = [
                        p for idx, p in enumerate(worker_shards) if (idx % num_workers) == worker_id
                    ]
                else:
                    sample_modulo = (worker_id, num_workers)

    resolved_shards = (
        stage_feature_shards_to_nvme(
            worker_shards,
            stage_dir,
            drive_remote=drive_remote,
            rclone_conf=rclone_conf,
            expected_sha256=expected_sha256,
        )
        if stage_dir is not None
        else [Path(p) for p in worker_shards]
    )

    known_suffixes = (
        ".latent.npy",
        ".chosen.npy",
        ".rejected.npy",
        ".mask.npy",
        ".region_masks.npy",
        ".segment_weights.npy",
        ".prompt.npy",
        ".fgpp_cond.npy",
        ".meta.json",
    )

    sample_idx = 0
    for shard_path in resolved_shards:
        shard_path = Path(shard_path)
        if not shard_path.is_file():
            raise AssetNotFoundError(
                f"Shard file not found: {shard_path}",
                agent_fix_hint=f"Ensure shard file exists at '{shard_path}' before iterating.",
            )

        # Aggregate members by sample_id so both ordered and interleaved/out-of-order
        # WebDataset tars assemble without losing parts. Complete samples (all parts
        # present according to meta.json) flush immediately to keep memory O(1) on
        # ordered shards.
        pending: dict[str, dict[str, bytes]] = {}

        with tarfile.open(shard_path, "r|") as tf:  # streaming mode
            for member in tf:
                if not member.isfile():
                    continue
                if member.size > _MAX_MEMBER_BYTES:
                    continue  # skip oversized members

                name = member.name
                f = tf.extractfile(member)
                if f is None:
                    continue
                with f:
                    data = f.read()

                # Parse: {sample_id}.{suffix} matching known suffixes from the right
                matched_sid: str | None = None
                matched_suffix: str | None = None
                for suf in known_suffixes:
                    if name.endswith(suf):
                        matched_sid = name[: -len(suf)]
                        matched_suffix = suf[1:]  # e.g. "latent.npy"
                        break
                if matched_sid is None or matched_suffix is None:
                    continue

                # Validate sample_id format
                if not _SID_RE.match(matched_sid):
                    continue

                parts = pending.setdefault(matched_sid, {})
                parts[matched_suffix] = data

                # Immediate O(1) flush once single or paired sample + prompt + meta
                # (and all declared optional arrays) are present for this sample_id.
                has_single = "latent.npy" in parts
                has_paired = "chosen.npy" in parts and "rejected.npy" in parts
                if (has_single or has_paired) and "prompt.npy" in parts and "meta.json" in parts:
                    try:
                        meta_obj = json.loads(parts["meta.json"].decode("utf-8"))
                    except (json.JSONDecodeError, UnicodeDecodeError, TypeError) as exc:
                        raise ContractValidationError(
                            f"Corrupt meta.json in shard for sample '{matched_sid}': {exc}",
                            agent_fix_hint="Re-encode feature shards with valid UTF-8 JSON meta.json.",
                        ) from exc
                    if not isinstance(meta_obj, dict):
                        raise ContractValidationError(
                            f"Expected JSON object in meta.json for sample '{matched_sid}', "
                            f"got {type(meta_obj).__name__}.",
                            agent_fix_hint="Ensure meta.json encodes a JSON dictionary.",
                        )
                    ready = (
                        ("fgpp_cond_shape" not in meta_obj or "fgpp_cond.npy" in parts)
                        and ("mask_shape" not in meta_obj or "mask.npy" in parts)
                        and ("region_masks_shape" not in meta_obj or "region_masks.npy" in parts)
                        and (
                            "segment_weights_shape" not in meta_obj
                            or "segment_weights.npy" in parts
                        )
                    )
                    if ready:
                        completed_parts = pending.pop(matched_sid)
                        sample = _assemble_sample(matched_sid, completed_parts)
                        if sample is not None:
                            if (
                                sample_modulo is None
                                or (sample_idx % sample_modulo[1]) == sample_modulo[0]
                            ):
                                yield sample
                            sample_idx += 1

        # Flush any remaining pending samples in insertion order (e.g. tars without meta.json
        # or out-of-order trailing members).
        for sid, parts in pending.items():
            sample = _assemble_sample(sid, parts)
            if sample is not None:
                if sample_modulo is None or (sample_idx % sample_modulo[1]) == sample_modulo[0]:
                    yield sample
                sample_idx += 1


def _assemble_sample(
    sid: str,
    parts: dict[str, bytes],
) -> dict[str, Any] | None:
    """Assemble a single or paired preference training sample from raw byte parts.

    Returns ``None`` if neither single ``latent`` nor paired ``chosen``/``rejected``
    (alongside ``prompt``) are present.
    """
    latent = None
    chosen = None
    rejected = None
    prompt = None
    fgpp_cond = None
    mask = None
    region_masks = None
    segment_weights = None
    meta: dict[str, Any] = {}

    if "latent.npy" in parts:
        latent = np.load(io.BytesIO(parts["latent.npy"]), allow_pickle=False)
    if "chosen.npy" in parts:
        chosen = np.load(io.BytesIO(parts["chosen.npy"]), allow_pickle=False)
    if "rejected.npy" in parts:
        rejected = np.load(io.BytesIO(parts["rejected.npy"]), allow_pickle=False)
    if "prompt.npy" in parts:
        prompt = np.load(io.BytesIO(parts["prompt.npy"]), allow_pickle=False)
    if "fgpp_cond.npy" in parts:
        fgpp_cond = np.load(
            io.BytesIO(parts["fgpp_cond.npy"]),
            allow_pickle=False,
        )
    if "mask.npy" in parts:
        mask = np.load(io.BytesIO(parts["mask.npy"]), allow_pickle=False)
    if "region_masks.npy" in parts:
        region_masks = np.load(io.BytesIO(parts["region_masks.npy"]), allow_pickle=False)
    if "segment_weights.npy" in parts:
        segment_weights = np.load(io.BytesIO(parts["segment_weights.npy"]), allow_pickle=False)
    if "meta.json" in parts:
        meta = json.loads(
            parts["meta.json"].decode("utf-8"),
        )

    if chosen is not None and rejected is not None and prompt is not None:
        record: dict[str, Any] = {
            "sample_id": sid,
            "sample_type": "preference",
            "chosen": chosen,
            "rejected": rejected,
            "latent": chosen,
            "prompt": prompt,
            "fgpp_cond": fgpp_cond,
            "meta": meta,
        }
        if mask is not None:
            record["mask"] = mask
        if region_masks is not None:
            record["region_masks"] = region_masks
        if segment_weights is not None:
            record["segment_weights"] = segment_weights
        return record

    if latent is not None and prompt is not None:
        record = {
            "sample_id": sid,
            "latent": latent,
            "prompt": prompt,
            "fgpp_cond": fgpp_cond,
            "meta": meta,
        }
        if mask is not None:
            record["mask"] = mask
        if region_masks is not None:
            record["region_masks"] = region_masks
        if segment_weights is not None:
            record["segment_weights"] = segment_weights
        return record
    return None
