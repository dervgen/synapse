"""Single-GPU LRU VRAM slot manager and ephemeral Drive credential guard (RFC 0099).

Implements DESIGN-0099-01 §3.1:
- L1 VRAM slot pool (OrderedDict LRU) with strict T4/L4/A100 budgets (INV-099-06)
- L2 NVMe cache eviction guard (<12 GiB free triggers LRU dir eviction)
- Fragmentation watchdog (3 consecutive switches with >1.5 GiB residual flags graceful restart)
- Ephemeral rclone config context manager (chmod 0600 + guaranteed wipe on exit/exception/SIGINT, NEG-099-03)
"""

from __future__ import annotations

import atexit
import contextlib
import gc
import importlib
import mmap
import os
import shutil
import signal
import tarfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any


class InsufficientVramError(RuntimeError):
    """Raised when a model's required VRAM exceeds device budget and offload is disabled (NEG-099-07)."""

    error_code: str = "ERR_INSUFFICIENT_VRAM"


class VramBusyRetryError(RuntimeError):
    """Raised when all resident VRAM slots are pinned by in-flight jobs."""

    error_code: str = "ERR_VRAM_BUSY_RETRY"


@dataclass(frozen=True)
class GpuBudgetProfile:
    """Hardware VRAM budget profile (91% safety ceiling per DESIGN-0099-01 §1)."""

    name: str
    physical_vram_gb: float
    safe_budget_gb: float
    prefer_bf16: bool


GPU_BUDGET_PROFILES: dict[str, GpuBudgetProfile] = {
    "colab-t4": GpuBudgetProfile("NVIDIA T4", 16.0, 14.5, False),
    "colab-l4": GpuBudgetProfile("NVIDIA L4", 24.0, 22.5, True),
    "colab-a100-40g": GpuBudgetProfile("NVIDIA A100-40G", 40.0, 37.0, True),
    "colab-a100-80g": GpuBudgetProfile("NVIDIA A100-80G", 80.0, 74.0, True),
}

_GPU_PROFILE_ALIASES: dict[str, str] = {
    "t4": "colab-t4",
    "colab-t4": "colab-t4",
    "l4": "colab-l4",
    "colab-l4": "colab-l4",
    "a100": "colab-a100-40g",
    "a100-40g": "colab-a100-40g",
    "colab-a100-40g": "colab-a100-40g",
    "a100-80g": "colab-a100-80g",
    "colab-a100-80g": "colab-a100-80g",
}


def resolve_gpu_budget_profile(gpu_profile: str | None = None) -> tuple[str, float]:
    """Resolve ``(profile_name, safe_budget_gb)`` from explicit profile, env, or CUDA probe.

    Supports ``auto`` (default), ``t4``, ``l4``, ``a100`` (plus canonical ``colab-*`` keys).
    In ``auto`` mode, probes ``torch.cuda`` total VRAM and applies the 91% safety ceiling;
    falls back to ``colab-l4`` (22.5 GiB) when CUDA is unavailable.
    """
    raw = (
        gpu_profile
        if gpu_profile is not None and gpu_profile.strip()
        else os.environ.get("DERVGEN_GPU_PROFILE", "auto")
    )
    key = raw.strip().lower() or "auto"
    if key != "auto":
        canonical = _GPU_PROFILE_ALIASES.get(key)
        if canonical is None:
            supported = ", ".join(("auto", "t4", "l4", "a100"))
            raise ValueError(
                f"Unsupported GPU profile {raw!r}; expected one of: {supported} "
                f"(or canonical keys {sorted(GPU_BUDGET_PROFILES)})"
            )
        return canonical, GPU_BUDGET_PROFILES[canonical].safe_budget_gb

    try:
        import importlib

        torch = importlib.import_module("torch")
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            total_gb = float(props.total_memory) / float(1024**3)
            if total_gb >= 70.0:
                return "colab-a100-80g", GPU_BUDGET_PROFILES["colab-a100-80g"].safe_budget_gb
            if total_gb >= 35.0:
                return "colab-a100-40g", GPU_BUDGET_PROFILES["colab-a100-40g"].safe_budget_gb
            if total_gb >= 20.0:
                return "colab-l4", GPU_BUDGET_PROFILES["colab-l4"].safe_budget_gb
            if total_gb >= 12.0:
                return "colab-t4", GPU_BUDGET_PROFILES["colab-t4"].safe_budget_gb
            return "auto", round(max(1.0, total_gb * 0.91), 2)
    except Exception:
        pass
    return "colab-l4", GPU_BUDGET_PROFILES["colab-l4"].safe_budget_gb


@dataclass
class LoadedModelSlot:
    """Resident L1 VRAM slot tracked by VRAMBudgetManager."""

    model_id: str
    estimated_vram_gb: float
    handle: Any
    last_used_ts: float = field(default_factory=time.monotonic)
    active_refs: int = 0
    offloaded: bool = False
    unload_hook: Callable[[Any], None] | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class ModelBundleLayout:
    """Zero-copy mmap model weights + extracted metadata directory (PLAN-0151 PR-151-05)."""

    model_id: str
    meta_dir: Path
    weight_paths: tuple[Path, ...]
    mmap_views: tuple[mmap.mmap | memoryview, ...]
    uses_pak_mmap: bool = False
    _closers: tuple[Callable[[], None], ...] = field(default=(), repr=False, compare=False)

    def close(self) -> None:
        """Release open memory mappings and underlying descriptors cleanly."""
        for closer in self._closers:
            closer()


def _assert_no_symlink_components(rel_posix: str, root: Path) -> None:
    cur = root
    for part in PurePosixPath(rel_posix).parts:
        if part in {"", "."}:
            continue
        cur = cur / part
        if os.path.islink(cur):
            raise ValueError(f"Blocked two-step symlink traversal in meta bundle: {cur}")


def _safe_extract_meta_tar(tar_path: Path, meta_dir: Path) -> Path:
    """Safely extract `meta_bundle.tar` atomically via temp staging, rejecting links & traversal."""
    meta_dir.parent.mkdir(parents=True, exist_ok=True)
    unpack_tmp = (
        meta_dir.parent / f".{meta_dir.name}.{os.getpid()}.{threading.get_ident()}.meta_tmp"
    )
    shutil.rmtree(unpack_tmp, ignore_errors=True)
    unpack_tmp.mkdir(parents=True, exist_ok=True)
    unpack_root = unpack_tmp.resolve()
    try:
        with tarfile.open(tar_path, "r:*") as tf:
            for member in tf.getmembers():
                norm = member.name.replace("\\", "/").strip()
                if norm in {"", ".", "./"}:
                    continue
                if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
                    raise ValueError(f"Unsafe path traversal entry in meta bundle: {member.name!r}")
                member_path = PurePosixPath(norm)
                if ".." in member_path.parts:
                    raise ValueError(f"Unsafe path traversal entry in meta bundle: {member.name!r}")
                if (
                    member.issym()
                    or member.islnk()
                    or member.isdev()
                    or member.ischr()
                    or member.isblk()
                    or member.isfifo()
                ):
                    raise ValueError(
                        f"Blocked unsafe non-regular tar member in meta bundle: {member.name!r}"
                    )
                parent_rel = member_path.parent.as_posix()
                if parent_rel not in {"", "."}:
                    _assert_no_symlink_components(parent_rel, unpack_root)
                target = (unpack_root / norm).resolve()
                if target != unpack_root and unpack_root not in target.parents:
                    raise ValueError(f"Escaping archive path in meta bundle: {member.name!r}")
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src_f = tf.extractfile(member)
                    if src_f is not None:
                        with src_f, target.open("wb") as out_f:
                            shutil.copyfileobj(src_f, out_f)
        if meta_dir.exists() or meta_dir.is_symlink():
            if meta_dir.is_symlink() or meta_dir.is_file():
                meta_dir.unlink()
            else:
                shutil.rmtree(meta_dir)
        os.replace(unpack_tmp, meta_dir)
    finally:
        shutil.rmtree(unpack_tmp, ignore_errors=True)
    return meta_dir


@dataclass
class _PakReaderEntry:
    """Thread-safe refcounted open PakArchiveReader cache entry."""

    reader: Any
    refcount: int = 0
    stale: bool = False


class _PakReaderPool:
    """Process-local LRU + refcounted pool of open ``PakArchiveReader`` instances."""

    def __init__(self, max_cached: int = 16) -> None:
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, int, int], _PakReaderEntry] = OrderedDict()
        self._by_realpath: dict[str, tuple[str, int, int]] = {}
        self._max_cached = max(1, int(max_cached))

    def acquire(self, path: Path) -> tuple[tuple[str, int, int], _PakReaderEntry]:
        """Return an open ``PakArchiveReader`` slot keyed by canonical path and stat stamp."""
        real_path = os.path.realpath(str(path))
        st = os.stat(real_path)
        key = (real_path, int(st.st_mtime_ns), int(st.st_size))
        stale_to_close: list[Any] = []

        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                entry.refcount += 1
                self._entries.move_to_end(key)
                return key, entry

            prev_key = self._by_realpath.get(real_path)
            if prev_key is not None and prev_key != key:
                prev_entry = self._entries.pop(prev_key, None)
                if prev_entry is not None:
                    prev_entry.stale = True
                    if prev_entry.refcount == 0:
                        stale_to_close.append(prev_entry.reader)

            while len(self._entries) >= self._max_cached:
                evict_key = next(
                    (k for k, v in self._entries.items() if v.refcount == 0),
                    None,
                )
                if evict_key is None:
                    break
                evict_entry = self._entries.pop(evict_key)
                if self._by_realpath.get(evict_key[0]) == evict_key:
                    self._by_realpath.pop(evict_key[0], None)
                evict_entry.stale = True
                stale_to_close.append(evict_entry.reader)

        for old_reader in stale_to_close:
            with contextlib.suppress(Exception):
                old_reader.close()

        aether_fs = importlib.import_module("aether.fs")

        new_reader = aether_fs.PakArchiveReader()
        new_reader.open(real_path)

        created_duplicate_to_close: Any | None = None
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                existing.refcount += 1
                self._entries.move_to_end(key)
                created_duplicate_to_close = new_reader
                chosen_entry = existing
            else:
                chosen_entry = _PakReaderEntry(reader=new_reader, refcount=1, stale=False)
                self._entries[key] = chosen_entry
                self._by_realpath[real_path] = key

        if created_duplicate_to_close is not None:
            with contextlib.suppress(Exception):
                created_duplicate_to_close.close()

        return key, chosen_entry

    def release(self, key: tuple[str, int, int], entry: _PakReaderEntry) -> None:
        """Decrement refcount for ``entry`` and close if invalidated and unreferenced."""
        reader_to_close: Any | None = None
        with self._lock:
            if entry.refcount > 0:
                entry.refcount -= 1
            if entry.stale and entry.refcount == 0:
                reader_to_close = entry.reader
        if reader_to_close is not None:
            with contextlib.suppress(Exception):
                reader_to_close.close()

    def clear(self, path: Path | str | None = None) -> None:
        """Close all idle cached readers (optionally scoped to ``path``)."""
        target_real = os.path.realpath(str(path)) if path is not None else None
        to_close: list[Any] = []
        with self._lock:
            keys = [
                k for k in list(self._entries.keys()) if target_real is None or k[0] == target_real
            ]
            for k in keys:
                entry = self._entries.pop(k)
                if self._by_realpath.get(k[0]) == k:
                    self._by_realpath.pop(k[0], None)
                entry.stale = True
                if entry.refcount == 0:
                    to_close.append(entry.reader)
        for r in to_close:
            with contextlib.suppress(Exception):
                r.close()

    def reset_after_fork(self) -> None:
        """Reset inherited pool state after POSIX fork without closing parent FDs/mmaps."""
        self._lock = threading.Lock()
        self._entries.clear()
        self._by_realpath.clear()


_PAK_READER_POOL = _PakReaderPool()
atexit.register(_PAK_READER_POOL.clear)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_PAK_READER_POOL.reset_after_fork)


def clear_pak_reader_cache(path: Path | str | None = None) -> None:
    """Release cached open ``PakArchiveReader`` descriptors (optionally scoped to one archive)."""
    _PAK_READER_POOL.clear(path)


def open_weight_mmap(
    path: Path,
    *,
    pak_entry: str | None = None,
    pak_reader: Any | None = None,
    cache_reader: bool = True,
) -> tuple[mmap.mmap | memoryview, Callable[[], None]]:
    """Map a single weight file (or uncompressed PAK v5 entry) read-only with zero payload copies."""
    low = path.name.lower()
    if low.endswith((".tar.gz", ".tgz", ".zip")):
        raise ValueError(
            f"Refusing mmap on compressed weight archive '{path.name}'; "
            "keep .safetensors/.bin uncompressed for zero-copy mmap."
        )
    if low.endswith((".pak", ".flpk")) and pak_entry is not None:
        if pak_reader is not None:
            view = pak_reader.view_entry(pak_entry)
            mv = memoryview(view)
            return mv, mv.release

        try:
            aether_fs = importlib.import_module("aether.fs")
        except ImportError as exc:
            raise RuntimeError(
                "aether.fs extension is required to memory-map entries inside .pak/.flpk"
            ) from exc

        if cache_reader:
            key, entry = _PAK_READER_POOL.acquire(path)
            try:
                view = entry.reader.view_entry(pak_entry)
                mv = memoryview(view)
            except Exception:
                _PAK_READER_POOL.release(key, entry)
                raise

            def _close_cached_pak() -> None:
                try:
                    mv.release()
                finally:
                    _PAK_READER_POOL.release(key, entry)

            return mv, _close_cached_pak

        reader = aether_fs.PakArchiveReader()
        reader.open(os.path.realpath(str(path)))
        try:
            view = reader.view_entry(pak_entry)
            mv = memoryview(view)
        except Exception:
            with contextlib.suppress(Exception):
                reader.close()
            raise

        def _close_pak() -> None:
            try:
                mv.release()
            finally:
                reader.close()

        return mv, _close_pak

    fh = path.open("rb")
    try:
        file_size = path.stat().st_size
        if file_size == 0:
            raise ValueError(f"Cannot mmap empty weight file: {path}")
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    except Exception:
        fh.close()
        raise

    def _close_mmap() -> None:
        try:
            mm.close()
        finally:
            fh.close()

    return mm, _close_mmap


class VRAMBudgetManager:
    """Thread-safe single-GPU L1 VRAM LRU slot manager & L2 NVMe cache coordinator."""

    def __init__(
        self,
        *,
        max_vram_gb: float = 14.5,
        nvme_cache_dir: Path | None = None,
        nvme_min_free_gb: float = 12.0,
        fragmentation_threshold_gb: float = 1.5,
        fragmentation_limit_switches: int = 3,
        allocated_vram_probe: Callable[[], float] | None = None,
        cuda_cleanup_hook: Callable[[], None] | None = None,
        on_evict: Callable[[str], None] | None = None,
    ) -> None:
        if max_vram_gb <= 0:
            raise ValueError("max_vram_gb must be positive")
        self.max_vram_gb = float(max_vram_gb)
        self.nvme_cache_dir = nvme_cache_dir
        self.nvme_min_free_gb = float(nvme_min_free_gb)
        self.fragmentation_threshold_gb = float(fragmentation_threshold_gb)
        self.fragmentation_limit_switches = int(fragmentation_limit_switches)
        self._allocated_vram_probe = allocated_vram_probe
        self._cuda_cleanup_hook = cuda_cleanup_hook or self._default_cuda_cleanup
        self._on_evict = on_evict

        self._lock = threading.Lock()
        self._vram_slots: OrderedDict[str, LoadedModelSlot] = OrderedDict()
        self._nvme_cached: OrderedDict[str, float] = OrderedDict()
        self._peak_vram_gb: float = 0.0
        self._eviction_count: int = 0
        self._consecutive_frag_switches: int = 0
        self.needs_graceful_restart: bool = False

    @classmethod
    def for_profile(
        cls,
        profile_name: str,
        *,
        nvme_cache_dir: Path | None = None,
        allocated_vram_probe: Callable[[], float] | None = None,
        cuda_cleanup_hook: Callable[[], None] | None = None,
    ) -> VRAMBudgetManager:
        prof = GPU_BUDGET_PROFILES.get(profile_name.strip().lower())
        if prof is None:
            raise ValueError(f"Unknown GPU budget profile: {profile_name!r}")
        return cls(
            max_vram_gb=prof.safe_budget_gb,
            nvme_cache_dir=nvme_cache_dir,
            allocated_vram_probe=allocated_vram_probe,
            cuda_cleanup_hook=cuda_cleanup_hook,
        )

    @staticmethod
    def _default_cuda_cleanup() -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except Exception:
            pass

    def _used_vram_locked(self) -> float:
        return sum(slot.estimated_vram_gb for slot in self._vram_slots.values())

    def used_vram_gb(self) -> float:
        with self._lock:
            return self._used_vram_locked()

    def free_vram_gb(self) -> float:
        with self._lock:
            return max(0.0, self.max_vram_gb - self._used_vram_locked())

    def peak_vram_gb(self) -> float:
        with self._lock:
            return self._peak_vram_gb

    def eviction_count(self) -> int:
        with self._lock:
            return self._eviction_count

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            used = self._used_vram_locked()
            return {
                "max_vram_gb": self.max_vram_gb,
                "used_vram_gb": round(used, 3),
                "free_vram_gb": round(max(0.0, self.max_vram_gb - used), 3),
                "peak_vram_gb": round(self._peak_vram_gb, 3),
                "loaded_models": list(self._vram_slots.keys()),
                "nvme_cached": list(self._nvme_cached.keys()),
                "eviction_count": self._eviction_count,
                "needs_graceful_restart": self.needs_graceful_restart,
            }

    def mark_nvme_cached(self, model_id: str) -> None:
        with self._lock:
            self._nvme_cached[model_id] = time.monotonic()
            self._nvme_cached.move_to_end(model_id)

    def stage_model_bundle(
        self,
        model_id: str,
        meta_bundle_tar: Path | None = None,
        weight_files: Sequence[Path] = (),
        *,
        meta_dir: Path | None = None,
        pak_entry_map: dict[Path, str] | None = None,
        mmap_weights: bool = True,
        cleanup_meta_tar: bool = False,
    ) -> ModelBundleLayout:
        """Stage split `meta_bundle.tar` + single-file zero-copy `mmap` weights (PLAN-0151)."""
        target_meta = meta_dir or (
            (self.nvme_cache_dir / model_id / "meta")
            if self.nvme_cache_dir is not None
            else (
                (meta_bundle_tar.parent / f"{model_id}_meta")
                if meta_bundle_tar is not None
                else Path(model_id)
            )
        )
        if meta_bundle_tar is not None:
            _safe_extract_meta_tar(Path(meta_bundle_tar), target_meta)
            if cleanup_meta_tar:
                Path(meta_bundle_tar).unlink(missing_ok=True)
        else:
            target_meta.mkdir(parents=True, exist_ok=True)

        views: list[mmap.mmap | memoryview] = []
        closers: list[Callable[[], None]] = []
        used_pak = False
        resolved_weights = tuple(Path(p) for p in weight_files)
        try:
            if mmap_weights:
                for wp in resolved_weights:
                    entry_name = pak_entry_map.get(wp) if pak_entry_map else None
                    if entry_name is not None:
                        used_pak = True
                    mv, closer = open_weight_mmap(wp, pak_entry=entry_name)
                    views.append(mv)
                    closers.append(closer)
        except Exception:
            for closer in closers:
                closer()
            raise

        self.mark_nvme_cached(model_id)
        self.evict_nvme_lru_if_needed()
        return ModelBundleLayout(
            model_id=model_id,
            meta_dir=target_meta,
            weight_paths=resolved_weights,
            mmap_views=tuple(views),
            uses_pak_mmap=used_pak,
            _closers=tuple(closers),
        )

    def _pick_unpinned_lru_locked(self) -> str | None:
        for mid, slot in self._vram_slots.items():
            if slot.active_refs == 0:
                return mid
        return None

    def _evict_from_vram_locked(self, model_id: str) -> None:
        slot = self._vram_slots.pop(model_id)
        handle = slot.handle
        with contextlib.suppress(Exception):
            if slot.unload_hook is not None:
                slot.unload_hook(handle)
            elif hasattr(handle, "unload") and callable(handle.unload):
                handle.unload()
            elif hasattr(handle, "close") and callable(handle.close):
                handle.close()
            elif hasattr(handle, "to") and callable(handle.to):
                handle.to("cpu")
        del handle, slot.handle
        if self._on_evict is not None:
            self._on_evict(model_id)
        self._eviction_count += 1
        self._cuda_cleanup_hook()

        if self._allocated_vram_probe is not None:
            expected_used = self._used_vram_locked()
            actual_used = float(self._allocated_vram_probe())
            residual = actual_used - expected_used
            if residual > self.fragmentation_threshold_gb:
                self._consecutive_frag_switches += 1
                if self._consecutive_frag_switches >= self.fragmentation_limit_switches:
                    self.needs_graceful_restart = True
            else:
                self._consecutive_frag_switches = 0

    def acquire_model(
        self,
        model_id: str,
        required_gb: float,
        *,
        allow_offload: bool = False,
        loader: Callable[[str, bool], Any] | None = None,
        unload_hook: Callable[[Any], None] | None = None,
    ) -> LoadedModelSlot:
        """Acquire and pin a model in L1 VRAM, evicting unpinned LRU slots if needed."""
        req_gb = float(required_gb)
        if req_gb <= 0:
            raise ValueError("required_gb must be positive")

        with self._lock:
            if model_id in self._vram_slots:
                slot = self._vram_slots[model_id]
                slot.active_refs += 1
                slot.last_used_ts = time.monotonic()
                self._vram_slots.move_to_end(model_id)
                return slot

            effective_gb = req_gb
            offloaded = False
            if req_gb > self.max_vram_gb:
                if not allow_offload:
                    raise InsufficientVramError(
                        f"{model_id} requires {req_gb:.1f} GiB > {self.max_vram_gb:.1f} GiB VRAM budget "
                        "(offload disabled)"
                    )
                effective_gb = min(req_gb * 0.65, self.max_vram_gb * 0.90)
                offloaded = True

            while (self.max_vram_gb - self._used_vram_locked()) < effective_gb:
                victim = self._pick_unpinned_lru_locked()
                if victim is None:
                    raise VramBusyRetryError(
                        f"Cannot load {model_id}: all resident models are pinned by active jobs"
                    )
                self._evict_from_vram_locked(victim)

            handle = loader(model_id, offloaded) if loader is not None else {"model_id": model_id}
            slot = LoadedModelSlot(
                model_id=model_id,
                estimated_vram_gb=effective_gb,
                handle=handle,
                last_used_ts=time.monotonic(),
                active_refs=1,
                offloaded=offloaded,
                unload_hook=unload_hook,
            )
            self._vram_slots[model_id] = slot
            self._nvme_cached[model_id] = slot.last_used_ts
            self._nvme_cached.move_to_end(model_id)
            used = self._used_vram_locked()
            if used > self._peak_vram_gb:
                self._peak_vram_gb = used
            return slot

    def release_model(self, model_id: str) -> None:
        with self._lock:
            slot = self._vram_slots.get(model_id)
            if slot is not None and slot.active_refs > 0:
                slot.active_refs -= 1
                slot.last_used_ts = time.monotonic()

    @contextlib.contextmanager
    def pin_model(
        self,
        model_id: str,
        required_gb: float,
        *,
        allow_offload: bool = False,
        loader: Callable[[str, bool], Any] | None = None,
        unload_hook: Callable[[Any], None] | None = None,
    ) -> Iterator[LoadedModelSlot]:
        slot = self.acquire_model(
            model_id,
            required_gb,
            allow_offload=allow_offload,
            loader=loader,
            unload_hook=unload_hook,
        )
        try:
            yield slot
        finally:
            self.release_model(model_id)

    def evict_nvme_lru_if_needed(self, *, free_space_gb_override: float | None = None) -> list[str]:
        """Evict oldest unpinned L2 NVMe model directories when free disk drops below threshold."""
        if self.nvme_cache_dir is None or not self.nvme_cache_dir.exists():
            return []
        if free_space_gb_override is not None:
            free_gb = float(free_space_gb_override)
        else:
            usage = shutil.disk_usage(self.nvme_cache_dir)
            free_gb = usage.free / (1024**3)
        if free_gb >= self.nvme_min_free_gb:
            return []

        evicted: list[str] = []
        with self._lock:
            pinned = {mid for mid, slot in self._vram_slots.items() if slot.active_refs > 0}
            candidates = [mid for mid in list(self._nvme_cached.keys()) if mid not in pinned]
            for mid in candidates:
                target = self.nvme_cache_dir / mid
                if target.exists() and target.is_dir():
                    shutil.rmtree(target, ignore_errors=True)
                self._nvme_cached.pop(mid, None)
                evicted.append(mid)
                if free_space_gb_override is not None:
                    break
                usage = shutil.disk_usage(self.nvme_cache_dir)
                if usage.free / (1024**3) >= self.nvme_min_free_gb:
                    break
        return evicted


def _secure_wipe_file(path: Path) -> None:
    """Overwrite file bytes with zeros before unlinking (NEG-099-03)."""
    try:
        if path.exists() and path.is_file():
            size = path.stat().st_size
            if size > 0:
                with path.open("r+b") as fh:
                    fh.write(b"\x00" * size)
                    fh.flush()
                    os.fsync(fh.fileno())
            path.unlink(missing_ok=True)
    except OSError:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


@contextlib.contextmanager
def ephemeral_rclone_config(conf_path: Path, config_content: str) -> Iterator[Path]:
    """Create a chmod 0600 rclone config and guarantee secure deletion on exit/exception/SIGINT.

    Satisfies INV-099-12 and NEG-099-03.
    """
    conf_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(conf_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.chmod(conf_path, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(config_content)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        _secure_wipe_file(conf_path)
        raise

    is_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigint = None
    prev_sigterm = None

    def _signal_cleanup(signum: int, frame: Any) -> None:
        _secure_wipe_file(conf_path)
        if signum == signal.SIGINT:
            raise KeyboardInterrupt("Interrupted during ephemeral rclone pull")
        raise SystemExit(128 + signum)

    if is_main_thread:
        prev_sigint = signal.signal(signal.SIGINT, _signal_cleanup)
        prev_sigterm = signal.signal(signal.SIGTERM, _signal_cleanup)

    try:
        yield conf_path
    finally:
        _secure_wipe_file(conf_path)
        if is_main_thread:
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
