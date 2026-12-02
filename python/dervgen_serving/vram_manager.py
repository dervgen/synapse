"""Single-GPU LRU VRAM slot manager and ephemeral Drive credential guard (RFC 0099).

Implements DESIGN-0099-01 §3.1:
- L1 VRAM slot pool (OrderedDict LRU) with strict T4/L4/A100 budgets (INV-099-06)
- L2 NVMe cache eviction guard (<12 GiB free triggers LRU dir eviction)
- Fragmentation watchdog (3 consecutive switches with >1.5 GiB residual flags graceful restart)
- Ephemeral rclone config context manager (chmod 0600 + guaranteed wipe on exit/exception/SIGINT, NEG-099-03)
"""

from __future__ import annotations

import contextlib
import gc
import os
import shutil
import signal
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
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


@dataclass
class LoadedModelSlot:
    """Resident L1 VRAM slot tracked by VRAMBudgetManager."""

    model_id: str
    estimated_vram_gb: float
    handle: Any
    last_used_ts: float = field(default_factory=time.monotonic)
    active_refs: int = 0
    offloaded: bool = False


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
            import torch  # type: ignore[import-not-found]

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

    def _pick_unpinned_lru_locked(self) -> str | None:
        for mid, slot in self._vram_slots.items():
            if slot.active_refs == 0:
                return mid
        return None

    def _evict_from_vram_locked(self, model_id: str) -> None:
        slot = self._vram_slots.pop(model_id)
        del slot.handle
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
    ) -> Iterator[LoadedModelSlot]:
        slot = self.acquire_model(
            model_id,
            required_gb,
            allow_offload=allow_offload,
            loader=loader,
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
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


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
