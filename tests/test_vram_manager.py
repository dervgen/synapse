"""Tests for VRAMBudgetManager and ephemeral rclone credential wiping (RFC 0099 PR-137-09)."""

from __future__ import annotations

import os
import stat
import tempfile
import unittest
from pathlib import Path

from dervgen_serving.vram_manager import (
    InsufficientVramError,
    VRAMBudgetManager,
    VramBusyRetryError,
    ephemeral_rclone_config,
)


class TestVRAMBudgetManager(unittest.TestCase):
    def test_g099_03_t4_four_model_rotation_zero_oom(self) -> None:
        mgr = VRAMBudgetManager.for_profile("colab-t4", cuda_cleanup_hook=lambda: None)
        sequence = [
            ("flux", 10.5),
            ("instantmesh", 9.0),
            ("triposg", 12.8),
            ("unirig", 9.8),
        ]
        for model_id, vram_gb in sequence:
            with mgr.pin_model(model_id, vram_gb) as slot:
                self.assertEqual(slot.model_id, model_id)
                self.assertLessEqual(mgr.used_vram_gb(), 14.5)
        self.assertLessEqual(mgr.peak_vram_gb() / 16.0, 0.92)
        self.assertGreaterEqual(mgr.eviction_count(), 3)

    def test_neg099_07_t4_rejects_oversized_non_offload_model(self) -> None:
        mgr = VRAMBudgetManager.for_profile("colab-t4", cuda_cleanup_hook=lambda: None)
        with self.assertRaises(InsufficientVramError):
            mgr.acquire_model("hunyuan3d", 19.5, allow_offload=False)

    def test_pinned_model_cannot_be_evicted(self) -> None:
        mgr = VRAMBudgetManager(max_vram_gb=14.5, cuda_cleanup_hook=lambda: None)
        mgr.acquire_model("trellis", 12.0)
        with self.assertRaises(VramBusyRetryError):
            mgr.acquire_model("triposg", 10.0)
        mgr.release_model("trellis")
        mgr.acquire_model("triposg", 10.0)
        self.assertEqual(mgr.snapshot()["loaded_models"], ["triposg"])

    def test_fragmentation_watchdog_flags_graceful_restart(self) -> None:
        # Simulate 2.0 GiB leaked residual VRAM on every eviction.
        mgr = VRAMBudgetManager(
            max_vram_gb=14.5,
            fragmentation_threshold_gb=1.5,
            fragmentation_limit_switches=3,
            allocated_vram_probe=lambda: 2.0,
            cuda_cleanup_hook=lambda: None,
        )
        for mid in ("m1", "m2", "m3", "m4"):
            with mgr.pin_model(mid, 10.0):
                pass
        self.assertTrue(mgr.needs_graceful_restart)

    def test_nvme_lru_eviction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            for mid in ("old_model", "new_model"):
                (cache_dir / mid).mkdir()
                (cache_dir / mid / "weights.safetensors").write_bytes(b"1234")
            mgr = VRAMBudgetManager(
                max_vram_gb=22.5,
                nvme_cache_dir=cache_dir,
                nvme_min_free_gb=12.0,
                cuda_cleanup_hook=lambda: None,
            )
            mgr.mark_nvme_cached("old_model")
            mgr.mark_nvme_cached("new_model")
            evicted = mgr.evict_nvme_lru_if_needed(free_space_gb_override=5.0)
            self.assertEqual(evicted, ["old_model"])
            self.assertFalse((cache_dir / "old_model").exists())
            self.assertTrue((cache_dir / "new_model").exists())

    def test_neg099_03_ephemeral_rclone_config_wiped_on_exception(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            conf = Path(tmp) / ".rclone_drive.conf"
            with self.assertRaises(RuntimeError):
                with ephemeral_rclone_config(conf, "[gdrive]\ntype = drive\ntoken = secret\n"):
                    self.assertTrue(conf.exists())
                    mode = stat.S_IMODE(os.stat(conf).st_mode)
                    self.assertEqual(mode, 0o600)
                    raise RuntimeError("simulated pull interruption")
            self.assertFalse(conf.exists())


if __name__ == "__main__":
    unittest.main()
