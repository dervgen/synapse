"""Tests for VRAMBudgetManager and ephemeral rclone credential wiping (RFC 0099 PR-137-09)."""

from __future__ import annotations

import os
import stat
import tempfile
import unittest
from pathlib import Path

import pytest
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
                assert slot.model_id == model_id
                assert mgr.used_vram_gb() <= 14.5
        assert mgr.peak_vram_gb() / 16.0 <= 0.92
        assert mgr.eviction_count() >= 3

    def test_neg099_07_t4_rejects_oversized_non_offload_model(self) -> None:
        mgr = VRAMBudgetManager.for_profile("colab-t4", cuda_cleanup_hook=lambda: None)
        with pytest.raises(InsufficientVramError):
            mgr.acquire_model("hunyuan3d", 19.5, allow_offload=False)

    def test_pinned_model_cannot_be_evicted(self) -> None:
        mgr = VRAMBudgetManager(max_vram_gb=14.5, cuda_cleanup_hook=lambda: None)
        mgr.acquire_model("trellis", 12.0)
        with pytest.raises(VramBusyRetryError):
            mgr.acquire_model("triposg", 10.0)
        mgr.release_model("trellis")
        mgr.acquire_model("triposg", 10.0)
        assert mgr.snapshot()["loaded_models"] == ["triposg"]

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
        assert mgr.needs_graceful_restart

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
            assert evicted == ["old_model"]
            assert not (cache_dir / "old_model").exists()
            assert (cache_dir / "new_model").exists()

    def test_neg099_03_ephemeral_rclone_config_wiped_on_exception(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            conf = Path(tmp) / ".rclone_drive.conf"
            with (
                pytest.raises(RuntimeError),
                ephemeral_rclone_config(conf, "[gdrive]\ntype = drive\ntoken = secret\n"),
            ):
                assert conf.exists()
                mode = stat.S_IMODE(os.stat(conf).st_mode)
                assert mode == 384
                raise RuntimeError("simulated pull interruption")
            assert not conf.exists()

    def test_neg_m104_06_gpu_lock_order_shared_embed_and_terminal_job_receipt(self) -> None:
        """NEG-M104-06: concurrent GPU requests serialize cleanly, embed adapters share one service, submit_job returns terminal state."""
        import threading
        import time

        from dervgen_serving.adapters import AdapterMetadata, BaseServingAdapter
        from dervgen_serving.server import ServingEngine

        class _SlowVramAdapter(BaseServingAdapter):
            commercial_allowed = True

            def __init__(self, *, cas_dir: Path, name: str, vram_gb: int) -> None:
                self.meta = AdapterMetadata(
                    service_name=name, model_repo=f"local/{name}", role="test", min_vram_gb=vram_gb
                )
                super().__init__(cas_dir=cas_dir, allow_mock=True)

            def _infer_torch(
                self, inputs: dict[str, object], params: dict[str, object]
            ) -> dict[str, object]:
                _ = (inputs, params)
                time.sleep(0.05)
                return {"ok": True, "service": self.meta.service_name}

            def _infer_synthetic(
                self, inputs: dict[str, object], params: dict[str, object]
            ) -> dict[str, object]:
                return self._infer_torch(inputs, params)

        with tempfile.TemporaryDirectory() as tmp:
            cas_dir = Path(tmp)
            vram = VRAMBudgetManager(max_vram_gb=12.0, cuda_cleanup_hook=lambda: None)
            engine = ServingEngine(
                adapters={
                    "model_a": _SlowVramAdapter(cas_dir=cas_dir, name="model_a", vram_gb=8),
                    "model_b": _SlowVramAdapter(cas_dir=cas_dir, name="model_b", vram_gb=8),
                },
                cas_dir=cas_dir,
                allow_mock=True,
                vram_manager=vram,
            )
            try:
                results: list[tuple[str, int, dict[str, object]]] = []
                lock = threading.Lock()
                barrier = threading.Barrier(2)

                def _call(svc: str) -> None:
                    barrier.wait()
                    code, body = engine.infer(svc, {"inputs": {}, "params": {}})
                    with lock:
                        results.append((svc, code, body))

                t1 = threading.Thread(target=_call, args=("model_a",))
                t2 = threading.Thread(target=_call, args=("model_b",))
                t1.start()
                t2.start()
                t1.join(timeout=5.0)
                t2.join(timeout=5.0)

                assert len(results) == 2
                for svc, code, body in results:
                    assert code == 200, f"{svc} failed with {code}: {body}"

                # submit_job returns real terminal state immediately (never stale "queued")
                jcode, jbody = engine.submit_job("model_a", {"inputs": {}, "params": {}})
                assert jcode == 202
                assert jbody["state"] == "succeeded"
                assert jbody["progress"] == 1.0
            finally:
                engine.close()

            # Shared CatalogEmbeddingService across HTTP route and clip_embed/dinov2_embed adapters
            full_engine = ServingEngine(cas_dir=cas_dir, allow_mock=True)
            try:
                clip_adp = full_engine.adapters["clip_embed"]
                dino_adp = full_engine.adapters["dinov2_embed"]
                assert clip_adp._service() is full_engine.embedding_service  # type: ignore[attr-defined]
                assert dino_adp._embedding_service() is full_engine.embedding_service  # type: ignore[attr-defined]
            finally:
                full_engine.close()


if __name__ == "__main__":
    unittest.main()
