"""Tests for PLAN-0151 PR-151-05: WebDataset DriveFS guard/staging & meta.tar + mmap loading."""

from __future__ import annotations

import shutil
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving.vram_manager import VRAMBudgetManager, open_weight_mmap
from synapse.errors import ContractValidationError
from synapse.training.feature_store import (
    FeatureStoreBuilder,
    LinearProjectionEncoder,
    LinearProjectionTextEncoder,
    is_drive_fuse_path,
    iter_feature_shards,
    stage_feature_shards_to_nvme,
)


def _create_meta_tar(tar_path: Path, files: dict[str, bytes]) -> None:
    with tarfile.open(tar_path, "w") as tf:
        for name, payload in files.items():
            tmp_file = tar_path.parent / f".tmp_{Path(name).name}"
            tmp_file.write_bytes(payload)
            tf.add(tmp_file, arcname=name)
            tmp_file.unlink()


class TestPlan0151StorageGuards:
    def test_neg_151_05_drive_fuse_direct_read_blocked_without_stage_dir(self) -> None:
        drive_shard = Path("/content/drive/MyDrive/dervgen/data/shards/shard_000.tar")
        assert is_drive_fuse_path(drive_shard)
        with pytest.raises(ContractValidationError, match="NEG-151-05"):
            list(iter_feature_shards([drive_shard]))

    def test_stage_and_stream_feature_shards_via_nvme(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Build a valid WebDataset tar shard locally first.
        builder = FeatureStoreBuilder(
            LinearProjectionEncoder(),
            LinearProjectionTextEncoder(),
        )
        rng = np.random.RandomState(7)
        builder.add_sample(
            sample_id="s_000",
            video_frames=rng.randint(0, 256, (17, 32, 32, 3), dtype=np.uint8),
            caption="sunset ocean wave",
        )
        local_shards = builder.build_shards(tmp_path / "src_shards")
        shard_bytes = local_shards[0].read_bytes()

        fake_drive_shard = Path("/content/drive/MyDrive/dervgen/data/shards/shard_00000.tar")
        nvme_stage = tmp_path / "nvme_shards"
        rclone_cmds: list[list[str]] = []

        class _Proc:
            returncode = 0

        def _fake_which(name: str) -> str | None:
            return "/usr/bin/rclone" if name == "rclone" else None

        monkeypatch.setattr(shutil, "which", _fake_which)

        def fake_run(cmd: list[str], **kwargs: Any) -> _Proc:
            rclone_cmds.append(cmd)
            dst = Path(cmd[cmd.index("copyto") + 2])
            dst.write_bytes(shard_bytes)
            return _Proc()

        monkeypatch.setattr("synapse.training.feature_store.subprocess.run", fake_run)

        samples = list(
            iter_feature_shards(
                [fake_drive_shard],
                stage_dir=nvme_stage,
                drive_remote="gdrive",
            )
        )
        assert len(samples) == 1
        assert samples[0]["sample_id"] == "s_000"
        assert len(rclone_cmds) == 1
        assert "--drive-chunk-size" in rclone_cmds[0]

        # Second stage hits NVMe cache with zero remote pulls.
        staged_again = stage_feature_shards_to_nvme(
            [fake_drive_shard],
            nvme_stage,
            drive_remote="gdrive",
        )
        assert staged_again == [nvme_stage / "shard_00000.tar"]
        assert len(rclone_cmds) == 1

    def test_vram_manager_stage_model_bundle_meta_tar_and_mmap(self, tmp_path: Path) -> None:
        nvme_cache = tmp_path / "nvme_models"
        nvme_cache.mkdir()
        meta_tar = tmp_path / "meta_bundle.tar"
        _create_meta_tar(
            meta_tar,
            {
                "config.json": b'{"model_type":"wan2.1"}',
                "tokenizer/vocab.json": b"{}",
            },
        )
        weight_path = tmp_path / "diffusion_pytorch_model.safetensors"
        weight_payload = b'{"__metadata__":{"format":"pt"}}' + b"\x01\x02\x03\x04" * 256
        weight_path.write_bytes(weight_payload)

        mgr = VRAMBudgetManager(
            max_vram_gb=14.5,
            nvme_cache_dir=nvme_cache,
            nvme_min_free_gb=0.0,
            cuda_cleanup_hook=lambda: None,
        )
        layout = mgr.stage_model_bundle(
            "wan2.1-i2v",
            meta_bundle_tar=meta_tar,
            weight_files=[weight_path],
            mmap_weights=True,
        )
        try:
            assert (layout.meta_dir / "config.json").read_bytes() == b'{"model_type":"wan2.1"}'
            assert (layout.meta_dir / "tokenizer" / "vocab.json").is_file()
            assert len(layout.mmap_views) == 1
            assert bytes(layout.mmap_views[0][:32]) == weight_payload[:32]
            assert "wan2.1-i2v" in mgr.snapshot()["nvme_cached"]
        finally:
            layout.close()

    def test_compressed_weight_archive_rejected_for_mmap(self, tmp_path: Path) -> None:
        bad_weight = tmp_path / "weights.tar.gz"
        bad_weight.write_bytes(b"fake_gz")
        with pytest.raises(ValueError, match="compressed"):
            open_weight_mmap(bad_weight)
