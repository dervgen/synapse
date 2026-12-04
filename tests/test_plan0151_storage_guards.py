"""Tests for PLAN-0151 PR-151-05: WebDataset DriveFS guard/staging & meta.tar + mmap loading."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shutil
import struct
import sys
import tarfile
import threading
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving.vram_manager import (
    VRAMBudgetManager,
    clear_pak_reader_cache,
    open_weight_mmap,
)
from synapse.errors import ContractValidationError
from synapse.training.feature_store import (
    FeatureStoreBuilder,
    LinearProjectionEncoder,
    LinearProjectionTextEncoder,
    is_drive_fuse_path,
    iter_feature_shards,
    stage_feature_shards_to_nvme,
)


def _write_valid_safetensors(path: Path, tensors: dict[str, np.ndarray[Any, Any]]) -> None:
    """Serialize numpy arrays into standard HuggingFace .safetensors binary format."""
    dtype_codes = {
        np.dtype(np.float16): "F16",
        np.dtype(np.float32): "F32",
        np.dtype(np.int64): "I64",
    }
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    body = bytearray()
    for name, arr in tensors.items():
        contig = np.ascontiguousarray(arr)
        raw = contig.tobytes()
        start = len(body)
        body.extend(raw)
        header[name] = {
            "dtype": dtype_codes[contig.dtype],
            "shape": list(contig.shape),
            "data_offsets": [start, len(body)],
        }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body))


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
        assert "--multi-thread-streams" in rclone_cmds[0]
        assert "--multi-thread-cutoff" in rclone_cmds[0]
        assert "--drive-chunk-size" not in rclone_cmds[0]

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

    def test_valid_safetensors_binary_mmap_zero_copy_slices(self, tmp_path: Path) -> None:
        w1 = np.arange(128, dtype=np.float16).reshape(8, 16)
        w2 = np.linspace(-1.0, 1.0, 64, dtype=np.float32).reshape(4, 16)
        sf_path = tmp_path / "model.safetensors"
        _write_valid_safetensors(sf_path, {"proj.weight": w1, "norm.scale": w2})

        mm_view, closer = open_weight_mmap(sf_path)
        flat_w1: np.ndarray[Any, Any] | None = None
        flat_w2: np.ndarray[Any, Any] | None = None
        try:
            hdr_len = struct.unpack("<Q", mm_view[:8])[0]
            hdr = json.loads(bytes(mm_view[8 : 8 + hdr_len]).decode("utf-8"))
            data_base = 8 + hdr_len
            s0, e0 = hdr["proj.weight"]["data_offsets"]
            flat_w1 = np.frombuffer(mm_view, dtype=np.float16, count=w1.size, offset=data_base + s0)
            assert isinstance(flat_w1.base, memoryview) and flat_w1.base.obj is mm_view
            assert np.array_equal(flat_w1.reshape(w1.shape), w1)
            assert e0 - s0 == w1.nbytes
            s1, e1 = hdr["norm.scale"]["data_offsets"]
            flat_w2 = np.frombuffer(mm_view, dtype=np.float32, count=w2.size, offset=data_base + s1)
            assert isinstance(flat_w2.base, memoryview) and flat_w2.base.obj is mm_view
            assert np.allclose(flat_w2.reshape(w2.shape), w2)
            assert e1 - s1 == w2.nbytes
        finally:
            flat_w1 = None
            flat_w2 = None
            closer()

        try:
            import safetensors
        except ImportError:
            pass
        else:
            with safetensors.safe_open(str(sf_path), framework="numpy") as f:
                assert np.array_equal(f.get_tensor("proj.weight"), w1)
                assert np.allclose(f.get_tensor("norm.scale"), w2)

    def test_concurrent_four_worker_shard_staging_and_streaming(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        builder = FeatureStoreBuilder(
            LinearProjectionEncoder(),
            LinearProjectionTextEncoder(),
            max_shard_bytes=1024,
        )
        rng = np.random.RandomState(11)
        expected_ids: set[str] = set()
        for idx in range(8):
            sid = f"sample_{idx:03d}"
            expected_ids.add(sid)
            builder.add_sample(
                sample_id=sid,
                video_frames=rng.randint(0, 256, (9, 16, 16, 3), dtype=np.uint8),
                caption=f"clip {idx}",
            )
        local_shards = builder.build_shards(tmp_path / "src_shards")
        assert len(local_shards) >= 2

        fake_drive_shards = [
            Path(f"/content/drive/MyDrive/dervgen/data/shards/{p.name}") for p in local_shards
        ]
        by_name = {p.name: p.read_bytes() for p in local_shards}
        nvme_stage = tmp_path / "nvme_concurrent"

        class _Proc:
            returncode = 0

        monkeypatch.setattr(
            shutil, "which", lambda n: "/usr/bin/rclone" if n == "rclone" else None
        )

        rclone_lock = threading.Lock()
        rclone_calls: list[str] = []

        def fake_run(cmd: list[str], **kwargs: Any) -> _Proc:
            dst = Path(cmd[cmd.index("copyto") + 2])
            remote_name = Path(cmd[cmd.index("copyto") + 1]).name
            with rclone_lock:
                rclone_calls.append(remote_name)
            time.sleep(0.02)  # induce thread overlap during .part writes
            dst.write_bytes(by_name[remote_name])
            return _Proc()

        monkeypatch.setattr("synapse.training.feature_store.subprocess.run", fake_run)

        def _worker(shard_subset: list[Path]) -> list[str]:
            out: list[str] = []
            for sample in iter_feature_shards(
                shard_subset, stage_dir=nvme_stage, drive_remote="gdrive"
            ):
                out.append(str(sample["sample_id"]))
            return out

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_worker, fake_drive_shards) for _ in range(4)]
            worker_results = [fut.result() for fut in futs]

        for got_ids in worker_results:
            assert set(got_ids) == expected_ids
            assert len(got_ids) == len(expected_ids)
        assert sorted(rclone_calls) == sorted(by_name.keys())
        assert list(nvme_stage.glob(".*.part")) == []

    def test_symlink_into_drive_fuse_blocked_via_realpath_neg_153_09(
        self, tmp_path: Path
    ) -> None:
        alias_dir = tmp_path / "local_mount"
        alias_dir.mkdir(parents=True)
        symlink_shard = alias_dir / "linked_shard.tar"
        try:
            symlink_shard.symlink_to("/content/drive/MyDrive/dervgen/data/shards/shard_001.tar")
        except OSError as exc:
            pytest.skip(f"Symlink creation unsupported on filesystem: {exc}")

        assert is_drive_fuse_path(symlink_shard)
        with pytest.raises(ContractValidationError, match="NEG-151-05"):
            list(iter_feature_shards([symlink_shard]))

    def test_stage_feature_shards_sha256_verification_and_self_heal_neg_153_09(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        builder = FeatureStoreBuilder(
            LinearProjectionEncoder(),
            LinearProjectionTextEncoder(),
        )
        rng = np.random.RandomState(23)
        builder.add_sample(
            sample_id="sha_000",
            video_frames=rng.randint(0, 256, (9, 16, 16, 3), dtype=np.uint8),
            caption="amber glass",
        )
        local_shard = builder.build_shards(tmp_path / "src")[0]
        payload = local_shard.read_bytes()
        want_sha = hashlib.sha256(payload).hexdigest()

        drive_shard = Path(f"/content/drive/MyDrive/dervgen/data/shards/{local_shard.name}")
        nvme_stage = tmp_path / "nvme_sha"

        class _Proc:
            returncode = 0

        pull_count = 0
        seen_cmds: list[list[str]] = []
        monkeypatch.setattr(
            shutil, "which", lambda n: "/usr/bin/rclone" if n == "rclone" else None
        )

        def fake_run(cmd: list[str], **kwargs: Any) -> _Proc:
            nonlocal pull_count
            pull_count += 1
            seen_cmds.append(cmd)
            Path(cmd[cmd.index("copyto") + 2]).write_bytes(payload)
            return _Proc()

        monkeypatch.setattr("synapse.training.feature_store.subprocess.run", fake_run)

        staged = stage_feature_shards_to_nvme(
            [drive_shard],
            nvme_stage,
            drive_remote="gdrive",
            expected_sha256={drive_shard.name: want_sha},
        )
        assert len(staged) == 1
        assert pull_count == 1
        assert "--multi-thread-streams" in seen_cmds[0]
        assert "--drive-chunk-size" not in seen_cmds[0]

        # Corrupt staged cache on NVMe: next stage detects SHA-256 mismatch and self-heals.
        staged[0].write_bytes(b"corrupted_bytes")
        healed = stage_feature_shards_to_nvme(
            [drive_shard],
            nvme_stage,
            drive_remote="gdrive",
            expected_sha256={drive_shard.name: want_sha},
        )
        assert pull_count == 2
        assert healed[0].read_bytes() == payload

        # Corrupt upstream checksum fails closed and deletes any bad file/part.
        healed[0].unlink()
        with pytest.raises(ContractValidationError, match="NEG-153-09"):
            stage_feature_shards_to_nvme(
                [drive_shard],
                nvme_stage,
                drive_remote="gdrive",
                expected_sha256={drive_shard.name: "0" * 64},
            )
        assert not healed[0].exists()
        assert list(nvme_stage.glob(".*.part")) == []

    def test_iter_feature_shards_deterministic_worker_info_partitioning(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        builder = FeatureStoreBuilder(
            LinearProjectionEncoder(),
            LinearProjectionTextEncoder(),
            max_shard_bytes=512,
        )
        rng = np.random.RandomState(42)
        all_ids: list[str] = []
        for i in range(6):
            sid = f"worker_sample_{i:02d}"
            all_ids.append(sid)
            builder.add_sample(
                sample_id=sid,
                video_frames=rng.randint(0, 256, (9, 16, 16, 3), dtype=np.uint8),
                caption=f"sample {i}",
            )
        many_shards = builder.build_shards(tmp_path / "many_shards")
        assert len(many_shards) >= 3

        fake_torch = types.ModuleType("torch")
        fake_utils = types.ModuleType("torch.utils")
        fake_data = types.ModuleType("torch.utils.data")
        worker_state = {"id": 0, "num_workers": 3}

        fake_data.get_worker_info = lambda: types.SimpleNamespace(  # type: ignore[attr-defined]
            id=worker_state["id"], num_workers=worker_state["num_workers"]
        )
        fake_utils.data = fake_data  # type: ignore[attr-defined]
        fake_torch.utils = fake_utils  # type: ignore[attr-defined]

        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "torch.utils", fake_utils)
        monkeypatch.setitem(sys.modules, "torch.utils.data", fake_data)

        per_worker_shard_mode: list[list[str]] = []
        for wid in range(3):
            worker_state["id"] = wid
            got = [s["sample_id"] for s in iter_feature_shards(many_shards)]
            per_worker_shard_mode.append(got)

        flattened = [sid for part in per_worker_shard_mode for sid in part]
        assert sorted(flattened) == sorted(all_ids)
        assert len(flattened) == len(set(flattened))

        # Single-shard fallback when shards < num_workers: sample-level modulo split.
        single_builder = FeatureStoreBuilder(
            LinearProjectionEncoder(),
            LinearProjectionTextEncoder(),
            max_shard_bytes=64 * 1024 * 1024,
        )
        for i in range(5):
            single_builder.add_sample(
                sample_id=f"single_{i:02d}",
                video_frames=rng.randint(0, 256, (9, 16, 16, 3), dtype=np.uint8),
                caption=f"single {i}",
            )
        one_shard = single_builder.build_shards(tmp_path / "one_shard")
        assert len(one_shard) == 1

        worker_state["num_workers"] = 4
        per_worker_single: list[list[str]] = []
        for wid in range(4):
            worker_state["id"] = wid
            per_worker_single.append([s["sample_id"] for s in iter_feature_shards(one_shard)])
        flat_single = [sid for part in per_worker_single for sid in part]
        assert sorted(flat_single) == [f"single_{i:02d}" for i in range(5)]
        assert all(len(part) >= 1 for part in per_worker_single)

    def test_pak_archive_reader_pooled_reuse_and_invalidation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pak_file = tmp_path / "weights.flpk"
        pak_file.write_bytes(b"PAK_STUB_V1")
        symlink_pak = tmp_path / "weights_link.flpk"
        try:
            symlink_pak.symlink_to(pak_file)
            alias_path = symlink_pak
        except OSError:
            alias_path = pak_file

        events: dict[str, int] = {"open": 0, "close": 0, "view": 0}
        pool_lock = threading.Lock()
        entries = {"layer0.bin": bytearray(b"WEIGHT_ZERO"), "layer1.bin": bytearray(b"WEIGHT_ONE_")}

        class _FakePakReader:
            def open(self, p: str) -> None:
                with pool_lock:
                    events["open"] += 1
                self.path = p

            def view_entry(self, name: str) -> memoryview:
                with pool_lock:
                    events["view"] += 1
                if name not in entries:
                    raise KeyError(name)
                return memoryview(entries[name])

            def close(self) -> None:
                with pool_lock:
                    events["close"] += 1

        fake_aether_fs = types.ModuleType("aether_fs")
        fake_aether_fs.PakArchiveReader = _FakePakReader  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "aether_fs", fake_aether_fs)
        clear_pak_reader_cache()

        try:
            mv0, c0 = open_weight_mmap(pak_file, pak_entry="layer0.bin")
            mv1, c1 = open_weight_mmap(alias_path, pak_entry="layer1.bin")
            assert bytes(mv0) == b"WEIGHT_ZERO"
            assert bytes(mv1) == b"WEIGHT_ONE_"
            assert events["open"] == 1
            assert events["view"] == 2

            with pytest.raises(KeyError):
                open_weight_mmap(pak_file, pak_entry="missing.bin")

            c0()
            c1()
            assert events["close"] == 0

            # Replace archive on disk (size + mtime change) -> invalidates stale reader safely.
            time.sleep(0.01)
            pak_file.write_bytes(b"PAK_STUB_V2_LARGER")
            mv2, c2 = open_weight_mmap(pak_file, pak_entry="layer0.bin")
            assert events["open"] == 2
            assert events["close"] == 1
            c2()

            clear_pak_reader_cache(pak_file)
            assert events["close"] == 2
        finally:
            clear_pak_reader_cache()

    def test_pak_pool_fork_reset_and_atomic_meta_tar_guards(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import io
        import tarfile
        from dervgen_serving.vram_manager import _PAK_READER_POOL, _safe_extract_meta_tar

        pak_file = tmp_path / "fork_weights.flpk"
        pak_file.write_bytes(b"PAK_FORK")
        closes: list[str] = []
        views = {"w": bytearray(b"FORK_BYTES")}

        class _Reader:
            def open(self, p: str) -> None:
                self.p = p

            def view_entry(self, name: str) -> memoryview:
                return memoryview(views[name])

            def close(self) -> None:
                closes.append(self.p)

        fake_aether_fs = types.ModuleType("aether_fs")
        fake_aether_fs.PakArchiveReader = _Reader  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "aether_fs", fake_aether_fs)
        clear_pak_reader_cache()
        try:
            mv, release = open_weight_mmap(pak_file, pak_entry="w")
            assert bytes(mv) == b"FORK_BYTES"
            release()
            # Simulating child post-fork cleanup clears table without closing parent reader.
            _PAK_READER_POOL.reset_after_fork()
            assert closes == []
            mv2, release2 = open_weight_mmap(pak_file, pak_entry="w")
            release2()
            clear_pak_reader_cache()
            assert len(closes) == 1
        finally:
            clear_pak_reader_cache()

        # Atomic meta tar rejects symlinks and rolls back partial files without touching destination.
        meta_dir = tmp_path / "model" / "meta"
        meta_dir.mkdir(parents=True)
        (meta_dir / "existing.txt").write_text("KEEP", encoding="utf-8")
        evil_tar = tmp_path / "evil_meta.tar"
        with tarfile.open(evil_tar, "w") as tf:
            ok_ti = tarfile.TarInfo(name="config.json")
            ok_b = b"{}"
            ok_ti.size = len(ok_b)
            tf.addfile(ok_ti, io.BytesIO(ok_b))
            sym_ti = tarfile.TarInfo(name="evil_link")
            sym_ti.type = tarfile.SYMTYPE
            sym_ti.linkname = "/etc/passwd"
            tf.addfile(sym_ti)

        with pytest.raises(ValueError, match="non-regular"):
            _safe_extract_meta_tar(evil_tar, meta_dir)
        assert (meta_dir / "existing.txt").read_text(encoding="utf-8") == "KEEP"
        assert not (meta_dir / "config.json").exists()
        assert list((tmp_path / "model").glob("*.meta_tmp")) == []
