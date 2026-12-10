"""Offline latent pre-encoding and WebDataset-compatible shard builder.

Provides Protocol classes for pluggable latent/text encoders,
deterministic test implementations, a ``FeatureStoreBuilder`` that
pre-encodes video+caption samples into ``.tar`` shards, and a streaming
iterator ``iter_feature_shards()`` for reading them back.

Heavy dependencies are lazy-imported inside methods.
"""

from __future__ import annotations

import io
import json
import re
import tarfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from synapse.errors import (
    AssetNotFoundError,
    ContractValidationError,
)
from synapse.training._feature_encoders import _SAMPLE_ID_REGEX, logger
from synapse.training._license_guard import assert_commercial_training_license


class _FeatureStorePreferenceMixin:
    """Preference-pair ingestion & shard serialization mixin for FeatureStoreBuilder (PR-M95-03)."""

    if TYPE_CHECKING:
        _commercial_only: bool
        _require_license_metadata: bool
        rejected_count: int
        _lat_enc: Any
        _txt_enc: Any
        _streaming: bool
        _stream_output_dir: Path | None
        _stream_tar: tarfile.TarFile | None
        _stream_path: Path | None
        _stream_shard_size: int
        _stream_shard_idx: int
        _stream_shard_paths: list[Path]
        _max_shard: int
        _samples: list[
            tuple[str, np.ndarray, np.ndarray, np.ndarray | None, str, str | None, str | None]
        ]
        _preference_entries: list[list[tuple[str, bytes]]]

        def _validate_ingestion_quality(self, *args: Any, **kwargs: Any) -> Any: ...
        def build_shards(self, *args: Any, **kwargs: Any) -> Any: ...

    def add_preference_sample(
        self,
        sample_id: str,
        chosen_frames: np.ndarray,
        rejected_frames: np.ndarray,
        caption: str,
        *,
        mask: np.ndarray | None = None,
        region_masks: Sequence[np.ndarray] | np.ndarray | None = None,
        segment_weights: Sequence[float] | np.ndarray | None = None,
        fgpp_cond: np.ndarray | None = None,
        camera_matrices: np.ndarray | None = None,
        source_sha256: str = "",
        min_roi_coverage: float = 0.01,
        max_roi_coverage: float = 0.65,
        license_spdx: str | None = None,
        source_model_id: str | None = None,
    ) -> None:
        """Pre-encode and store a paired preference sample (DPO / M-DPO / LocalDPO / DenseDPO)."""
        if (
            not sample_id
            or not _SAMPLE_ID_REGEX.match(sample_id)
            or ".." in sample_id
            or "/" in sample_id
            or "\\" in sample_id
        ):
            raise ContractValidationError(
                f"Invalid sample_id '{sample_id}': must be alphanumeric/dashes/underscores with no path traversal",
                agent_fix_hint="Use a valid sample_id without slashes or '..'.",
            )

        assert_commercial_training_license(
            license_spdx=license_spdx,
            source_model_id=source_model_id,
            commercial_only=self._commercial_only,
            require_license_metadata=self._require_license_metadata,
            context=f"FeatureStoreBuilder.add_preference_sample({sample_id})",
        )

        chosen_arr = np.asarray(chosen_frames)
        rejected_arr = np.asarray(rejected_frames)
        if chosen_arr.shape != rejected_arr.shape:
            raise ContractValidationError(
                f"Paired sample '{sample_id}' shape mismatch: chosen {chosen_arr.shape} != rejected {rejected_arr.shape}.",
                agent_fix_hint="Ensure chosen_frames and rejected_frames have matching shapes.",
            )

        passed, reason = self._validate_ingestion_quality(
            {
                "sample_id": sample_id,
                "video_frames": chosen_arr,
                "fgpp_cond": fgpp_cond,
                "camera_matrices": camera_matrices,
            }
        )
        if not passed:
            self.rejected_count += 1
            logger.warning(
                "Preference sample '%s' rejected by ingestion gate: %s",
                sample_id,
                reason,
            )
            return

        # Rule R8 mask coverage gate when spatial ROI mask is supplied
        mask_arr = np.asarray(mask, dtype=np.float32) if mask is not None else None
        reg_arr: np.ndarray | None = None
        if region_masks is not None:
            reg_np = np.asarray(region_masks, dtype=np.float32)
            if reg_np.ndim == 3:
                reg_np = reg_np[np.newaxis, ...]
            reg_arr = reg_np

        check_cov_mask: np.ndarray | None = mask_arr
        if check_cov_mask is None and reg_arr is not None and reg_arr.size > 0:
            check_cov_mask = np.max(reg_arr, axis=0)
        if check_cov_mask is not None:
            cov = float(np.mean(check_cov_mask > 0.5))
            if cov < min_roi_coverage or cov > max_roi_coverage:
                self.rejected_count += 1
                logger.warning(
                    "Preference sample '%s' rejected by Rule R8 mask coverage: %.4f not in [%.4f, %.4f]",
                    sample_id,
                    cov,
                    min_roi_coverage,
                    max_roi_coverage,
                )
                return

        seg_arr = (
            np.asarray(segment_weights, dtype=np.float32) if segment_weights is not None else None
        )

        chosen_lat = self._lat_enc.encode(chosen_arr)
        rejected_lat = self._lat_enc.encode(rejected_arr)
        prompt = self._txt_enc.encode(caption)
        entries = self._serialize_preference_sample(
            sample_id=sample_id,
            chosen_latent=chosen_lat,
            rejected_latent=rejected_lat,
            prompt=prompt,
            fgpp_cond=fgpp_cond,
            mask=mask_arr,
            region_masks=reg_arr,
            segment_weights=seg_arr,
            source_sha256=source_sha256,
            license_spdx=license_spdx,
            source_model_id=source_model_id,
        )

        if self._streaming and self._stream_output_dir is not None:
            sample_size = sum(len(d) for _, d in entries)
            if (
                self._stream_tar is not None
                and self._stream_shard_size > 0
                and self._stream_shard_size + sample_size > self._max_shard
            ):
                self._stream_tar.close()
                self._stream_tar = None
            if self._stream_tar is None:
                name = f"shard-{self._stream_shard_idx:05d}.tar"
                self._stream_path = self._stream_output_dir / name
                self._stream_tar = tarfile.open(self._stream_path, "w")  # noqa: SIM115
                self._stream_shard_idx += 1
                self._stream_shard_paths.append(self._stream_path)
                self._stream_shard_size = 0
            for entry_name, data in entries:
                info = tarfile.TarInfo(name=entry_name)
                info.size = len(data)
                self._stream_tar.addfile(info, io.BytesIO(data))
            self._stream_shard_size += sample_size
        else:
            self._preference_entries.append(entries)

    def ingest_preference_pairs_jsonl(
        self,
        jsonl_path: Path | str,
        output_dir: Path | str,
        *,
        uri_resolver: Callable[[str], np.ndarray] | None = None,
        min_roi_coverage: float = 0.01,
        max_roi_coverage: float = 0.65,
    ) -> tuple[list[Path], dict[str, Any]]:
        """Parse a unified ``PreferencePair`` JSONL file and build paired WebDataset shards.

        Resolves each pair's ``chosen_uri`` and ``rejected_uri`` either via
        *uri_resolver* or from local ``.npy``/``.npz`` paths (supporting
        ``file://`` prefixes), enforces commercial SPDX licensing, and writes
        paired preference ``.tar`` shards to *output_dir*.
        """
        src = Path(jsonl_path)
        if not src.is_file():
            raise AssetNotFoundError(
                f"PreferencePair JSONL not found: {src}",
                agent_fix_hint="Run 'synapse rl mine-pairs --output <path>' or flywheel exporter first.",
            )

        def _default_load_uri(uri: str) -> np.ndarray:
            raw = uri[7:] if uri.startswith("file://") else uri
            p = Path(raw)
            if not p.is_file():
                raise AssetNotFoundError(
                    f"PreferencePair media URI not found on disk: {uri!r}",
                    agent_fix_hint="Ensure chosen_uri/rejected_uri point to existing .npy/.npz files or supply uri_resolver.",
                )
            if p.suffix.lower() == ".npy":
                return np.asarray(np.load(p, allow_pickle=False))
            if p.suffix.lower() == ".npz":
                with np.load(p, allow_pickle=False) as data:
                    first_key = next(iter(data.files), None)
                    if first_key is None:
                        raise ContractValidationError(f"Empty .npz archive at {p}")
                    return np.asarray(data[first_key])
            raise ContractValidationError(
                f"Unsupported media URI suffix {p.suffix!r} for {uri!r}; provide .npy/.npz or uri_resolver."
            )

        resolver = uri_resolver or _default_load_uri
        ingested = 0
        skipped = 0
        golden_ingested = 0

        for line_no, raw_line in enumerate(src.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ContractValidationError(
                    f"Invalid JSON on line {line_no} of {src}: {exc}",
                    agent_fix_hint="Verify JSONL formatting of PreferencePair export.",
                ) from exc
            if not isinstance(rec, dict):
                raise ContractValidationError(f"Line {line_no} of {src} must be a JSON object.")

            chosen_uri = str(rec.get("chosen_uri") or "").strip()
            rejected_uri = str(rec.get("rejected_uri") or "").strip()
            if not chosen_uri or not rejected_uri:
                raise ContractValidationError(
                    f"Line {line_no} of {src} missing chosen_uri/rejected_uri (legacy mixed schema rejected).",
                    agent_fix_hint="Export unified PreferencePair JSONL via 'synapse rl mine-pairs'.",
                )

            raw_id = str(rec.get("pair_id") or rec.get("record_id") or f"pair_{line_no:06d}")
            safe_id = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_id).strip("_") or f"pair_{line_no:06d}"
            caption = str(rec.get("prompt") or rec.get("prompt_context") or "preference pair")
            chosen_frames = resolver(chosen_uri)
            rejected_frames = resolver(rejected_uri)

            raw_meta = rec.get("metadata")
            meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
            lic = (
                rec.get("license_spdx")
                or rec.get("license_id")
                or meta.get("license_spdx")
                or meta.get("license_id")
            )
            src_model = (
                rec.get("source_model_id")
                or rec.get("provenance")
                or meta.get("source_model_id")
                or meta.get("provenance")
            )
            before_rej = self.rejected_count
            self.add_preference_sample(
                safe_id,
                chosen_frames,
                rejected_frames,
                caption,
                min_roi_coverage=min_roi_coverage,
                max_roi_coverage=max_roi_coverage,
                license_spdx=str(lic) if lic is not None else None,
                source_model_id=str(src_model) if src_model is not None else None,
            )
            if self.rejected_count > before_rej:
                skipped += 1
            else:
                ingested += 1
                if bool(rec.get("is_golden", False)):
                    golden_ingested += 1

        shard_paths = self.build_shards(Path(output_dir)) if ingested > 0 else []
        summary = {
            "source_jsonl": str(src),
            "ingested_pairs": ingested,
            "skipped_pairs": skipped,
            "golden_pairs": golden_ingested,
            "shard_count": len(shard_paths),
            "shard_paths": [str(p) for p in shard_paths],
        }
        return shard_paths, summary

    def _build_buffered_shards(self, output_dir: Path) -> list[Path]:
        """Write internally buffered samples to ``.tar`` shard files."""

        if not self._samples and not self._preference_entries:
            return []

        shard_paths: list[Path] = []
        shard_idx = 0
        current_size = 0
        current_tar: tarfile.TarFile | None = None

        def _open_new_shard() -> tuple[tarfile.TarFile, Path]:
            nonlocal shard_idx
            name = f"shard-{shard_idx:05d}.tar"
            path = output_dir / name
            tf = tarfile.open(path, "w")  # noqa: SIM115
            shard_idx += 1
            shard_paths.append(path)
            return tf, path

        current_tar, _current_path = _open_new_shard()

        all_entries: list[list[tuple[str, bytes]]] = [
            self._serialize_sample(
                sid,
                lat,
                prm,
                cond,
                sha,
                license_spdx=lic,
                source_model_id=src_model,
            )
            for sid, lat, prm, cond, sha, lic, src_model in self._samples
        ]
        all_entries.extend(self._preference_entries)

        for entries in all_entries:
            sample_size = sum(len(d) for _, d in entries)

            # Check if we need a new shard
            if current_size > 0 and current_size + sample_size > self._max_shard:
                current_tar.close()
                current_tar, _current_path = _open_new_shard()
                current_size = 0

            for entry_name, data in entries:
                info = tarfile.TarInfo(name=entry_name)
                info.size = len(data)
                current_tar.addfile(info, io.BytesIO(data))

            current_size += sample_size

        if current_tar is not None:
            current_tar.close()

        self._samples.clear()
        self._preference_entries.clear()
        return shard_paths

    @staticmethod
    def _serialize_sample(
        sample_id: str,
        latent: np.ndarray,
        prompt: np.ndarray,
        fgpp_cond: np.ndarray | None,
        source_sha256: str,
        *,
        license_spdx: str | None = None,
        source_model_id: str | None = None,
    ) -> list[tuple[str, bytes]]:
        """Serialize a single sample to (name, bytes) pairs."""
        entries: list[tuple[str, bytes]] = []

        # Latent
        buf = io.BytesIO()
        np.save(buf, latent)
        entries.append(
            (f"{sample_id}.latent.npy", buf.getvalue()),
        )

        # Prompt
        buf = io.BytesIO()
        np.save(buf, prompt)
        entries.append(
            (f"{sample_id}.prompt.npy", buf.getvalue()),
        )

        # FGPP condition (optional)
        if fgpp_cond is not None:
            buf = io.BytesIO()
            np.save(buf, fgpp_cond)
            entries.append(
                (f"{sample_id}.fgpp_cond.npy", buf.getvalue()),
            )

        # Meta
        meta: dict[str, Any] = {
            "sample_id": sample_id,
            "source_sha256": source_sha256,
            "latent_shape": list(latent.shape),
            "prompt_shape": list(prompt.shape),
        }
        if fgpp_cond is not None:
            meta["fgpp_cond_shape"] = list(fgpp_cond.shape)
        if license_spdx is not None:
            meta["license_spdx"] = license_spdx
        if source_model_id is not None:
            meta["source_model_id"] = source_model_id
        meta_bytes = json.dumps(
            meta,
            indent=2,
        ).encode("utf-8")
        entries.append(
            (f"{sample_id}.meta.json", meta_bytes),
        )

        return entries

    @staticmethod
    def _serialize_preference_sample(
        sample_id: str,
        chosen_latent: np.ndarray,
        rejected_latent: np.ndarray,
        prompt: np.ndarray,
        fgpp_cond: np.ndarray | None,
        mask: np.ndarray | None,
        region_masks: np.ndarray | None,
        segment_weights: np.ndarray | None,
        source_sha256: str,
        *,
        license_spdx: str | None = None,
        source_model_id: str | None = None,
    ) -> list[tuple[str, bytes]]:
        """Serialize a paired preference sample to (name, bytes) tar entries."""
        entries: list[tuple[str, bytes]] = []

        def _npy_bytes(arr: np.ndarray) -> bytes:
            buf = io.BytesIO()
            np.save(buf, arr)
            return buf.getvalue()

        entries.append((f"{sample_id}.chosen.npy", _npy_bytes(chosen_latent)))
        entries.append((f"{sample_id}.rejected.npy", _npy_bytes(rejected_latent)))
        entries.append((f"{sample_id}.prompt.npy", _npy_bytes(prompt)))

        meta: dict[str, Any] = {
            "sample_id": sample_id,
            "sample_type": "preference",
            "source_sha256": source_sha256,
            "chosen_shape": list(chosen_latent.shape),
            "rejected_shape": list(rejected_latent.shape),
            "prompt_shape": list(prompt.shape),
        }
        if fgpp_cond is not None:
            entries.append((f"{sample_id}.fgpp_cond.npy", _npy_bytes(fgpp_cond)))
            meta["fgpp_cond_shape"] = list(fgpp_cond.shape)
        if mask is not None:
            entries.append((f"{sample_id}.mask.npy", _npy_bytes(mask)))
            meta["mask_shape"] = list(mask.shape)
        if region_masks is not None:
            entries.append((f"{sample_id}.region_masks.npy", _npy_bytes(region_masks)))
            meta["region_masks_shape"] = list(region_masks.shape)
        if segment_weights is not None:
            entries.append((f"{sample_id}.segment_weights.npy", _npy_bytes(segment_weights)))
            meta["segment_weights_shape"] = list(segment_weights.shape)
        if license_spdx is not None:
            meta["license_spdx"] = license_spdx
        if source_model_id is not None:
            meta["source_model_id"] = source_model_id

        entries.append((f"{sample_id}.meta.json", json.dumps(meta, indent=2).encode("utf-8")))
        return entries
