"""Offline latent pre-encoding and WebDataset-compatible shard builder.

Provides Protocol classes for pluggable latent/text encoders,
deterministic test implementations, a ``FeatureStoreBuilder`` that
pre-encodes video+caption samples into ``.tar`` shards, and a streaming
iterator ``iter_feature_shards()`` for reading them back.

Heavy dependencies are lazy-imported inside methods.
"""

from __future__ import annotations

import io
import tarfile
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import (
    ContractValidationError,
)
from synapse.training._feature_builder_prefs import _FeatureStorePreferenceMixin
from synapse.training._feature_encoders import (
    _SAMPLE_ID_REGEX,
    LatentEncoderProtocol,
    TextEncoderProtocol,
    logger,
)
from synapse.training._license_guard import assert_commercial_training_license

# -------------------------------------------------------------------
# FeatureStoreBuilder
# -------------------------------------------------------------------

_BUFFERED_SAMPLE = tuple[
    str,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    str,
    str | None,
    str | None,
]


class FeatureStoreBuilder(_FeatureStorePreferenceMixin):
    """Build WebDataset-compatible ``.tar`` shards from pre-encoded samples.

    Args:
        latent_encoder: Encoder for video frames -> latent tensor.
        text_encoder: Encoder for caption text -> embedding.
        max_shard_bytes: Maximum bytes per shard (default 2 GiB).
        streaming: If ``True``, write samples directly to disk shards
            instead of buffering in memory.
        output_dir: **Required when ``streaming=True``**.  Directory for
            streaming shard files.  Enables true O(1)-memory ingestion
            without calling ``build_shards`` first.
        commercial_only: When ``True`` (default), enforces SPDX commercial
            allowlist and non-commercial model denylist (NEG-M88-07).
        require_license_metadata: When ``True`` alongside ``commercial_only=True``,
            rejects samples missing explicit ``license_spdx``.
    """

    def __init__(
        self,
        latent_encoder: LatentEncoderProtocol,
        text_encoder: TextEncoderProtocol,
        max_shard_bytes: int = 2 * 1024**3,
        streaming: bool = False,
        output_dir: Path | str | None = None,
        *,
        commercial_only: bool = True,
        require_license_metadata: bool = False,
    ) -> None:
        if streaming and output_dir is None:
            raise ContractValidationError(
                "FeatureStoreBuilder(streaming=True) requires an explicit output_dir.",
                agent_fix_hint="Pass output_dir=<path> when enabling streaming=True.",
            )

        self._lat_enc = latent_encoder
        self._txt_enc = text_encoder
        self._max_shard = max_shard_bytes
        self._commercial_only = bool(commercial_only)
        self._require_license_metadata = bool(require_license_metadata)
        self._samples: list[_BUFFERED_SAMPLE] = []
        self._preference_entries: list[list[tuple[str, bytes]]] = []
        self.rejected_count: int = 0
        self._streaming = streaming
        self._stream_tar: tarfile.TarFile | None = None
        self._stream_path: Path | None = None
        self._stream_shard_idx: int = 0
        self._stream_shard_size: int = 0
        self._stream_shard_paths: list[Path] = []
        self._stream_output_dir: Path | None = None

        if output_dir is not None:
            self._stream_output_dir = Path(output_dir)
            self._stream_output_dir.mkdir(parents=True, exist_ok=True)

    def close(self) -> None:
        """Close any open streaming shard file handle."""
        if self._stream_tar is not None:
            self._stream_tar.close()
            self._stream_tar = None

    def __enter__(self) -> FeatureStoreBuilder:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def add_sample(
        self,
        sample_id: str,
        video_frames: np.ndarray,
        caption: str,
        fgpp_cond: np.ndarray | None = None,
        camera_matrices: np.ndarray | None = None,
        source_sha256: str = "",
        *,
        license_spdx: str | None = None,
        source_model_id: str | None = None,
    ) -> None:
        """Pre-encode and buffer a training sample.

        Applies SPDX commercial compliance guard and 5 quality ingestion gates
        before encoding.  Non-commercial license/model violations fail closed
        with :class:`ContractValidationError` (ExitCode 10); quality gate
        failures increment ``rejected_count``.

        Args:
            sample_id: Unique sample identifier.
            video_frames: ``[T, H, W, 3]`` uint8 frames.
            caption: Caption text to encode.
            fgpp_cond: Optional FGPP condition tensor.  Accepts either
                raw ``[T, H, W, 15]`` FGPP pixel tensors **or**
                pre-built ``[7, T, H, W]`` Wan control tensors.  The
                two layouts are distinguished by shape (see
                ``_validate_ingestion_quality``).
            camera_matrices: Optional ``[T, 4, 4]`` camera-to-world
                matrices.
            source_sha256: Optional source sequence SHA-256.
            license_spdx: Optional SPDX license identifier checked by commercial guard.
            source_model_id: Optional upstream model identifier checked by commercial guard.
        """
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
            context=f"FeatureStoreBuilder.add_sample({sample_id})",
        )

        passed, reason = self._validate_ingestion_quality(
            {
                "sample_id": sample_id,
                "video_frames": video_frames,
                "fgpp_cond": fgpp_cond,
                "camera_matrices": camera_matrices,
            }
        )
        if not passed:
            self.rejected_count += 1
            logger.warning(
                "Sample '%s' rejected by ingestion gate: %s",
                sample_id,
                reason,
            )
            return

        latent = self._lat_enc.encode(video_frames)
        prompt = self._txt_enc.encode(caption)

        if self._streaming and self._stream_output_dir is not None:
            # Streaming mode: write directly to tar shard, no buffering
            entries = self._serialize_sample(
                sample_id,
                latent,
                prompt,
                fgpp_cond,
                source_sha256,
                license_spdx=license_spdx,
                source_model_id=source_model_id,
            )
            sample_size = sum(len(d) for _, d in entries)
            # Rotate shard if needed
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
            self._samples.append(
                (
                    sample_id,
                    latent,
                    prompt,
                    fgpp_cond,
                    source_sha256,
                    license_spdx,
                    source_model_id,
                ),
            )

    def add_relight_augmented_samples(
        self,
        sample_id: str,
        video_frames: np.ndarray,
        caption: str,
        *,
        environment_maps: list[np.ndarray],
        renderer: Any,
        gbuffer: Any | None = None,
        fgpp_cond: np.ndarray | None = None,
        lighting_labels: list[str] | None = None,
        camera_matrices: np.ndarray | None = None,
        source_sha256: str = "",
        license_spdx: str | None = None,
        source_model_id: str | None = None,
    ) -> int:
        """Augment a training sample under multiple HDR environment maps (PR-221).

        Uses :class:`~synapse.bridge.diffusion_renderer.DiffusionRendererTransport`
        forward rendering to relight either a supplied ``gbuffer`` or one decomposed
        via ``renderer.inverse_render(video_frames)``, and ingests each relit variant
        through the standard quality ingestion gates.

        Args:
            sample_id: Base sample identifier prefix.
            video_frames: ``[T, H, W, 3]`` uint8 base video frames.
            caption: Base caption text.
            environment_maps: Non-empty list of environment maps (``[H, W, 3]`` float32).
            renderer: ``DiffusionRendererTransport`` instance (must be available).
            gbuffer: Optional pre-computed ``GBufferResult``.
            fgpp_cond: Optional FGPP condition tensor forwarded to ingestion gates.
            lighting_labels: Optional per-environment caption modifiers.
            camera_matrices: Optional ``[T, 4, 4]`` matrices for Gate 5.
            source_sha256: Optional SHA-256 tag.

        Returns:
            Number of relit samples accepted by the ingestion gates.
        """
        if not environment_maps:
            raise ContractValidationError(
                "add_relight_augmented_samples requires at least 1 environment map.",
                agent_fix_hint="Pass a non-empty list of environment_maps.",
            )
        if not renderer.is_available():
            from synapse.errors import BackendUnavailableError

            raise BackendUnavailableError(
                "DiffusionRenderer transport is unavailable for relight augmentation.",
                agent_fix_hint="Provide MockDiffusionRendererBackend or a connected foundary endpoint.",
            )

        active_gbuf = gbuffer if gbuffer is not None else renderer.inverse_render(video_frames)
        accepted = 0
        for idx, env_map in enumerate(environment_maps):
            relit = renderer.forward_render(active_gbuf, environment_map=env_map)
            label = (
                lighting_labels[idx]
                if lighting_labels is not None and idx < len(lighting_labels)
                else f"env_variant_{idx:02d}"
            )
            variant_caption = f"{caption}, {label}"
            before_rej = self.rejected_count
            self.add_sample(
                sample_id=f"{sample_id}_relight_{idx:02d}",
                video_frames=relit.frames_srgb_u8,
                caption=variant_caption,
                fgpp_cond=fgpp_cond,
                camera_matrices=camera_matrices,
                source_sha256=source_sha256,
                license_spdx=license_spdx,
                source_model_id=source_model_id,
            )
            if self.rejected_count == before_rej:
                accepted += 1
        return accepted

    # ── quality ingestion gates ────────────────────────────────────

    @staticmethod
    def _is_wan_control_layout(arr: np.ndarray) -> bool:
        """Return *True* when *arr* looks like a ``[7, T, H, W]`` Wan control tensor (C=7, T>=1)."""
        if arr.ndim != 4:
            return False
        c, t, h, w = arr.shape
        return bool(c == 7 and t >= 1 and h >= 1 and w >= 1 and arr.shape[-1] != 15)

    @staticmethod
    def _validate_ingestion_quality(
        sample: dict[str, Any],
    ) -> tuple[bool, str]:
        """Apply 5 quality pre-filters before ingesting a sample.

        Accepts two distinct ``fgpp_cond`` layouts:

        - **Raw FGPP**: ``[T, H, W, 15]`` — 15-scalar channel tensor per
          ``fgpp_types.h``.  Gates 1-4 apply pixel-level checks;
          Gate 5 requires a separate ``camera_matrices`` ``[T, 4, 4]``
          entry in *sample*.
        - **Wan control**: ``[7, T, H, W]`` — pre-built 7-channel
          adapter tensor.  Pixel-level Gates 1-4 are skipped because
          the channel semantics no longer match raw FGPP columns.
          Gate 5 still runs when ``camera_matrices`` is supplied.

        Gates:
            1. Foreground coverage ≥ 5 % — via Cryptomatte mask if available.
            2. Depth span ≥ 0.1 m — ``max(depth) - min(depth)`` in valid region.
            3. DirectRadiance 95th-percentile ≤ 65 504 — no half-float overflow.
            4. Normal unit-length ratio ≥ 95 % — ``|n| ∈ [0.99, 1.01]`` for
               ≥ 95 % of pixels.
            5. Rotation determinant ``|det(R) − 1| < 1e-5`` — SO(3) validity
               on ``camera_matrices[0, :3, :3]``.

        Args:
            sample: Dict with at least ``"video_frames"`` (``[T, H, W, C]``
                uint8/float) and optional ``"fgpp_cond"`` (either
                ``[T, H, W, 15]`` raw FGPP **or** ``[7, T, H, W]`` Wan
                control tensor) and optional ``"camera_matrices"``
                (``[T, 4, 4]`` float32 camera-to-world matrices).

        Returns:
            ``(passed, reason)`` — *True* if every gate passes, else
            *False* with a human-readable failure reason.
        """
        fgpp = sample.get("fgpp_cond")
        cam_mats = sample.get("camera_matrices")

        # Detect layout:  [7, T, H, W] Wan control  vs  [T, H, W, 15] raw FGPP
        is_wan = fgpp is not None and FeatureStoreBuilder._is_wan_control_layout(fgpp)
        is_raw_fgpp = fgpp is not None and not is_wan

        # ── Gates 1-4 apply only on raw [T, H, W, 15] FGPP ─────────

        # Gate 1 — Foreground coverage (Cryptomatte channel, index 14).
        if is_raw_fgpp and fgpp is not None and fgpp.shape[-1] >= 15:
            crypto = fgpp[..., 14]  # Cryptomatte.ID
            fg_mask = crypto > 0
            coverage = float(fg_mask.mean())
            if coverage < 0.05:
                return False, (f"Gate 1 (foreground coverage): {coverage:.3f} < 0.05")

        # Gate 2 — Depth span (CameraLinearDepth.Z, index 0).
        if is_raw_fgpp and fgpp is not None and fgpp.shape[-1] >= 1:
            depth = fgpp[..., 0]
            valid = depth[depth > 0]
            if valid.size == 0:
                return False, "Gate 2 (depth missing): all depth pixels <= 0"
            span = float(valid.max() - valid.min())
            if span < 0.1:
                return False, (f"Gate 2 (depth span): {span:.4f} m < 0.1 m")

        # Gate 3 — DirectRadiance 95th percentile (indices 1-3).
        if is_raw_fgpp and fgpp is not None and fgpp.shape[-1] >= 4:
            radiance = fgpp[..., 1:4]
            p95 = float(np.percentile(radiance, 95))
            if p95 > 65504.0:
                return False, (f"Gate 3 (radiance overflow): p95={p95:.1f} > 65504")

        # Gate 4 — Normal unit-length (WorldNormal indices 4-6).
        if is_raw_fgpp and fgpp is not None and fgpp.shape[-1] >= 7:
            normals = fgpp[..., 4:7]
            norms = np.linalg.norm(normals, axis=-1)
            # Only check pixels that have a non-zero normal.
            active = norms > 0.01
            if active.sum() == 0:
                return False, "Gate 4 (normals missing): all world normals are zero"
            unit_ok = np.abs(norms[active] - 1.0) < 0.01
            ratio = float(unit_ok.mean())
            if ratio < 0.95:
                return False, (f"Gate 4 (normal unit-length): {ratio:.3f} < 0.95")

        # ── Wan 7ch control tensor validation (depth span & normal unit-length) ──
        if is_wan and fgpp is not None:
            # Gate-2w zero tensor rejection: reject all-zero Wan control tensors
            if np.all(fgpp == 0):
                return False, "Gate 2w (Wan zero tensor): entire 7ch control tensor is zero"

            # Wan control: [7, T, H, W] — ch0=depth (may be log-encoded [0,1])
            wan_depth = fgpp[0]  # [T, H, W]
            valid_d = wan_depth[wan_depth > 0]
            if valid_d.size == 0:
                return False, "Gate 2w (Wan depth missing): all depth pixels <= 0"
            d_min, d_max = float(valid_d.min()), float(valid_d.max())
            # Log-encoded depth in [0,1]: check log-domain span, not metric span.
            # A span of 0.005 in log-depth corresponds to negligible depth variation.
            if d_max <= 1.0 and d_min >= 0.0:
                log_span = d_max - d_min
                if log_span < 0.005:
                    return False, (f"Gate 2w (Wan log-depth span): {log_span:.4f} < 0.005")
            else:
                # Metric-space depth: apply standard 0.1m span check
                span = d_max - d_min
                if span < 0.1:
                    return False, (f"Gate 2w (Wan depth span): {span:.4f} m < 0.1 m")
            wan_normals = fgpp[1:4]  # [3, T, H, W]
            wan_norms = np.linalg.norm(wan_normals, axis=0)  # [T, H, W]
            active_w = wan_norms > 0.01
            if active_w.sum() == 0:
                return False, "Gate 4w (Wan normals missing): all normals are zero"
            unit_ok_w = np.abs(wan_norms[active_w] - 1.0) < 0.01
            ratio_w = float(unit_ok_w.mean())
            if ratio_w < 0.95:
                return False, (f"Gate 4w (Wan normal unit-length): {ratio_w:.3f} < 0.95")

        # ── Gate 5 — Rotation determinant and orthogonality ──────────
        if cam_mats is not None:
            cam = np.asarray(cam_mats)
            if cam.ndim == 3 and cam.shape[1] >= 3 and cam.shape[2] >= 3:
                for t in range(cam.shape[0]):
                    rot = cam[t, :3, :3]
                    det = float(np.linalg.det(rot))
                    ortho_err = float(np.linalg.norm(rot.T @ rot - np.eye(3), ord="fro"))
                    if abs(det - 1.0) >= 1e-4 or ortho_err >= 1e-4:
                        return False, (
                            f"Gate 5 (rotation det): frame {t} |det(R)-1| = "
                            f"{abs(det - 1.0):.2e} >= 1e-4, ortho_err = {ortho_err:.2e}"
                        )
            elif cam.ndim == 2 and cam.shape[0] >= 3 and cam.shape[1] >= 3:
                rot = cam[:3, :3]
                det = float(np.linalg.det(rot))
                ortho_err = float(np.linalg.norm(rot.T @ rot - np.eye(3), ord="fro"))
                if abs(det - 1.0) >= 1e-4 or ortho_err >= 1e-4:
                    return False, (
                        f"Gate 5 (rotation det): |det(R)-1| = "
                        f"{abs(det - 1.0):.2e} >= 1e-4, ortho_err = {ortho_err:.2e}"
                    )
        # Dead-code fallback for shape[-1] >= 16 removed (FGPP is 15ch only)

        return True, ""

    def build_shards(self, output_dir: Path) -> list[Path]:
        """Write buffered samples to ``.tar`` shard files.

        In streaming mode (``streaming=True``), returns the list of shard
        files that were incrementally written during ``add_sample`` calls
        and flushes any open shard.  Call this to finalize.

        Each sample in the tar contains:

        - ``{sample_id}.latent.npy`` — latent tensor
        - ``{sample_id}.prompt.npy`` — text embedding
        - ``{sample_id}.fgpp_cond.npy`` — condition tensor
          (if provided)
        - ``{sample_id}.meta.json`` — metadata

        Shards split when the current shard would exceed
        *max_shard_bytes*.

        Args:
            output_dir: Directory to write shard files into.

        Returns:
            List of created shard file paths.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Streaming mode: set output_dir for future add_sample calls
        # and flush any existing open shard
        if self._streaming:
            if self._stream_output_dir is None:
                self._stream_output_dir = output_dir
            # Flush remaining open tar
            if self._stream_tar is not None:
                self._stream_tar.close()
                self._stream_tar = None
            # Return streaming shard paths + any buffered samples
            paths = list(self._stream_shard_paths)
            self._stream_shard_paths.clear()
            # Also flush any non-streaming buffered samples
            if self._samples or self._preference_entries:
                paths.extend(self._build_buffered_shards(output_dir))
            return paths

        return self._build_buffered_shards(output_dir)
