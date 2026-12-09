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
import logging
import os
import re
import shutil
import subprocess
import tarfile
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from synapse.errors import (
    AssetNotFoundError,
    BackendUnavailableError,
    ContractValidationError,
)
from synapse.training._license_guard import assert_commercial_training_license

logger = logging.getLogger(__name__)

_SAMPLE_ID_REGEX = re.compile(r"^[A-Za-z0-9_\-.]+$")

# -------------------------------------------------------------------
# Structured caption formatter
# -------------------------------------------------------------------


def format_structured_caption(
    trigger_token: str,
    subject_desc: str,
    lighting_env: str,
    camera_motion: str,
    art_style_tag: str,
) -> str:
    """Build a five-segment deterministic caption string.

    Format::

        "{trigger_token}, {subject_desc}, {lighting_env},
         {camera_motion}, {art_style_tag}"

    Args:
        trigger_token: LoRA trigger word (e.g. ``"sks"``).
        subject_desc: Subject description.
        lighting_env: Lighting / environment note.
        camera_motion: Camera motion label.
        art_style_tag: Art style tag.

    Returns:
        Concatenated caption string.

    Raises:
        ContractValidationError: If any field is empty.
    """
    fields = {
        "trigger_token": trigger_token,
        "subject_desc": subject_desc,
        "lighting_env": lighting_env,
        "camera_motion": camera_motion,
        "art_style_tag": art_style_tag,
    }
    for name, value in fields.items():
        if not value or not value.strip():
            raise ContractValidationError(
                f"Caption field '{name}' must not be empty",
                agent_fix_hint=(f"Provide a non-empty value for '{name}'."),
            )

    return f"{trigger_token}, {subject_desc}, {lighting_env}, {camera_motion}, {art_style_tag}"


# -------------------------------------------------------------------
# Encoder protocols
# -------------------------------------------------------------------


@runtime_checkable
class LatentEncoderProtocol(Protocol):
    """Protocol for video-to-latent encoders."""

    def encode(self, frames: np.ndarray) -> np.ndarray:
        """Encode ``[T, H, W, C]`` uint8 to latent tensor.

        Returns:
            ``[C_latent, tau, H/8, W/8]`` float32 latent.
        """
        ...


@runtime_checkable
class TextEncoderProtocol(Protocol):
    """Protocol for text-to-embedding encoders."""

    def encode(self, text: str) -> np.ndarray:
        """Encode text to ``[D]`` float32 embedding vector."""
        ...


# -------------------------------------------------------------------
# Real Wan 2.1 Causal VAE & UMT5-XXL Encoders (PR-M88-07)
# -------------------------------------------------------------------


def _select_torch_device_and_dtype(
    torch_mod: Any,
    device: str | None,
    torch_dtype: Any | None,
) -> tuple[str, Any]:
    """Select inference device and safe default dtype for local Wan VAE / UMT5 encoders."""
    resolved_dev = device or ("cuda" if torch_mod.cuda.is_available() else "cpu")
    if torch_dtype is not None:
        return resolved_dev, torch_dtype
    if resolved_dev.startswith("cuda"):
        use_bf16 = False
        try:
            use_bf16 = bool(torch_mod.cuda.is_bf16_supported())
            if use_bf16:
                cap = torch_mod.cuda.get_device_capability(0)
                if isinstance(cap, tuple) and cap and isinstance(cap[0], int) and cap[0] < 8:
                    use_bf16 = False
        except (RuntimeError, AttributeError, AssertionError, ValueError):
            use_bf16 = False
        return resolved_dev, (torch_mod.bfloat16 if use_bf16 else torch_mod.float16)
    return resolved_dev, torch_mod.float32


def _resolve_local_component_dir(
    model_path: str | Path | None,
    *,
    subfolder: str | None,
    component_label: str,
    require_config_json: bool = True,
) -> Path:
    """Resolve and validate a local model component directory, failing closed with ExitCode 30."""
    if model_path is None or not str(model_path).strip():
        raise BackendUnavailableError(
            f"{component_label} requires a local 'model_path' pointing to pretrained weights.",
            agent_fix_hint=(
                f"Pass model_path pointing to local {component_label} weights, or explicitly pass "
                "allow_mock_encoder=True / --mock-encoder for CPU smoke tests."
            ),
        )
    root = Path(model_path)
    if not root.exists():
        raise BackendUnavailableError(
            f"Local {component_label} weights directory not found at '{root}'.",
            agent_fix_hint=(
                f"Mount or download pretrained {component_label} weights to '{root}', or pass "
                "allow_mock_encoder=True / --mock-encoder for offline testing."
            ),
        )
    candidate = (root / subfolder) if (subfolder and (root / subfolder).is_dir()) else root
    if require_config_json and not (candidate / "config.json").is_file():
        raise BackendUnavailableError(
            f"Local {component_label} directory '{candidate}' is missing 'config.json'.",
            agent_fix_hint=(
                f"Ensure '{root}' contains a valid HuggingFace/Diffusers {component_label} "
                "checkpoint (with config.json and safetensors weights)."
            ),
        )
    return candidate


class WanCausalVAEEncoder:
    """Real Wan 2.1 3D Causal VAE latent encoder (``diffusers.AutoencoderKLWan``).

    Lazily imports ``torch`` and ``diffusers`` and loads local weights strictly
    with ``local_files_only=True``. Fails closed with
    :class:`~synapse.errors.BackendUnavailableError` (ExitCode 30) when
    dependencies or local weights are absent.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        subfolder: str | None = "vae",
        device: str | None = None,
        torch_dtype: Any | None = None,
        vae_model: Any | None = None,
    ) -> None:
        self.model_path = str(model_path) if model_path is not None else ""
        self._subfolder = subfolder
        self._device_str = device
        self._torch_dtype = torch_dtype
        self._vae = vae_model
        self._resolved_device: str | None = device
        self._resolved_dtype: Any | None = torch_dtype

    def is_available(self) -> bool:
        """Return ``True`` if a VAE instance is pre-injected or local weights + deps exist."""
        if self._vae is not None:
            return True
        if not self.model_path:
            return False
        root = Path(self.model_path)
        if not root.exists():
            return False
        candidate = (
            (root / self._subfolder)
            if (self._subfolder and (root / self._subfolder).is_dir())
            else root
        )
        if not (candidate / "config.json").is_file():
            return False
        import importlib.util

        return bool(importlib.util.find_spec("torch") and importlib.util.find_spec("diffusers"))

    def ensure_loaded(self) -> Any:
        """Lazily load ``AutoencoderKLWan`` from local ``model_path`` or raise ExitCode 30."""
        if self._vae is not None:
            return self._vae

        target_dir = _resolve_local_component_dir(
            self.model_path,
            subfolder=self._subfolder,
            component_label="WanCausalVAEEncoder",
            require_config_json=True,
        )

        try:
            import torch
        except ImportError as exc:
            raise BackendUnavailableError(
                "PyTorch is required for WanCausalVAEEncoder but is not installed.",
                agent_fix_hint="Install GPU/PyTorch extras: pip install 'synapse[gpu]'",
            ) from exc

        try:
            import diffusers
        except ImportError as exc:
            raise BackendUnavailableError(
                "diffusers is required for WanCausalVAEEncoder but is not installed.",
                agent_fix_hint="Install diffusers: pip install 'synapse[gpu]' or pip install diffusers",
            ) from exc

        vae_cls = getattr(diffusers, "AutoencoderKLWan", None)
        if vae_cls is None or not hasattr(vae_cls, "from_pretrained"):
            raise BackendUnavailableError(
                "Installed diffusers does not expose AutoencoderKLWan.from_pretrained.",
                agent_fix_hint="Upgrade diffusers to a version providing AutoencoderKLWan.",
            )

        dev, dtype = _select_torch_device_and_dtype(torch, self._device_str, self._torch_dtype)
        try:
            vae = vae_cls.from_pretrained(
                str(target_dir),
                torch_dtype=dtype,
                local_files_only=True,
            )
            if hasattr(vae, "to"):
                vae = vae.to(dev)
            if hasattr(vae, "eval"):
                vae.eval()
        except BackendUnavailableError:
            raise
        except Exception as exc:
            raise BackendUnavailableError(
                f"Failed to load AutoencoderKLWan from '{target_dir}': {exc}",
                agent_fix_hint=(
                    f"Verify local Wan VAE weights at '{target_dir}' are complete and compatible "
                    "with the installed diffusers version."
                ),
            ) from exc

        self._vae = vae
        self._resolved_device = dev
        self._resolved_dtype = dtype
        return self._vae

    def encode(self, frames: np.ndarray) -> np.ndarray:
        """Encode ``[T, H, W, 3]`` frames into ``[C_latent, tau, H/8, W/8]`` float32 latents."""
        arr = np.asarray(frames)
        if arr.ndim != 4 or arr.shape[-1] != 3 or arr.shape[0] < 1:
            raise ContractValidationError(
                f"WanCausalVAEEncoder expected frames shape [T, H, W, 3], got {arr.shape}.",
                agent_fix_hint="Pass video frames with shape (T, H, W, 3) and T >= 1.",
            )

        vae = self.ensure_loaded()
        try:
            import torch
        except ImportError as exc:
            raise BackendUnavailableError(
                "PyTorch is required for WanCausalVAEEncoder.encode().",
                agent_fix_hint="Install PyTorch via pip install 'synapse[gpu]'.",
            ) from exc

        if np.issubdtype(arr.dtype, np.integer):
            f32 = (arr.astype(np.float32) / 127.5) - 1.0
        else:
            f32 = arr.astype(np.float32, copy=False)
            if f32.size > 0:
                fmin, fmax = float(np.min(f32)), float(np.max(f32))
                if fmin >= -1e-3 and fmax <= 1.0 + 1e-3:
                    f32 = f32 * 2.0 - 1.0
                elif fmax > 1.0 + 1e-3:
                    f32 = (f32 / 127.5) - 1.0

        # [T, H, W, C] -> [1, C, T, H, W]
        ncthw = np.ascontiguousarray(np.transpose(f32, (3, 0, 1, 2))[np.newaxis, ...])

        dev = self._resolved_device
        dtype = self._resolved_dtype
        if dev is None or dtype is None:
            param_iter = getattr(vae, "parameters", None)
            first_param = next(iter(param_iter()), None) if callable(param_iter) else None
            if first_param is not None:
                dev = dev or str(first_param.device)
                dtype = dtype or first_param.dtype
            else:
                dev, dtype = _select_torch_device_and_dtype(torch, dev, dtype)

        tensor = torch.from_numpy(ncthw).to(device=dev, dtype=dtype)
        with torch.no_grad():
            enc_out = vae.encode(tensor)
            if hasattr(enc_out, "latent_dist"):
                dist = enc_out.latent_dist
                lat = dist.mean if hasattr(dist, "mean") else dist.mode()
            elif hasattr(enc_out, "latents"):
                lat = enc_out.latents
            elif isinstance(enc_out, tuple):
                lat = enc_out[0]
            else:
                lat = enc_out

            cfg = getattr(vae, "config", None)
            lat_mean = getattr(cfg, "latents_mean", None)
            lat_std = getattr(cfg, "latents_std", None)
            if lat_mean is not None and lat_std is not None:
                mean_t = torch.as_tensor(lat_mean, device=lat.device, dtype=lat.dtype).view(
                    1, -1, 1, 1, 1
                )
                std_t = torch.as_tensor(lat_std, device=lat.device, dtype=lat.dtype).view(
                    1, -1, 1, 1, 1
                )
                lat = (lat - mean_t) / torch.clamp(std_t, min=1e-6)
            else:
                scale = getattr(cfg, "scaling_factor", None)
                if isinstance(scale, (int, float)) and scale > 0:
                    lat = lat * float(scale)

        if lat.ndim == 5 and lat.shape[0] == 1:
            lat = lat[0]
        return np.asarray(lat.detach().to(dtype=torch.float32).cpu().numpy(), dtype=np.float32)


class UMT5TextEncoder:
    """Real UMT5-XXL text encoder (``AutoTokenizer`` + ``UMT5EncoderModel``).

    Lazily imports ``torch`` and ``transformers`` and loads local weights strictly
    with ``local_files_only=True``. Fails closed with
    :class:`~synapse.errors.BackendUnavailableError` (ExitCode 30) when
    dependencies or local weights are absent.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        tokenizer_subfolder: str | None = "tokenizer",
        encoder_subfolder: str | None = "text_encoder",
        max_length: int = 512,
        device: str | None = None,
        torch_dtype: Any | None = None,
        tokenizer: Any | None = None,
        text_encoder: Any | None = None,
    ) -> None:
        self.model_path = str(model_path) if model_path is not None else ""
        self._tokenizer_subfolder = tokenizer_subfolder
        self._encoder_subfolder = encoder_subfolder
        self._max_length = max(1, int(max_length))
        self._device_str = device
        self._torch_dtype = torch_dtype
        self._tokenizer = tokenizer
        self._text_encoder = text_encoder
        self._resolved_device: str | None = device
        self._resolved_dtype: Any | None = torch_dtype

    def is_available(self) -> bool:
        """Return ``True`` if tokenizer+encoder are pre-injected or local weights + deps exist."""
        if self._tokenizer is not None and self._text_encoder is not None:
            return True
        if not self.model_path:
            return False
        root = Path(self.model_path)
        if not root.exists():
            return False
        enc_dir = (
            (root / self._encoder_subfolder)
            if (self._encoder_subfolder and (root / self._encoder_subfolder).is_dir())
            else root
        )
        if not (enc_dir / "config.json").is_file():
            return False
        import importlib.util

        return bool(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"))

    def ensure_loaded(self) -> tuple[Any, Any]:
        """Lazily load ``AutoTokenizer`` + ``UMT5EncoderModel`` or raise ExitCode 30."""
        if self._tokenizer is not None and self._text_encoder is not None:
            return self._tokenizer, self._text_encoder

        enc_dir = _resolve_local_component_dir(
            self.model_path,
            subfolder=self._encoder_subfolder,
            component_label="UMT5TextEncoder",
            require_config_json=True,
        )
        tok_dir = _resolve_local_component_dir(
            self.model_path,
            subfolder=self._tokenizer_subfolder,
            component_label="UMT5TextEncoder tokenizer",
            require_config_json=False,
        )

        try:
            import torch
        except ImportError as exc:
            raise BackendUnavailableError(
                "PyTorch is required for UMT5TextEncoder but is not installed.",
                agent_fix_hint="Install GPU/PyTorch extras: pip install 'synapse[gpu]'",
            ) from exc

        try:
            import transformers
        except ImportError as exc:
            raise BackendUnavailableError(
                "transformers is required for UMT5TextEncoder but is not installed.",
                agent_fix_hint="Install transformers: pip install 'synapse[gpu]' or pip install transformers",
            ) from exc

        tok_cls = getattr(transformers, "AutoTokenizer", None)
        enc_cls = getattr(transformers, "UMT5EncoderModel", None)
        if tok_cls is None or enc_cls is None:
            raise BackendUnavailableError(
                "Installed transformers does not expose AutoTokenizer and UMT5EncoderModel.",
                agent_fix_hint="Upgrade transformers to a version providing UMT5EncoderModel.",
            )

        dev, dtype = _select_torch_device_and_dtype(torch, self._device_str, self._torch_dtype)
        try:
            tok = tok_cls.from_pretrained(str(tok_dir), local_files_only=True)
            enc = enc_cls.from_pretrained(
                str(enc_dir),
                torch_dtype=dtype,
                local_files_only=True,
            )
            if hasattr(enc, "to"):
                enc = enc.to(dev)
            if hasattr(enc, "eval"):
                enc.eval()
        except BackendUnavailableError:
            raise
        except Exception as exc:
            raise BackendUnavailableError(
                f"Failed to load UMT5TextEncoder from '{enc_dir}': {exc}",
                agent_fix_hint=(
                    f"Verify local UMT5 tokenizer/encoder weights at '{self.model_path}' are "
                    "complete and compatible with the installed transformers version."
                ),
            ) from exc

        self._tokenizer = tok
        self._text_encoder = enc
        self._resolved_device = dev
        self._resolved_dtype = dtype
        return self._tokenizer, self._text_encoder

    def encode(self, text: str) -> np.ndarray:
        """Encode *text* via UMT5-XXL into a float32 embedding tensor ``[L, D]``."""
        tok, enc = self.ensure_loaded()
        try:
            import torch
        except ImportError as exc:
            raise BackendUnavailableError(
                "PyTorch is required for UMT5TextEncoder.encode().",
                agent_fix_hint="Install PyTorch via pip install 'synapse[gpu]'.",
            ) from exc

        dev = self._resolved_device
        if dev is None:
            param_iter = getattr(enc, "parameters", None)
            first_param = next(iter(param_iter()), None) if callable(param_iter) else None
            dev = str(first_param.device) if first_param is not None else "cpu"

        encoded_inputs = tok(
            text,
            max_length=self._max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        call_kwargs: dict[str, Any] = {}
        for k in ("input_ids", "attention_mask"):
            val = (
                encoded_inputs.get(k)
                if isinstance(encoded_inputs, Mapping)
                else getattr(encoded_inputs, k, None)
            )
            if val is not None:
                call_kwargs[k] = val.to(dev) if hasattr(val, "to") else val

        with torch.no_grad():
            out = enc(**call_kwargs)
            if hasattr(out, "last_hidden_state"):
                hidden = out.last_hidden_state
            elif isinstance(out, tuple) and len(out) > 0:
                hidden = out[0]
            else:
                hidden = out

        if hasattr(hidden, "ndim") and hidden.ndim >= 3 and hidden.shape[0] == 1:
            hidden = hidden[0]
        return np.asarray(hidden.detach().to(dtype=torch.float32).cpu().numpy(), dtype=np.float32)


# -------------------------------------------------------------------
# Deterministic test encoders
# -------------------------------------------------------------------


class LinearProjectionEncoder:
    """Deterministic latent encoder for CI/testing.

    Down-samples spatially by 8x (average pooling) and temporally
    by 4x, then projects to 16 latent channels via a fixed random
    matrix seeded with 42.

    Args:
        latent_channels: Number of output latent channels.
        seed: RNG seed for the projection matrix.
    """

    def __init__(
        self,
        latent_channels: int = 16,
        seed: int = 42,
    ) -> None:
        self._channels = latent_channels
        self._seed = seed

    def encode(self, frames: np.ndarray) -> np.ndarray:
        """Encode ``[T, H, W, C]`` uint8 frames.

        Returns:
            ``[C_latent, tau, H//8, W//8]`` float32.
        """
        frames = np.asarray(frames, dtype=np.float32) / 255.0
        t, h, w, c = frames.shape

        # Temporal compression: Wan 3D causal 4x binning — frame 0 is isolated,
        # subsequent frames are grouped as [1:5], [5:9], ...
        tau = (t - 1) // 4 + 1
        temporal = np.zeros(
            (tau, h, w, c),
            dtype=np.float32,
        )
        temporal[0] = frames[0]
        for i in range(1, tau):
            src_start = 1 + (i - 1) * 4
            src_end = min(src_start + 4, t)
            temporal[i] = frames[src_start:src_end].mean(axis=0)

        # Spatial compression: 8x average pooling
        h8 = h // 8
        w8 = w // 8
        spatial = np.zeros(
            (tau, h8, w8, c),
            dtype=np.float32,
        )
        for yi in range(h8):
            for xi in range(w8):
                block = temporal[
                    :,
                    yi * 8 : (yi + 1) * 8,
                    xi * 8 : (xi + 1) * 8,
                    :,
                ]
                spatial[:, yi, xi, :] = block.mean(axis=(1, 2))

        # Linear projection: [C] -> [C_latent]
        rng = np.random.RandomState(self._seed)
        proj = rng.randn(c, self._channels).astype(np.float32)
        proj *= 0.1

        # spatial: [tau, h8, w8, C] -> [tau, h8, w8, C_latent]
        flat = spatial.reshape(-1, c)
        projected = (flat @ proj).reshape(
            tau,
            h8,
            w8,
            self._channels,
        )

        # Rearrange to [C_latent, tau, h8, w8]
        return np.asarray(projected.transpose(3, 0, 1, 2))


class LinearProjectionTextEncoder:
    """Deterministic text encoder for CI/testing.

    Hashes the input text to produce a fixed-length float32 vector.

    Args:
        embed_dim: Output embedding dimension.
    """

    def __init__(self, embed_dim: int = 512) -> None:
        self._dim = embed_dim

    def encode(self, text: str) -> np.ndarray:
        """Encode *text* to ``[D]`` float32 embedding.

        Uses SHA-256 hash expansion for determinism.
        """
        digest = hashlib.sha256(
            text.encode("utf-8"),
        ).digest()

        # Expand hash to fill embed_dim floats
        result = np.zeros(self._dim, dtype=np.float32)
        hash_floats = (
            np.frombuffer(
                digest,
                dtype=np.uint8,
            ).astype(np.float32)
            / 255.0
        )

        n_hash = len(hash_floats)
        for i in range(self._dim):
            idx = i % n_hash
            # Combine with position for variation
            result[i] = hash_floats[idx] * (0.5 + 0.5 * np.sin(float(i) * 0.1))

        return result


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


class FeatureStoreBuilder:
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
                    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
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
    import re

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
