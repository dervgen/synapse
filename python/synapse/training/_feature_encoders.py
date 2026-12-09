"""Offline latent pre-encoding and WebDataset-compatible shard builder.

Provides Protocol classes for pluggable latent/text encoders,
deterministic test implementations, a ``FeatureStoreBuilder`` that
pre-encodes video+caption samples into ``.tar`` shards, and a streaming
iterator ``iter_feature_shards()`` for reading them back.

Heavy dependencies are lazy-imported inside methods.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from synapse.errors import (
    BackendUnavailableError,
    ContractValidationError,
)

logger = logging.getLogger(__name__)

_SAMPLE_ID_REGEX = re.compile(r"^[A-Za-z0-9_\-.]+$")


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
    from synapse.bridge.wire_codec import select_default_cuda_dtype

    resolved_dev = device or ("cuda" if torch_mod.cuda.is_available() else "cpu")
    if torch_dtype is not None:
        return resolved_dev, torch_dtype
    return resolved_dev, select_default_cuda_dtype(torch_mod, resolved_dev)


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
