"""Commercial-safe CLIP ViT-B/32 (512d) and DINOv2 ViT-B/14 (768d) embedding endpoints (RFC 0128).

Provides ``/encode-text``, ``/encode-image`` (``multipart/form-data`` or JSON single/multi-view
``multiview_0..5.png``), and ``/encode-shape-768`` with mandatory CAS ``SHA256SUMS`` verification
(Fail-Closed HTTP 503 on missing/tampered weights or unavailable runtime, NEG-203-07), strict
local media root sandboxing, outbound SSRF validation, and ``X-Callback-Signature`` HMAC-SHA256
``ProcessingCallbackInput`` delivery for Asset Vault (G203-09 / PL128-P0-06 / PL128-P0-07).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import importlib
import io
import ipaddress
import json
import math
import os
import socket
import threading
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from email.parser import BytesParser
from email.policy import default as default_email_policy
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from dervgen_serving.cas import compute_sha256

CLIP_EMBEDDING_DIM = 512
DINOV2_EMBEDDING_DIM = 768
EMBEDDING_VRAM_GB: dict[str, float] = {
    "clip_embed": 1.5,
    "dinov2_embed": 1.5,
}
CLIP_MODEL_ID = "clip-vit-base-patch32"
DINOV2_MODEL_ID = "dinov2-vitb14"
LEGACY_EMBEDDING_MODEL_ALIASES: dict[str, str] = {
    "clip-vit-b-32": CLIP_MODEL_ID,
    "clip_vit_b32": CLIP_MODEL_ID,
    "dinov2-vit-b-14": DINOV2_MODEL_ID,
    "dinov2_vitb14": DINOV2_MODEL_ID,
}
CALLBACK_SIGNATURE_HEADER = "X-Callback-Signature"


def normalize_embedding_model_name(model_name: str) -> str:
    """Resolve legacy RFC 0128 model aliases to canonical Asset Vault model IDs."""
    key = model_name.strip()
    return LEGACY_EMBEDDING_MODEL_ALIASES.get(key.lower(), key)


_WEIGHT_EXTENSIONS: tuple[str, ...] = (".safetensors", ".pt", ".pth", ".bin", ".onnx")
_ALLOWED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
)
_MAX_IMAGE_DOWNLOAD_BYTES = 32 * 1024 * 1024
_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
_LINK_LOCAL_V4_NETWORK = ipaddress.ip_network("169.254.0.0/16")
_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(1, 3, 1, 1)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(1, 3, 1, 1)


class EmbeddingWeightsUnavailableError(RuntimeError):
    """Raised Fail-Closed (HTTP 503) when CLIP/DINOv2 weights, SHA256SUMS, or runtime are unavailable."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "WEIGHTS_MISSING",
        agent_fix_hint: str = (
            "Stage verified CLIP ViT-B/32 (MIT) or DINOv2 ViT-B/14 (Apache-2.0) weights with a "
            "complete SHA256SUMS manifest in DERVGEN_CLIP_WEIGHTS_DIR / DERVGEN_DINOV2_WEIGHTS_DIR "
            "or DERVGEN_CAS_DIR, and ensure torch/transformers (or open_clip/onnxruntime) is installed."
        ),
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.exit_code = 30
        self.agent_fix_hint = agent_fix_hint


class UnsafeMediaRequestError(ValueError):
    """Raised (HTTP 400) when image_path, image_urls, or callback_url violates sandbox/SSRF policy."""

    def __init__(self, message: str, *, error_code: str = "ERR_INVALID_REQUEST") -> None:
        super().__init__(message)
        self.error_code = error_code


class ClipEncoderRuntime(Protocol):
    """Protocol implemented by real local CLIP ViT-B/32 runtimes."""

    def encode_text(self, prompt: str) -> np.ndarray:
        """Encode text prompt into a raw 512d float32 feature vector."""

    def encode_images(self, pil_images: list[Any]) -> np.ndarray:
        """Encode 1..N RGB PIL images and mean-pool into a raw 512d float32 vector."""


class Dinov2EncoderRuntime(Protocol):
    """Protocol implemented by real local DINOv2 ViT-B/14 runtimes."""

    def encode_images(self, rgb_arrays: list[np.ndarray]) -> np.ndarray:
        """Encode 1..N float32 [0, 1] HWC RGB arrays and mean-pool into a raw 768d float32 vector."""


ClipLoaderFn = Callable[[Path, list[Path]], ClipEncoderRuntime]
Dinov2LoaderFn = Callable[[Path, list[Path]], Dinov2EncoderRuntime]


def _l2_normalize(vec: np.ndarray, *, expected_dim: int) -> list[float]:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.shape != (expected_dim,):
        raise EmbeddingWeightsUnavailableError(
            f"Encoder produced vector of shape {arr.shape}, expected ({expected_dim},).",
            error_code="WEIGHTS_MISSING",
        )
    if not bool(np.all(np.isfinite(arr))):
        raise EmbeddingWeightsUnavailableError(
            "Encoder produced non-finite (NaN/Inf) embedding vector.",
            error_code="WEIGHTS_MISSING",
        )
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise EmbeddingWeightsUnavailableError(
            "Encoder produced degenerate zero embedding vector.",
            error_code="WEIGHTS_MISSING",
        )
    return [float(x) for x in (arr / norm)]


def _decode_pil_rgb(raw_bytes: bytes) -> Any:
    """Decode PNG/JPEG/WebP image bytes into a PIL RGB image (fail-closed on corrupt input)."""
    if not raw_bytes:
        raise ValueError("Empty image payload.")
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted image bytes: {exc}") from exc


def _resolve_model_dir_and_manifest(
    cas_dir: Path,
    *,
    env_keys: tuple[str, ...],
    subdirs: tuple[str, ...],
    model_label: str,
) -> tuple[Path, list[Path], bytes, tuple[Any, ...]]:
    """Locate local model dir, checkpoints, mandatory ``SHA256SUMS``, and stat fingerprint."""
    model_dir: Path | None = None
    explicit_env_used: str | None = None
    for env_key in env_keys:
        raw = os.environ.get(env_key, "").strip()
        if not raw:
            continue
        explicit_env_used = env_key
        cand = Path(raw).expanduser()
        if cand.is_dir():
            model_dir = cand
        elif cand.is_file():
            model_dir = cand.parent
        else:
            raise EmbeddingWeightsUnavailableError(
                f"{model_label} weights directory from {env_key} does not exist: {cand}",
                error_code="WEIGHTS_MISSING",
            )
        break

    if model_dir is None:
        for subdir in subdirs:
            cand = cas_dir / subdir
            if cand.is_dir():
                model_dir = cand
                break

    if model_dir is None or not model_dir.is_dir():
        joined_subdirs = ",".join(subdirs)
        loc = explicit_env_used or f"{cas_dir}/{{{joined_subdirs}}}"
        raise EmbeddingWeightsUnavailableError(
            f"{model_label} model weights directory missing ({loc}).",
            error_code="WEIGHTS_MISSING",
        )

    candidates = sorted(
        p for p in model_dir.iterdir() if p.is_file() and p.suffix.lower() in _WEIGHT_EXTENSIONS
    )
    if not candidates:
        exts_text = ", ".join(_WEIGHT_EXTENSIONS)
        raise EmbeddingWeightsUnavailableError(
            f"No verified weight checkpoints ({exts_text}) found under {model_dir}.",
            error_code="WEIGHTS_MISSING",
        )

    sums_path = model_dir / "SHA256SUMS"
    if not sums_path.is_file():
        raise EmbeddingWeightsUnavailableError(
            f"Mandatory SHA256SUMS manifest missing in {model_dir}.",
            error_code="WEIGHTS_MISSING",
            agent_fix_hint=(
                f"Generate a SHA256SUMS file inside {model_dir} covering every weight checkpoint "
                "file (e.g. `sha256sum model.safetensors > SHA256SUMS`)."
            ),
        )
    sums_bytes = sums_path.read_bytes()
    ckpt_stats = tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in candidates)
    fingerprint = (str(model_dir.resolve()), ckpt_stats, sums_bytes)
    return model_dir, candidates, sums_bytes, fingerprint


def _verify_mandatory_sha256sums(
    model_dir: Path,
    candidates: list[Path],
    sums_bytes: bytes,
) -> None:
    """Strictly verify that ``SHA256SUMS`` lists and matches EVERY checkpoint in ``candidates``."""
    try:
        text = sums_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise EmbeddingWeightsUnavailableError(
            f"SHA256SUMS in {model_dir} is not valid UTF-8: {exc}",
            error_code="WEIGHTS_MISSING",
        ) from exc

    expected: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        digest = parts[0].strip().lower()
        filename = parts[-1].lstrip("*").removeprefix("./")
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise EmbeddingWeightsUnavailableError(
                f"Malformed SHA-256 entry in {model_dir / 'SHA256SUMS'} for '{filename}'.",
                error_code="WEIGHTS_MISSING",
            )
        expected[filename] = digest

    if not expected:
        raise EmbeddingWeightsUnavailableError(
            f"SHA256SUMS in {model_dir} contains no valid SHA-256 entries.",
            error_code="WEIGHTS_MISSING",
        )

    for ckpt in candidates:
        if ckpt.name not in expected:
            raise EmbeddingWeightsUnavailableError(
                f"Checkpoint '{ckpt.name}' is not listed in {model_dir / 'SHA256SUMS'}.",
                error_code="WEIGHTS_MISSING",
            )
        actual = compute_sha256(ckpt).lower()
        if actual != expected[ckpt.name]:
            raise EmbeddingWeightsUnavailableError(
                f"SHA-256 mismatch for {ckpt.name}: expected {expected[ckpt.name]}, got {actual}.",
                error_code="WEIGHTS_MISSING",
            )


class _TransformersClipRuntime:
    """Real local HuggingFace ``transformers.CLIPModel`` + ``CLIPProcessor`` runtime."""

    def __init__(self, *, torch_mod: Any, device: Any, model: Any, processor: Any) -> None:
        self._torch = torch_mod
        self._device = device
        self._model = model
        self._processor = processor

    def _move_inputs(self, encoded: Any) -> dict[str, Any]:
        items = encoded.items() if hasattr(encoded, "items") else dict(encoded).items()
        return {k: (v.to(self._device) if hasattr(v, "to") else v) for k, v in items}

    @staticmethod
    def _extract_tensor(out: Any, attr_names: tuple[str, ...]) -> Any:
        if hasattr(out, "detach"):
            return out
        for attr in attr_names:
            val = getattr(out, attr, None)
            if val is not None and hasattr(val, "detach"):
                return val
        raise EmbeddingWeightsUnavailableError(
            f"CLIP model returned unsupported feature type {type(out).__name__}.",
            error_code="WEIGHTS_MISSING",
        )

    def encode_text(self, prompt: str) -> np.ndarray:
        encoded = self._processor(text=[prompt], return_tensors="pt", padding=True, truncation=True)
        inputs = self._move_inputs(encoded)
        with self._torch.no_grad():
            raw = self._model.get_text_features(**inputs)
            feats = self._extract_tensor(raw, ("text_embeds", "pooler_output"))
            arr = feats.detach().float().cpu().numpy().astype(np.float32)
        if arr.ndim == 2:
            arr = arr[0]
        return np.asarray(arr, dtype=np.float32)

    def encode_images(self, pil_images: list[Any]) -> np.ndarray:
        encoded = self._processor(images=pil_images, return_tensors="pt")
        inputs = self._move_inputs(encoded)
        with self._torch.no_grad():
            raw = self._model.get_image_features(**inputs)
            feats = self._extract_tensor(raw, ("image_embeds", "pooler_output"))
            arr = feats.detach().float().cpu().numpy().astype(np.float32)
        if arr.ndim == 1:
            return np.asarray(arr, dtype=np.float32)
        return np.asarray(arr.mean(axis=0), dtype=np.float32)


class _OpenClipRuntime:
    """Real local ``open_clip`` ViT-B/32 runtime."""

    def __init__(
        self,
        *,
        torch_mod: Any,
        device: Any,
        model: Any,
        preprocess: Any,
        tokenizer: Any,
    ) -> None:
        self._torch = torch_mod
        self._device = device
        self._model = model
        self._preprocess = preprocess
        self._tokenizer = tokenizer

    def encode_text(self, prompt: str) -> np.ndarray:
        tokens = self._tokenizer([prompt])
        if hasattr(tokens, "to"):
            tokens = tokens.to(self._device)
        with self._torch.no_grad():
            feats = self._model.encode_text(tokens)
            arr = feats.detach().float().cpu().numpy().astype(np.float32)
        return np.asarray(arr[0] if arr.ndim == 2 else arr, dtype=np.float32)

    def encode_images(self, pil_images: list[Any]) -> np.ndarray:
        batch = self._torch.stack([self._preprocess(img) for img in pil_images])
        if hasattr(batch, "to"):
            batch = batch.to(self._device)
        with self._torch.no_grad():
            feats = self._model.encode_image(batch)
            arr = feats.detach().float().cpu().numpy().astype(np.float32)
        return np.asarray(arr if arr.ndim == 1 else arr.mean(axis=0), dtype=np.float32)


class _OnnxClipRuntime:
    """Real local ``onnxruntime`` CLIP ViT-B/32 runtime (zero network download)."""

    def __init__(
        self,
        *,
        vision_session: Any | None,
        text_session: Any | None,
        tokenizer: Any | None,
    ) -> None:
        self._vision_session = vision_session
        self._text_session = text_session
        self._tokenizer = tokenizer

    def encode_text(self, prompt: str) -> np.ndarray:
        if self._text_session is None or self._tokenizer is None:
            raise EmbeddingWeightsUnavailableError(
                "ONNX CLIP text encoder or local tokenizer is not staged in weights directory.",
                error_code="WEIGHTS_MISSING",
            )
        encoded = self._tokenizer(
            [prompt], return_tensors="np", padding="max_length", truncation=True, max_length=77
        )
        feed: dict[str, Any] = {}
        for inp in self._text_session.get_inputs():
            if inp.name in encoded:
                feed[inp.name] = np.asarray(encoded[inp.name], dtype=np.int64)
        outputs = self._text_session.run(None, feed)
        arr = np.asarray(outputs[0], dtype=np.float32)
        return arr[0] if arr.ndim == 2 else arr.reshape(-1)

    def encode_images(self, pil_images: list[Any]) -> np.ndarray:
        if self._vision_session is None:
            raise EmbeddingWeightsUnavailableError(
                "ONNX CLIP vision encoder is not staged in weights directory.",
                error_code="WEIGHTS_MISSING",
            )
        from PIL import Image

        batch_list: list[np.ndarray] = []
        for img in pil_images:
            resized = img.resize((224, 224), Image.Resampling.BICUBIC)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
            chw = np.transpose(arr, (2, 0, 1))
            batch_list.append(chw)
        batch = (np.stack(batch_list, axis=0) - _CLIP_MEAN) / _CLIP_STD
        input_name = self._vision_session.get_inputs()[0].name
        outputs = self._vision_session.run(None, {input_name: batch.astype(np.float32)})
        arr = np.asarray(outputs[0], dtype=np.float32)
        return arr if arr.ndim == 1 else arr.mean(axis=0)


class _TorchDinov2Runtime:
    """Real local PyTorch DINOv2 ViT-B/14 runtime delegating to ``donor_probe_router``."""

    def __init__(
        self,
        *,
        torch_mod: Any,
        device: Any,
        model: Any,
        prepare_batch_fn: Any,
        extract_cls_fn: Any,
    ) -> None:
        self._torch = torch_mod
        self._device = device
        self._model = model
        self._prepare_batch = prepare_batch_fn
        self._extract_cls = extract_cls_fn

    def encode_images(self, rgb_arrays: list[np.ndarray]) -> np.ndarray:
        from synapse.recon.donor_probe_router import MissingWeightsError

        batch = self._prepare_batch(self._torch, rgb_arrays)
        try:
            with self._torch.no_grad():
                raw_out = self._model(batch.to(self._device))
                feats = self._extract_cls(self._torch, raw_out)
                arr = feats.detach().float().cpu().numpy().astype(np.float32)
        except MissingWeightsError as exc:
            raise EmbeddingWeightsUnavailableError(
                str(exc),
                error_code="WEIGHTS_MISSING",
                agent_fix_hint=getattr(exc, "agent_fix_hint", "") or str(exc),
            ) from exc
        if arr.ndim != 2 or arr.shape[1] != DINOV2_EMBEDDING_DIM:
            raise EmbeddingWeightsUnavailableError(
                f"DINOv2 forward pass returned invalid shape {arr.shape}, expected (N, {DINOV2_EMBEDDING_DIM}).",
                error_code="WEIGHTS_MISSING",
            )
        return np.asarray(arr.mean(axis=0), dtype=np.float32)


def _default_clip_loader(model_dir: Path, candidates: list[Path]) -> ClipEncoderRuntime:
    """Load real local CLIP ViT-B/32 via Transformers, OpenCLIP, or ONNX Runtime (zero downloads)."""
    onnx_files = [p for p in candidates if p.suffix.lower() == ".onnx"]
    non_onnx_files = [p for p in candidates if p.suffix.lower() != ".onnx"]

    # 1. Pure ONNX deployment (no PyTorch required)
    if onnx_files and not non_onnx_files:
        try:
            ort = importlib.import_module("onnxruntime")
        except ImportError as exc:
            raise EmbeddingWeightsUnavailableError(
                f"onnxruntime is required to load ONNX CLIP weights in {model_dir}: {exc}",
                error_code="TORCH_UNAVAILABLE",
                agent_fix_hint="Install onnxruntime (or stage PyTorch/Transformers CLIP weights).",
            ) from exc
        available = list(ort.get_available_providers())
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available
            else ["CPUExecutionProvider"]
        )
        vision_path = next((p for p in onnx_files if "vision" in p.name.lower()), onnx_files[0])
        text_path = next((p for p in onnx_files if "text" in p.name.lower()), None)
        try:
            vision_sess = ort.InferenceSession(str(vision_path), providers=providers)
            text_sess = (
                ort.InferenceSession(str(text_path), providers=providers)
                if text_path is not None
                else None
            )
        except Exception as exc:
            raise EmbeddingWeightsUnavailableError(
                f"Failed to initialize ONNX CLIP session from {model_dir}: {exc}",
                error_code="WEIGHTS_MISSING",
            ) from exc
        tokenizer = None
        if text_sess is not None:
            try:
                transformers = importlib.import_module("transformers")
                tokenizer = transformers.CLIPTokenizerFast.from_pretrained(
                    str(model_dir), local_files_only=True
                )
            except Exception:
                tokenizer = None
        return _OnnxClipRuntime(
            vision_session=vision_sess,
            text_session=text_sess,
            tokenizer=tokenizer,
        )

    # 2. PyTorch backends (Transformers CLIPModel+CLIPProcessor or OpenCLIP)
    try:
        torch_mod = importlib.import_module("torch")
    except ImportError as exc:
        raise EmbeddingWeightsUnavailableError(
            f"PyTorch ('torch') is not installed; cannot load CLIP ViT-B/32 weights from {model_dir}: {exc}",
            error_code="TORCH_UNAVAILABLE",
            agent_fix_hint="Install torch + transformers (or open_clip_torch) in the serving environment.",
        ) from exc

    device = torch_mod.device("cuda" if torch_mod.cuda.is_available() else "cpu")

    if (model_dir / "config.json").is_file():
        tf_mod: Any = None
        try:
            tf_mod = importlib.import_module("transformers")
        except ImportError:
            tf_mod = None
        if tf_mod is not None:
            try:
                model = tf_mod.CLIPModel.from_pretrained(str(model_dir), local_files_only=True)
                processor = tf_mod.CLIPProcessor.from_pretrained(
                    str(model_dir), local_files_only=True
                )
                model = model.to(device)
                model.eval()
                return _TransformersClipRuntime(
                    torch_mod=torch_mod,
                    device=device,
                    model=model,
                    processor=processor,
                )
            except Exception as exc:
                raise EmbeddingWeightsUnavailableError(
                    f"Failed to load local HuggingFace CLIP ViT-B/32 from {model_dir}: {exc}",
                    error_code="WEIGHTS_MISSING",
                    agent_fix_hint=(
                        "Ensure complete local_files_only CLIP ViT-B/32 config, tokenizer, "
                        "preprocessor_config.json, and verified safetensors/bin weights exist."
                    ),
                ) from exc

    try:
        open_clip = importlib.import_module("open_clip")
    except ImportError as exc:
        raise EmbeddingWeightsUnavailableError(
            f"Neither transformers (with config.json) nor open_clip is available to load CLIP weights in {model_dir}: {exc}",
            error_code="TORCH_UNAVAILABLE",
            agent_fix_hint=(
                "Install transformers (for HuggingFace CLIP dirs) or open_clip_torch (for OpenCLIP checkpoints)."
            ),
        ) from exc

    ckpt = non_onnx_files[0] if non_onnx_files else candidates[0]
    try:
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained=str(ckpt), device=device
        )
        tokenizer = open_clip.get_tokenizer("ViT-B-32")
        model.eval()
    except Exception as exc:
        raise EmbeddingWeightsUnavailableError(
            f"Failed to load local OpenCLIP ViT-B/32 checkpoint '{ckpt}': {exc}",
            error_code="WEIGHTS_MISSING",
        ) from exc

    return _OpenClipRuntime(
        torch_mod=torch_mod,
        device=device,
        model=model,
        preprocess=preprocess,
        tokenizer=tokenizer,
    )


def _default_dinov2_loader(model_dir: Path, candidates: list[Path]) -> Dinov2EncoderRuntime:
    """Load real local PyTorch DINOv2 ViT-B/14 via ``donor_probe_router._load_dinov2_vitb14_model``."""
    try:
        torch_mod = importlib.import_module("torch")
    except ImportError as exc:
        raise EmbeddingWeightsUnavailableError(
            f"PyTorch ('torch') is not installed; cannot load DINOv2 ViT-B/14 weights from {model_dir}: {exc}",
            error_code="TORCH_UNAVAILABLE",
            agent_fix_hint="Install torch (and transformers/timm) in the serving environment.",
        ) from exc

    from synapse.recon.donor_probe_router import (
        MissingWeightsError,
        _extract_cls_features_from_output,
        _load_dinov2_vitb14_model,
        _prepare_dinov2_batch,
    )

    source = model_dir if (model_dir / "config.json").is_file() else candidates[0]
    try:
        device, vit = _load_dinov2_vitb14_model(torch_mod, source)
    except MissingWeightsError as exc:
        raise EmbeddingWeightsUnavailableError(
            str(exc),
            error_code="WEIGHTS_MISSING",
            agent_fix_hint=getattr(exc, "agent_fix_hint", "")
            or "Stage verified DINOv2 ViT-B/14 weights in DERVGEN_DINOV2_WEIGHTS_DIR with SHA256SUMS.",
        ) from exc
    except Exception as exc:
        raise EmbeddingWeightsUnavailableError(
            f"Failed to load DINOv2 ViT-B/14 from '{source}': {exc}",
            error_code="WEIGHTS_MISSING",
        ) from exc

    return _TorchDinov2Runtime(
        torch_mod=torch_mod,
        device=device,
        model=vit,
        prepare_batch_fn=_prepare_dinov2_batch,
        extract_cls_fn=_extract_cls_features_from_output,
    )


def _parse_allowed_outbound_hosts(
    purpose: str = "callback",
) -> tuple[set[str], list[ipaddress.IPv4Network | ipaddress.IPv6Network]]:
    """Parse allowed hostnames/IPs/CIDRs strictly separated by purpose (image_url vs callback)."""
    env_var = (
        "DERVGEN_ALLOWED_IMAGE_HOSTS"
        if purpose == "image_url"
        else "DERVGEN_ALLOWED_CALLBACK_HOSTS"
    )
    raw = os.environ.get(env_var, "").strip()
    hosts: set[str] = set()
    networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for token in raw.split(",") if raw else ():
        item = token.strip().lower().rstrip(".")
        if not item:
            continue
        if "/" in item:
            try:
                networks.append(ipaddress.ip_network(item, strict=False))
                continue
            except ValueError:
                pass
        if item.startswith("[") and "]" in item:
            item = item[1 : item.index("]")]
        elif item.count(":") == 1 and item.split(":", 1)[1].isdigit():
            item = item.split(":", 1)[0]
        hosts.add(item)
    return hosts, networks


def _parse_allowed_callback_hosts() -> tuple[
    set[str], list[ipaddress.IPv4Network | ipaddress.IPv6Network]
]:
    return _parse_allowed_outbound_hosts("callback")


def _is_ip_allowed(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    allowed_hosts: set[str],
    allowed_networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network],
) -> bool:
    if str(ip_obj).lower() in allowed_hosts:
        return True
    if any(ip_obj in net for net in allowed_networks):
        return True
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return _is_ip_allowed(ip_obj.ipv4_mapped, allowed_hosts, allowed_networks)
    if isinstance(ip_obj, ipaddress.IPv4Address) and (
        ip_obj in _LINK_LOCAL_V4_NETWORK or ip_obj in _CGNAT_NETWORK
    ):
        return False
    return not (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_outbound_url(raw_url: str, *, purpose: str = "callback") -> str:
    """Validate outbound HTTP/HTTPS URL against SSRF rules (private/loopback/metadata IPs blocked)."""
    cleaned = str(raw_url).strip()
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme.lower() not in ("http", "https"):
        raise UnsafeMediaRequestError(
            f"ERR_SSRF_BLOCKED: unsupported {purpose} URL scheme {parsed.scheme!r}.",
            error_code="ERR_SSRF_BLOCKED",
        )
    if parsed.username is not None or parsed.password is not None:
        raise UnsafeMediaRequestError(
            f"ERR_SSRF_BLOCKED: embedded credentials are forbidden in {purpose} URL.",
            error_code="ERR_SSRF_BLOCKED",
        )
    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise UnsafeMediaRequestError(
            f"ERR_SSRF_BLOCKED: {purpose} URL missing hostname.",
            error_code="ERR_SSRF_BLOCKED",
        )

    allowed_hosts, allowed_networks = _parse_allowed_outbound_hosts(purpose)
    if hostname in allowed_hosts:
        return cleaned

    try:
        ip_literal = ipaddress.ip_address(hostname)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if not _is_ip_allowed(ip_literal, allowed_hosts, allowed_networks):
            raise UnsafeMediaRequestError(
                f"ERR_SSRF_BLOCKED: {purpose} URL targets disallowed IP '{hostname}'.",
                error_code="ERR_SSRF_BLOCKED",
            )
        return cleaned

    if (
        hostname == "localhost"
        or hostname.endswith(".localhost")
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
    ):
        raise UnsafeMediaRequestError(
            f"ERR_SSRF_BLOCKED: {purpose} URL targets internal hostname '{hostname}'.",
            error_code="ERR_SSRF_BLOCKED",
        )

    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise UnsafeMediaRequestError(
            f"ERR_SSRF_BLOCKED: unable to resolve {purpose} host '{hostname}': {exc}",
            error_code="ERR_SSRF_BLOCKED",
        ) from exc

    if not infos:
        raise UnsafeMediaRequestError(
            f"ERR_SSRF_BLOCKED: DNS returned no addresses for {purpose} host '{hostname}'.",
            error_code="ERR_SSRF_BLOCKED",
        )

    for info in infos:
        sockaddr = info[4]
        resolved_ip = ipaddress.ip_address(sockaddr[0])
        if not _is_ip_allowed(resolved_ip, allowed_hosts, allowed_networks):
            raise UnsafeMediaRequestError(
                f"ERR_SSRF_BLOCKED: {purpose} host '{hostname}' resolved to disallowed IP '{resolved_ip}'.",
                error_code="ERR_SSRF_BLOCKED",
            )
    return cleaned


def _is_explicitly_allowlisted_host(raw_url: str, purpose: str) -> bool:
    host = (urllib.parse.urlsplit(raw_url.strip()).hostname or "").strip().lower().rstrip(".")
    allowed_hosts, allowed_nets = _parse_allowed_outbound_hosts(purpose)
    if host in allowed_hosts:
        return True
    try:
        ip_lit = ipaddress.ip_address(host)
    except ValueError:
        return False
    return any(ip_lit in net for net in allowed_nets)


def fetch_image_from_url(raw_url: str, *, timeout_sec: float = 10.0) -> bytes:
    """Download image bytes from an SSRF-validated HTTP/HTTPS URL with pinned-IP sockets."""
    from synapse.bridge.http_security import safe_urlopen

    safe_url = validate_outbound_url(raw_url, purpose="image_url")
    req = urllib.request.Request(  # noqa: S310
        safe_url, headers={"User-Agent": "dervgen-serving/1.0"}, method="GET"
    )
    with safe_urlopen(
        req,
        timeout=timeout_sec,
        allow_loopback=_is_explicitly_allowlisted_host(safe_url, "image_url"),
    ) as resp:
        data = resp.read(_MAX_IMAGE_DOWNLOAD_BYTES + 1)
    if len(data) > _MAX_IMAGE_DOWNLOAD_BYTES:
        raise ValueError(
            f"Image from URL exceeds maximum allowed size of {_MAX_IMAGE_DOWNLOAD_BYTES} bytes."
        )
    if not data:
        raise ValueError("Downloaded image payload is empty.")
    return bytes(data)


def _resolve_allowed_media_roots() -> tuple[Path, ...]:
    raw = os.environ.get("DERVGEN_SERVING_MEDIA_ROOT", "").strip()
    return tuple(Path(c).expanduser().resolve() for s in raw.split(os.pathsep) if (c := s.strip()))


def resolve_safe_media_image_path(raw_path: str) -> Path:
    """Validate ``image_path`` strictly inside ``DERVGEN_SERVING_MEDIA_ROOT`` (zero traversal)."""
    cleaned = str(raw_path).strip()
    if cleaned.lower().startswith("file://"):
        cleaned = cleaned[7:]
    if not cleaned or "\x00" in cleaned:
        raise UnsafeMediaRequestError(
            "ERR_UNSAFE_IMAGE_PATH: invalid empty or NUL image_path.",
            error_code="ERR_UNSAFE_IMAGE_PATH",
        )
    if ".." in Path(cleaned).parts:
        raise UnsafeMediaRequestError(
            f"ERR_UNSAFE_IMAGE_PATH: path traversal '..' is forbidden in '{raw_path}'.",
            error_code="ERR_UNSAFE_IMAGE_PATH",
        )
    allowed_roots = _resolve_allowed_media_roots()
    if not allowed_roots:
        raise UnsafeMediaRequestError(
            "ERR_UNSAFE_IMAGE_PATH: DERVGEN_SERVING_MEDIA_ROOT is not configured; "
            "local image_path reads are forbidden.",
            error_code="ERR_UNSAFE_IMAGE_PATH",
        )
    from dervgen_serving._studio.security import UnsafeImagePathError, _resolve_safe_image_path

    try:
        resolved = _resolve_safe_image_path(cleaned, allowed_roots)
    except UnsafeImagePathError as exc:
        raise UnsafeMediaRequestError(str(exc), error_code="ERR_UNSAFE_IMAGE_PATH") from exc

    if resolved.suffix.lower() not in _ALLOWED_IMAGE_EXTENSIONS:
        raise UnsafeMediaRequestError(
            f"ERR_UNSAFE_IMAGE_PATH: '{resolved.name}' does not have an allowed image extension.",
            error_code="ERR_UNSAFE_IMAGE_PATH",
        )
    return resolved


def parse_multipart_images(
    content_type: str, raw_body: bytes
) -> tuple[list[bytes], dict[str, str]]:
    """Parse ``multipart/form-data`` ``file``/``files`` uploads and optional form fields."""
    if not content_type.lower().startswith("multipart/form-data"):
        raise ValueError(f"Expected multipart/form-data Content-Type, got {content_type!r}")
    header_block = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    msg = BytesParser(policy=default_email_policy).parsebytes(header_block + raw_body)
    if not msg.is_multipart():
        raise ValueError("Malformed multipart/form-data request body.")
    images: list[bytes] = []
    fields: dict[str, str] = {}
    for part in msg.iter_parts():
        field_name = part.get_param("name", header="content-disposition")
        if not field_name:
            continue
        payload = part.get_payload(decode=True)
        if payload is None:
            continue
        raw_bytes = (
            bytes(payload) if isinstance(payload, (bytes, bytearray)) else str(payload).encode()
        )
        if field_name in ("file", "files"):
            if not raw_bytes:
                raise ValueError(f"Uploaded multipart field '{field_name}' is empty.")
            images.append(raw_bytes)
        else:
            fields[str(field_name)] = raw_bytes.decode("utf-8", errors="replace").strip()
    return images, fields


def resolve_callback_secret() -> str:
    """Resolve Asset Vault HMAC secret strictly from server environment (never request JSON)."""
    for env_key in (
        "AV_CALLBACK_SECRET",
        "DERVGEN_VAULT_CALLBACK_SECRET",
        "AV_PROCESSING_CALLBACK_SECRET",
    ):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    return ""


def sign_vault_callback(payload_bytes: bytes, secret: str) -> str:
    """Compute ``sha256=<hex>`` HMAC signature matching Asset Vault ``X-Callback-Signature``."""
    mac = hmac.new(secret.encode(), payload_bytes, hashlib.sha256).hexdigest()
    return f"sha256={mac}"


def build_vault_callback_payload(
    *,
    asset_id: str,
    version_id: str,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Build exact Asset Vault ``ProcessingCallbackInput`` JSON schema (PL128-P0-07)."""
    return {
        "asset_id": asset_id,
        "version_id": version_id,
        "callback_type": "embedding",
        "status": "completed",
        "embedding": {
            "model_name": normalize_embedding_model_name(str(result["model"])),
            "dim": int(result["dim"]),
            "embedding": result["embedding"],
        },
    }


def post_catalog_embedding_callback(
    callback_url: str,
    payload: dict[str, Any],
    *,
    hmac_secret: str | None = None,
    timeout_sec: float = 10.0,
) -> int:
    """Validate SSRF rules and POST signed ``ProcessingCallbackInput`` via pinned-IP sockets."""
    from synapse.bridge.http_security import safe_urlopen

    safe_url = validate_outbound_url(callback_url, purpose="callback")
    allow_lb = _is_explicitly_allowlisted_host(safe_url, "callback")
    secret = resolve_callback_secret() if hmac_secret is None else hmac_secret
    body = json.dumps(payload, separators=(",", ":")).encode()
    headers = {"Content-Type": "application/json"}
    if secret:
        headers[CALLBACK_SIGNATURE_HEADER] = sign_vault_callback(body, secret)
    req = urllib.request.Request(safe_url, data=body, headers=headers, method="POST")  # noqa: S310
    with safe_urlopen(req, timeout=timeout_sec, allow_loopback=allow_lb) as resp:
        return int(resp.status)


@dataclass
class CatalogEmbeddingService:
    """Commercial-safe CLIP ViT-B/32 (512d) & DINOv2 ViT-B/14 (768d) embedding runtime."""

    cas_dir: Path
    clip_loader: ClipLoaderFn | None = None
    dinov2_loader: Dinov2LoaderFn | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _clip_cache: tuple[tuple[Any, ...], ClipEncoderRuntime] | None = field(
        default=None, init=False, repr=False
    )
    _dinov2_cache: tuple[tuple[Any, ...], Dinov2EncoderRuntime] | None = field(
        default=None, init=False, repr=False
    )

    def evict_runtime(self, which: str = "all") -> None:
        """Release cached CLIP/DINOv2 encoder runtimes when evicted by VRAMBudgetManager."""
        key = which.strip().lower()
        with self._lock:
            if key in ("clip", "clip_embed", "all"):
                self._clip_cache = None
            if key in ("dinov2", "dinov2_embed", "all"):
                self._dinov2_cache = None

    def _get_clip_runtime(self) -> ClipEncoderRuntime:
        model_dir, candidates, sums_bytes, fingerprint = _resolve_model_dir_and_manifest(
            self.cas_dir,
            env_keys=("DERVGEN_CLIP_WEIGHTS_DIR", "SYNAPSE_CLIP_WEIGHTS_DIR"),
            subdirs=("clip_vit_b32", "clip-vit-b-32", "clip-vit-base-patch32", "clip"),
            model_label="CLIP ViT-B/32",
        )
        with self._lock:
            if self._clip_cache is not None and self._clip_cache[0] == fingerprint:
                return self._clip_cache[1]
            _verify_mandatory_sha256sums(model_dir, candidates, sums_bytes)
            loader = self.clip_loader or _default_clip_loader
            runtime = loader(model_dir, candidates)
            self._clip_cache = (fingerprint, runtime)
            return runtime

    def _get_dinov2_runtime(self) -> Dinov2EncoderRuntime:
        model_dir, candidates, sums_bytes, fingerprint = _resolve_model_dir_and_manifest(
            self.cas_dir,
            env_keys=(
                "DERVGEN_DINOV2_WEIGHTS_DIR",
                "SYNAPSE_DINOV2_WEIGHTS_DIR",
                "DERVGEN_DINOV2_WEIGHTS_PATH",
                "DINOV2_VITB14_WEIGHTS_PATH",
            ),
            subdirs=("dinov2_vitb14", "dinov2-vit-b-14", "dinov2_embed", "dinov2-base", "dinov2"),
            model_label="DINOv2 ViT-B/14",
        )
        with self._lock:
            if self._dinov2_cache is not None and self._dinov2_cache[0] == fingerprint:
                return self._dinov2_cache[1]
            _verify_mandatory_sha256sums(model_dir, candidates, sums_bytes)
            loader = self.dinov2_loader or _default_dinov2_loader
            runtime = loader(model_dir, candidates)
            self._dinov2_cache = (fingerprint, runtime)
            return runtime

    def encode_text(self, text: str) -> dict[str, Any]:
        """Encode a text prompt into a 512-dim L2-normalized CLIP ViT-B/32 vector."""
        prompt = text.strip()
        if not prompt:
            raise ValueError("text must be non-empty.")
        runtime = self._get_clip_runtime()
        raw_vec = runtime.encode_text(prompt)
        vec = _l2_normalize(raw_vec, expected_dim=CLIP_EMBEDDING_DIM)
        return {
            "embedding": vec,
            "dim": CLIP_EMBEDDING_DIM,
            "model": CLIP_MODEL_ID,
            "license": "MIT",
            "commercial_allowed": True,
        }

    def encode_images_clip(self, raw_images: list[bytes]) -> dict[str, Any]:
        """Encode 1..N images (e.g. ``multiview_0..5.png``) and mean-pool into 512d CLIP."""
        if not raw_images:
            raise ValueError("At least one image is required.")
        pil_images = [_decode_pil_rgb(raw) for raw in raw_images]
        runtime = self._get_clip_runtime()
        raw_vec = runtime.encode_images(pil_images)
        vec = _l2_normalize(raw_vec, expected_dim=CLIP_EMBEDDING_DIM)
        return {
            "embedding": vec,
            "dim": CLIP_EMBEDDING_DIM,
            "model": CLIP_MODEL_ID,
            "license": "MIT",
            "commercial_allowed": True,
            "views_used": len(pil_images),
        }

    def encode_multiview_dinov2(self, raw_images: list[bytes]) -> dict[str, Any]:
        """Encode multi-view images into a 768-dim L2-normalized DINOv2 ViT-B/14 vector."""
        if not raw_images:
            raise ValueError("At least one image is required.")
        rgb_arrays = [
            np.asarray(_decode_pil_rgb(raw), dtype=np.float32) / 255.0 for raw in raw_images
        ]
        runtime = self._get_dinov2_runtime()
        raw_vec = runtime.encode_images(rgb_arrays)
        vec = _l2_normalize(raw_vec, expected_dim=DINOV2_EMBEDDING_DIM)
        return {
            "embedding": vec,
            "dim": DINOV2_EMBEDDING_DIM,
            "model": DINOV2_MODEL_ID,
            "license": "Apache-2.0",
            "commercial_allowed": True,
            "views_used": len(rgb_arrays),
        }


def collect_image_payloads(body: dict[str, Any]) -> list[bytes]:
    """Extract validated image bytes from base64, SSRF-safe ``image_urls``, or sandboxed ``image_paths``."""
    out: list[bytes] = []
    if isinstance(body.get("image_base64"), str) and body["image_base64"].strip():
        out.append(base64.b64decode(body["image_base64"], validate=True))
    if isinstance(body.get("image_base64s"), list):
        for item in body["image_base64s"]:
            if isinstance(item, str) and item.strip():
                out.append(base64.b64decode(item, validate=True))
    if isinstance(body.get("image_url"), str) and body["image_url"].strip():
        out.append(fetch_image_from_url(body["image_url"]))
    if isinstance(body.get("image_urls"), list):
        for item in body["image_urls"]:
            if isinstance(item, str) and item.strip():
                out.append(fetch_image_from_url(item))
    if isinstance(body.get("image_path"), str) and body["image_path"].strip():
        safe = resolve_safe_media_image_path(body["image_path"])
        out.append(safe.read_bytes())
    if isinstance(body.get("image_paths"), list):
        for item in body["image_paths"]:
            if isinstance(item, str) and item.strip():
                safe = resolve_safe_media_image_path(item)
                out.append(safe.read_bytes())
    return out
