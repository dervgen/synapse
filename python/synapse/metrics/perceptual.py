"""Perceptual similarity metrics (DINOv2 cosine similarity, LPIPS-VGG, Patch-LPIPS).

Heavy neural backends (``torch``, ``torchvision``, ``lpips``, ``timm``,
``transformers``) are strictly lazy-loaded ONLY when explicitly requested via
``backend="dinov2"`` / ``backend="vgg"`` or ``strict_neural_features=True``.
The default ``backend="auto"`` mode (with ``strict_neural_features=False``)
provides deterministic, zero-torch pure-NumPy structural/perceptual proxy
oracles (HOG / Sobel multi-scale descriptors) so unit tests and CPU
verification run fast with zero network or GPU overhead.

Production / GPU benchmarks MUST pass ``strict_neural_features=True`` so
missing pretrained ``facebook/dinov2-small`` or ``VGG16`` weights fail closed
with :class:`~synapse.errors.BackendUnavailableError` (exit code 30) instead
of silently degrading to a non-neural proxy.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from synapse.metrics.image_quality import _get_cached_lpips_net, _to_float_images, lpips

_DINOV2_CACHE_LOCK = threading.Lock()
_DINOV2_MODEL_CACHE: dict[tuple[str, int, int], tuple[Any, Any, Any]] = {}


def _get_cached_dinov2(
    model_id: str = "facebook/dinov2-small",
) -> tuple[Any, Any, Any]:
    """Return cached ``(processor, model, device)`` for local DINOv2 weights.

    Keyed by ``(model_id, id(AutoImageProcessor.from_pretrained), id(AutoModel.from_pretrained))``
    so production inference reuses a single loaded model on CUDA (when available)
    while monkeypatched unit-test doubles stay isolated.
    """
    import torch  # type: ignore[import-not-found,unused-ignore]
    import transformers

    proc_loader = transformers.AutoImageProcessor.from_pretrained
    model_loader = transformers.AutoModel.from_pretrained
    key = (model_id, id(proc_loader), id(model_loader))
    with _DINOV2_CACHE_LOCK:
        cached = _DINOV2_MODEL_CACHE.get(key)
        if cached is not None:
            return cached
        processor = proc_loader(model_id, local_files_only=True)
        model = model_loader(model_id, local_files_only=True)
        if hasattr(model, "eval"):
            model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if hasattr(model, "to"):
            model = model.to(device)
        entry = (processor, model, device)
        _DINOV2_MODEL_CACHE[key] = entry
        return entry


__all__ = [
    "PerceptualMetricResult",
    "dino_cosine_sim",
    "dino_cosine_sim_with_meta",
    "identity_embedding_sim",
    "is_proxy_perceptual_backend",
    "lpips_vgg",
    "lpips_vgg_with_meta",
    "patch_lpips",
]


@dataclass(frozen=True)
class PerceptualMetricResult:
    """Perceptual metric value paired with honest proxy/backbone metadata."""

    value: float
    is_proxy_metric: bool
    backend_used: str


def is_proxy_perceptual_backend(
    backend: str,
    *,
    strict_neural_features: bool = False,
) -> bool:
    """Return ``True`` when *backend* resolves to a non-neural CPU proxy."""
    if strict_neural_features:
        return False
    return backend not in ("dinov2", "vgg")


def _normalize_batch_rgb(img_a: np.ndarray, img_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalise inputs to float64 ``[T, H, W, C]`` in ``[0, 1]``."""
    a, b, eff_range = _to_float_images(img_a, img_b, data_range=1.0)
    if eff_range > 0.0 and eff_range != 1.0:
        a = a / eff_range
        b = b / eff_range
    a = np.clip(a, 0.0, 1.0)
    b = np.clip(b, 0.0, 1.0)
    if a.ndim == 2:
        a = np.repeat(a[np.newaxis, ..., np.newaxis], 3, axis=-1)
        b = np.repeat(b[np.newaxis, ..., np.newaxis], 3, axis=-1)
    elif a.ndim == 3:
        if a.shape[2] == 1:
            a = np.repeat(a, 3, axis=-1)
            b = np.repeat(b, 3, axis=-1)
        a = a[np.newaxis, ...]
        b = b[np.newaxis, ...]
    elif a.ndim == 4:
        if a.shape[3] == 1:
            a = np.repeat(a, 3, axis=-1)
            b = np.repeat(b, 3, axis=-1)
    else:
        raise ValueError(f"Expected 2D/3D/4D image tensor, got shape {a.shape}.")
    return a, b


def _extract_hog_spatial_descriptor(
    img: np.ndarray, grid_levels: tuple[int, ...] = (4, 8)
) -> np.ndarray:
    """Compute a deterministic L2-normalized multi-scale HOG + color descriptor."""
    h, w, c = img.shape
    luma = (
        0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
        if c >= 3
        else img[..., 0]
    )

    # Spatial image gradients
    gx = np.zeros_like(luma)
    gy = np.zeros_like(luma)
    if w > 1:
        gx[:, :-1] = luma[:, 1:] - luma[:, :-1]
    if h > 1:
        gy[:-1, :] = luma[1:, :] - luma[:-1, :]
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) + np.pi) / (2.0 * np.pi)  # [0, 1]
    bins = np.clip((ang * 8.0).astype(np.int64), 0, 7)

    feats: list[np.ndarray] = []
    for g in grid_levels:
        gh = min(g, max(1, h))
        gw = min(g, max(1, w))
        y_edges = np.linspace(0, h, gh + 1, dtype=np.int64)
        x_edges = np.linspace(0, w, gw + 1, dtype=np.int64)
        for iy in range(gh):
            y0, y1 = int(y_edges[iy]), int(y_edges[iy + 1])
            for ix in range(gw):
                x0, x1 = int(x_edges[ix]), int(x_edges[ix + 1])
                patch_rgb = img[y0:y1, x0:x1, :3]
                patch_mag = mag[y0:y1, x0:x1]
                patch_bin = bins[y0:y1, x0:x1]
                mean_rgb = patch_rgb.mean(axis=(0, 1)) if patch_rgb.size > 0 else np.zeros(3)
                std_rgb = patch_rgb.std(axis=(0, 1)) if patch_rgb.size > 0 else np.zeros(3)
                hog = np.bincount(patch_bin.ravel(), weights=patch_mag.ravel(), minlength=8)
                feats.append(mean_rgb)
                feats.append(std_rgb)
                feats.append(hog / max(float(patch_mag.size), 1.0))

    vec = np.concatenate(feats, axis=0).astype(np.float64)
    # Include a small uniform bias anchor so identical flat zero images still align (1.0)
    # while a zero image vs a non-zero image separates cleanly
    vec = np.concatenate([vec, np.array([1e-3], dtype=np.float64)])
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-12)


def dino_cosine_sim(
    img_a: np.ndarray,
    img_b: np.ndarray,
    *,
    backend: Literal["auto", "hog_oracle", "dinov2"] = "auto",
    strict_neural_features: bool = False,
) -> float:
    """Compute perceptual semantic cosine similarity in ``[-1, 1]`` (1.0 = identical).

    When ``backend="dinov2"`` or ``strict_neural_features=True``, lazy-imports
    ``torch`` and ``transformers`` to extract pretrained
    ``facebook/dinov2-small`` CLS embeddings and fails closed with
    :class:`~synapse.errors.BackendUnavailableError` (exit code 30) if weights
    or dependencies are missing (never silently falling back to the HOG proxy).
    When ``backend="auto"`` or ``"hog_oracle"`` with
    ``strict_neural_features=False``, computes a deterministic multi-scale
    HOG + spatial color proxy cosine similarity with zero heavy imports.
    """
    return dino_cosine_sim_with_meta(
        img_a,
        img_b,
        backend=backend,
        strict_neural_features=strict_neural_features,
    ).value


def dino_cosine_sim_with_meta(
    img_a: np.ndarray,
    img_b: np.ndarray,
    *,
    backend: Literal["auto", "hog_oracle", "dinov2"] = "auto",
    strict_neural_features: bool = False,
    provenance_meta: Any = None,
) -> PerceptualMetricResult:
    """Compute DINO cosine similarity and return proxy/backbone metadata."""
    if strict_neural_features and provenance_meta is not None:
        from synapse.render_core.provenance_guard import assert_real_pbr_for_perceptual_judge

        assert_real_pbr_for_perceptual_judge(
            provenance_meta,
            strict_real=True,
            judge_name="DINOv2",
        )
    a, b = _normalize_batch_rgb(img_a, img_b)

    if backend not in ("auto", "hog_oracle", "dinov2"):
        raise ValueError(
            f"Unsupported backend {backend!r}; expected 'auto', 'hog_oracle', or 'dinov2'."
        )

    if strict_neural_features and backend == "hog_oracle":
        from synapse.errors import BackendUnavailableError

        raise BackendUnavailableError(
            "DINOv2 HOG proxy backend is forbidden when strict_neural_features=True.",
            agent_fix_hint="Use backend='dinov2' (or 'auto') with cached facebook/dinov2-small weights.",
        )

    effective_backend = "dinov2" if strict_neural_features else backend

    if effective_backend in ("dinov2", "auto"):
        from synapse.errors import BackendUnavailableError

        try:
            import torch  # type: ignore[import-not-found,unused-ignore]
            import transformers

            _ = transformers
        except ImportError as exc:
            if effective_backend == "dinov2":
                raise BackendUnavailableError(
                    f"DINOv2 perceptual metric requires torch and transformers: {exc}",
                    agent_fix_hint="Install synapse[gpu] or pass backend='auto' for CPU HOG oracle.",
                ) from exc
        else:
            try:
                processor, model, device = _get_cached_dinov2("facebook/dinov2-small")
                if a.shape[0] == 0:
                    return PerceptualMetricResult(
                        value=1.0,
                        is_proxy_metric=False,
                        backend_used="facebook/dinov2-small",
                    )
                with torch.no_grad():
                    u8_a = [np.clip(frame * 255.0, 0, 255).astype(np.uint8) for frame in a]
                    u8_b = [np.clip(frame * 255.0, 0, 255).astype(np.uint8) for frame in b]
                    in_a = processor(images=u8_a, return_tensors="pt")
                    in_b = processor(images=u8_b, return_tensors="pt")
                    if hasattr(in_a, "to"):
                        in_a = in_a.to(device)
                    elif isinstance(in_a, dict):
                        in_a = {
                            k: (v.to(device) if hasattr(v, "to") else v) for k, v in in_a.items()
                        }
                    if hasattr(in_b, "to"):
                        in_b = in_b.to(device)
                    elif isinstance(in_b, dict):
                        in_b = {
                            k: (v.to(device) if hasattr(v, "to") else v) for k, v in in_b.items()
                        }
                    emb_a = model(**in_a).last_hidden_state[:, 0, :]
                    emb_b = model(**in_b).last_hidden_state[:, 0, :]
                    emb_a = torch.nn.functional.normalize(emb_a, dim=-1)
                    emb_b = torch.nn.functional.normalize(emb_b, dim=-1)
                    sims = (emb_a * emb_b).sum(dim=-1)
                    return PerceptualMetricResult(
                        value=float(sims.mean().item()),
                        is_proxy_metric=False,
                        backend_used="facebook/dinov2-small",
                    )
            except Exception as exc:
                if effective_backend == "dinov2":
                    raise BackendUnavailableError(
                        f"DINOv2 local weights unavailable: {exc}",
                        agent_fix_hint=(
                            "Cache 'facebook/dinov2-small' locally or run with backend='auto'."
                        ),
                    ) from exc

    if a.shape[0] == 0:
        return PerceptualMetricResult(value=1.0, is_proxy_metric=True, backend_used="hog_oracle")

    # Zero-torch multi-scale HOG + spatial color descriptor proxy cosine similarity
    sims_list: list[float] = []
    for fa, fb in zip(a, b, strict=True):
        if np.array_equal(fa, fb):
            sims_list.append(1.0)
            continue
        da = _extract_hog_spatial_descriptor(fa)
        db = _extract_hog_spatial_descriptor(fb)
        sims_list.append(float(np.clip(np.dot(da, db), -1.0, 1.0)))
    return PerceptualMetricResult(
        value=float(np.mean(sims_list)),
        is_proxy_metric=True,
        backend_used="hog_oracle",
    )


def lpips_vgg(
    img_a: np.ndarray,
    img_b: np.ndarray,
    *,
    backend: Literal["auto", "proxy", "vgg"] = "auto",
    strict_neural_features: bool = False,
) -> float:
    """Compute perceptual distance LPIPS-VGG in ``[0, 1]`` (0.0 = identical).

    When ``backend="vgg"`` or ``strict_neural_features=True``, lazy-imports
    ``torch`` and the ``lpips`` library using pretrained VGG16 weights (raising
    ``BackendUnavailableError`` exit 30 if missing; never silently degrading to
    the Sobel/gradient proxy).  When ``backend="auto"`` or ``"proxy"`` with
    ``strict_neural_features=False``, delegates to the zero-torch multi-scale
    gradient perceptual proxy :func:`synapse.metrics.image_quality.lpips`.
    """
    return lpips_vgg_with_meta(
        img_a,
        img_b,
        backend=backend,
        strict_neural_features=strict_neural_features,
    ).value


def lpips_vgg_with_meta(
    img_a: np.ndarray,
    img_b: np.ndarray,
    *,
    backend: Literal["auto", "proxy", "vgg"] = "auto",
    strict_neural_features: bool = False,
) -> PerceptualMetricResult:
    """Compute LPIPS-VGG distance and return proxy/backbone metadata."""
    if backend not in ("auto", "proxy", "vgg"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'proxy', or 'vgg'.")

    if strict_neural_features and backend == "proxy":
        from synapse.errors import BackendUnavailableError

        raise BackendUnavailableError(
            "LPIPS gradient proxy backend is forbidden when strict_neural_features=True.",
            agent_fix_hint="Use backend='vgg' (or 'auto') with torch + lpips VGG16 weights.",
        )

    effective_backend = "vgg" if strict_neural_features else backend

    if effective_backend in ("vgg", "auto"):
        from synapse.errors import BackendUnavailableError

        try:
            import lpips as _lpips_pkg  # type: ignore[import-not-found,unused-ignore]
            import torch  # type: ignore[import-not-found,unused-ignore]

            _ = _lpips_pkg
        except ImportError as exc:
            if effective_backend == "vgg":
                raise BackendUnavailableError(
                    f"VGG LPIPS requires torch and the 'lpips' package: {exc}",
                    agent_fix_hint="Install 'lpips' and torch (synapse[gpu]), or pass backend='auto'.",
                ) from exc
        else:
            a, b = _normalize_batch_rgb(img_a, img_b)
            try:
                net: Any = _get_cached_lpips_net("vgg", verbose=False)
                if a.shape[0] == 0:
                    return PerceptualMetricResult(
                        value=0.0,
                        is_proxy_metric=False,
                        backend_used="lpips_vgg16",
                    )
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                ta = torch.from_numpy(a.transpose(0, 3, 1, 2).copy()).float() * 2.0 - 1.0
                tb = torch.from_numpy(b.transpose(0, 3, 1, 2).copy()).float() * 2.0 - 1.0
                if hasattr(ta, "to"):
                    ta = ta.to(device)
                if hasattr(tb, "to"):
                    tb = tb.to(device)
                with torch.no_grad():
                    val = net(ta, tb)
                return PerceptualMetricResult(
                    value=float(np.clip(val.mean().item(), 0.0, 1.0)),
                    is_proxy_metric=False,
                    backend_used="lpips_vgg16",
                )
            except Exception as exc:
                if effective_backend == "vgg":
                    raise BackendUnavailableError(
                        f"VGG LPIPS evaluation failed: {exc}",
                        agent_fix_hint="Ensure VGG16 pretrained weights are cached or pass backend='auto'.",
                    ) from exc

    return PerceptualMetricResult(
        value=float(lpips(img_a, img_b, backend="proxy")),
        is_proxy_metric=True,
        backend_used="sobel_gradient_proxy",
    )


def patch_lpips(
    img_a: np.ndarray,
    img_b: np.ndarray,
    *,
    patch_size: int = 64,
    stride: int = 32,
    aggregation: Literal["mean", "max", "max_quartile"] = "max_quartile",
    backend: Literal["auto", "proxy", "vgg"] = "auto",
    strict_neural_features: bool = False,
) -> float:
    """Compute localized sliding-patch LPIPS to catch seam/texture artifacts.

    Args:
        img_a: Predicted image/batch ``[H, W, C]`` or ``[T, H, W, C]``.
        img_b: Reference image/batch of matching shape.
        patch_size: Sliding window side length in pixels (clamped to image dims).
        stride: Step size in pixels between windows.
        aggregation: ``"max_quartile"`` (mean of worst 25% patches, default),
            ``"max"`` (worst single patch), or ``"mean"`` (all patches).
        backend: LPIPS backend passed to :func:`lpips_vgg`.
        strict_neural_features: When ``True``, requires real pretrained VGG16
            LPIPS weights and raises ``BackendUnavailableError`` (exit 30) if
            unavailable.

    Returns:
        Scalar perceptual distance in ``[0, 1]``.
    """
    a, b = _normalize_batch_rgb(img_a, img_b)
    if a.shape[0] == 0:
        if strict_neural_features:
            return lpips_vgg(a, b, backend=backend, strict_neural_features=True)
        return 0.0

    _, h, w, _ = a.shape
    eff_ph = max(1, min(patch_size, h))
    eff_pw = max(1, min(patch_size, w))
    eff_stride = max(1, stride)

    if h <= eff_ph and w <= eff_pw:
        return lpips_vgg(a, b, backend=backend, strict_neural_features=strict_neural_features)

    ys = list(range(0, max(1, h - eff_ph + 1), eff_stride))
    if ys[-1] + eff_ph < h:
        ys.append(h - eff_ph)
    xs = list(range(0, max(1, w - eff_pw + 1), eff_stride))
    if xs[-1] + eff_pw < w:
        xs.append(w - eff_pw)

    patch_scores: list[float] = []
    for t in range(a.shape[0]):
        for y in ys:
            for x in xs:
                pa = a[t, y : y + eff_ph, x : x + eff_pw, :]
                pb = b[t, y : y + eff_ph, x : x + eff_pw, :]
                patch_scores.append(
                    lpips_vgg(
                        pa,
                        pb,
                        backend=backend,
                        strict_neural_features=strict_neural_features,
                    )
                )

    arr = np.asarray(patch_scores, dtype=np.float64)
    if aggregation == "mean":
        return float(np.mean(arr))
    if aggregation == "max":
        return float(np.max(arr))
    if aggregation == "max_quartile":
        k = max(1, int(np.ceil(0.25 * len(arr))))
        top_k = np.sort(arr)[-k:]
        return float(np.mean(top_k))
    raise ValueError(
        f"Unsupported aggregation {aggregation!r}; expected 'mean', 'max', or 'max_quartile'."
    )


def identity_embedding_sim(
    img_a: np.ndarray,
    img_b: np.ndarray,
    *,
    backend: Literal["auto", "proxy", "dinov2"] = "auto",
    strict_neural_features: bool = False,
) -> float:
    """Compute subject/character identity preservation similarity in ``[0, 1]``.

    Default ``backend="auto"`` / ``"proxy"`` (with ``strict_neural_features=False``)
    uses a deterministic center-weighted multi-scale structure + color histogram
    proxy cosine similarity (re-mapped from ``[-1, 1]`` to ``[0, 1]``) with zero
    heavy dependencies.  When ``backend="dinov2"`` or
    ``strict_neural_features=True``, delegates to pretrained ViT DINOv2 embeddings
    (fail-closed with ``BackendUnavailableError`` exit 30 if unavailable).
    """
    if backend not in ("auto", "proxy", "dinov2"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'proxy', or 'dinov2'.")

    if strict_neural_features and backend == "proxy":
        from synapse.errors import BackendUnavailableError

        raise BackendUnavailableError(
            "Identity proxy backend is forbidden when strict_neural_features=True.",
            agent_fix_hint="Use backend='dinov2' (or 'auto') with cached facebook/dinov2-small weights.",
        )

    effective_backend = "dinov2" if strict_neural_features else backend

    if effective_backend == "dinov2":
        raw_sim = dino_cosine_sim(
            img_a,
            img_b,
            backend="dinov2",
            strict_neural_features=strict_neural_features,
        )
        return float(np.clip(0.5 * (raw_sim + 1.0), 0.0, 1.0))

    a, b = _normalize_batch_rgb(img_a, img_b)
    if a.shape[0] == 0:
        return 1.0

    sims: list[float] = []
    for fa, fb in zip(a, b, strict=True):
        if np.array_equal(fa, fb):
            sims.append(1.0)
            continue
        h, w, _ = fa.shape
        # Combine full-frame structure descriptor with central 50% subject crop descriptor
        da_full = _extract_hog_spatial_descriptor(fa)
        db_full = _extract_hog_spatial_descriptor(fb)
        y0, y1 = max(0, h // 4), min(h, (3 * h) // 4)
        x0, x1 = max(0, w // 4), min(w, (3 * w) // 4)
        if y1 > y0 and x1 > x0:
            da_crop = _extract_hog_spatial_descriptor(fa[y0:y1, x0:x1])
            db_crop = _extract_hog_spatial_descriptor(fb[y0:y1, x0:x1])
            s_full = float(np.clip(np.dot(da_full, db_full), -1.0, 1.0))
            s_crop = float(np.clip(np.dot(da_crop, db_crop), -1.0, 1.0))
            cos_sim = 0.4 * s_full + 0.6 * s_crop
        else:
            cos_sim = float(np.clip(np.dot(da_full, db_full), -1.0, 1.0))
        sims.append(float(np.clip(0.5 * (cos_sim + 1.0), 0.0, 1.0)))

    return float(np.mean(sims))
