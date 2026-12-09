"""RFC 0116 Video-to-Cinema-Asset 4-stage execution engine.

Decoupled from ``synapse.cli._video_to_asset`` into Tier-4 ``synapse.pipeline``
so ``JobBundleWorker`` stage adapters (``synapse.pipeline.stages.workflow``) and
CLI entrypoints share a single authoritative execution core with zero
``cli <-> pipeline`` import cycles.

Key invariants (PLAN-M88 PR-M88-06):
- ``cloud_http`` routes (e.g. ``gemini-4-hydrogen``, ``deepseek-cloud``) are
  executed over SSRF-safe HTTP (``synapse.bridge.http_security.safe_urlopen``)
  using ``cloud_endpoints`` or ``DERVGEN_*_ENDPOINT`` environment variables,
  failing closed with ``BackendUnavailableError`` (ExitCode 30) in live runs
  unless ``allow_partial_skip=True`` or ``dry_run_plan=True``.
- ``dinov2_torch`` probe decoding loads **real keyframes** from input images,
  directories, numpy arrays, or videos — never synthetic RNG noise.
- Stage 1 Foundary POST payloads align with ``dervgen_serving`` schemas
  (``/v1/dinov2_embed``, ``/v1/wan4_open``, ``/v1/trellis2*``).
- Stage 2 (sculpt) and Stage 3 (bake) execute independently when selected via
  ``--stage stage2`` vs ``--stage stage3``, pass ``--input <src>`` to
  ``aether_geo_worker``, and fail closed (ExitCode 30) when gateway/render-farm
  endpoints are unconfigured in live mode.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import importlib
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from synapse.bridge.http_security import safe_urlopen
from synapse.errors import (
    AssetNotFoundError,
    BackendUnavailableError,
    CircuitBreakerError,
    ContractValidationError,
    NotImplementedStageError,
)
from synapse.orchestration.provider_router import ProviderRouter
from synapse.recon.donor_probe_router import (
    EMBEDDING_DIM,
    NUM_CLAY_VIEWS,
    DonorCandidate,
    MorphDistortionReport,
    ProbeBackend,
    _resolve_dinov2_weights_source,
    extract_8view_clay_probe,
    route_donor_initialization,
)

STAGE2_TIMEOUT_LIMIT_S: float = 900.0  # 15 min circuit breaker (ExitCode 40)
_VALID_STAGES: frozenset[str] = frozenset(
    {"all", "stage1", "stage2", "stage3", "stage4", "1", "2", "3", "4"}
)
_IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})
_VIDEO_EXTS: frozenset[str] = frozenset({".mp4", ".mov", ".mkv", ".avi", ".webm"})
_ARRAY_EXTS: frozenset[str] = frozenset({".npy", ".npz"})


def _parse_models(raw: str | Sequence[str]) -> list[str]:
    if isinstance(raw, str):
        models = [m.strip() for m in raw.split(",") if m.strip()]
    else:
        models = [str(m).strip() for m in raw if str(m).strip()]
    if not models:
        raise ContractValidationError(
            "Model list '--models' must contain at least one model ID.",
            agent_fix_hint="Pass e.g. '--models gemini-4-hydrogen,wan4_open,trellis2'.",
        )
    return models


def _compute_input_sha256(src: Path) -> str:
    """Compute a deterministic SHA-256 fingerprint for an input file or frame directory."""
    digest = hashlib.sha256()
    if src.is_file():
        with src.open("rb") as fh:
            while True:
                chunk = fh.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()
    for child in sorted(p for p in src.rglob("*") if p.is_file()):
        rel = str(child.relative_to(src))
        digest.update(rel.encode("utf-8"))
        digest.update(child.read_bytes())
    return digest.hexdigest()


def _write_json_artifact(
    output_dir: Path | None, filename: str, payload: dict[str, Any]
) -> str | None:
    """Persist structured JSON stage artifact when ``output_dir`` is configured."""
    if output_dir is None:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / filename
    dest.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return str(dest)


def _encode_ndarray_wire(arr: np.ndarray) -> dict[str, Any]:
    """Encode an ndarray in the zlib+base64 wire envelope accepted by ``dervgen_serving``."""
    contiguous = np.ascontiguousarray(arr)
    compressed = zlib.compress(contiguous.tobytes(), level=3)
    return {
        "__ndarray__": True,
        "dtype": str(contiguous.dtype),
        "shape": list(contiguous.shape),
        "encoding": "zlib_b64",
        "data": base64.b64encode(compressed).decode("ascii"),
    }


def _normalize_rgb_frame(raw: np.ndarray) -> NDArray[np.float32]:
    """Normalize a 2D/3D numeric image into contiguous float32 ``(H, W, 3)`` in ``[0, 1]``."""
    arr = np.asarray(raw, dtype=np.float32)
    if arr.size == 0:
        raise ContractValidationError(
            "Decoded keyframe is empty.",
            agent_fix_hint="Provide a non-empty RGB image, frame directory, or video file.",
        )
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    elif arr.ndim == 3:
        if arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        elif arr.shape[-1] >= 3:
            arr = arr[..., :3]
        else:
            arr = np.concatenate([arr, arr[..., :1]], axis=-1)
    else:
        raise ContractValidationError(
            f"Unsupported keyframe array shape {arr.shape}; expected (H, W[, C]).",
            agent_fix_hint="Provide 2D/3D RGB frames or 4D (T, H, W, C) arrays.",
        )
    if float(np.max(arr)) > 1.5:
        arr = arr / 255.0
    return np.ascontiguousarray(np.clip(arr, 0.0, 1.0), dtype=np.float32)


def _load_single_image_rgb(path: Path) -> NDArray[np.float32]:
    """Load an image file into ``(H, W, 3)`` float32 in ``[0, 1]`` via PIL or OpenCV."""
    pil_err: Exception | None = None
    try:
        pil_image = importlib.import_module("PIL.Image")
        with pil_image.open(path) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
            return _normalize_rgb_frame(arr)
    except Exception as exc:
        pil_err = exc

    try:
        cv2 = importlib.import_module("cv2")
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is not None and bgr.size > 0:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return _normalize_rgb_frame(rgb)
    except Exception:
        pass

    raise ContractValidationError(
        f"Failed to decode image file '{path}': {pil_err or 'unreadable image format'}.",
        agent_fix_hint=("Provide a valid PNG/JPG/WEBP image file with Pillow or OpenCV installed."),
        details={"input_path": str(path)},
    )


def _expand_single_frame_to_views(
    frame: NDArray[np.float32], *, num_views: int = NUM_CLAY_VIEWS
) -> list[NDArray[np.float32]]:
    """Deterministically build ``num_views`` pixel-backed crops/mirrors from a single image."""
    h, w, _ = frame.shape
    flipped = np.ascontiguousarray(frame[:, ::-1, :], dtype=np.float32)
    if h < 4 or w < 4:
        base = [frame, flipped]
        return [base[i % 2] for i in range(num_views)]

    ch80 = max(2, round(h * 0.8))
    cw80 = max(2, round(w * 0.8))
    ch90 = max(2, round(h * 0.9))
    cw90 = max(2, round(w * 0.9))
    y_mid80 = (h - ch80) // 2
    x_mid80 = (w - cw80) // 2
    y_mid90 = (h - ch90) // 2
    x_mid90 = (w - cw90) // 2

    candidates: list[NDArray[np.float32]] = [
        frame,
        flipped,
        np.ascontiguousarray(frame[0:ch80, 0:cw80, :], dtype=np.float32),
        np.ascontiguousarray(frame[0:ch80, w - cw80 : w, :], dtype=np.float32),
        np.ascontiguousarray(frame[h - ch80 : h, 0:cw80, :], dtype=np.float32),
        np.ascontiguousarray(frame[h - ch80 : h, w - cw80 : w, :], dtype=np.float32),
        np.ascontiguousarray(
            frame[y_mid80 : y_mid80 + ch80, x_mid80 : x_mid80 + cw80, :], dtype=np.float32
        ),
        np.ascontiguousarray(
            frame[y_mid90 : y_mid90 + ch90, x_mid90 : x_mid90 + cw90, :], dtype=np.float32
        ),
    ]
    return [candidates[i % len(candidates)] for i in range(num_views)]


def _load_array_frames(path: Path, *, num_views: int = NUM_CLAY_VIEWS) -> list[NDArray[np.float32]]:
    """Decode ``.npy`` or ``.npz`` frame tensors into ``num_views`` RGB float32 views."""
    try:
        loaded = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise ContractValidationError(
            f"Failed to load numpy frame tensor '{path}': {exc}",
            agent_fix_hint="Provide a valid .npy/.npz array with shape (H,W,3) or (T,H,W,3).",
        ) from exc

    if hasattr(loaded, "files"):
        with loaded as npz_data:
            chosen_key: str | None = None
            for cand in ("frames", "images", "views", "rgb"):
                if cand in npz_data.files:
                    chosen_key = cand
                    break
            if chosen_key is None:
                if not npz_data.files:
                    raise ContractValidationError(f"Empty .npz archive: '{path}'.")
                chosen_key = npz_data.files[0]
            arr = np.asarray(npz_data[chosen_key])
    else:
        arr = np.asarray(loaded)

    if arr.ndim == 4 and arr.shape[0] > 0:
        indices = np.linspace(0, arr.shape[0] - 1, num=num_views).round().astype(np.int64)
        return [_normalize_rgb_frame(arr[int(idx)]) for idx in indices]
    if arr.ndim in (2, 3):
        return _expand_single_frame_to_views(_normalize_rgb_frame(arr), num_views=num_views)
    raise ContractValidationError(
        f"Unsupported numpy frame shape {arr.shape} in '{path}'; expected 2D, 3D, or 4D.",
        agent_fix_hint="Provide (H, W, 3) or (T, H, W, 3) frames.",
    )


def _load_video_frames(path: Path, *, num_views: int = NUM_CLAY_VIEWS) -> list[NDArray[np.float32]]:
    """Extract ``num_views`` evenly spaced real RGB keyframes from a video file."""
    try:
        cv2 = importlib.import_module("cv2")
        cap = cv2.VideoCapture(str(path))
        try:
            if cap.isOpened():
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                frames: list[NDArray[np.float32]] = []
                if total > 0:
                    indices = np.linspace(0, total - 1, num=num_views).round().astype(np.int64)
                    for idx in indices:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                        ok, bgr = cap.read()
                        if ok and bgr is not None and bgr.size > 0:
                            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                            frames.append(_normalize_rgb_frame(rgb))
                else:
                    while len(frames) < num_views:
                        ok, bgr = cap.read()
                        if not ok or bgr is None or bgr.size == 0:
                            break
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        frames.append(_normalize_rgb_frame(rgb))
                if frames:
                    if len(frames) == 1:
                        return _expand_single_frame_to_views(frames[0], num_views=num_views)
                    sample_idx = (
                        np.linspace(0, len(frames) - 1, num=num_views).round().astype(np.int64)
                    )
                    return [frames[int(i)] for i in sample_idx]
        finally:
            cap.release()
    except Exception:
        pass

    try:
        iio = importlib.import_module("imageio.v3")
        raw_frames = np.asarray(iio.imread(str(path)))
        if raw_frames.ndim == 4 and raw_frames.shape[0] > 0:
            indices = (
                np.linspace(0, raw_frames.shape[0] - 1, num=num_views).round().astype(np.int64)
            )
            return [_normalize_rgb_frame(raw_frames[int(i)]) for i in indices]
        if raw_frames.ndim in (2, 3):
            return _expand_single_frame_to_views(
                _normalize_rgb_frame(raw_frames), num_views=num_views
            )
    except Exception:
        pass

    raise ContractValidationError(
        f"Failed to decode real keyframes from video '{path}'.",
        agent_fix_hint=(
            "Provide a decodable video file (with OpenCV/imageio installed), "
            "a PNG/JPG image, a frame directory, or a .npy frame tensor."
        ),
        details={"input_path": str(path)},
    )


def decode_keyframes_for_probe(
    src: Path,
    *,
    num_views: int = NUM_CLAY_VIEWS,
) -> list[NDArray[np.float32]]:
    """Decode ``num_views`` real RGB float32 keyframes from an image, video, array, or directory.

    Strictly forbids synthetic RNG noise generation.
    """
    if not src.exists():
        raise AssetNotFoundError(
            f"Input source not found: {src}",
            agent_fix_hint="Verify the input image, video, or frame directory exists on disk.",
            details={"input_path": str(src)},
        )

    if src.is_dir():
        img_files = sorted(
            p for p in src.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
        )
        if img_files:
            if len(img_files) == 1:
                return _expand_single_frame_to_views(
                    _load_single_image_rgb(img_files[0]), num_views=num_views
                )
            indices = np.linspace(0, len(img_files) - 1, num=num_views).round().astype(np.int64)
            return [_load_single_image_rgb(img_files[int(i)]) for i in indices]

        arr_files = sorted(
            p for p in src.iterdir() if p.is_file() and p.suffix.lower() in _ARRAY_EXTS
        )
        if arr_files:
            return _load_array_frames(arr_files[0], num_views=num_views)

        vid_files = sorted(
            p for p in src.iterdir() if p.is_file() and p.suffix.lower() in _VIDEO_EXTS
        )
        if vid_files:
            return _load_video_frames(vid_files[0], num_views=num_views)

        raise ContractValidationError(
            f"No decodable image, numpy array, or video files found in directory '{src}'.",
            agent_fix_hint="Populate the input directory with PNG/JPG frames, .npy tensors, or MP4 clips.",
            details={"input_path": str(src)},
        )

    suffix = src.suffix.lower()
    if suffix in _IMAGE_EXTS:
        return _expand_single_frame_to_views(_load_single_image_rgb(src), num_views=num_views)
    if suffix in _ARRAY_EXTS:
        return _load_array_frames(src, num_views=num_views)
    if suffix in _VIDEO_EXTS:
        return _load_video_frames(src, num_views=num_views)

    # Fallback: try decoding unknown extension as image before failing closed.
    return _expand_single_frame_to_views(_load_single_image_rgb(src), num_views=num_views)


def _try_decode_keyframes_optional(src: Path) -> list[NDArray[np.float32]] | None:
    """Best-effort keyframe decoding for non-neural offline probes and serving payloads."""
    try:
        return decode_keyframes_for_probe(src)
    except (ContractValidationError, AssetNotFoundError):
        return None


def _http_json_request(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout_s: float = 30.0,
    service_label: str = "upstream service",
    headers: dict[str, str] | None = None,
    allow_loopback: bool = True,
) -> tuple[int, dict[str, Any]]:
    """Send an SSRF-safe HTTP JSON request and distinguish 5xx/network vs 4xx contract errors."""
    body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers: dict[str, str] = {"Accept": "application/json"}
    if body_bytes is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=body_bytes, headers=req_headers, method=method)
    try:
        with safe_urlopen(
            req,
            timeout=max(0.1, float(timeout_s)),
            allow_loopback=allow_loopback,
        ) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw) if raw.strip() else {}
            if not isinstance(parsed, dict):
                parsed = {"data": parsed}
            return int(resp.status), parsed
    except ContractValidationError:
        raise
    except urllib.error.HTTPError as err:
        raw = ""
        try:
            raw = err.read().decode("utf-8")
        except Exception:
            raw = ""
        parsed_err: dict[str, Any]
        try:
            obj = json.loads(raw) if raw.strip() else {}
            parsed_err = obj if isinstance(obj, dict) else {"error": raw}
        except json.JSONDecodeError:
            parsed_err = {"error": raw or str(err)}
        return int(err.code), parsed_err
    except TimeoutError as exc:
        raise TimeoutError(
            f"{service_label} request to '{url}' timed out after {timeout_s:.1f}s"
        ) from exc
    except (urllib.error.URLError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, TimeoutError):
            raise TimeoutError(
                f"{service_label} request to '{url}' timed out after {timeout_s:.1f}s"
            ) from exc
        raise BackendUnavailableError(
            f"{service_label} unreachable at '{url}': {exc}",
            agent_fix_hint=f"Verify {service_label} is running and reachable at '{url}'.",
            details={"service": service_label, "url": url},
        ) from exc


def _check_service_health(base_url: str, *, service_label: str, timeout_s: float) -> dict[str, Any]:
    """Verify live service health via ``GET /healthz`` (fallback ``/health``)."""
    root = base_url.rstrip("/")
    last_status = 0
    last_body: dict[str, Any] = {}
    for suffix in ("/healthz", "/health"):
        try:
            status, body = _http_json_request(
                f"{root}{suffix}",
                method="GET",
                timeout_s=timeout_s,
                service_label=service_label,
            )
        except TimeoutError as exc:
            raise BackendUnavailableError(
                f"{service_label} health check timed out at '{root}{suffix}': {exc}",
                agent_fix_hint=f"Verify {service_label} responsiveness at '{root}'.",
                details={"service": service_label, "url": f"{root}{suffix}"},
            ) from exc
        if status == 404 and suffix == "/healthz":
            last_status, last_body = status, body
            continue
        if 200 <= status < 300:
            if body.get("status") not in (None, "ok", "healthy", "up"):
                raise BackendUnavailableError(
                    f"{service_label} reported unhealthy status at '{root}{suffix}': {body}",
                    agent_fix_hint=f"Inspect {service_label} health diagnostics at '{root}{suffix}'.",
                    details={"service": service_label, "health": body},
                )
            return body
        last_status, last_body = status, body
        break

    raise BackendUnavailableError(
        f"{service_label} health check failed at '{root}' (HTTP {last_status}): {last_body}",
        agent_fix_hint=f"Start or repair {service_label} at '{root}' before retrying.",
        details={"service": service_label, "http_status": last_status, "body": last_body},
    )


def _resolve_cloud_endpoint(
    route: Mapping[str, Any],
    cloud_endpoints: Mapping[str, str] | None,
) -> tuple[str, str]:
    """Resolve endpoint URL and environment variable name for a ``cloud_http`` route."""
    model_id = str(route.get("model_id", "")).strip()
    hint = str(route.get("endpoint_hint", "")).strip()
    env_var = hint.removeprefix("env:").strip() if hint.startswith("env:") else ""

    if cloud_endpoints:
        for key in (model_id, model_id.lower(), env_var):
            if key and key in cloud_endpoints and str(cloud_endpoints[key]).strip():
                return str(cloud_endpoints[key]).strip(), env_var

    if env_var:
        env_val = os.environ.get(env_var, "").strip()
        if env_val:
            return env_val, env_var

    return "", env_var


def _extract_embedding_from_outputs(outputs: Mapping[str, Any]) -> NDArray[np.float32] | None:
    """Extract and L2-normalize a 768-dim probe vector from Foundary / dinov2_embed outputs."""
    for key in ("probe_embedding", "embedding_768"):
        raw = outputs.get(key)
        if isinstance(raw, list):
            cand_vec = np.asarray(raw, dtype=np.float32)
            if cand_vec.shape == (EMBEDDING_DIM,):
                norm = float(np.linalg.norm(cand_vec))
                if np.isfinite(norm) and norm > 1e-8:
                    return cast(NDArray[np.float32], (cand_vec / norm).astype(np.float32))
    return None


def _build_foundary_inputs(
    model_id: str,
    *,
    src: Path,
    input_sha256: str,
    asset_id: str,
    category: str,
    prompt: str,
    decoded_frame: NDArray[np.float32] | None = None,
) -> dict[str, Any]:
    """Build schema-aligned ``inputs`` payload for ``dervgen_serving`` ``POST /v1/{model_id}``."""
    effective_prompt = prompt.strip() or f"video-to-asset {category} {asset_id}"
    inputs: dict[str, Any] = {
        "input_path": str(src),
        "input_sha256": input_sha256,
        "asset_id": asset_id,
        "prompt": effective_prompt,
    }
    if src.is_dir():
        inputs["frames_dir"] = str(src)
        img_files = sorted(
            p for p in src.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
        )
        if img_files:
            inputs["image_path"] = str(img_files[0])
            inputs["image_uri"] = str(img_files[0])
    elif src.suffix.lower() in _IMAGE_EXTS:
        inputs["image_path"] = str(src)
        inputs["image_uri"] = str(src)
    elif src.suffix.lower() in _VIDEO_EXTS:
        inputs["video_path"] = str(src)
        inputs["video_uri"] = str(src)
    else:
        inputs["image_path"] = str(src)
        inputs["image_uri"] = str(src)

    if model_id == "dinov2_embed" and decoded_frame is not None:
        inputs["image"] = _encode_ndarray_wire(decoded_frame)

    return inputs


def plan_video_to_asset(
    *,
    models: str | Sequence[str] = "gemini-4-hydrogen,wan4_open,trellis2",
    commercial_only: bool = True,
) -> dict[str, Any]:
    """Plan cloud HTTP vs Foundary GPU routing and authoritative commercial compliance."""
    router = ProviderRouter()
    parsed_models = _parse_models(models)
    decisions, commercial_and = router.plan_pipeline(parsed_models, commercial_only=commercial_only)
    return {
        "command": "video-to-asset.plan",
        "commercial_only": commercial_only,
        "commercial_allowed": commercial_and,
        "routes": [
            {
                "model_id": d.model_id,
                "execution_plane": d.execution_plane,
                "gpu_slots_allocated": d.gpu_slots_allocated,
                "min_vram_gb": d.min_vram_gb,
                "commercial_allowed": d.commercial_allowed,
                "license_id": d.license_id,
                "endpoint_hint": d.endpoint_hint,
            }
            for d in decisions
        ],
    }


def probe_video_to_asset(
    *,
    input_path: str | Path | None = None,
    asset_id: str = "probe_asset",
    category: str = "hero_asset",
    models: str | Sequence[str] = "wan4_open,trellis2",
    commercial_only: bool = True,
    similarity: float = 0.0,
    donor_id: str = "donor_hero_001",
    donor_license: str = "CC0-1.0",
    max_jacobian: float = 1.5,
    probe_backend: ProbeBackend = "cpu_deterministic",
    dinov2_weights: str | Path | None = None,
) -> dict[str, Any]:
    """Compute 8-view clay 768-dim probe and 3-way ARAP initialization route.

    When ``probe_backend == "dinov2_torch"``, decodes real keyframes from ``input_path``
    and NEVER synthesizes random noise.
    """
    parsed_models = _parse_models(models)
    clay_views: list[NDArray[np.float32]] | None = None

    if probe_backend == "dinov2_torch":
        if input_path is None or not str(input_path).strip():
            # Preserve NEG-196-08 fail-closed MissingWeightsError (ExitCode 30) when weights
            # are absent; if weights ARE present, fail closed with ContractValidationError (10)
            # instead of inventing RNG noise.
            _resolve_dinov2_weights_source(weights_path=dinov2_weights)
            raise ContractValidationError(
                "probe_backend='dinov2_torch' requires '--input <image|video|dir>' to decode real frames.",
                agent_fix_hint=(
                    "Pass '--input <path>' pointing to a real PNG/JPG/MP4/frame directory "
                    "(synthetic RNG noise is forbidden)."
                ),
            )
        clay_views = decode_keyframes_for_probe(Path(str(input_path)))
    elif input_path is not None and str(input_path).strip():
        src_p = Path(str(input_path))
        if not src_p.exists():
            raise AssetNotFoundError(
                f"Input source not found: {src_p}",
                agent_fix_hint="Verify --input exists on disk.",
            )
        clay_views = _try_decode_keyframes_optional(src_p)

    probe_vec = extract_8view_clay_probe(
        clay_views,
        asset_signature=asset_id,
        backend=probe_backend,
        weights_path=dinov2_weights,
    )
    candidates: list[DonorCandidate] = []
    if similarity > 0.0:
        candidates.append(
            DonorCandidate(
                donor_id=donor_id,
                category=category,
                cosine_similarity=similarity,
                license_id=donor_license,
            )
        )
    distortion = MorphDistortionReport(
        max_jacobian_ratio=max_jacobian,
        inverted_face_count=0,
        loop_guard_passed=True,
    )
    decision = route_donor_initialization(
        candidates,
        pipeline_model_ids=parsed_models,
        commercial_only=commercial_only,
        distortion_report=distortion,
        probe_embedding=probe_vec,
    )
    return {
        "command": "video-to-asset.probe",
        "probe_backend": probe_backend,
        "probe_dim": int(probe_vec.shape[0]),
        "probe_l2_norm": round(float((probe_vec @ probe_vec) ** 0.5), 6),
        "probe_embedding_sha256": hashlib.sha256(
            np.ascontiguousarray(probe_vec, dtype=np.float32).tobytes()
        ).hexdigest(),
        "real_frames_decoded": clay_views is not None,
        "route": decision.route,
        "selected_donor_id": decision.selected_donor_id,
        "cosine_similarity": decision.cosine_similarity,
        "commercial_allowed": decision.commercial_allowed,
        "fallback_reason": decision.fallback_reason,
    }


@runtime_checkable
class DonorVaultConnector(Protocol):
    """Injectable protocol decoupling Stage 1 donor retrieval from direct asset-vault HTTP (NG-4)."""

    def query_donors(
        self,
        *,
        category: str,
        shape_vec: list[float],
        commercial_only: bool,
        top_k: int = 5,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Return ``(matches, summary)`` for donor templates matching *shape_vec*."""
        ...


@runtime_checkable
class RenderFarmConnector(Protocol):
    """Injectable protocol decoupling Stage 4 job submission from direct render-farm HTTP (NG-4)."""

    def submit_job(
        self,
        *,
        job_payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Submit a ``video_to_asset`` job bundle and return receipt metadata."""
        ...


class HttpDonorVaultConnector:
    """Default HTTP adapter for explicit ``asset_vault_url`` donor queries."""

    def __init__(self, asset_vault_url: str, *, timeout_s: float = 30.0) -> None:
        self._root = asset_vault_url.rstrip("/")
        self._timeout_s = timeout_s

    def query_donors(
        self,
        *,
        category: str,
        shape_vec: list[float],
        commercial_only: bool,
        top_k: int = 5,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        try:
            v_status, v_body = _http_json_request(
                f"{self._root}/api/v1/donor-templates/query",
                method="POST",
                payload={
                    "category": category,
                    "shape_vec": shape_vec,
                    "commercial_only": commercial_only,
                    "exclude_copyleft": commercial_only,
                    "top_k": top_k,
                },
                timeout_s=self._timeout_s,
                service_label="asset-vault",
            )
        except TimeoutError as exc:
            raise BackendUnavailableError(
                f"asset-vault donor query timed out: {exc}",
                agent_fix_hint="Verify asset-vault availability at --asset-vault-url / ASSET_VAULT_URL.",
            ) from exc

        if v_status >= 500:
            raise BackendUnavailableError(
                f"asset-vault donor-templates query failed (HTTP {v_status}): {v_body}",
                agent_fix_hint="Verify asset-vault PostgreSQL/pgvector pool health.",
                details={"http_status": v_status, "asset_vault_url": self._root},
            )
        if v_status >= 400:
            raise ContractValidationError(
                f"asset-vault rejected donor-templates query (HTTP {v_status}): {v_body}",
                agent_fix_hint=str(
                    v_body.get(
                        "agent_fix_hint",
                        "Verify category and 768-dim shape_vec for POST /api/v1/donor-templates/query.",
                    )
                ),
                details={"http_status": v_status},
            )

        raw_matches = v_body.get("matches")
        matches = (
            [item for item in raw_matches if isinstance(item, dict)]
            if isinstance(raw_matches, list)
            else []
        )
        summary = {
            "endpoint": f"{self._root}/api/v1/donor-templates/query",
            "http_status": v_status,
            "match_count": len(matches),
            "commercial_only": commercial_only,
        }
        return matches, summary


class HttpRenderFarmConnector:
    """Default HTTP adapter for explicit ``render_farm_url`` job submission."""

    def __init__(self, render_farm_url: str, *, timeout_s: float = 30.0) -> None:
        self._root = render_farm_url.rstrip("/")
        self._timeout_s = timeout_s

    def submit_job(self, *, job_payload: dict[str, Any]) -> dict[str, Any]:
        rf_health = _check_service_health(
            self._root, service_label="render-farm", timeout_s=self._timeout_s
        )
        try:
            status, body = _http_json_request(
                f"{self._root}/api/v1/projects",
                method="POST",
                payload=job_payload,
                timeout_s=self._timeout_s,
                service_label="render-farm",
            )
        except TimeoutError as exc:
            raise BackendUnavailableError(
                f"render-farm video_to_asset submission timed out: {exc}",
                agent_fix_hint="Verify render-farm API responsiveness at --render-farm-url / RENDER_FARM_URL.",
            ) from exc

        if status >= 500:
            raise BackendUnavailableError(
                f"render-farm video_to_asset job submission failed (HTTP {status}): {body}",
                agent_fix_hint="Inspect render-farm API/worker logs and retry.",
                details={"http_status": status, "render_farm_url": self._root},
            )
        if status >= 400:
            raise ContractValidationError(
                f"render-farm rejected video_to_asset job payload (HTTP {status}): {body}",
                agent_fix_hint="Verify render-farm POST /api/v1/projects contract and pipeline_type='video_to_asset'.",
                details={"http_status": status},
            )

        return {
            "stage": "stage4_frame_match_and_parity",
            "executor": "render_farm",
            "render_farm_url": self._root,
            "render_farm_health": rf_health,
            "pipeline_type": "video_to_asset",
            "http_status": status,
            "job_id": body.get("id") or body.get("job_id") or body.get("project_id"),
            "status": "submitted",
            "response": body,
        }


def _stage1_foundary_and_vault(
    *,
    src: Path,
    input_sha256: str,
    asset_id: str,
    category: str,
    models: list[str],
    plan_res: dict[str, Any],
    commercial_only: bool,
    probe_backend: ProbeBackend,
    dinov2_weights: str | Path | None,
    foundary_url: str,
    asset_vault_url: str,
    require_live_gpu: bool,
    http_timeout_s: float,
    similarity_fallback: float,
    donor_id_fallback: str,
    donor_license_fallback: str,
    max_jacobian: float,
    cloud_endpoints: Mapping[str, str] | None = None,
    allow_partial_skip: bool = False,
    dry_run_plan: bool = False,
    prompt: str = "",
    donor_vault_connector: DonorVaultConnector | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute Stage 1: cloud_http routes + Foundary GPU inference + probe + Asset-Vault routing."""
    cloud_receipts: list[dict[str, Any]] = []
    foundary_receipts: list[dict[str, Any]] = []
    foundary_outputs: dict[str, dict[str, Any]] = {}
    foundary_health: dict[str, Any] | None = None
    foundary_probe_vec: NDArray[np.float32] | None = None
    active_prompt = prompt.strip() or f"video-to-asset {category} {asset_id}"

    cloud_routes = [r for r in plan_res["routes"] if r["execution_plane"] == "cloud_http"]
    gpu_routes = [r for r in plan_res["routes"] if r["execution_plane"] == "foundary_gpu"]

    # 1A. Execute cloud_http routes via SSRF-safe HTTP (never silently dropped!)
    for route in cloud_routes:
        model_id = str(route["model_id"])
        endpoint_url, env_var = _resolve_cloud_endpoint(route, cloud_endpoints)
        if dry_run_plan:
            cloud_receipts.append(
                {
                    "model_id": model_id,
                    "execution_plane": "cloud_http",
                    "endpoint": endpoint_url or None,
                    "env_var": env_var or None,
                    "status": "skipped_dry_run_plan",
                    "commercial_allowed": route["commercial_allowed"],
                }
            )
            continue
        if not endpoint_url:
            if allow_partial_skip:
                cloud_receipts.append(
                    {
                        "model_id": model_id,
                        "execution_plane": "cloud_http",
                        "endpoint": None,
                        "env_var": env_var or None,
                        "status": "skipped_no_cloud_endpoint",
                        "commercial_allowed": route["commercial_allowed"],
                    }
                )
                continue
            env_hint = env_var or "DERVGEN_GEMINI_ENDPOINT / DERVGEN_DEEPSEEK_ENDPOINT"
            raise BackendUnavailableError(
                f"Cloud HTTP route '{model_id}' has no configured endpoint ({env_hint}).",
                agent_fix_hint=(
                    f"Set {env_hint} or pass '--cloud-endpoint {model_id}=https://...' "
                    "for live execution, or pass '--allow-partial-skip' / '--dry-run-plan'."
                ),
                details={
                    "model_id": model_id,
                    "execution_plane": "cloud_http",
                    "env_var": env_var,
                },
            )

        try:
            c_status, c_body = _http_json_request(
                endpoint_url,
                method="POST",
                payload={
                    "model": model_id,
                    "asset_id": asset_id,
                    "category": category,
                    "input_path": str(src),
                    "input_sha256": input_sha256,
                    "commercial_only": commercial_only,
                    "prompt": active_prompt,
                },
                timeout_s=http_timeout_s,
                service_label=f"cloud_http:{model_id}",
            )
        except TimeoutError as exc:
            raise BackendUnavailableError(
                f"Cloud HTTP route '{model_id}' timed out at '{endpoint_url}': {exc}",
                agent_fix_hint="Increase --http-timeout-s or verify cloud proxy responsiveness.",
                details={"model_id": model_id, "endpoint": endpoint_url},
            ) from exc

        if c_status == 403 or c_body.get("error_code") == "ERR_COMMERCIAL_LICENSE_VIOLATION":
            raise ContractValidationError(
                f"Cloud HTTP provider rejected '{model_id}' (HTTP {c_status}): {c_body}",
                agent_fix_hint="Verify commercial API policy and credentials.",
                details={"model_id": model_id, "http_status": c_status},
            )
        if c_status >= 500 or c_status == 404:
            raise BackendUnavailableError(
                f"Cloud HTTP provider '{model_id}' failed (HTTP {c_status}): {c_body}",
                agent_fix_hint=f"Verify cloud endpoint '{endpoint_url}' is healthy.",
                details={"model_id": model_id, "http_status": c_status, "endpoint": endpoint_url},
            )
        if c_status >= 400:
            raise ContractValidationError(
                f"Cloud HTTP provider '{model_id}' rejected payload (HTTP {c_status}): {c_body}",
                agent_fix_hint="Check request payload schema for cloud provider endpoint.",
                details={"model_id": model_id, "http_status": c_status},
            )

        refined = c_body.get("refined_prompt") or c_body.get("prompt")
        if isinstance(refined, str) and refined.strip():
            active_prompt = refined.strip()

        cloud_receipts.append(
            {
                "model_id": model_id,
                "execution_plane": "cloud_http",
                "endpoint": endpoint_url,
                "http_status": c_status,
                "status": c_body.get("status", "ok"),
                "commercial_allowed": c_body.get("commercial_allowed", route["commercial_allowed"]),
                "response_keys": sorted(c_body.keys()),
            }
        )

    # Decode real keyframes once if needed for dinov2_torch or dinov2_embed serving payload
    decoded_views: list[NDArray[np.float32]] | None = None
    if probe_backend == "dinov2_torch":
        decoded_views = decode_keyframes_for_probe(src)
    else:
        decoded_views = _try_decode_keyframes_optional(src)
    first_frame = decoded_views[0] if decoded_views else None

    # 1B. Execute foundary_gpu routes with schema-aligned dervgen_serving payloads
    if foundary_url and not dry_run_plan:
        foundary_health = _check_service_health(
            foundary_url, service_label="foundary", timeout_s=http_timeout_s
        )
        weights_ready = foundary_health.get("weights_ready")
        runtime_ready = foundary_health.get("runtime_ready")
        allow_mock_srv = bool(foundary_health.get("allow_mock", False))
        if (
            (isinstance(weights_ready, dict) or isinstance(runtime_ready, dict))
            and require_live_gpu
            and not allow_mock_srv
        ):
            missing_models: list[str] = []
            for r in gpu_routes:
                mid = str(r["model_id"])
                in_rt = isinstance(runtime_ready, dict) and mid in runtime_ready
                in_wt = isinstance(weights_ready, dict) and mid in weights_ready
                if not (in_rt or in_wt):
                    continue
                is_ready = bool(
                    (isinstance(runtime_ready, dict) and runtime_ready.get(mid))
                    or (isinstance(weights_ready, dict) and weights_ready.get(mid))
                )
                if not is_ready:
                    missing_models.append(mid)
            if missing_models:
                raise BackendUnavailableError(
                    f"Foundary serving weights not ready for required GPU model(s): {missing_models}",
                    agent_fix_hint=(
                        "Materialize model weights into Foundry CAS before running with --require-live-gpu."
                    ),
                    details={"missing_models": missing_models, "foundary_url": foundary_url},
                )

        root = foundary_url.rstrip("/")
        for route in gpu_routes:
            model_id = str(route["model_id"])
            req_inputs = _build_foundary_inputs(
                model_id,
                src=src,
                input_sha256=input_sha256,
                asset_id=asset_id,
                category=category,
                prompt=active_prompt,
                decoded_frame=first_frame,
            )
            try:
                status, body = _http_json_request(
                    f"{root}/v1/{model_id}",
                    method="POST",
                    payload={
                        "service": model_id,
                        "inputs": req_inputs,
                        "params": {
                            "commercial_only": commercial_only,
                            "allow_non_commercial": not commercial_only,
                        },
                    },
                    timeout_s=http_timeout_s,
                    service_label=f"foundary:{model_id}",
                )
            except TimeoutError as exc:
                raise BackendUnavailableError(
                    f"Foundary inference timed out for '{model_id}': {exc}",
                    agent_fix_hint="Increase --http-timeout-s or inspect Foundary GPU worker load.",
                    details={"model_id": model_id, "foundary_url": foundary_url},
                ) from exc

            if status == 403 or body.get("error_code") == "ERR_COMMERCIAL_LICENSE_VIOLATION":
                raise ContractValidationError(
                    f"Foundary commercial firewall rejected '{model_id}': {body.get('error_message', body)}",
                    agent_fix_hint=str(
                        body.get(
                            "agent_fix_hint",
                            "Use commercial-safe models or pass --no-commercial-only.",
                        )
                    ),
                    details={"model_id": model_id, "commercial_allowed": False},
                )
            if status >= 500 or status == 404:
                raise BackendUnavailableError(
                    f"Foundary inference failed for '{model_id}' (HTTP {status}): "
                    f"{body.get('error_message', body)}",
                    agent_fix_hint=(
                        f"Verify Foundary serving adapter '{model_id}' and CAS weights at '{root}'."
                    ),
                    details={
                        "model_id": model_id,
                        "http_status": status,
                        "error_code": body.get("error_code", ""),
                    },
                )
            if status >= 400:
                raise ContractValidationError(
                    f"Foundary rejected request for '{model_id}' (HTTP {status}): {body}",
                    agent_fix_hint="Verify input payload and model parameters for Foundary serving.",
                    details={"model_id": model_id, "http_status": status},
                )

            outputs = body.get("outputs", {}) if isinstance(body.get("outputs"), dict) else {}
            if foundary_probe_vec is None:
                foundary_probe_vec = _extract_embedding_from_outputs(outputs)
            # Preserve structured Stage 1 outputs for downstream Stage 2/3 consumption
            foundary_outputs[model_id] = {
                k: v
                for k, v in outputs.items()
                if not isinstance(v, (bytes, bytearray))
                and not (isinstance(v, str) and len(v) > 65536)
            }

            foundary_receipts.append(
                {
                    "model_id": model_id,
                    "http_status": status,
                    "status": body.get("status", "ok"),
                    "output_keys": sorted(outputs.keys()),
                    "weights_sha256": outputs.get("weights_sha256"),
                    "commercial_allowed": outputs.get(
                        "commercial_allowed", route["commercial_allowed"]
                    ),
                }
            )

        # Query dedicated /v1/dinov2_embed when advertised ready or requested for dinov2_torch
        dinov2_advertised = bool(
            (isinstance(runtime_ready, dict) and runtime_ready.get("dinov2_embed"))
            or (isinstance(weights_ready, dict) and weights_ready.get("dinov2_embed"))
        )
        should_query_dinov2 = foundary_probe_vec is None and (
            dinov2_advertised or (probe_backend == "dinov2_torch" and not dinov2_weights)
        )
        if should_query_dinov2:
            dino_inputs = _build_foundary_inputs(
                "dinov2_embed",
                src=src,
                input_sha256=input_sha256,
                asset_id=asset_id,
                category=category,
                prompt=active_prompt,
                decoded_frame=first_frame,
            )
            try:
                d_status, d_body = _http_json_request(
                    f"{root}/v1/dinov2_embed",
                    method="POST",
                    payload={
                        "service": "dinov2_embed",
                        "inputs": dino_inputs,
                        "params": {
                            "commercial_only": commercial_only,
                            "allow_non_commercial": not commercial_only,
                        },
                    },
                    timeout_s=http_timeout_s,
                    service_label="foundary:dinov2_embed",
                )
            except TimeoutError as exc:
                raise BackendUnavailableError(
                    f"Foundary dinov2_embed request timed out: {exc}",
                    agent_fix_hint="Increase --http-timeout-s or verify Foundary dinov2_embed load.",
                ) from exc

            if 200 <= d_status < 300:
                d_outputs = (
                    d_body.get("outputs", {}) if isinstance(d_body.get("outputs"), dict) else {}
                )
                foundary_probe_vec = _extract_embedding_from_outputs(d_outputs)
                foundary_receipts.append(
                    {
                        "model_id": "dinov2_embed",
                        "http_status": d_status,
                        "status": d_body.get("status", "ok"),
                        "output_keys": sorted(d_outputs.keys()),
                        "commercial_allowed": d_outputs.get("commercial_allowed", True),
                    }
                )
            elif dinov2_advertised or require_live_gpu:
                raise BackendUnavailableError(
                    f"Foundary /v1/dinov2_embed failed (HTTP {d_status}): "
                    f"{d_body.get('error_message', d_body)}",
                    agent_fix_hint="Verify dinov2_embed adapter weights and payload at Foundary.",
                    details={"model_id": "dinov2_embed", "http_status": d_status},
                )
    elif require_live_gpu and not dry_run_plan:
        raise BackendUnavailableError(
            "Foundary GPU inference endpoint not configured (--foundary-url / FOUNDARY_URL) "
            "while --require-live-gpu is set.",
            agent_fix_hint=(
                "Pass '--foundary-url http://<host>:<port>' or set FOUNDARY_URL, or omit "
                "'--require-live-gpu' for offline validation."
            ),
            details={"require_live_gpu": True},
        )

    # 1C. Compute probe vector from Foundary embedding or real decoded keyframes
    if foundary_probe_vec is not None:
        probe_vec = foundary_probe_vec
    else:
        probe_vec = extract_8view_clay_probe(
            decoded_views,
            asset_signature=asset_id,
            backend=probe_backend,
            weights_path=dinov2_weights,
        )

    # 1D. Asset-Vault donor query (via injectable DonorVaultConnector protocol) + 3-way ARAP routing
    candidates: list[DonorCandidate] = []
    vault_response_summary: dict[str, Any] | None = None
    active_vault_connector: DonorVaultConnector | None = donor_vault_connector
    if active_vault_connector is None and asset_vault_url and not dry_run_plan:
        active_vault_connector = HttpDonorVaultConnector(asset_vault_url, timeout_s=http_timeout_s)
    if active_vault_connector is not None and not dry_run_plan:
        raw_matches, vault_response_summary = active_vault_connector.query_donors(
            category=category,
            shape_vec=[float(x) for x in probe_vec.tolist()],
            commercial_only=commercial_only,
            top_k=5,
        )
        for item in raw_matches:
            did = str(item.get("asset_id") or item.get("donor_id") or "donor_unknown")
            lic = str(item.get("spdx_license_id") or item.get("license_id") or "UNKNOWN")
            sim = float(item.get("cosine_similarity", 0.0))
            cat = str(item.get("category") or category)
            candidates.append(
                DonorCandidate(
                    donor_id=did,
                    category=cat,
                    cosine_similarity=sim,
                    license_id=lic,
                )
            )
    elif similarity_fallback > 0.0:
        candidates.append(
            DonorCandidate(
                donor_id=donor_id_fallback,
                category=category,
                cosine_similarity=similarity_fallback,
                license_id=donor_license_fallback,
            )
        )

    distortion = MorphDistortionReport(
        max_jacobian_ratio=max_jacobian,
        inverted_face_count=0,
        loop_guard_passed=True,
    )
    decision = route_donor_initialization(
        candidates,
        pipeline_model_ids=models,
        commercial_only=commercial_only,
        distortion_report=distortion,
        probe_embedding=probe_vec,
    )

    probe_res: dict[str, Any] = {
        "command": "video-to-asset.probe",
        "probe_backend": probe_backend,
        "probe_dim": int(probe_vec.shape[0]),
        "probe_l2_norm": round(float((probe_vec @ probe_vec) ** 0.5), 6),
        "probe_embedding_sha256": hashlib.sha256(
            np.ascontiguousarray(probe_vec, dtype=np.float32).tobytes()
        ).hexdigest(),
        "real_frames_decoded": decoded_views is not None,
        "route": decision.route,
        "selected_donor_id": decision.selected_donor_id,
        "cosine_similarity": decision.cosine_similarity,
        "commercial_allowed": decision.commercial_allowed,
        "fallback_reason": decision.fallback_reason,
    }
    stage1_artifact: dict[str, Any] = {
        "stage": "stage1_recon_probe_donor_fit",
        "asset_id": asset_id,
        "category": category,
        "input_path": str(src),
        "input_sha256": input_sha256,
        "cloud_receipts": cloud_receipts,
        "foundary_url": foundary_url or None,
        "foundary_health": foundary_health,
        "foundary_receipts": foundary_receipts,
        "foundary_outputs": foundary_outputs,
        "asset_vault": vault_response_summary,
        "probe": probe_res,
    }
    return probe_res, stage1_artifact


def _run_aether_geo_worker(
    *,
    worker_bin: str,
    algorithm: str,
    src: Path,
    route: str,
    asset_id: str,
    timeout_s: float,
    stage2_elapsed_prior_s: float,
    effective_limit_s: float,
    ckpt_s1_path: str | None,
    stage_label: str,
) -> tuple[dict[str, Any], float]:
    """Invoke ``aether_geo_worker`` subprocess with explicit ``--input <src>``."""
    worker_path = Path(worker_bin)
    if not worker_path.is_file():
        raise BackendUnavailableError(
            f"Configured aether_geo_worker binary not found: {worker_path}",
            agent_fix_hint="Build @aether//tools:aether_geo_worker or set AETHER_GEO_WORKER_BIN.",
            details={"worker_bin": str(worker_path)},
        )
    t0 = time.monotonic()
    try:
        proc = subprocess.run(  # noqa: S603
            [
                str(worker_path),
                "--algorithm",
                algorithm,
                "--input",
                str(src),
                "--route",
                route,
                "--asset-id",
                asset_id,
            ],
            capture_output=True,
            text=True,
            timeout=max(0.05, timeout_s),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = stage2_elapsed_prior_s + (time.monotonic() - t0)
        raise CircuitBreakerError(
            f"{stage_label} aether_geo_worker timed out after {elapsed:.2f}s "
            f"(limit={effective_limit_s:.1f}s).",
            agent_fix_hint="Preserve ckpt_s1 checkpoint and reduce sculpt/ARAP iterations.",
            details={
                "stage2_elapsed_s": round(elapsed, 3),
                "checkpoint_preserved": True,
                "ckpt_s1_path": ckpt_s1_path,
            },
        ) from exc

    elapsed_worker = stage2_elapsed_prior_s + (time.monotonic() - t0)
    if proc.returncode != 0:
        raise BackendUnavailableError(
            f"aether_geo_worker exited with code {proc.returncode}: {proc.stderr.strip()[:400]}",
            agent_fix_hint="Inspect aether_geo_worker binary and ARAP/bake arguments.",
        )
    if stage_label == "Stage 2" and elapsed_worker > effective_limit_s:
        raise CircuitBreakerError(
            f"Stage 2 aether_geo_worker exceeded timeout "
            f"({elapsed_worker:.2f}s > {effective_limit_s:.1f}s).",
            agent_fix_hint="Preserve ckpt_s1 checkpoint and resume Stage 2.",
            details={
                "stage2_elapsed_s": round(elapsed_worker, 3),
                "checkpoint_preserved": True,
                "ckpt_s1_path": ckpt_s1_path,
            },
        )

    worker_out: dict[str, Any]
    try:
        parsed = json.loads(proc.stdout) if proc.stdout.strip() else {}
        worker_out = parsed if isinstance(parsed, dict) else {"stdout": proc.stdout.strip()}
    except json.JSONDecodeError:
        worker_out = {"stdout": proc.stdout.strip()}
    return worker_out, elapsed_worker


def _stage2_and_3_sculpt_bake(
    *,
    src: Path,
    asset_id: str,
    probe_res: dict[str, Any],
    commercial_only: bool,
    forgekit_gateway_url: str,
    aether_geo_worker_bin: str,
    stage2_elapsed_prior_s: float,
    stage2_timeout_s: float,
    http_timeout_s: float,
    ckpt_s1_path: str | None,
    run_stage2: bool = True,
    run_stage3: bool = True,
    allow_partial_skip: bool = False,
    dry_run_plan: bool = False,
    stage1_outputs: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute Stage 2 (ARAP/sculpt) and/or Stage 3 (bake) independently via gateway or worker."""
    stage2_skipped: dict[str, Any] = {"stage": "stage2_tri_model_sculpt", "status": "skipped"}
    stage3_skipped: dict[str, Any] = {"stage": "stage3_delight_and_dual_bake", "status": "skipped"}

    if not run_stage2 and not run_stage3:
        return stage2_skipped, stage3_skipped

    effective_limit_s = min(float(stage2_timeout_s), STAGE2_TIMEOUT_LIMIT_S)
    if run_stage2 and stage2_elapsed_prior_s > effective_limit_s:
        raise CircuitBreakerError(
            f"Stage 2 iterative sculpt exceeded circuit breaker "
            f"({stage2_elapsed_prior_s:.1f}s > {effective_limit_s:.1f}s).",
            agent_fix_hint=(
                "Preserve ckpt_s1 and best-round checkpoint; resume with reduced sculpt "
                "iterations or escalate to HITL."
            ),
            details={
                "stage2_elapsed_s": stage2_elapsed_prior_s,
                "stage2_timeout_s": effective_limit_s,
                "checkpoint_preserved": True,
                "ckpt_s1_path": ckpt_s1_path,
            },
        )

    if dry_run_plan:
        s2_out = (
            {
                "stage": "stage2_tri_model_sculpt",
                "executor": "offline_dry_run",
                "route": probe_res["route"],
                "elapsed_s": round(stage2_elapsed_prior_s, 4),
                "status": "skipped_dry_run_plan",
            }
            if run_stage2
            else stage2_skipped
        )
        s3_out = (
            {
                "stage": "stage3_delight_and_dual_bake",
                "executor": "offline_dry_run",
                "status": "skipped_dry_run_plan",
            }
            if run_stage3
            else stage3_skipped
        )
        return s2_out, s3_out

    t0 = time.monotonic()
    remaining_s = max(0.05, effective_limit_s - stage2_elapsed_prior_s)
    req_timeout_s = min(float(http_timeout_s), remaining_s)

    if forgekit_gateway_url:
        gw_root = forgekit_gateway_url.rstrip("/")
        gw_health = _check_service_health(
            gw_root, service_label="forgekit-gateway", timeout_s=req_timeout_s
        )
        session_id = ""
        stage2_res = stage2_skipped
        stage3_res = stage3_skipped

        try:
            if run_stage2:
                try:
                    s_status, s_body = _http_json_request(
                        f"{gw_root}/api/v1/sculpt/sessions",
                        method="POST",
                        payload={
                            "asset_id": asset_id,
                            "input_path": str(src),
                            "route": probe_res["route"],
                            "donor_id": probe_res["selected_donor_id"],
                            "commercial_only": commercial_only,
                            "timeout_s": remaining_s,
                            "stage1_outputs": dict(stage1_outputs or {}),
                        },
                        timeout_s=req_timeout_s,
                        service_label="forgekit-gateway:sculpt",
                    )
                except TimeoutError as exc:
                    elapsed = stage2_elapsed_prior_s + (time.monotonic() - t0)
                    raise CircuitBreakerError(
                        f"Stage 2 sculpt session timed out after {elapsed:.2f}s "
                        f"(limit={effective_limit_s:.1f}s): {exc}",
                        agent_fix_hint="Preserve ckpt_s1 checkpoint and retry Stage 2 with fewer sculpt iterations.",
                        details={
                            "stage2_elapsed_s": round(elapsed, 3),
                            "stage2_timeout_s": effective_limit_s,
                            "checkpoint_preserved": True,
                            "ckpt_s1_path": ckpt_s1_path,
                        },
                    ) from exc

                elapsed_after_s2 = stage2_elapsed_prior_s + (time.monotonic() - t0)
                if s_status == 504 or s_body.get("stop_reason") == "timeout_15m_circuit_breaker":
                    raise CircuitBreakerError(
                        f"Stage 2 sculpt circuit breaker triggered by forgekit-gateway ({elapsed_after_s2:.2f}s).",
                        agent_fix_hint="Preserve ckpt_s1 checkpoint and inspect Stage 2 sculpt diagnostics.",
                        details={
                            "stage2_elapsed_s": round(elapsed_after_s2, 3),
                            "checkpoint_preserved": True,
                            "ckpt_s1_path": ckpt_s1_path,
                        },
                    )
                if s_status >= 500:
                    raise BackendUnavailableError(
                        f"forgekit-gateway sculpt session failed (HTTP {s_status}): {s_body}",
                        agent_fix_hint="Verify forgekit-gateway (:8086) and aether_geo_worker daemon health.",
                        details={
                            "http_status": s_status,
                            "forgekit_gateway_url": forgekit_gateway_url,
                        },
                    )
                if s_status >= 400:
                    raise ContractValidationError(
                        f"forgekit-gateway rejected sculpt session (HTTP {s_status}): {s_body}",
                        agent_fix_hint="Verify Stage 2 sculpt session payload and donor route parameters.",
                    )
                if elapsed_after_s2 > effective_limit_s:
                    raise CircuitBreakerError(
                        f"Stage 2 iterative sculpt exceeded timeout "
                        f"({elapsed_after_s2:.2f}s > {effective_limit_s:.1f}s).",
                        agent_fix_hint="Preserve ckpt_s1 checkpoint and resume Stage 2 with bounded rounds.",
                        details={
                            "stage2_elapsed_s": round(elapsed_after_s2, 3),
                            "stage2_timeout_s": effective_limit_s,
                            "checkpoint_preserved": True,
                            "ckpt_s1_path": ckpt_s1_path,
                        },
                    )

                session_id = str(s_body.get("session_id") or s_body.get("sessionId") or "")
                stage2_res = {
                    "stage": "stage2_tri_model_sculpt",
                    "executor": "forgekit_gateway",
                    "gateway_url": gw_root,
                    "gateway_health": gw_health,
                    "session_id": session_id,
                    "route": probe_res["route"],
                    "elapsed_s": round(elapsed_after_s2, 4),
                    "status": "completed",
                    "response": s_body,
                }

            if run_stage3:
                try:
                    b_status, b_body = _http_json_request(
                        f"{gw_root}/api/v1/mesh/process",
                        method="POST",
                        payload={
                            "algorithm": "optimize_recon",
                            "asset_id": asset_id,
                            "input_path": str(src),
                            "session_id": session_id,
                            "route": probe_res["route"],
                            "donor_id": probe_res["selected_donor_id"],
                            "commercial_only": commercial_only,
                        },
                        timeout_s=float(http_timeout_s),
                        service_label="forgekit-gateway:mesh_process",
                    )
                except TimeoutError as exc:
                    raise BackendUnavailableError(
                        f"Stage 3 forgekit-gateway mesh bake timed out: {exc}",
                        agent_fix_hint="Check forgekit-gateway (:8086) load or increase --http-timeout-s.",
                    ) from exc

                if b_status >= 500:
                    raise BackendUnavailableError(
                        f"forgekit-gateway Stage 3 bake failed (HTTP {b_status}): {b_body}",
                        agent_fix_hint="Verify aether_geo_worker behind forgekit-gateway (:8086).",
                    )
                if b_status >= 400:
                    raise ContractValidationError(
                        f"forgekit-gateway rejected Stage 3 mesh bake (HTTP {b_status}): {b_body}",
                        agent_fix_hint="Check Stage 3 mesh process parameters.",
                    )

                stage3_res = {
                    "stage": "stage3_delight_and_dual_bake",
                    "executor": "forgekit_gateway",
                    "gateway_url": gw_root,
                    "status": "completed",
                    "response": b_body,
                }
        finally:
            if session_id:
                with contextlib.suppress(Exception):
                    _http_json_request(
                        f"{gw_root}/api/v1/sculpt/sessions/{session_id}",
                        method="DELETE",
                        timeout_s=min(5.0, float(http_timeout_s)),
                        service_label="forgekit-gateway:close_session",
                    )

        return stage2_res, stage3_res

    if aether_geo_worker_bin:
        stage2_res = stage2_skipped
        stage3_res = stage3_skipped
        if run_stage2:
            s2_out, elapsed_worker = _run_aether_geo_worker(
                worker_bin=aether_geo_worker_bin,
                algorithm="donor_arap",
                src=src,
                route=str(probe_res["route"]),
                asset_id=asset_id,
                timeout_s=remaining_s,
                stage2_elapsed_prior_s=stage2_elapsed_prior_s,
                effective_limit_s=effective_limit_s,
                ckpt_s1_path=ckpt_s1_path,
                stage_label="Stage 2",
            )
            stage2_res = {
                "stage": "stage2_tri_model_sculpt",
                "executor": "aether_geo_worker",
                "worker_bin": str(Path(aether_geo_worker_bin)),
                "route": probe_res["route"],
                "elapsed_s": round(elapsed_worker, 4),
                "status": "completed",
                "response": s2_out,
            }
        if run_stage3:
            s3_out, _ = _run_aether_geo_worker(
                worker_bin=aether_geo_worker_bin,
                algorithm="optimize_recon",
                src=src,
                route=str(probe_res["route"]),
                asset_id=asset_id,
                timeout_s=float(http_timeout_s),
                stage2_elapsed_prior_s=0.0,
                effective_limit_s=effective_limit_s,
                ckpt_s1_path=ckpt_s1_path,
                stage_label="Stage 3",
            )
            stage3_res = {
                "stage": "stage3_delight_and_dual_bake",
                "executor": "aether_geo_worker",
                "worker_bin": str(Path(aether_geo_worker_bin)),
                "status": "completed",
                "response": s3_out,
            }
        return stage2_res, stage3_res

    if not allow_partial_skip:
        missing_stages = [
            name for name, active in (("stage2", run_stage2), ("stage3", run_stage3)) if active
        ]
        raise BackendUnavailableError(
            f"Stage(s) {missing_stages} require forgekit-gateway (--forgekit-gateway-url / "
            "FORGEKIT_GATEWAY_URL) or aether_geo_worker (--aether-geo-worker-bin / "
            "AETHER_GEO_WORKER_BIN).",
            agent_fix_hint=(
                "Configure FORGEKIT_GATEWAY_URL or AETHER_GEO_WORKER_BIN, or explicitly pass "
                "'--allow-partial-skip' / '--dry-run-plan'."
            ),
            details={"stages": missing_stages},
        )

    return (
        {
            "stage": "stage2_tri_model_sculpt",
            "executor": "offline_dry_run",
            "route": probe_res["route"],
            "elapsed_s": round(stage2_elapsed_prior_s, 4),
            "status": "skipped_no_gateway_configured",
        }
        if run_stage2
        else stage2_skipped,
        {
            "stage": "stage3_delight_and_dual_bake",
            "executor": "offline_dry_run",
            "status": "skipped_no_gateway_configured",
        }
        if run_stage3
        else stage3_skipped,
    )


def _stage4_render_farm_submit(
    *,
    render_farm_url: str,
    asset_id: str,
    src: Path,
    input_sha256: str,
    models: list[str],
    probe_res: dict[str, Any],
    commercial_allowed: bool,
    ckpt_s1_path: str | None,
    http_timeout_s: float,
    allow_partial_skip: bool = False,
    dry_run_plan: bool = False,
    render_farm_connector: RenderFarmConnector | None = None,
) -> dict[str, Any]:
    """Execute Stage 4: submit ``video_to_asset`` pipeline job via ``RenderFarmConnector``."""
    if dry_run_plan:
        return {
            "stage": "stage4_frame_match_and_parity",
            "executor": "offline_dry_run",
            "status": "skipped_dry_run_plan",
        }
    active_farm_connector: RenderFarmConnector | None = render_farm_connector
    if active_farm_connector is None and render_farm_url:
        active_farm_connector = HttpRenderFarmConnector(render_farm_url, timeout_s=http_timeout_s)
    if active_farm_connector is None:
        if allow_partial_skip:
            return {
                "stage": "stage4_frame_match_and_parity",
                "executor": "offline_dry_run",
                "status": "skipped_no_render_farm_configured",
            }
        raise BackendUnavailableError(
            "Stage 4 requires render-farm endpoint (--render-farm-url / RENDER_FARM_URL) "
            "or an injected RenderFarmConnector.",
            agent_fix_hint=(
                "Configure RENDER_FARM_URL or pass '--render-farm-url http://<host>:<port>', "
                "or explicitly pass '--allow-partial-skip' / '--dry-run-plan'."
            ),
            details={"stage": "stage4"},
        )
    job_payload: dict[str, Any] = {
        "name": f"v2a-{asset_id}",
        "pipeline_type": "video_to_asset",
        "auto_submit": True,
        "scene_source": {
            "type": "local",
            "uri": str(src),
            "sha256": input_sha256,
        },
        "output": {
            "format": "exr",
            "destination": f"asset-vault://video-to-asset/{asset_id}",
        },
        "render_settings": {
            "width": 1024,
            "height": 1024,
            "samples": 32,
            "engine": "caelum",
        },
        "metadata": {
            "asset_id": asset_id,
            "models": models,
            "route": probe_res["route"],
            "selected_donor_id": probe_res["selected_donor_id"],
            "commercial_allowed": commercial_allowed,
            "ckpt_s1_path": ckpt_s1_path,
        },
    }
    return active_farm_connector.submit_job(job_payload=job_payload)


def run_video_to_asset(
    *,
    input_path: str | Path | None,
    stage: str = "all",
    models: str | Sequence[str] = "gemini-4-hydrogen,wan4_open,trellis2",
    commercial_only: bool = True,
    asset_id: str = "probe_asset",
    category: str = "hero_asset",
    probe_backend: ProbeBackend = "cpu_deterministic",
    dinov2_weights: str | Path | None = None,
    require_live_gpu: bool = False,
    http_timeout_s: float = 30.0,
    stage2_elapsed_s: float = 0.0,
    stage2_timeout_s: float = STAGE2_TIMEOUT_LIMIT_S,
    foundary_url: str = "",
    asset_vault_url: str = "",
    forgekit_gateway_url: str = "",
    render_farm_url: str = "",
    aether_geo_worker_bin: str = "",
    cloud_endpoints: Mapping[str, str] | None = None,
    output_dir: str | Path | None = None,
    similarity: float = 0.0,
    donor_id: str = "donor_hero_001",
    donor_license: str = "CC0-1.0",
    max_jacobian: float = 1.5,
    allow_partial_skip: bool = False,
    dry_run_plan: bool = False,
    prompt: str = "",
    donor_vault_connector: DonorVaultConnector | None = None,
    render_farm_connector: RenderFarmConnector | None = None,
) -> dict[str, Any]:
    """Orchestrate the RFC 0116 4-stage video-to-asset pipeline."""
    if not input_path:
        raise AssetNotFoundError(
            "Missing required '--input' video or multi-view frame directory.",
            agent_fix_hint="Pass '--input <path>' pointing to an existing video file or frame directory.",
        )
    src = Path(str(input_path))
    if not src.exists():
        raise AssetNotFoundError(
            f"Input source not found: {src}",
            agent_fix_hint="Verify the input path exists on disk or mount CAS before retrying.",
        )

    stage_sel = str(stage).strip().lower()
    if stage_sel not in _VALID_STAGES:
        raise NotImplementedStageError(
            f"Requested stage {stage_sel!r} is not implemented.",
            agent_fix_hint="Use '--stage all' or standard RFC 0116 stages stage1..stage4.",
        )

    effective_s2_limit = min(float(stage2_timeout_s), STAGE2_TIMEOUT_LIMIT_S)
    if float(stage2_elapsed_s) > effective_s2_limit:
        raise CircuitBreakerError(
            f"Stage 2 iterative sculpt exceeded 15 min circuit breaker "
            f"({float(stage2_elapsed_s):.1f}s > {effective_s2_limit:.0f}s).",
            agent_fix_hint=(
                "Preserve ckpt_s1 and best-round checkpoint; resume with reduced sculpt "
                "iterations or escalate to HITL."
            ),
            details={"stage2_elapsed_s": float(stage2_elapsed_s), "checkpoint_preserved": True},
        )

    parsed_models = _parse_models(models)
    resolved_foundary = (
        foundary_url.strip()
        or os.environ.get("FOUNDARY_URL", "").strip()
        or os.environ.get("DERVGEN_SERVING_URL", "").strip()
    )
    resolved_vault = asset_vault_url.strip() or os.environ.get("ASSET_VAULT_URL", "").strip()
    resolved_gw = forgekit_gateway_url.strip() or os.environ.get("FORGEKIT_GATEWAY_URL", "").strip()
    resolved_farm = render_farm_url.strip() or os.environ.get("RENDER_FARM_URL", "").strip()
    resolved_worker = (
        aether_geo_worker_bin.strip() or os.environ.get("AETHER_GEO_WORKER_BIN", "").strip()
    )

    out_dir_path = Path(str(output_dir)) if output_dir else None
    input_sha256 = _compute_input_sha256(src)
    plan_res = plan_video_to_asset(models=parsed_models, commercial_only=commercial_only)

    artifacts: dict[str, str] = {}
    run_s1 = stage_sel in ("all", "stage1", "1")
    ckpt_s1_path: str | None = None

    if run_s1:
        probe_res, stage1_artifact = _stage1_foundary_and_vault(
            src=src,
            input_sha256=input_sha256,
            asset_id=asset_id,
            category=category,
            models=parsed_models,
            plan_res=plan_res,
            commercial_only=commercial_only,
            probe_backend=probe_backend,
            dinov2_weights=dinov2_weights,
            foundary_url=resolved_foundary,
            asset_vault_url=resolved_vault,
            require_live_gpu=require_live_gpu,
            http_timeout_s=http_timeout_s,
            similarity_fallback=similarity,
            donor_id_fallback=donor_id,
            donor_license_fallback=donor_license,
            max_jacobian=max_jacobian,
            cloud_endpoints=cloud_endpoints,
            allow_partial_skip=allow_partial_skip,
            dry_run_plan=dry_run_plan,
            prompt=prompt,
            donor_vault_connector=donor_vault_connector,
        )
        s1_path = _write_json_artifact(out_dir_path, "stage1_probe_route.json", stage1_artifact)
        ckpt_s1_path = _write_json_artifact(
            out_dir_path,
            "ckpt_s1.json",
            {
                "checkpoint": "ckpt_s1",
                "asset_id": asset_id,
                "input_sha256": input_sha256,
                "route": probe_res["route"],
                "selected_donor_id": probe_res["selected_donor_id"],
                "foundary_outputs": stage1_artifact.get("foundary_outputs", {}),
                "commercial_allowed": bool(
                    plan_res["commercial_allowed"] and probe_res["commercial_allowed"]
                ),
            },
        )
        if s1_path:
            artifacts["stage1"] = s1_path
        if ckpt_s1_path:
            artifacts["ckpt_s1"] = ckpt_s1_path
    else:
        # Stage 2/3/4 selected: reuse saved Stage 1 checkpoint if present instead of re-running Stage 1
        saved_s1_path = out_dir_path / "stage1_probe_route.json" if out_dir_path else None
        saved_ckpt_path = out_dir_path / "ckpt_s1.json" if out_dir_path else None
        if saved_s1_path is not None and saved_s1_path.is_file():
            loaded_s1 = json.loads(saved_s1_path.read_text(encoding="utf-8"))
            probe_res = dict(loaded_s1.get("probe") or {})
            stage1_artifact = {
                **loaded_s1,
                "status": "reused_from_checkpoint",
            }
            artifacts["stage1"] = str(saved_s1_path)
            if saved_ckpt_path is not None and saved_ckpt_path.is_file():
                ckpt_s1_path = str(saved_ckpt_path)
                artifacts["ckpt_s1"] = ckpt_s1_path
        elif saved_ckpt_path is not None and saved_ckpt_path.is_file():
            loaded_ckpt = json.loads(saved_ckpt_path.read_text(encoding="utf-8"))
            probe_res = {
                "command": "video-to-asset.probe",
                "route": loaded_ckpt.get("route", "from_scratch_3d"),
                "selected_donor_id": loaded_ckpt.get("selected_donor_id"),
                "commercial_allowed": bool(loaded_ckpt.get("commercial_allowed", True)),
            }
            stage1_artifact = {
                "stage": "stage1_recon_probe_donor_fit",
                "status": "reused_from_checkpoint",
                "foundary_outputs": dict(loaded_ckpt.get("foundary_outputs") or {}),
                "probe": probe_res,
            }
            ckpt_s1_path = str(saved_ckpt_path)
            artifacts["ckpt_s1"] = ckpt_s1_path
        else:
            probe_res = probe_video_to_asset(
                asset_id=asset_id,
                category=category,
                similarity=similarity,
                donor_id=donor_id,
                donor_license=donor_license,
                models=parsed_models,
                commercial_only=commercial_only,
                max_jacobian=max_jacobian,
                probe_backend=probe_backend,
                input_path=src,
                dinov2_weights=dinov2_weights,
            )
            stage1_artifact = {
                "stage": "stage1_recon_probe_donor_fit",
                "status": "skipped",
                "foundary_outputs": {},
                "probe": probe_res,
            }

    commercial_allowed = bool(
        plan_res["commercial_allowed"] and probe_res.get("commercial_allowed", True)
    )

    stage2_res: dict[str, Any] = {"stage": "stage2_tri_model_sculpt", "status": "skipped"}
    stage3_res: dict[str, Any] = {"stage": "stage3_delight_and_dual_bake", "status": "skipped"}
    stage4_res: dict[str, Any] = {"stage": "stage4_frame_match_and_parity", "status": "skipped"}

    run_s2 = stage_sel in ("all", "stage2", "2")
    run_s3 = stage_sel in ("all", "stage3", "3")
    if run_s2 or run_s3:
        stage2_res, stage3_res = _stage2_and_3_sculpt_bake(
            src=src,
            asset_id=asset_id,
            probe_res=probe_res,
            commercial_only=commercial_only,
            forgekit_gateway_url=resolved_gw,
            aether_geo_worker_bin=resolved_worker,
            stage2_elapsed_prior_s=float(stage2_elapsed_s),
            stage2_timeout_s=float(stage2_timeout_s),
            http_timeout_s=http_timeout_s,
            ckpt_s1_path=ckpt_s1_path,
            run_stage2=run_s2,
            run_stage3=run_s3,
            allow_partial_skip=allow_partial_skip,
            dry_run_plan=dry_run_plan,
            stage1_outputs=stage1_artifact.get("foundary_outputs"),
        )
        if run_s2:
            s2_path = _write_json_artifact(out_dir_path, "stage2_sculpt_arap.json", stage2_res)
            if s2_path:
                artifacts["stage2"] = s2_path
        if run_s3:
            s3_path = _write_json_artifact(out_dir_path, "stage3_bake_export.json", stage3_res)
            if s3_path:
                artifacts["stage3"] = s3_path

    if stage_sel in ("all", "stage4", "4"):
        stage4_res = _stage4_render_farm_submit(
            render_farm_url=resolved_farm,
            asset_id=asset_id,
            src=src,
            input_sha256=input_sha256,
            models=parsed_models,
            probe_res=probe_res,
            commercial_allowed=commercial_allowed,
            ckpt_s1_path=ckpt_s1_path,
            http_timeout_s=http_timeout_s,
            allow_partial_skip=allow_partial_skip,
            dry_run_plan=dry_run_plan,
            render_farm_connector=render_farm_connector,
        )
        s4_path = _write_json_artifact(out_dir_path, "stage4_render_farm.json", stage4_res)
        if s4_path:
            artifacts["stage4"] = s4_path

    result: dict[str, Any] = {
        "command": "video-to-asset.run",
        "input": str(src),
        "input_sha256": input_sha256,
        "plan": plan_res,
        "probe": probe_res,
        "stages": {
            "stage1": stage1_artifact,
            "stage2": stage2_res,
            "stage3": stage3_res,
            "stage4": stage4_res,
        },
        "artifacts": artifacts,
        "commercial_allowed": commercial_allowed,
    }
    summary_path = _write_json_artifact(out_dir_path, "run_summary.json", result)
    if summary_path:
        result["artifacts"]["summary"] = summary_path
    return result


__all__ = [
    "STAGE2_TIMEOUT_LIMIT_S",
    "_VALID_STAGES",
    "DonorVaultConnector",
    "HttpDonorVaultConnector",
    "HttpRenderFarmConnector",
    "RenderFarmConnector",
    "_check_service_health",
    "_compute_input_sha256",
    "_http_json_request",
    "_parse_models",
    "_stage1_foundary_and_vault",
    "_stage2_and_3_sculpt_bake",
    "_stage4_render_farm_submit",
    "_write_json_artifact",
    "decode_keyframes_for_probe",
    "plan_video_to_asset",
    "probe_video_to_asset",
    "run_video_to_asset",
]
