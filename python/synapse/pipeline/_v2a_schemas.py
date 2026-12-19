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

import hashlib
import importlib
import json
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from synapse.bridge.http_security import safe_urlopen
from synapse.errors import (
    AssetNotFoundError,
    BackendUnavailableError,
    ContractValidationError,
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
    from synapse.io.hashing import sha256_file

    if src.is_file():
        return sha256_file(src)
    digest = hashlib.sha256()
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
    """Delegate ndarray wire encoding to Tier-0 ``synapse.bridge.wire_codec``."""
    from synapse.bridge.wire_codec import encode_wire_ndarray

    return encode_wire_ndarray(arr)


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
    from synapse.bridge.http_json import resolve_ai_gateway_url

    model_id = str(route.get("model_id", "")).strip()
    hint = str(route.get("endpoint_hint", "")).strip()
    env_var = hint.removeprefix("env:").strip() if hint.startswith("env:") else ""
    legacy_hint = str(route.get("legacy_endpoint_hint", "")).strip()
    legacy_env = legacy_hint.removeprefix("env:").strip() if legacy_hint.startswith("env:") else ""
    if not legacy_env:
        if "deepseek" in model_id.lower():
            legacy_env = "DERVGEN_DEEPSEEK_ENDPOINT"
        elif "gemini" in model_id.lower():
            legacy_env = "DERVGEN_GEMINI_ENDPOINT"

    if cloud_endpoints:
        for key in (model_id, model_id.lower(), env_var, legacy_env):
            if key and key in cloud_endpoints and str(cloud_endpoints[key]).strip():
                return str(cloud_endpoints[key]).strip(), legacy_env or env_var

    legacy_vars = tuple(v for v in (env_var, legacy_env) if v and v != "DERVGEN_AI_GATEWAY_URL")
    url, resolved_from = resolve_ai_gateway_url("/chat/completions", legacy_env_vars=legacy_vars)
    if url:
        return url, resolved_from or env_var or legacy_env

    if env_var and legacy_env and env_var != legacy_env:
        return "", f"{env_var} / {legacy_env}"
    return "", env_var or legacy_env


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
        "orchestration_owner": "render-farm",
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
                "legacy_endpoint_hint": getattr(d, "legacy_endpoint_hint", ""),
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
