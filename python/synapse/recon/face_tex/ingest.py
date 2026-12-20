# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Three-modality facial ingest, 19-class semantic parsing & dual-bank keyframe selection (PR-FT04).

Handles:
- Single image, multi-view directory, and monocular video loading (reusing ``synapse.recon.io``)
- Face detection, 68-landmark extraction (pluggable MediaPipe / external / CPU fallback)
- 19-class CelebAMask-HQ semantic parsing & occluder masking (glasses, hair, hands, cloth)
- Yaw x Pitch pose binning, Laplacian sharpness, visibility & expression scoring
- Split into Neutral Bank (base PBR & video UV SR) + Expression Bank (dynamic wrinkles)
- Identity outlier rejection (NEG-FT05) & D65 linear RGB/ACEScg color normalization
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from synapse.errors import AssetNotFoundError, BackendUnavailableError, ContractValidationError
from synapse.metrics.face_texture import compute_identity_similarity
from synapse.recon._delight_color_ops import ColorSpaceDesc, _ensure_linear
from synapse.recon.face_tex.schemas import (
    FACE_TEX_RECIPE_SPECS,
    OCCLUDER_PARSING_IDS,
    SKIN_PARSING_IDS,
    FaceKeyframe,
    FaceTexConfig,
)


@dataclass
class FrameHint:
    """Optional per-frame metadata supplied alongside synthetic or studio captures."""

    landmarks_2d: np.ndarray | None = None
    parsing_mask: np.ndarray | None = None
    yaw_deg: float | None = None
    pitch_deg: float | None = None
    roll_deg: float | None = None
    arkit_weights: dict[str, float] | None = None
    identity_embedding: np.ndarray | None = None
    camera_matrix: np.ndarray | None = None
    extrinsics_w2c: np.ndarray | None = None


@dataclass
class FaceIngestBundle:
    """Result of Stage 1 ingestion across single_image, multi_view, or video inputs."""

    neutral_bank: list[FaceKeyframe]
    expression_bank: list[FaceKeyframe]
    total_input_frames: int
    rejected_frames: int
    rejected_reasons: dict[int, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class FaceDetectorParser(Protocol):
    """Protocol for pluggable face landmark & 19-class semantic parser backends."""

    def detect_and_parse(
        self,
        image_linear: np.ndarray,
        hint: FrameHint | None = None,
    ) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float], dict[str, float]]:
        """Return ``(landmarks_2d (68,2), parsing_mask (H,W) u8, (yaw,pitch,roll), arkit_weights)``."""
        ...


def compute_laplacian_sharpness(image_linear: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Compute focus sharpness via discrete 4-neighbor Laplacian variance."""
    img = np.asarray(image_linear, dtype=np.float64)
    lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    if min(lum.shape) < 3:
        return 0.0
    lap = -4.0 * lum[1:-1, 1:-1] + lum[:-2, 1:-1] + lum[2:, 1:-1] + lum[1:-1, :-2] + lum[1:-1, 2:]
    if mask is not None:
        m = np.asarray(mask[1:-1, 1:-1], dtype=np.float64) > 0.5
        if np.any(m):
            return float(np.var(lap[m]))
    return float(np.var(lap))


def _ensure_linear_float32(
    frame: np.ndarray,
    *,
    color_space: str | ColorSpaceDesc | None = None,
) -> np.ndarray:
    """Normalize shape/range and delegate linear conversion to ``_delight_color_ops._ensure_linear``.

    Never guesses transfer function from dtype or pixel percentiles (PLAN-0285 NEG-285-06).
    """
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.shape[-1] > 3:
        arr = arr[..., :3]
    scaled = arr.astype(np.float64) / 255.0 if arr.dtype == np.uint8 else arr.astype(np.float64)
    lin = _ensure_linear(scaled, color_space=color_space)
    return np.asarray(np.clip(lin, 0.0, 1.0), dtype=np.float32)


def _d65_skin_white_balance(image_linear: np.ndarray, skin_mask: np.ndarray) -> np.ndarray:
    """Mild neutral D65 white-balance preserving true Fitzpatrick skin melanin hue."""
    img = np.asarray(image_linear, dtype=np.float64)
    m = np.asarray(skin_mask, dtype=np.float64) > 0.5
    if not np.any(m):
        return img.astype(np.float32)
    # Only gently neutralize extreme color-cast illuminants (keep gains within [0.85, 1.18]).
    bg_bright = (~m) & (np.mean(img, axis=-1) > 0.55)
    if np.sum(bg_bright) >= 32:
        ref = np.mean(img[bg_bright], axis=0)
        mean_ref = float(np.mean(ref))
        if mean_ref > 1e-4:
            gains = np.clip(mean_ref / np.maximum(ref, 1e-4), 0.85, 1.18)
            img = np.clip(img * gains[None, None, :], 0.0, 1.0)
    return img.astype(np.float32)


def _cpu_heuristic_face_parse(
    image_linear: np.ndarray,
    *,
    min_face_size_px: int = 64,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Deterministic zero-GPU skin/occluder segmentation & 68-landmark locator."""
    img = np.asarray(image_linear, dtype=np.float64)
    h, w = img.shape[:2]
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b

    # Broad Fitzpatrick I-VI linear skin chromaticity heuristic (excludes dark bg, green/blue cloth, pure black glasses).
    is_fg = lum > 0.035
    warm_skin = (r >= g * 0.92) & (r >= b * 1.02) & (g >= b * 0.82) & (lum <= 0.92)
    skin_cand = is_fg & warm_skin

    # Dark occluders (e.g. black eyeglasses frames, dark hair bangs, dark sunglasses) inside fg bbox.
    if np.sum(skin_cand) < max(64, (min_face_size_px * min_face_size_px) // 8):
        return (
            np.zeros((68, 2), dtype=np.float32),
            np.zeros((h, w), dtype=np.uint8),
            (0.0, 0.0, 0.0),
        )

    ys, xs = np.nonzero(skin_cand)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    box_h = y1 - y0 + 1
    box_w = x1 - x0 + 1

    parsing = np.zeros((h, w), dtype=np.uint8)
    parsing[skin_cand] = 1  # skin

    # Classify interior non-skin occluders inside the face bounding box.
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    in_face_box = (yy >= y0) & (yy <= y1) & (xx >= x0) & (xx <= x1)
    # Upper forehead/scalp dark regions -> hair (17); mid-upper dark bars -> eye_g (6)
    eye_band = (yy >= y0 + int(0.24 * box_h)) & (yy <= y0 + int(0.50 * box_h))
    hair_band = yy <= y0 + int(0.24 * box_h)
    dark_non_skin = in_face_box & (~skin_cand) & (lum < 0.08)
    bright_glare_glasses = in_face_box & eye_band & (lum > 0.92)
    parsing[dark_non_skin & hair_band] = 17  # hair
    parsing[(dark_non_skin & eye_band) | bright_glare_glasses] = 6  # eye_g (glasses)
    # Saturated non-skin regions inside box -> cloth/occluder (16)
    sat_occluder = in_face_box & (~skin_cand) & is_fg & (parsing == 0)
    parsing[sat_occluder] = 16  # cloth/hand/occluder

    # Mark approximate anatomical sub-classes (eyes 4/5, nose 10, lips 12/13) inside skin_cand.
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    nx = (xx - cx) / max(0.5 * box_w, 1.0)
    ny = (yy - cy) / max(0.5 * box_h, 1.0)

    l_eye_m = skin_cand & (((nx + 0.34) / 0.14) ** 2 + ((ny + 0.18) / 0.08) ** 2 <= 1.0)
    r_eye_m = skin_cand & (((nx - 0.34) / 0.14) ** 2 + ((ny + 0.18) / 0.08) ** 2 <= 1.0)
    nose_m = skin_cand & ((nx / 0.14) ** 2 + ((ny - 0.03) / 0.20) ** 2 <= 1.0)
    u_lip_m = skin_cand & ((nx / 0.24) ** 2 + ((ny - 0.36) / 0.05) ** 2 <= 1.0)
    l_lip_m = skin_cand & ((nx / 0.22) ** 2 + ((ny - 0.43) / 0.05) ** 2 <= 1.0)
    parsing[nose_m] = 10
    parsing[u_lip_m] = 12
    parsing[l_lip_m] = 13
    parsing[l_eye_m] = 4
    parsing[r_eye_m] = 5

    # Estimate coarse yaw from horizontal skin centroid asymmetry vs bounding box center.
    mean_x = float(np.mean(xs))
    yaw_est = float(np.clip(((mean_x - cx) / max(0.5 * box_w, 1.0)) * 70.0, -75.0, 75.0))
    mean_y = float(np.mean(ys))
    pitch_est = float(np.clip(((cy - mean_y) / max(0.5 * box_h, 1.0)) * 45.0, -35.0, 35.0))

    # Synthesize canonical 68 landmarks inside the detected face bounding box.
    lmk = _synthetic_68_landmarks_in_box(x0, y0, box_w, box_h, yaw_deg=yaw_est)
    return lmk, parsing, (yaw_est, pitch_est, 0.0)


def _synthetic_68_landmarks_in_box(
    x0: float,
    y0: float,
    bw: float,
    bh: float,
    *,
    yaw_deg: float = 0.0,
) -> np.ndarray:
    """Place 68 standard facial landmarks inside ``(x0, y0, bw, bh)`` with yaw foreshortening."""
    cx = x0 + 0.5 * bw
    cy = y0 + 0.5 * bh
    rx = 0.45 * bw
    ry = 0.46 * bh
    yaw_shift = 0.25 * float(np.sin(np.deg2rad(yaw_deg))) * rx

    pts: list[tuple[float, float]] = []
    # 0..16 jaw
    for k in range(17):
        t = (k - 8) / 8.0
        pts.append((cx + t * rx, cy + ry * (0.95 - 0.85 * t * t)))
    # 17..21 left brow
    for k in range(5):
        t = k / 4.0
        pts.append(
            (cx + yaw_shift + (-0.56 + 0.36 * t) * rx, cy - (0.34 + 0.05 * np.sin(np.pi * t)) * ry)
        )
    # 22..26 right brow
    for k in range(5):
        t = k / 4.0
        pts.append(
            (cx + yaw_shift + (0.20 + 0.36 * t) * rx, cy - (0.34 + 0.05 * np.sin(np.pi * t)) * ry)
        )
    # 27..30 nose bridge
    for k in range(4):
        pts.append((cx + yaw_shift, cy + (-0.24 + 0.11 * k) * ry))
    # 31..35 nose base
    for k in range(5):
        pts.append((cx + yaw_shift + (-0.16 + 0.08 * k) * rx, cy + 0.14 * ry))
    # 36..41 left eye
    for a in np.linspace(np.pi, -np.pi, 6, endpoint=False):
        pts.append(
            (cx + yaw_shift + (-0.36 + 0.12 * np.cos(a)) * rx, cy + (-0.18 + 0.05 * np.sin(a)) * ry)
        )
    # 42..47 right eye
    for a in np.linspace(np.pi, -np.pi, 6, endpoint=False):
        pts.append(
            (cx + yaw_shift + (0.36 + 0.12 * np.cos(a)) * rx, cy + (-0.18 + 0.05 * np.sin(a)) * ry)
        )
    # 48..59 outer lip
    for a in np.linspace(np.pi, -np.pi, 12, endpoint=False):
        pts.append((cx + yaw_shift + 0.25 * np.cos(a) * rx, cy + (0.39 + 0.08 * np.sin(a)) * ry))
    # 60..67 inner lip
    for a in np.linspace(np.pi, -np.pi, 8, endpoint=False):
        pts.append((cx + yaw_shift + 0.17 * np.cos(a) * rx, cy + (0.39 + 0.04 * np.sin(a)) * ry))

    return np.asarray(pts, dtype=np.float32)


class CpuHeuristicFaceParser:
    """Zero-GPU deterministic face detector, landmark locator, and 19-class parser."""

    def __init__(self, *, min_face_size_px: int = 64) -> None:
        self._min_face_size_px = min_face_size_px

    def detect_and_parse(
        self,
        image_linear: np.ndarray,
        hint: FrameHint | None = None,
    ) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float], dict[str, float]]:
        lmk, parsing, pose = _cpu_heuristic_face_parse(
            image_linear, min_face_size_px=self._min_face_size_px
        )
        arkit: dict[str, float] = {}
        if hint is not None:
            if hint.landmarks_2d is not None:
                lmk = np.asarray(hint.landmarks_2d, dtype=np.float32)
            if hint.parsing_mask is not None:
                parsing = np.asarray(hint.parsing_mask, dtype=np.uint8)
            yaw = hint.yaw_deg if hint.yaw_deg is not None else pose[0]
            pitch = hint.pitch_deg if hint.pitch_deg is not None else pose[1]
            roll = hint.roll_deg if hint.roll_deg is not None else pose[2]
            pose = (float(yaw), float(pitch), float(roll))
            if hint.arkit_weights is not None:
                arkit = {k: float(v) for k, v in hint.arkit_weights.items()}
        return lmk, parsing, pose, arkit


class ServingFaceParser:
    """GPU face parser delegating to ``dervgen_serving`` (fail-closed ExitCode 30, NEG-FT02)."""

    def __init__(self, *, serving_url: str | None = None, client: Any = None) -> None:
        self._serving_url = serving_url
        self._client = client

    def detect_and_parse(
        self,
        image_linear: np.ndarray,
        hint: FrameHint | None = None,
    ) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float], dict[str, float]]:
        if self._client is None and not self._serving_url:
            raise BackendUnavailableError(
                "GPU face_parsing backend unavailable (no serving_url or client configured).",
                agent_fix_hint=(
                    "Start dervgen_serving on 127.0.0.1:8080 with SegFormer/MediaPipe weights, "
                    "or run with '--recipe cpu_classical' for zero-GPU execution."
                ),
            )
        if self._client is not None:
            resp = self._client.infer(
                "face_parsing",
                inputs={"image": image_linear},
                params={},
            )
            out = getattr(resp, "outputs", resp)
        else:
            import json
            import urllib.error
            import urllib.request

            from synapse.bridge.foundary_client import (
                decode_foundary_ndarray,
                encode_foundary_ndarray,
            )
            from synapse.bridge.http_security import safe_urlopen

            assert self._serving_url is not None
            endpoint = f"{self._serving_url.rstrip('/')}/v1/face_parsing"
            payload = {
                "service": "face_parsing",
                "inputs": {
                    "image": encode_foundary_ndarray(np.asarray(image_linear, dtype=np.float32)),
                },
                "params": {},
            }
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                method="POST",
            )
            try:
                with safe_urlopen(req, timeout=30.0, allow_loopback=True) as http_resp:
                    parsed = json.loads(http_resp.read().decode("utf-8"))
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                raise BackendUnavailableError(
                    f"Remote face_parsing endpoint unreachable: {endpoint} ({exc})",
                    agent_fix_hint="Pass a configured Foundary client or start dervgen_serving locally.",
                ) from exc
            out = parsed.get("outputs", parsed) if isinstance(parsed, dict) else {}
            if isinstance(out, dict):
                if isinstance(out.get("landmarks_2d"), dict):
                    out["landmarks_2d"] = decode_foundary_ndarray(
                        out["landmarks_2d"], dtype=np.float32
                    )
                if isinstance(out.get("parsing_mask"), dict):
                    out["parsing_mask"] = decode_foundary_ndarray(
                        out["parsing_mask"], dtype=np.uint8
                    )

        if not isinstance(out, dict) or "parsing_mask" not in out or "landmarks_2d" not in out:
            raise BackendUnavailableError(
                "Invalid response from face_parsing serving backend.",
                agent_fix_hint="Verify dervgen_serving face_parsing adapter returns landmarks_2d and parsing_mask.",
            )
        pose_raw = out.get("pose_deg", (0.0, 0.0, 0.0))
        pose = (float(pose_raw[0]), float(pose_raw[1]), float(pose_raw[2]))
        arkit = {str(k): float(v) for k, v in dict(out.get("arkit_weights", {})).items()}
        return (
            np.asarray(out["landmarks_2d"], dtype=np.float32),
            np.asarray(out["parsing_mask"], dtype=np.uint8),
            pose,
            arkit,
        )


def _load_frames_from_source(
    source: str | Path | np.ndarray | list[np.ndarray],
    *,
    color_space: str | ColorSpaceDesc | None = None,
) -> tuple[list[np.ndarray], list[FrameHint]]:
    """Load RGB image(s) or video sequence into a list of linear float32 frames & optional hints."""
    if isinstance(source, np.ndarray):
        arr = np.asarray(source)
        if arr.ndim == 3:
            return [_ensure_linear_float32(arr, color_space=color_space)], [FrameHint()]
        if arr.ndim == 4:
            frames = [
                _ensure_linear_float32(arr[i], color_space=color_space) for i in range(arr.shape[0])
            ]
            return frames, [FrameHint() for _ in frames]
        raise ContractValidationError(
            f"Expected 3-D (H,W,3) or 4-D (T,H,W,3) image array, got shape {arr.shape}."
        )

    if isinstance(source, list):
        if not source:
            raise ContractValidationError("Input frame list is empty.")
        frames = [_ensure_linear_float32(f, color_space=color_space) for f in source]
        return frames, [FrameHint() for _ in frames]

    path = Path(source)
    if not path.exists():
        raise AssetNotFoundError(
            f"Facial texture input path does not exist: {path}",
            agent_fix_hint="Provide a valid image (.png/.jpg/.npy), multi-view directory, or video (.mp4/.mov).",
        )

    if path.is_dir():
        img_paths = sorted(
            p
            for p in path.iterdir()
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy"}
        )
        if not img_paths:
            raise AssetNotFoundError(
                f"No supported image files found in directory: {path}",
                agent_fix_hint="Populate the directory with .png/.jpg/.npy portrait views.",
            )
        cameras_meta: list[dict[str, Any]] = []
        cam_json = path / "cameras.json"
        if cam_json.is_file():
            loaded_cam = json.loads(cam_json.read_text(encoding="utf-8"))
            if isinstance(loaded_cam, list):
                cameras_meta = loaded_cam
            elif isinstance(loaded_cam, dict) and isinstance(loaded_cam.get("cameras"), list):
                cameras_meta = loaded_cam["cameras"]

        frames_out: list[np.ndarray] = []
        hints_out: list[FrameHint] = []
        for idx, ip in enumerate(img_paths):
            frames_out.append(_load_single_image_file(ip, color_space=color_space))
            hint = FrameHint()
            if idx < len(cameras_meta):
                cm = cameras_meta[idx]
                if "K" in cm:
                    hint.camera_matrix = np.asarray(cm["K"], dtype=np.float32)
                if "w2c" in cm:
                    hint.extrinsics_w2c = np.asarray(cm["w2c"], dtype=np.float32)
                if "yaw_deg" in cm:
                    hint.yaw_deg = float(cm["yaw_deg"])
                if "pitch_deg" in cm:
                    hint.pitch_deg = float(cm["pitch_deg"])
            hints_out.append(hint)
        return frames_out, hints_out

    suffix = path.suffix.lower()
    if suffix in {".mp4", ".mov", ".mkv", ".avi", ".webm"}:
        from synapse.recon.io import load_video_frames

        raw_seq, _meta = load_video_frames(path)
        video_cs = color_space if color_space is not None else ColorSpaceDesc.srgb()
        frames = [
            _ensure_linear_float32(raw_seq[i], color_space=video_cs)
            for i in range(raw_seq.shape[0])
        ]
        return frames, [FrameHint() for _ in frames]

    if suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
        return _load_frames_from_source(arr, color_space=color_space)

    return [_load_single_image_file(path, color_space=color_space)], [FrameHint()]


def _load_single_image_file(
    path: Path,
    *,
    color_space: str | ColorSpaceDesc | None = None,
) -> np.ndarray:
    """Read a single image file (.npy, .png, .jpg) into linear float32 RGB."""
    if path.suffix.lower() == ".npy":
        return _ensure_linear_float32(np.load(path, allow_pickle=False), color_space=color_space)
    raster_cs = color_space if color_space is not None else ColorSpaceDesc.srgb()
    try:
        from PIL import Image

        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        return _ensure_linear_float32(rgb, color_space=raster_cs)
    except ImportError:
        pass
    try:
        import cv2

        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise AssetNotFoundError(f"Failed to decode image file: {path}")
        rgb_cv = np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
        return _ensure_linear_float32(rgb_cv, color_space=raster_cs)
    except ImportError as exc:
        raise BackendUnavailableError(
            f"Neither Pillow nor OpenCV is installed to read image {path.name}.",
            agent_fix_hint="Install 'synapse[image]' (pillow / opencv-python-headless) or supply .npy input.",
        ) from exc


def build_clean_skin_mask(parsing_mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute clean skin visibility mask excluding glasses/hair/cloth/mouth occluders."""
    pm = np.asarray(parsing_mask, dtype=np.uint8)
    skin = np.isin(pm, list(SKIN_PARSING_IDS))
    occl = np.isin(pm, list(OCCLUDER_PARSING_IDS))
    clean = (skin & (~occl)).astype(np.float32)

    fg = pm > 0
    fg_count = int(np.sum(fg))
    vis_ratio = float(np.sum(clean) / max(fg_count, 1)) if fg_count > 0 else 0.0
    return clean, vis_ratio


def _compute_expression_magnitude(arkit_weights: dict[str, float]) -> float:
    """Summarize expression intensity from ARKit weights (0 = neutral, >=0.35 = expressive)."""
    if not arkit_weights:
        return 0.0
    vals = [abs(float(v)) for v in arkit_weights.values()]
    return float(max(vals)) if vals else 0.0


def _pose_bin_index(yaw_deg: float, pitch_deg: float) -> tuple[int, int]:
    """Discretize head orientation into a 5 (Yaw) x 3 (Pitch) pose coverage grid."""
    yaw_edges = (-45.0, -15.0, 15.0, 45.0)
    pitch_edges = (-12.0, 12.0)
    yb = int(np.digitize(yaw_deg, yaw_edges))
    pb = int(np.digitize(pitch_deg, pitch_edges))
    return yb, pb


def ingest_facial_inputs(
    source: str | Path | np.ndarray | list[np.ndarray],
    config: FaceTexConfig,
    *,
    frame_hints: list[FrameHint] | None = None,
    parser: FaceDetectorParser | None = None,
    serving_client: Any = None,
    color_space: str | ColorSpaceDesc | None = None,
) -> FaceIngestBundle:
    """Execute Stage 1 facial ingestion, parsing, identity filtering & dual-bank selection."""
    config.validate_commercial_policy()
    effective_cs: str | ColorSpaceDesc | None = color_space
    if effective_cs is None:
        if isinstance(source, (np.ndarray, list)):
            effective_cs = config.input_color_space
        else:
            src_path = Path(source)
            if src_path.suffix.lower() == ".npy" or (
                src_path.is_dir() and any(p.suffix.lower() == ".npy" for p in src_path.iterdir())
            ):
                effective_cs = config.input_color_space
    frames, auto_hints = _load_frames_from_source(source, color_space=effective_cs)
    hints = frame_hints if frame_hints is not None else auto_hints
    if len(hints) < len(frames):
        hints = [*hints, *[FrameHint() for _ in range(len(frames) - len(hints))]]

    if parser is None:
        recipe_spec = FACE_TEX_RECIPE_SPECS[config.recipe]
        if recipe_spec.parser_kind == "cpu":
            parser = CpuHeuristicFaceParser(min_face_size_px=config.min_face_size_px)
        else:
            parser = ServingFaceParser(serving_url=config.serving_url, client=serving_client)

    candidates: list[FaceKeyframe] = []
    rejected: dict[int, str] = {}
    warnings: list[str] = []

    for idx, img in enumerate(frames):
        hint = hints[idx]
        lmk, pm, (yaw, pitch, roll), arkit = parser.detect_and_parse(img, hint=hint)
        clean_skin, vis_ratio = build_clean_skin_mask(pm)

        # Face presence & minimum size gate (NEG-FT05)
        ys, xs = np.nonzero(clean_skin > 0.5)
        if ys.size == 0:
            rejected[idx] = "no_face_detected"
            continue
        face_h = int(ys.max() - ys.min() + 1)
        face_w = int(xs.max() - xs.min() + 1)
        if min(face_h, face_w) < config.min_face_size_px:
            rejected[idx] = f"face_too_small ({face_w}x{face_h} < {config.min_face_size_px})"
            continue

        # Reject heavily occluded frames (e.g. >75% of face bbox covered by occluders)
        if vis_ratio < 0.25:
            rejected[idx] = f"heavy_occlusion (vis_ratio={vis_ratio:.2f})"
            continue

        balanced = _d65_skin_white_balance(img, clean_skin)
        sharp = compute_laplacian_sharpness(balanced, clean_skin)
        expr_mag = _compute_expression_magnitude(arkit)

        emb = (
            np.asarray(hint.identity_embedding, dtype=np.float32)
            if hint.identity_embedding is not None
            else None
        )
        candidates.append(
            FaceKeyframe(
                frame_index=idx,
                image_linear=balanced,
                landmarks_2d=lmk,
                parsing_mask=pm,
                clean_skin_mask=clean_skin,
                yaw_deg=yaw,
                pitch_deg=pitch,
                roll_deg=roll,
                sharpness_score=sharp,
                visibility_score=vis_ratio,
                expression_magnitude=expr_mag,
                bank="neutral",
                arkit_weights=arkit,
                identity_embedding=emb,
                camera_matrix=hint.camera_matrix,
                extrinsics_w2c=hint.extrinsics_w2c,
            )
        )

    if not candidates:
        raise ContractValidationError(
            f"No valid face detected across {len(frames)} input frame(s): {rejected}",
            agent_fix_hint=(
                "Ensure input contains a clearly visible human face (>= 64x64 px) "
                "without complete occlusion."
            ),
        )

    # Identity consistency filtering across multi-view/video frames (NEG-FT05)
    if len(candidates) > 1:
        # Pick sharpest near-frontal frame as reference anchor.
        ref_kf = max(
            candidates,
            key=lambda k: (
                k.visibility_score * (1.0 / (1.0 + abs(k.yaw_deg) / 30.0)),
                k.sharpness_score,
            ),
        )
        filtered: list[FaceKeyframe] = []
        for kf in candidates:
            if kf.frame_index == ref_kf.frame_index:
                filtered.append(kf)
                continue
            if kf.identity_embedding is not None and ref_kf.identity_embedding is not None:
                sim, _ = compute_identity_similarity(
                    kf.identity_embedding, ref_kf.identity_embedding
                )
            else:
                # Only compare images when poses are close (large yaw naturally alters 2D layout).
                if abs(kf.yaw_deg - ref_kf.yaw_deg) > 25.0:
                    filtered.append(kf)
                    continue
                sim, _ = compute_identity_similarity(
                    kf.image_linear,
                    ref_kf.image_linear,
                    mask=kf.clean_skin_mask * ref_kf.clean_skin_mask,
                )
            if sim < config.identity_min_cosine:
                rejected[kf.frame_index] = (
                    f"identity_mismatch (cos={sim:.3f} < {config.identity_min_cosine:.2f})"
                )
                warnings.append(
                    f"Frame {kf.frame_index} rejected due to identity mismatch ({sim:.3f})."
                )
            else:
                filtered.append(kf)
        candidates = filtered

    # Split into Neutral Bank & Expression Bank
    expr_threshold = 0.35
    neutral_pool = [k for k in candidates if k.expression_magnitude < expr_threshold]
    expr_pool = [k for k in candidates if k.expression_magnitude >= expr_threshold]
    if not neutral_pool:
        # Fallback: pick the least expressive frames as neutral anchor
        sorted_by_expr = sorted(candidates, key=lambda k: k.expression_magnitude)
        neutral_pool = sorted_by_expr[: max(1, len(sorted_by_expr) // 2)]
        expr_pool = sorted_by_expr[len(neutral_pool) :]

    # Select Neutral Bank via Yaw x Pitch pose binning (prefer highest sharpness * visibility per bin)
    if config.modality == "video" and len(neutral_pool) > config.max_neutral_keyframes:
        bins: dict[tuple[int, int], list[FaceKeyframe]] = {}
        for kf in neutral_pool:
            b = _pose_bin_index(kf.yaw_deg, kf.pitch_deg)
            bins.setdefault(b, []).append(kf)

        selected_neutral: list[FaceKeyframe] = []
        # Round-robin best frame from each pose bin to maximize multi-angle UV coverage.
        sorted_bins = {
            b: sorted(
                lst,
                key=lambda k: (
                    k.sharpness_score * k.visibility_score * (1.0 - 0.5 * k.expression_magnitude)
                ),
                reverse=True,
            )
            for b, lst in bins.items()
        }
        while len(selected_neutral) < config.max_neutral_keyframes:
            added_any = False
            for b in sorted(sorted_bins):
                if sorted_bins[b] and len(selected_neutral) < config.max_neutral_keyframes:
                    kf = sorted_bins[b].pop(0)
                    kf.bank = "neutral"
                    selected_neutral.append(kf)
                    added_any = True
            if not added_any:
                break
        neutral_bank = sorted(selected_neutral, key=lambda k: k.frame_index)
    else:
        ranked_neu = sorted(
            neutral_pool,
            key=lambda k: k.sharpness_score * k.visibility_score,
            reverse=True,
        )[: config.max_neutral_keyframes]
        for kf in ranked_neu:
            kf.bank = "neutral"
        neutral_bank = sorted(ranked_neu, key=lambda k: k.frame_index)

    # Select Expression Bank (highest expression magnitude * sharpness)
    if config.extract_wrinkles and config.max_expr_keyframes > 0:
        ranked_expr = sorted(
            expr_pool,
            key=lambda k: (
                k.expression_magnitude * (0.2 + k.sharpness_score * 100.0) * k.visibility_score
            ),
            reverse=True,
        )[: config.max_expr_keyframes]
        for kf in ranked_expr:
            kf.bank = "expression"
        expression_bank = sorted(ranked_expr, key=lambda k: k.frame_index)
    else:
        expression_bank = []

    return FaceIngestBundle(
        neutral_bank=neutral_bank,
        expression_bank=expression_bank,
        total_input_frames=len(frames),
        rejected_frames=len(rejected),
        rejected_reasons=rejected,
        warnings=warnings,
    )
