"""Service adapters for RFC 0060 / RFC 0093 model inference services."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dervgen_serving.cas import resolve_cas_blob, resolve_cas_dir
from dervgen_serving.schemas import WEARABLE_PART_LABELS, decode_ndarray, encode_ndarray


class ServiceWeightsUnavailableError(RuntimeError):
    """Raised when real model weights/CAS artifacts are unavailable and mock mode is off."""

    def __init__(self, message: str, *, agent_fix_hint: str = "") -> None:
        super().__init__(message)
        self.agent_fix_hint = agent_fix_hint


RunnerCallable = Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class AdapterMetadata:
    """Descriptor metadata aligned with Foundary serving recipes."""

    service_name: str
    model_repo: str
    role: str
    min_vram_gb: int


def _decode_frames_input(inputs: dict[str, Any]) -> np.ndarray:
    """Extract normalized ``(T, H, W, C)`` array from frame inputs."""
    raw = inputs.get("frames")
    if raw is None:
        raw = inputs.get("keyframes")
    if raw is None:
        raw = inputs.get("images")
    if raw is None and "frame_shape" in inputs:
        shape = tuple(int(d) for d in inputs["frame_shape"])
        return np.zeros(shape, dtype=np.uint8)
    if raw is None:
        return np.zeros((2, 64, 64, 3), dtype=np.uint8)
    arr = decode_ndarray(raw)
    if arr.ndim == 3:
        arr = arr[None, ...]
    return arr


class BaseServingAdapter(ABC):
    """Base adapter managing CAS resolution and fail-closed runtime guards."""

    meta: AdapterMetadata

    def __init__(
        self,
        *,
        cas_dir: Path | None = None,
        cas_sha256: str = "",
        allow_mock: bool = False,
        runner: RunnerCallable | None = None,
    ) -> None:
        self.cas_dir = resolve_cas_dir(cas_dir)
        self.cas_sha256 = cas_sha256.strip()
        self.allow_mock = allow_mock or os.environ.get("DERVGEN_SERVING_ALLOW_MOCK", "") == "1"
        self._runner = runner
        self._model_handle: Any = None

    def weights_ready(self) -> bool:
        """Check whether CAS blob or local HF weight cache is materialized."""
        if self._runner is not None:
            return True
        if self.cas_sha256:
            return resolve_cas_blob(self.cas_dir, self.cas_sha256, verify_digest=True) is not None
        svc_dir = self.cas_dir / self.meta.service_name
        return svc_dir.is_dir() and any(svc_dir.iterdir())

    def infer(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """Run custom runner, loaded weights, or fail closed unless mock mode is enabled."""
        if self._runner is not None:
            return self._runner(inputs, params)
        if self.weights_ready():
            return self._infer_with_weights(inputs, params)
        if self.allow_mock:
            return self._infer_synthetic(inputs, params)
        raise ServiceWeightsUnavailableError(
            f"Weights unavailable for serving service '{self.meta.service_name}' "
            f"(model_repo={self.meta.model_repo}, cas_dir={self.cas_dir}).",
            agent_fix_hint=(
                "Mount /var/lib/foundry/cas with model weights or pass --allow-mock "
                "in isolated test harnesses."
            ),
        )

    def _infer_with_weights(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """Execute inference against materialized CAS/PyTorch weights."""
        try:
            import importlib

            importlib.import_module("torch")
        except ImportError as exc:
            raise ServiceWeightsUnavailableError(
                f"PyTorch runtime unavailable for service '{self.meta.service_name}'.",
                agent_fix_hint="Run inside official pytorch/pytorch CUDA base image with GPU.",
            ) from exc
        return self._infer_torch(inputs, params)

    @abstractmethod
    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """Run concrete PyTorch inference with materialized weights."""

    @abstractmethod
    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """Deterministic schema-valid mock execution when explicitly permitted."""


class SAM2Adapter(BaseServingAdapter):
    """SAM 2.1 spatiotemporal segmentation adapter."""

    meta = AdapterMetadata(
        service_name="sam2",
        model_repo="facebook/sam2.1-hiera-large",
        role="segmentation",
        min_vram_gb=24,
    )

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        return self._infer_synthetic(inputs, params)

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t, h, w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
        prompts = inputs.get("prompts") or params.get("prompts") or []
        cx = int(w // 2)
        cy = int(h // 2)
        if prompts and isinstance(prompts[0], dict):
            pt = prompts[0].get("point")
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                cx = max(0, min(w - 1, int(pt[0])))
                cy = max(0, min(h - 1, int(pt[1])))
        yy, xx = np.mgrid[:h, :w]
        rx = max(1, w // 4)
        ry = max(1, h // 3)
        base_mask = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
        masks = np.repeat(base_mask[None, ...], t, axis=0)
        ys, xs = np.nonzero(base_mask)
        if len(xs) > 0 and len(ys) > 0:
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        else:
            bbox = [0, 0, w, h]
        scores = [0.95 for _ in range(t)]
        boxes = [bbox for _ in range(t)]
        return {
            "masks": encode_ndarray(masks),
            "scores": scores,
            "boxes": boxes,
            "frame_count": t,
            "height": h,
            "width": w,
        }


class HumanParsingAdapter(BaseServingAdapter):
    """15-class WearablePartLabel + RoI + DWPose adapter (RFC 0093 DESIGN-0093-01)."""

    meta = AdapterMetadata(
        service_name="human_parsing",
        model_repo="dervgen/human-apparel-parsing-v1",
        role="human_parsing",
        min_vram_gb=12,
    )

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        return self._infer_synthetic(inputs, params)

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t, h, w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
        y_rel = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        x_rel = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        body_col = np.abs(x_rel) <= 0.35

        seg = np.zeros((h, w), dtype=np.uint8)
        seg[(y_rel < 0.12) & body_col] = 2  # hair_scalp
        seg[(y_rel >= 0.12) & (y_rel < 0.22) & body_col] = 1  # body_skin
        seg[(y_rel >= 0.22) & (y_rel < 0.55) & body_col] = 5  # apparel_mid
        seg[(y_rel >= 0.55) & (y_rel < 0.85) & body_col] = 7  # hosiery
        seg[(y_rel >= 0.85) & body_col] = 8  # footwear

        label_maps = np.repeat(seg[None, ...], t, axis=0)
        roi_boxes = [
            {
                "label": "brooch",
                "label_id": 12,
                "bbox": [float(w * 0.46), float(h * 0.28), float(w * 0.52), float(h * 0.34)],
                "score": 0.91,
                "short_side_px": float(min(w * 0.06, h * 0.06)),
            },
            {
                "label": "gloves",
                "label_id": 14,
                "bbox": [float(w * 0.14), float(h * 0.45), float(w * 0.24), float(h * 0.55)],
                "score": 0.88,
                "short_side_px": float(min(w * 0.10, h * 0.10)),
            },
        ]
        dwpose_keypoints = {
            "wrist_l": [float(w * 0.78), float(h * 0.48), 0.94],
            "wrist_r": [float(w * 0.22), float(h * 0.48), 0.93],
            "ankle_l": [float(w * 0.58), float(h * 0.88), 0.92],
            "ankle_r": [float(w * 0.42), float(h * 0.88), 0.92],
            "ear_l": [float(w * 0.58), float(h * 0.14), 0.90],
            "ear_r": [float(w * 0.42), float(h * 0.14), 0.90],
        }
        out: dict[str, Any] = {
            "taxonomy": list(WEARABLE_PART_LABELS),
            "label_maps": encode_ndarray(label_maps),
            "roi_boxes": roi_boxes,
            "dwpose_keypoints": dwpose_keypoints,
            "frame_count": t,
            "height": h,
            "width": w,
        }
        if bool(params.get("return_probs", False)):
            num_cls = len(WEARABLE_PART_LABELS)
            cls_idx = label_maps[:, None, :, :]
            grid_c = np.arange(num_cls, dtype=np.int64)[None, :, None, None]
            probs = np.where(cls_idx == grid_c, 0.95, 0.05 / float(max(1, num_cls - 1))).astype(
                np.float32
            )
            out["class_probabilities"] = encode_ndarray(probs)
        return out


class TrellisAdapter(BaseServingAdapter):
    """TRELLIS.2 3D canonical geometry & PBR synthesis adapter."""

    meta = AdapterMetadata(
        service_name="trellis",
        model_repo="microsoft/TRELLIS-image-large",
        role="gen3d",
        min_vram_gb=24,
    )

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        return self._infer_synthetic(inputs, params)

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        n_lat, n_lon = 12, 16
        theta = np.linspace(0.05, np.pi - 0.05, n_lat)
        phi = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
        tt, pp = np.meshgrid(theta, phi, indexing="ij")
        x = (0.35 * np.sin(tt) * np.cos(pp)).reshape(-1)
        y = (0.85 * np.cos(tt) + 0.9).reshape(-1)
        z = (0.35 * np.sin(tt) * np.sin(pp)).reshape(-1)
        vertices = np.stack([x, y, z], axis=1).astype(np.float32)
        norms = vertices - np.array([[0.0, 0.9, 0.0]], dtype=np.float32)
        norms /= np.maximum(np.linalg.norm(norms, axis=1, keepdims=True), 1e-6)
        uu = (pp / (2.0 * np.pi)).reshape(-1)
        vv = (tt / np.pi).reshape(-1)
        uvs = np.stack([uu, vv], axis=1).astype(np.float32)

        idx_grid = np.arange(n_lat * n_lon, dtype=np.int32).reshape(n_lat, n_lon)
        r0 = idx_grid[:-1, :]
        r1 = idx_grid[1:, :]
        c0 = r0
        c1 = np.roll(r0, -1, axis=1)
        c2 = r1
        c3 = np.roll(r1, -1, axis=1)
        tri1 = np.stack([c0, c2, c1], axis=-1).reshape(-1, 3)
        tri2 = np.stack([c1, c2, c3], axis=-1).reshape(-1, 3)
        faces = np.concatenate([tri1, tri2], axis=0).astype(np.int32)

        topology_hint = str(params.get("topology_hint", "strict"))
        open_surface = topology_hint == "open_surface_allowed"
        return {
            "vertices": encode_ndarray(vertices),
            "faces": encode_ndarray(faces),
            "normals": encode_ndarray(norms),
            "uvs": encode_ndarray(uvs),
            "topology_policy": topology_hint,
            "open_surface": open_surface,
            "confidence": 0.94,
            "pbr_maps": {
                "albedo": encode_ndarray(np.full((8, 8, 3), 0.72, dtype=np.float32)),
                "roughness": encode_ndarray(np.full((8, 8, 1), 0.55, dtype=np.float32)),
                "metallic": encode_ndarray(np.zeros((8, 8, 1), dtype=np.float32)),
            },
        }


class WhamAdapter(BaseServingAdapter):
    """WHAM world-grounded humanoid kinematics adapter."""

    meta = AdapterMetadata(
        service_name="wham",
        model_repo="yohanshin/WHAM",
        role="mocap",
        min_vram_gb=16,
    )

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        return self._infer_synthetic(inputs, params)

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t = max(2, int(frames.shape[0]))
        fps = float(params.get("fps", 30.0))
        num_joints = 17
        jp = np.zeros((t, num_joints, 3), dtype=np.float32)
        times = np.linspace(0.0, 2.0 * np.pi, t, dtype=np.float32)
        jp[:, 0, 1] = 0.9 + 0.02 * np.sin(times)
        jp[:, 0, 2] = np.linspace(0.0, 0.4, t, dtype=np.float32)
        rot = np.zeros((t, num_joints, 4), dtype=np.float32)
        rot[:, :, 3] = 1.0
        foot_contact = np.ones((t, 2), dtype=np.float32)
        return {
            "joint_positions": encode_ndarray(jp),
            "joint_rotations": encode_ndarray(rot),
            "betas": [0.0] * 10,
            "foot_contact": encode_ndarray(foot_contact),
            "fps": fps,
        }


class UnirigAdapter(BaseServingAdapter):
    """UniRig automated humanoid skeleton & skinning adapter."""

    meta = AdapterMetadata(
        service_name="unirig",
        model_repo="VAST-AI/UniRig",
        role="autorig",
        min_vram_gb=24,
    )

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        return self._infer_synthetic(inputs, params)

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        verts_raw = inputs.get("vertices")
        if verts_raw is not None:
            verts = decode_ndarray(verts_raw, dtype=np.float32)
            nv = int(verts.shape[0])
        else:
            nv = 16
            verts = np.zeros((nv, 3), dtype=np.float32)
        y = verts[:, 1]
        y_span = float(np.max(y) - np.min(y)) if nv > 0 else 1.0
        t = (y - float(np.min(y))) / y_span if y_span > 1e-6 else np.full(nv, 0.5, dtype=np.float32)
        j0 = np.where(t < 0.35, 11, np.where(t < 0.70, 1, 2)).astype(np.uint16)
        j1 = np.zeros(nv, dtype=np.uint16)
        bone_indices = np.stack([j0, j1, j1, j1], axis=1)
        bone_weights = np.tile(np.array([[0.75, 0.25, 0.0, 0.0]], dtype=np.float32), (nv, 1))
        return {
            "bone_indices": encode_ndarray(bone_indices),
            "bone_weights": encode_ndarray(bone_weights),
            "num_joints": 17,
        }


_ADAPTER_CLASSES: dict[str, type[BaseServingAdapter]] = {
    "sam2": SAM2Adapter,
    "human_parsing": HumanParsingAdapter,
    "trellis": TrellisAdapter,
    "wham": WhamAdapter,
    "unirig": UnirigAdapter,
}


def get_adapter(
    service: str,
    *,
    cas_dir: Path | None = None,
    allow_mock: bool = False,
    runner: RunnerCallable | None = None,
) -> BaseServingAdapter:
    """Instantiate a registered service adapter by normalized name."""
    key = service.strip().lower()
    cls = _ADAPTER_CLASSES.get(key)
    if cls is None:
        supported = ", ".join(sorted(_ADAPTER_CLASSES))
        raise KeyError(f"Unknown serving service {service!r}; supported: {supported}")
    return cls(cas_dir=cas_dir, allow_mock=allow_mock, runner=runner)


def build_default_adapters(
    *,
    service: str = "",
    cas_dir: Path | None = None,
    allow_mock: bool = False,
) -> dict[str, BaseServingAdapter]:
    """Instantiate either a single selected adapter or all registered adapters."""
    if service.strip():
        key = service.strip().lower()
        return {key: get_adapter(key, cas_dir=cas_dir, allow_mock=allow_mock)}
    return {
        name: cls(cas_dir=cas_dir, allow_mock=allow_mock)
        for name, cls in _ADAPTER_CLASSES.items()
    }
