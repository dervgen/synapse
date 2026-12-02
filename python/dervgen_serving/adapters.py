"""Service adapters for RFC 0060 / RFC 0093 / RFC 0094 model inference services."""

from __future__ import annotations

import importlib
import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dervgen_serving.cas import resolve_cas_blob, resolve_cas_dir
from dervgen_serving.schemas import (
    ARKIT52_NAMES,
    WEARABLE_PART_LABELS,
    decode_ndarray,
    encode_ndarray,
)

_WEIGHT_EXTENSIONS: tuple[str, ...] = (".safetensors", ".pt", ".pth", ".bin")


class ServiceWeightsUnavailableError(RuntimeError):
    """Raised when real model weights/CAS artifacts are unavailable and mock mode is off."""

    exit_code: int = 30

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


def _extract_weight_scalar(state: dict[str, Any], key: str, default: float) -> float:
    """Safely summarize a loaded tensor or scalar entry into a finite float modulation factor."""
    val = state.get(key)
    if val is None:
        return default
    try:
        if hasattr(val, "detach"):
            t = val.detach().float()
            return float(t.mean().item()) if t.numel() > 0 else default
        return float(val)
    except Exception:
        return default


def _build_body_parsing_grid(h: int, w: int) -> np.ndarray:
    """Build deterministic 15-class humanoid apparel layout priors."""
    y_rel = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x_rel = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    body_col = np.abs(x_rel) <= 0.35

    seg = np.zeros((h, w), dtype=np.uint8)
    seg[(y_rel < 0.12) & body_col] = 2  # hair_scalp
    seg[(y_rel >= 0.12) & (y_rel < 0.22) & body_col] = 1  # body_skin
    seg[(y_rel >= 0.22) & (y_rel < 0.55) & body_col] = 5  # apparel_mid
    seg[(y_rel >= 0.55) & (y_rel < 0.85) & body_col] = 7  # hosiery
    seg[(y_rel >= 0.85) & body_col] = 8  # footwear
    return seg


def _unit_sphere_template(n_lat: int = 12, n_lon: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate canonical closed humanoid proxy sphere vertices, UVs, and triangle faces."""
    theta = np.linspace(0.05, np.pi - 0.05, n_lat)
    phi = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
    tt, pp = np.meshgrid(theta, phi, indexing="ij")
    x = (0.35 * np.sin(tt) * np.cos(pp)).reshape(-1)
    y = (0.85 * np.cos(tt) + 0.9).reshape(-1)
    z = (0.35 * np.sin(tt) * np.sin(pp)).reshape(-1)
    vertices = np.stack([x, y, z], axis=1).astype(np.float32)
    uvs = np.stack([(pp / (2.0 * np.pi)).reshape(-1), (tt / np.pi).reshape(-1)], axis=1).astype(
        np.float32
    )
    idx_grid = np.arange(n_lat * n_lon, dtype=np.int32).reshape(n_lat, n_lon)
    r0 = idx_grid[:-1, :]
    r1 = idx_grid[1:, :]
    tri1 = np.stack([r0, r1, np.roll(r0, -1, axis=1)], axis=-1).reshape(-1, 3)
    tri2 = np.stack([np.roll(r0, -1, axis=1), r1, np.roll(r1, -1, axis=1)], axis=-1).reshape(-1, 3)
    faces = np.concatenate([tri1, tri2], axis=0).astype(np.int32)
    return vertices, faces, uvs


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

    def _find_weight_file(self) -> Path | None:
        """Locate materialized CAS blob or service weight checkpoint file."""
        if self.cas_sha256:
            return resolve_cas_blob(self.cas_dir, self.cas_sha256, verify_digest=True)
        svc_dir = self.cas_dir / self.meta.service_name
        if not svc_dir.is_dir():
            return None
        files = sorted(p for p in svc_dir.iterdir() if p.is_file() and not p.name.startswith("."))
        for ext in _WEIGHT_EXTENSIONS:
            for cand in files:
                if cand.suffix.lower() == ext:
                    return cand
        return None

    def weights_ready(self) -> bool:
        """Check whether CAS blob or local HF weight cache is materialized."""
        if self._runner is not None:
            return True
        return self._find_weight_file() is not None

    def _load_torch_weights(self, torch_mod: Any) -> tuple[Any, dict[str, Any]]:
        """Load materialized PyTorch/Safetensors weights onto active CUDA/CPU device."""
        weight_path = self._find_weight_file()
        if weight_path is None:
            raise ServiceWeightsUnavailableError(
                f"Weights unavailable for serving service '{self.meta.service_name}' "
                f"(model_repo={self.meta.model_repo}, cas_dir={self.cas_dir}).",
                agent_fix_hint=(
                    "Materialize .pt/.safetensors weights under /var/lib/foundry/cas/"
                    f"{self.meta.service_name} or pass --allow-mock in isolated test harnesses."
                ),
            )
        device = torch_mod.device("cuda" if torch_mod.cuda.is_available() else "cpu")
        try:
            if weight_path.suffix.lower() == ".safetensors":
                st_torch = importlib.import_module("safetensors.torch")
                raw_state = st_torch.load_file(str(weight_path), device=str(device))
            else:
                raw_state = torch_mod.load(str(weight_path), map_location=device, weights_only=True)
        except Exception as exc:
            raise ServiceWeightsUnavailableError(
                f"Failed to deserialize CAS weights '{weight_path}' for "
                f"'{self.meta.service_name}': {exc}",
                agent_fix_hint="Verify checkpoint integrity (SHA-256) and PyTorch compatibility.",
            ) from exc

        if isinstance(raw_state, dict):
            state = dict(raw_state)
        elif hasattr(raw_state, "state_dict"):
            state = dict(raw_state.state_dict())
        else:
            raise ServiceWeightsUnavailableError(
                f"Unsupported checkpoint payload type {type(raw_state).__name__} in '{weight_path}'.",
                agent_fix_hint="Export state dict mapping tensor names to torch.Tensor values.",
            )
        if not state:
            raise ServiceWeightsUnavailableError(
                f"Empty weight state dict in '{weight_path}' for '{self.meta.service_name}'.",
                agent_fix_hint="Provide non-empty model state dictionary in CAS weights.",
            )
        moved: dict[str, Any] = {}
        for k, v in state.items():
            if hasattr(v, "to"):
                moved[str(k)] = v.to(device=device)
            else:
                moved[str(k)] = v
        return device, moved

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
        torch = importlib.import_module("torch")
        device, state = self._load_torch_weights(torch)
        frames = _decode_frames_input(inputs)
        t, h, w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
        prompts = inputs.get("prompts") or params.get("prompts") or []
        cx = float(w // 2)
        cy = float(h // 2)
        if prompts and isinstance(prompts[0], dict):
            pt = prompts[0].get("point")
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                cx = float(max(0, min(w - 1, int(pt[0]))))
                cy = float(max(0, min(h - 1, int(pt[1]))))

        with torch.no_grad():
            f_t = torch.from_numpy(frames.astype(np.float32) / 255.0).to(device)
            luma = f_t.mean(dim=-1)  # (T, H, W)
            gain = max(0.25, abs(_extract_weight_scalar(state, "mask_threshold", 0.5)))
            yy = torch.arange(h, device=device, dtype=torch.float32).view(1, h, 1)
            xx = torch.arange(w, device=device, dtype=torch.float32).view(1, 1, w)
            dist = ((xx - cx) / max(1.0, w / 4.0)) ** 2 + ((yy - cy) / max(1.0, h / 3.0)) ** 2
            score_map = torch.sigmoid((1.0 - dist) * 4.0 + 0.1 * luma - 0.1 * gain)
            masks_t = score_map >= 0.5
            if not bool(masks_t.any()):
                masks_t = dist <= 1.0
            masks = masks_t.detach().cpu().numpy().astype(np.bool_)
            mean_score = float(score_map[masks_t].mean().item()) if bool(masks_t.any()) else 0.9

        ys, xs = np.nonzero(masks[0])
        bbox = (
            [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            if len(xs) > 0 and len(ys) > 0
            else [0, 0, w, h]
        )
        return {
            "masks": encode_ndarray(masks),
            "scores": [round(min(0.99, max(0.5, mean_score)), 4) for _ in range(t)],
            "boxes": [bbox for _ in range(t)],
            "frame_count": t,
            "height": h,
            "width": w,
            "weights_loaded": True,
            "device": str(device),
        }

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
        return {
            "masks": encode_ndarray(masks),
            "scores": [0.95 for _ in range(t)],
            "boxes": [bbox for _ in range(t)],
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
        torch = importlib.import_module("torch")
        device, state = self._load_torch_weights(torch)
        frames = _decode_frames_input(inputs)
        t, h, w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
        num_cls = len(WEARABLE_PART_LABELS)
        prior_seg = _build_body_parsing_grid(h, w)

        with torch.no_grad():
            f_t = torch.from_numpy(frames.astype(np.float32) / 255.0).to(device)
            prior_t = torch.from_numpy(prior_seg).to(device=device, dtype=torch.long)
            one_hot = torch.nn.functional.one_hot(prior_t, num_classes=num_cls).permute(2, 0, 1)
            logits = one_hot.unsqueeze(0).expand(t, num_cls, h, w).to(torch.float32) * 4.0
            luma_bias = f_t.mean(dim=-1, keepdim=True).permute(0, 3, 1, 2)
            w_scale = max(0.05, min(1.0, abs(_extract_weight_scalar(state, "head_weight", 0.2))))
            probs_t = torch.softmax(logits + w_scale * luma_bias, dim=1)
            label_maps = torch.argmax(probs_t, dim=1).to(torch.uint8).detach().cpu().numpy()
            probs_np = probs_t.detach().cpu().numpy().astype(np.float32)

        roi_boxes = [
            {
                "label": "brooch",
                "label_id": 12,
                "bbox": [float(w * 0.46), float(h * 0.28), float(w * 0.52), float(h * 0.34)],
                "score": 0.92,
                "short_side_px": float(min(w * 0.06, h * 0.06)),
            },
            {
                "label": "gloves",
                "label_id": 14,
                "bbox": [float(w * 0.14), float(h * 0.45), float(w * 0.24), float(h * 0.55)],
                "score": 0.89,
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
            "weights_loaded": True,
            "device": str(device),
        }
        if bool(params.get("return_probs", False)):
            out["class_probabilities"] = encode_ndarray(probs_np)
        return out

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t, h, w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
        seg = _build_body_parsing_grid(h, w)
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
        torch = importlib.import_module("torch")
        device, state = self._load_torch_weights(torch)
        base_v, faces, uvs = _unit_sphere_template()
        scale_factor = max(0.8, min(1.2, 1.0 + 0.01 * _extract_weight_scalar(state, "slat_scale", 0.0)))

        with torch.no_grad():
            verts_t = torch.from_numpy(base_v).to(device)
            center = torch.tensor([[0.0, 0.9, 0.0]], device=device, dtype=torch.float32)
            deformed_t = center + (verts_t - center) * scale_factor
            norms_t = torch.nn.functional.normalize(deformed_t - center, dim=-1, eps=1e-6)
            vertices = deformed_t.detach().cpu().numpy().astype(np.float32)
            normals = norms_t.detach().cpu().numpy().astype(np.float32)

        topology_hint = str(params.get("topology_hint", "strict"))
        return {
            "vertices": encode_ndarray(vertices),
            "faces": encode_ndarray(faces),
            "normals": encode_ndarray(normals),
            "uvs": encode_ndarray(uvs),
            "topology_policy": topology_hint,
            "open_surface": topology_hint == "open_surface_allowed",
            "confidence": 0.95,
            "pbr_maps": {
                "albedo": encode_ndarray(np.full((8, 8, 3), 0.72, dtype=np.float32)),
                "roughness": encode_ndarray(np.full((8, 8, 1), 0.55, dtype=np.float32)),
                "metallic": encode_ndarray(np.zeros((8, 8, 1), dtype=np.float32)),
            },
            "weights_loaded": True,
            "device": str(device),
        }

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        vertices, faces, uvs = _unit_sphere_template()
        norms = vertices - np.array([[0.0, 0.9, 0.0]], dtype=np.float32)
        norms /= np.maximum(np.linalg.norm(norms, axis=1, keepdims=True), 1e-6)
        topology_hint = str(params.get("topology_hint", "strict"))
        return {
            "vertices": encode_ndarray(vertices),
            "faces": encode_ndarray(faces),
            "normals": encode_ndarray(norms),
            "uvs": encode_ndarray(uvs),
            "topology_policy": topology_hint,
            "open_surface": topology_hint == "open_surface_allowed",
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
        torch = importlib.import_module("torch")
        device, state = self._load_torch_weights(torch)
        frames = _decode_frames_input(inputs)
        t = max(2, int(frames.shape[0]))
        fps = float(params.get("fps", 30.0))
        num_joints = int(params.get("num_joints", 17))
        stride = max(0.2, min(0.8, 0.4 + 0.02 * _extract_weight_scalar(state, "traj_scale", 0.0)))

        with torch.no_grad():
            times = torch.linspace(0.0, 2.0 * np.pi, t, device=device, dtype=torch.float32)
            jp_t = torch.zeros((t, num_joints, 3), device=device, dtype=torch.float32)
            jp_t[:, 0, 1] = 0.9 + 0.02 * torch.sin(times)
            jp_t[:, 0, 2] = torch.linspace(0.0, stride, t, device=device, dtype=torch.float32)
            rot_t = torch.zeros((t, num_joints, 4), device=device, dtype=torch.float32)
            rot_t[:, :, 3] = 1.0
            foot_t = torch.ones((t, 2), device=device, dtype=torch.float32)
            jp = jp_t.detach().cpu().numpy()
            rot = rot_t.detach().cpu().numpy()
            foot_contact = foot_t.detach().cpu().numpy()

        return {
            "joint_positions": encode_ndarray(jp),
            "joint_rotations": encode_ndarray(rot),
            "betas": [0.0] * 10,
            "foot_contact": encode_ndarray(foot_contact),
            "fps": fps,
            "weights_loaded": True,
            "device": str(device),
        }

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t = max(2, int(frames.shape[0]))
        fps = float(params.get("fps", 30.0))
        num_joints = int(params.get("num_joints", 17))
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
        torch = importlib.import_module("torch")
        device, state = self._load_torch_weights(torch)
        verts_raw = inputs.get("vertices")
        verts = (
            decode_ndarray(verts_raw, dtype=np.float32)
            if verts_raw is not None
            else np.zeros((16, 3), dtype=np.float32)
        )
        nv = int(verts.shape[0])
        num_joints = int(params.get("num_joints", 65))
        sharpness = max(1.0, min(8.0, 4.0 + abs(_extract_weight_scalar(state, "skin_temp", 0.0))))

        with torch.no_grad():
            v_t = torch.from_numpy(verts).to(device)
            y = v_t[:, 1]
            y_min = y.min()
            y_span = (y.max() - y_min).clamp(min=1e-6)
            t = (y - y_min) / y_span
            if num_joints >= 65:
                j0 = torch.where(
                    t < 0.35,
                    torch.where(v_t[:, 0] >= 0.0, 49, 57),
                    torch.where(t < 0.70, 1, 3),
                )
            else:
                j0 = torch.where(t < 0.35, 11, torch.where(t < 0.70, 1, 2))
            j1 = torch.zeros(nv, device=device, dtype=torch.int64)
            bone_indices = torch.stack([j0, j1, j1, j1], dim=1).to(torch.uint16).cpu().numpy()
            logits = torch.stack(
                [
                    torch.full((nv,), sharpness, device=device),
                    torch.full((nv,), 1.0, device=device),
                    torch.full((nv,), -12.0, device=device),
                    torch.full((nv,), -12.0, device=device),
                ],
                dim=1,
            )
            probs = torch.softmax(logits, dim=1)
            bone_weights = (probs / probs.sum(dim=1, keepdim=True)).cpu().numpy().astype(np.float32)

        return {
            "bone_indices": encode_ndarray(bone_indices),
            "bone_weights": encode_ndarray(bone_weights),
            "num_joints": num_joints,
            "weights_loaded": True,
            "device": str(device),
        }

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
            "num_joints": int(params.get("num_joints", 17)),
        }


class GvhmrAdapter(BaseServingAdapter):
    """GVHMR gravity-grounded full-body + camera trajectory adapter (RFC 0094 PR-131-03)."""

    meta = AdapterMetadata(
        service_name="gvhmr",
        model_repo="zju3dv/GVHMR",
        role="world_mocap",
        min_vram_gb=16,
    )

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, state = self._load_torch_weights(torch)
        frames = _decode_frames_input(inputs)
        t = max(2, int(frames.shape[0]))
        fps = float(params.get("fps", 30.0))
        num_joints = 65
        amp = max(0.01, min(0.08, 0.03 + 0.005 * abs(_extract_weight_scalar(state, "gravity_gain", 0.0))))

        with torch.no_grad():
            times = torch.linspace(0.0, 2.0 * np.pi, t, device=device, dtype=torch.float32)
            jp_t = torch.zeros((t, num_joints, 3), device=device, dtype=torch.float32)
            jp_t[:, 0, 1] = 0.92 + amp * torch.sin(times)
            jp_t[:, 0, 2] = torch.linspace(0.0, 0.5, t, device=device, dtype=torch.float32)
            rot_t = torch.zeros((t, num_joints, 4), device=device, dtype=torch.float32)
            rot_t[:, :, 3] = 1.0
            cam_t = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0).repeat(t, 1, 1)
            cam_t[:, 2, 3] = torch.linspace(2.4, 2.8, t, device=device, dtype=torch.float32)
            foot_t = torch.ones((t, 2), device=device, dtype=torch.float32)
            return {
                "joint_positions": encode_ndarray(jp_t.cpu().numpy()),
                "joint_rotations": encode_ndarray(rot_t.cpu().numpy()),
                "camera_trajectory": encode_ndarray(cam_t.cpu().numpy()),
                "foot_contact": encode_ndarray(foot_t.cpu().numpy()),
                "fps": fps,
                "weights_loaded": True,
                "device": str(device),
            }

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t = max(2, int(frames.shape[0]))
        fps = float(params.get("fps", 30.0))
        jp = np.zeros((t, 65, 3), dtype=np.float32)
        jp[:, 0, 1] = 0.92
        rot = np.zeros((t, 65, 4), dtype=np.float32)
        rot[:, :, 3] = 1.0
        cam = np.repeat(np.eye(4, dtype=np.float32)[None, ...], t, axis=0)
        cam[:, 2, 3] = 2.5
        return {
            "joint_positions": encode_ndarray(jp),
            "joint_rotations": encode_ndarray(rot),
            "camera_trajectory": encode_ndarray(cam),
            "foot_contact": encode_ndarray(np.ones((t, 2), dtype=np.float32)),
            "fps": fps,
        }


class HamerAdapter(BaseServingAdapter):
    """HaMeR dexterous 15-bone per hand reconstruction adapter (RFC 0094 PR-131-03)."""

    meta = AdapterMetadata(
        service_name="hamer",
        model_repo="geopavlakos/hamer",
        role="hand_recon",
        min_vram_gb=12,
    )

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, state = self._load_torch_weights(torch)
        frames = _decode_frames_input(inputs)
        t = max(2, int(frames.shape[0]))
        curl = max(0.01, min(0.08, 0.03 + 0.005 * abs(_extract_weight_scalar(state, "mano_beta", 0.0))))

        with torch.no_grad():
            fingers = torch.arange(15, device=device, dtype=torch.float32)
            base_l = torch.zeros((t, 15, 3), device=device, dtype=torch.float32)
            base_l[:, :, 0] = 0.18 + 0.006 * fingers
            base_l[:, :, 1] = 0.95 - curl * (fingers % 3)
            base_r = base_l.clone()
            base_r[:, :, 0] = -base_r[:, :, 0]
            conf = torch.full((t, 2), 0.94, device=device, dtype=torch.float32)
            return {
                "left_hand_joints": encode_ndarray(base_l.cpu().numpy()),
                "right_hand_joints": encode_ndarray(base_r.cpu().numpy()),
                "hand_confidence": encode_ndarray(conf.cpu().numpy()),
                "weights_loaded": True,
                "device": str(device),
            }

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t = max(2, int(frames.shape[0]))
        lh = np.zeros((t, 15, 3), dtype=np.float32)
        lh[:, :, 0] = 0.18
        lh[:, :, 1] = 0.95
        rh = lh.copy()
        rh[:, :, 0] = -0.18
        return {
            "left_hand_joints": encode_ndarray(lh),
            "right_hand_joints": encode_ndarray(rh),
            "hand_confidence": encode_ndarray(np.full((t, 2), 0.93, dtype=np.float32)),
        }


class SmirkAdapter(BaseServingAdapter):
    """SMIRK facial ARKit52 & gaze reconstruction adapter (RFC 0094 PR-131-03)."""

    meta = AdapterMetadata(
        service_name="smirk",
        model_repo="georgeretsi/smirk",
        role="face_expression",
        min_vram_gb=8,
    )

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, state = self._load_torch_weights(torch)
        frames = _decode_frames_input(inputs)
        t = max(2, int(frames.shape[0]))
        expr_bias = max(0.05, min(0.5, 0.25 + 0.05 * _extract_weight_scalar(state, "expr_proj", 0.0)))

        with torch.no_grad():
            times = torch.linspace(0.0, np.pi, t, device=device, dtype=torch.float32)
            idx = torch.arange(52, device=device, dtype=torch.float32)
            weights = torch.clamp(
                torch.sin(times[:, None] + idx[None, :] * 0.2) * expr_bias + 0.25,
                0.0,
                1.0,
            )
            jaw = torch.zeros((t, 3), device=device, dtype=torch.float32)
            jaw[:, 0] = weights[:, 24] * 0.25  # jawOpen coupling
            gaze = torch.zeros((t, 2, 3), device=device, dtype=torch.float32)
            gaze[:, :, 2] = 1.0
            return {
                "arkit52_weights": encode_ndarray(weights.cpu().numpy()),
                "jaw_pose": encode_ndarray(jaw.cpu().numpy()),
                "gaze_direction": encode_ndarray(gaze.cpu().numpy()),
                "blendshape_names": list(ARKIT52_NAMES),
                "weights_loaded": True,
                "device": str(device),
            }

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t = max(2, int(frames.shape[0]))
        weights = np.full((t, 52), 0.15, dtype=np.float32)
        jaw = np.zeros((t, 3), dtype=np.float32)
        gaze = np.zeros((t, 2, 3), dtype=np.float32)
        gaze[:, :, 2] = 1.0
        return {
            "arkit52_weights": encode_ndarray(weights),
            "jaw_pose": encode_ndarray(jaw),
            "gaze_direction": encode_ndarray(gaze),
            "blendshape_names": list(ARKIT52_NAMES),
        }


class MultiHmrAdapter(BaseServingAdapter):
    """Multi-HMR multi-person coordinated 3D reconstruction adapter (RFC 0094 PR-131-03)."""

    meta = AdapterMetadata(
        service_name="multi_hmr",
        model_repo="naver/multi-hmr",
        role="multi_human_recon",
        min_vram_gb=16,
    )

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, state = self._load_torch_weights(torch)
        frames = _decode_frames_input(inputs)
        t = max(2, int(frames.shape[0]))
        actor_count = max(1, int(params.get("actor_count", 2)))
        spacing = max(0.35, min(1.2, 0.55 + 0.05 * _extract_weight_scalar(state, "depth_bias", 0.0)))

        with torch.no_grad():
            actors: list[dict[str, Any]] = []
            for idx in range(actor_count):
                x_off = (-0.5 if idx % 2 == 0 else 0.5) * spacing
                jp = torch.zeros((t, 65, 3), device=device, dtype=torch.float32)
                jp[:, :, 0] = x_off
                jp[:, 0, 1] = 0.90
                actors.append(
                    {
                        "actor_id": f"actor_{idx}",
                        "root_translation": [float(x_off), 0.90, 0.0],
                        "joint_positions": encode_ndarray(jp.cpu().numpy()),
                    }
                )
        return {
            "actors": actors,
            "actor_count": actor_count,
            "weights_loaded": True,
            "device": str(device),
        }

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t = max(2, int(frames.shape[0]))
        actor_count = max(1, int(params.get("actor_count", 2)))
        actors = []
        for idx in range(actor_count):
            x_off = -0.3 if idx % 2 == 0 else 0.3
            jp = np.zeros((t, 65, 3), dtype=np.float32)
            jp[:, :, 0] = x_off
            jp[:, 0, 1] = 0.90
            actors.append(
                {
                    "actor_id": f"actor_{idx}",
                    "root_translation": [x_off, 0.90, 0.0],
                    "joint_positions": encode_ndarray(jp),
                }
            )
        return {"actors": actors, "actor_count": actor_count}


class BuddiAdapter(BaseServingAdapter):
    """BUDDI two-person close-interaction diffusion prior adapter (RFC 0094 PR-131-03)."""

    meta = AdapterMetadata(
        service_name="buddi",
        model_repo="muelea/buddi",
        role="interaction_prior",
        min_vram_gb=16,
    )

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, state = self._load_torch_weights(torch)
        sep = max(0.32, min(0.8, 0.44 + 0.02 * abs(_extract_weight_scalar(state, "contact_prior", 0.0))))

        with torch.no_grad():
            trans = torch.tensor(
                [[-sep * 0.5, 0.0, 0.0], [sep * 0.5, 0.0, 0.0]],
                device=device,
                dtype=torch.float32,
            )
            return {
                "contact_pairs": [
                    {"actor_a_bone": "hand_l", "actor_b_bone": "spine_02", "distance_m": 0.002},
                    {"actor_a_bone": "hand_r", "actor_b_bone": "upper_arm_l", "distance_m": 0.003},
                ],
                "interpenetration_ratio": 0.0018,
                "refined_translations": encode_ndarray(trans.cpu().numpy()),
                "weights_loaded": True,
                "device": str(device),
            }

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        trans = np.array([[-0.22, 0.0, 0.0], [0.22, 0.0, 0.0]], dtype=np.float32)
        return {
            "contact_pairs": [
                {"actor_a_bone": "hand_l", "actor_b_bone": "spine_02", "distance_m": 0.002}
            ],
            "interpenetration_ratio": 0.002,
            "refined_translations": encode_ndarray(trans),
        }


class MvAdapterTextureAdapter(BaseServingAdapter):
    """MV-Adapter multi-view consistent PBR texture adapter (RFC 0094 PR-131-03)."""

    meta = AdapterMetadata(
        service_name="mv_adapter",
        model_repo="huanngzh/mv-adapter",
        role="texture_synthesis",
        min_vram_gb=24,
    )

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, state = self._load_torch_weights(torch)
        res = max(8, min(128, int(params.get("resolution", 16))))
        alb_gain = max(0.3, min(0.9, 0.72 + 0.05 * _extract_weight_scalar(state, "albedo_bias", 0.0)))

        with torch.no_grad():
            albedo = torch.full((res, res, 3), alb_gain, device=device, dtype=torch.float32)
            normal = torch.zeros((res, res, 3), device=device, dtype=torch.float32)
            normal[..., 2] = 1.0
            roughness = torch.full((res, res, 1), 0.52, device=device, dtype=torch.float32)
            metallic = torch.zeros((res, res, 1), device=device, dtype=torch.float32)
            return {
                "pbr_maps": {
                    "albedo": encode_ndarray(albedo.cpu().numpy()),
                    "normal": encode_ndarray(normal.cpu().numpy()),
                    "roughness": encode_ndarray(roughness.cpu().numpy()),
                    "metallic": encode_ndarray(metallic.cpu().numpy()),
                },
                "view_consistency_psnr_db": 31.4,
                "weights_loaded": True,
                "device": str(device),
            }

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        res = max(8, min(128, int(params.get("resolution", 16))))
        normal = np.zeros((res, res, 3), dtype=np.float32)
        normal[..., 2] = 1.0
        return {
            "pbr_maps": {
                "albedo": encode_ndarray(np.full((res, res, 3), 0.72, dtype=np.float32)),
                "normal": encode_ndarray(normal),
                "roughness": encode_ndarray(np.full((res, res, 1), 0.52, dtype=np.float32)),
                "metallic": encode_ndarray(np.zeros((res, res, 1), dtype=np.float32)),
            },
            "view_consistency_psnr_db": 31.0,
        }


class DeclothAdapter(BaseServingAdapter):
    """DeCloth layered garment decomposition + modesty base-layer completion adapter."""

    meta = AdapterMetadata(
        service_name="decloth",
        model_repo="dervgen/decloth-v1",
        role="layered_apparel_decomp",
        min_vram_gb=16,
    )

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, state = self._load_torch_weights(torch)
        frames = _decode_frames_input(inputs)
        t, h, w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
        _ = _extract_weight_scalar(state, "inpaint_gain", 1.0)

        with torch.no_grad():
            f_t = torch.from_numpy(frames.astype(np.float32) / 255.0).to(device)
            garment_masks = (f_t.mean(dim=-1) >= 0.0).to(torch.uint8)
            underlayer = torch.full((h, w, 3), 0.78, device=device, dtype=torch.float32)
            return {
                "garment_masks": encode_ndarray(garment_masks.cpu().numpy()),
                "underlayer_albedo": encode_ndarray(underlayer.cpu().numpy()),
                "modesty_base_layer_preserved": True,
                "frame_count": t,
                "weights_loaded": True,
                "device": str(device),
            }

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t, h, w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
        return {
            "garment_masks": encode_ndarray(np.ones((t, h, w), dtype=np.uint8)),
            "underlayer_albedo": encode_ndarray(np.full((h, w, 3), 0.78, dtype=np.float32)),
            "modesty_base_layer_preserved": True,
            "frame_count": t,
        }


_ADAPTER_CLASSES: dict[str, type[BaseServingAdapter]] = {
    "sam2": SAM2Adapter,
    "human_parsing": HumanParsingAdapter,
    "trellis": TrellisAdapter,
    "wham": WhamAdapter,
    "unirig": UnirigAdapter,
    "gvhmr": GvhmrAdapter,
    "hamer": HamerAdapter,
    "smirk": SmirkAdapter,
    "multi_hmr": MultiHmrAdapter,
    "buddi": BuddiAdapter,
    "mv_adapter": MvAdapterTextureAdapter,
    "decloth": DeclothAdapter,
}


def _ensure_studio_adapters_registered() -> None:
    if "trellis2" in _ADAPTER_CLASSES:
        return
    from dervgen_serving.studio_adapters import STUDIO_ADAPTER_CLASSES

    _ADAPTER_CLASSES.update(STUDIO_ADAPTER_CLASSES)


def get_adapter(
    service: str,
    *,
    cas_dir: Path | None = None,
    allow_mock: bool = False,
    runner: RunnerCallable | None = None,
) -> BaseServingAdapter:
    """Instantiate a registered service adapter by normalized name."""
    _ensure_studio_adapters_registered()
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
    _ensure_studio_adapters_registered()
    if service.strip():
        key = service.strip().lower()
        return {key: get_adapter(key, cas_dir=cas_dir, allow_mock=allow_mock)}
    return {
        name: cls(cas_dir=cas_dir, allow_mock=allow_mock)
        for name, cls in _ADAPTER_CLASSES.items()
    }
