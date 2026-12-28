"""Service adapters for RFC 0060 / RFC 0093 / RFC 0094 model inference services."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
from pathlib import Path
from typing import Any

import numpy as np

from dervgen_serving._adapters.base import (
    AdapterMetadata,
    BaseServingAdapter,
    RunnerCallable,
    ServiceWeightsUnavailableError,
    _build_body_parsing_grid,
    _decode_frames_input,
    _frames_to_nchw_tensor,
    _unit_sphere_template,
)
from dervgen_serving.schemas import (
    WEARABLE_PART_LABELS,
    encode_ndarray,
)


class SAM2Adapter(BaseServingAdapter):
    """SAM 2.1 spatiotemporal segmentation adapter."""

    meta = AdapterMetadata(
        service_name="sam2",
        model_repo="facebook/sam2.1-hiera-large",
        role="segmentation",
        min_vram_gb=24,
    )

    def _find_sam2_checkpoint(self) -> Path | None:
        env_ckpt = os.environ.get("SYNAPSE_SAM2_CHECKPOINT", "").strip()
        if env_ckpt:
            cand = Path(env_ckpt).expanduser()
            if cand.is_file():
                return cand
        return self._find_weight_file()

    def _has_upstream_sam2_runtime(self) -> bool:
        try:
            has_pkg = importlib.util.find_spec("sam2") is not None
        except (ModuleNotFoundError, ValueError):
            has_pkg = False
        return has_pkg and self._find_sam2_checkpoint() is not None

    def weights_ready(self) -> bool:
        """Delegate to runtime_ready() so health/readiness probes agree on SAM2 readiness."""
        return self.runtime_ready()

    def runtime_ready(self) -> bool:
        """Ready when real Meta sam2 + checkpoint, custom runner, or CAS weights exist."""
        if self._has_upstream_sam2_runtime():
            return True
        return self._base_runtime_ready()

    @staticmethod
    def _infer_sam2_cfg_name(weight_path: Path, params: dict[str, Any]) -> str:
        explicit = str(
            params.get("model_cfg") or os.environ.get("SYNAPSE_SAM2_MODEL_CFG", "")
        ).strip()
        if explicit:
            return explicit
        name = weight_path.name.lower()
        if "tiny" in name:
            return "configs/sam2.1/sam2.1_hiera_t.yaml"
        if "small" in name:
            return "configs/sam2.1/sam2.1_hiera_s.yaml"
        if "base" in name:
            return "configs/sam2.1/sam2.1_hiera_b+.yaml"
        return "configs/sam2.1/sam2.1_hiera_l.yaml"

    def _infer_upstream_sam2(
        self,
        torch_mod: Any,
        inputs: dict[str, Any],
        params: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Attempt real Meta ``sam2`` inference via ``build_sam2`` + ``SAM2ImagePredictor``."""
        try:
            build_mod = importlib.import_module("sam2.build_sam")
            img_pred_mod = importlib.import_module("sam2.sam2_image_predictor")
        except ImportError:
            return None

        ckpt_path = self._find_sam2_checkpoint()
        if ckpt_path is None:
            return None

        build_sam2 = getattr(build_mod, "build_sam2", None)
        build_sam2_video_predictor = getattr(build_mod, "build_sam2_video_predictor", None)
        predictor_cls = getattr(img_pred_mod, "SAM2ImagePredictor", None)
        if build_sam2 is None or predictor_cls is None:
            return None

        device_str = "cuda" if torch_mod.cuda.is_available() else "cpu"
        model_cfg = self._infer_sam2_cfg_name(ckpt_path, params)

        raw_video = str(inputs.get("video_dir") or inputs.get("video_path") or "").strip()
        if raw_video and build_sam2_video_predictor is not None:
            cleaned_video = self._strip_file_uri(raw_video)
            resolved_video = Path(cleaned_video).expanduser().resolve()
            allowed = tuple(r.expanduser().resolve() for r in self._allowed_image_roots())
            if not any(resolved_video.is_relative_to(root) for root in allowed):
                from dervgen_serving._studio.security import UnsafeImagePathError

                raise UnsafeImagePathError(
                    f"{UnsafeImagePathError.error_code}: video_path '{raw_video}' escapes allowed serving roots"
                )
            video_predictor = build_sam2_video_predictor(
                model_cfg, str(ckpt_path), device=device_str
            )
            with torch_mod.inference_mode():
                inference_state = video_predictor.init_state(video_path=str(resolved_video))
                prompts = inputs.get("prompts") or params.get("prompts") or []
                pts_v: list[list[float]] = []
                lbls_v: list[int] = []
                for item in prompts:
                    if isinstance(item, dict) and isinstance(item.get("point"), (list, tuple)):
                        pt = item["point"]
                        if len(pt) >= 2:
                            pts_v.append([float(pt[0]), float(pt[1])])
                            lbls_v.append(int(item.get("label", 1)))
                if pts_v:
                    video_predictor.add_new_points_or_box(
                        inference_state=inference_state,
                        frame_idx=0,
                        obj_id=1,
                        points=np.asarray(pts_v, dtype=np.float32),
                        labels=np.asarray(lbls_v, dtype=np.int32),
                    )
                vid_masks: list[np.ndarray] = []
                vid_boxes: list[list[int]] = []
                for _fidx, _obj_ids, mask_logits in video_predictor.propagate_in_video(
                    inference_state
                ):
                    m_np = (
                        mask_logits[0].detach().cpu().numpy()
                        if hasattr(mask_logits[0], "detach")
                        else np.asarray(mask_logits[0])
                    )
                    m_bool = np.asarray(m_np.squeeze() > 0.0, dtype=np.bool_)
                    vid_masks.append(m_bool)
                    ys, xs = np.nonzero(m_bool)
                    if len(xs) > 0 and len(ys) > 0:
                        vid_boxes.append(
                            [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                        )
                    else:
                        vh, vw = int(m_bool.shape[0]), int(m_bool.shape[1])
                        vid_boxes.append([0, 0, vw, vh])
            if vid_masks:
                stacked = np.stack(vid_masks, axis=0).astype(np.bool_)
                return {
                    "masks": encode_ndarray(stacked),
                    "scores": [1.0 for _ in range(stacked.shape[0])],
                    "boxes": vid_boxes,
                    "frame_count": int(stacked.shape[0]),
                    "height": int(stacked.shape[1]),
                    "width": int(stacked.shape[2]),
                    "weights_loaded": True,
                    "is_mock": False,
                    "inference_backend": "meta_sam2_video_native",
                    "device": device_str,
                }

        mtime_ns = ckpt_path.stat().st_mtime_ns
        if (
            isinstance(self._model_handle, tuple)
            and len(self._model_handle) == 5
            and self._model_handle[0] == "meta_sam2"
            and self._model_handle[1] == ckpt_path
            and self._model_handle[2] == mtime_ns
            and self._model_handle[3] == model_cfg
        ):
            predictor = self._model_handle[4]
        else:
            sam2_model = build_sam2(model_cfg, str(ckpt_path), device=device_str)
            predictor = predictor_cls(sam2_model)
            self._model_handle = ("meta_sam2", ckpt_path, mtime_ns, model_cfg, predictor)

        frames = _decode_frames_input(inputs)
        if frames.dtype != np.uint8:
            scale = 255.0 if float(np.max(frames, initial=0.0)) <= 1.5 else 1.0
            frames_u8 = np.clip(frames * scale, 0, 255).astype(np.uint8)
        else:
            frames_u8 = frames
        t, h, w = int(frames_u8.shape[0]), int(frames_u8.shape[1]), int(frames_u8.shape[2])

        prompts = inputs.get("prompts") or params.get("prompts") or []
        point_coords: np.ndarray | None = None
        point_labels: np.ndarray | None = None
        box_arr: np.ndarray | None = None
        pts: list[list[float]] = []
        lbls: list[int] = []
        for item in prompts:
            if not isinstance(item, dict):
                continue
            pt = item.get("point")
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                pts.append([float(pt[0]), float(pt[1])])
                lbls.append(int(item.get("label", 1)))
            bx = item.get("box")
            if isinstance(bx, (list, tuple)) and len(bx) == 4 and box_arr is None:
                box_arr = np.asarray(bx, dtype=np.float32)
        if pts:
            point_coords = np.asarray(pts, dtype=np.float32)
            point_labels = np.asarray(lbls, dtype=np.int32)
        elif box_arr is None:
            point_coords = np.asarray([[float(w // 2), float(h // 2)]], dtype=np.float32)
            point_labels = np.asarray([1], dtype=np.int32)

        out_masks: list[np.ndarray] = []
        scores: list[float] = []
        boxes: list[list[int]] = []
        multimask = bool(params.get("multimask_output", False))
        with torch_mod.inference_mode():
            for i in range(t):
                predictor.set_image(frames_u8[i])
                pred_masks, pred_scores, _logits = predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    box=box_arr,
                    multimask_output=multimask,
                )
                pm_np = np.asarray(pred_masks)
                ps_np = np.asarray(pred_scores, dtype=np.float32).reshape(-1)
                best_idx = int(np.argmax(ps_np)) if ps_np.size > 0 else 0
                best_mask = np.asarray(pm_np[best_idx] > 0.5, dtype=np.bool_)
                out_masks.append(best_mask)
                scores.append(round(float(ps_np[best_idx]) if ps_np.size > 0 else 1.0, 4))
                ys, xs = np.nonzero(best_mask)
                if len(xs) > 0 and len(ys) > 0:
                    boxes.append(
                        [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                    )
                else:
                    boxes.append([0, 0, w, h])

        masks_arr = np.stack(out_masks, axis=0).astype(np.bool_)
        return {
            "masks": encode_ndarray(masks_arr),
            "scores": scores,
            "boxes": boxes,
            "frame_count": t,
            "height": h,
            "width": w,
            "weights_loaded": True,
            "is_mock": False,
            "inference_backend": "meta_sam2_native",
            "device": device_str,
        }

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        native_out = self._infer_upstream_sam2(torch, inputs, params)
        if native_out is not None:
            return native_out

        device, model = self._load_strict_model(torch, params=params)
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
            rgb = _frames_to_nchw_tensor(torch, frames, device)
            yy = torch.linspace(0.0, float(h - 1), h, device=device, dtype=torch.float32).view(
                1, 1, h, 1
            )
            xx = torch.linspace(0.0, float(w - 1), w, device=device, dtype=torch.float32).view(
                1, 1, 1, w
            )
            dx = ((xx - cx) / max(1.0, float(w))).expand(t, 1, h, w)
            dy = ((yy - cy) / max(1.0, float(h))).expand(t, 1, h, w)
            net_in = torch.cat([rgb, dx, dy], dim=1)
            logits = model(net_in)[:, 0]  # (T, H, W)
            score_map = torch.sigmoid(logits)
            masks_t = score_map >= 0.5
            masks = masks_t.detach().cpu().numpy().astype(np.bool_)
            scores = [round(float(score_map[i].mean().item()), 4) for i in range(t)]

        boxes: list[list[int]] = []
        for i in range(t):
            ys, xs = np.nonzero(masks[i])
            if len(xs) > 0 and len(ys) > 0:
                boxes.append([int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1])
            else:
                boxes.append([0, 0, w, h])
        return self._mark_mock_output(
            {
                "masks": encode_ndarray(masks),
                "scores": scores,
                "boxes": boxes,
                "frame_count": t,
                "height": h,
                "width": w,
                "weights_loaded": True,
                "device": str(device),
            },
            synthetic_reference=True,
        )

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
            "is_mock": True,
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
        device, model = self._load_strict_model(torch, params=params)
        frames = _decode_frames_input(inputs)
        t, h, w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])

        with torch.no_grad():
            rgb = _frames_to_nchw_tensor(torch, frames, device)
            yy = (
                torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32)
                .view(1, 1, h, 1)
                .expand(t, 1, h, w)
            )
            xx = (
                torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32)
                .view(1, 1, 1, w)
                .expand(t, 1, h, w)
            )
            logits, rois_t, kpts_t = model(torch.cat([rgb, xx, yy], dim=1))
            probs_t = torch.softmax(logits, dim=1)
            label_maps = torch.argmax(probs_t, dim=1).to(torch.uint8).detach().cpu().numpy()
            probs_np = probs_t.detach().cpu().numpy().astype(np.float32)
            rois_np = rois_t.detach().cpu().numpy().astype(np.float32)
            kpts_np = kpts_t.detach().cpu().numpy().astype(np.float32).reshape(6, 3)

        def _box_from_vec(vec: np.ndarray) -> tuple[list[float], float, float]:
            cx = float(vec[0]) * float(w)
            cy = float(vec[1]) * float(h)
            bw = max(2.0, float(vec[2]) * float(w) * 0.25)
            bh = max(2.0, float(vec[3]) * float(h) * 0.25)
            x0 = max(0.0, cx - 0.5 * bw)
            y0 = max(0.0, cy - 0.5 * bh)
            x1 = min(float(w), x0 + bw)
            y1 = min(float(h), y0 + bh)
            return [x0, y0, x1, y1], float(vec[4]), float(min(x1 - x0, y1 - y0))

        b_box, b_score, b_short = _box_from_vec(rois_np[0:5])
        g_box, g_score, g_short = _box_from_vec(rois_np[5:10])
        roi_boxes = [
            {
                "label": "brooch",
                "label_id": 12,
                "bbox": b_box,
                "score": round(b_score, 4),
                "short_side_px": b_short,
            },
            {
                "label": "gloves",
                "label_id": 14,
                "bbox": g_box,
                "score": round(g_score, 4),
                "short_side_px": g_short,
            },
        ]
        kpt_names = ("wrist_l", "wrist_r", "ankle_l", "ankle_r", "ear_l", "ear_r")
        dwpose_keypoints = {
            name: [
                float(kpts_np[i, 0] * w),
                float(kpts_np[i, 1] * h),
                round(float(kpts_np[i, 2]), 4),
            ]
            for i, name in enumerate(kpt_names)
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
        return self._mark_mock_output(out, synthetic_reference=True)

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
            "is_mock": True,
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
    license_id = "MIT"

    def __init__(
        self,
        *,
        cas_dir: Path | None = None,
        cas_sha256: str = "",
        allow_mock: bool = False,
        allow_non_commercial: bool = False,
        allow_synthetic_reference: bool = False,
        strict_real_3d: bool | None = None,
        runner: RunnerCallable | None = None,
    ) -> None:
        super().__init__(
            cas_dir=cas_dir,
            cas_sha256=cas_sha256,
            allow_mock=allow_mock,
            allow_non_commercial=allow_non_commercial,
            allow_synthetic_reference=allow_synthetic_reference,
            runner=runner,
        )
        if strict_real_3d is None:
            self._strict_real_3d = os.environ.get("DERVGEN_STRICT_REAL_3D", "1") == "1"
        else:
            self._strict_real_3d = bool(strict_real_3d)

    def _is_strict_real_3d(self, params: dict[str, Any]) -> bool:
        if params.get("strict_real_3d") is True:
            return True
        if self._strict_real_3d and not self.allow_mock:
            return True
        return bool(params.get("strict_real_3d", self._strict_real_3d))

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        from dervgen_serving._studio.security import Real3DRuntimeUnavailableError

        explicit_strict = params.get("strict_real_3d")
        if explicit_strict is True or (
            self._is_strict_real_3d(params) and not self._synthetic_reference_allowed(params)
        ):
            raise Real3DRuntimeUnavailableError(
                f"{Real3DRuntimeUnavailableError.error_code} "
                f"({ServiceWeightsUnavailableError.error_code}): real TRELLIS 3D runtime "
                "unavailable for 'trellis' — synthetic reference network fallback is forbidden "
                "in strict_real_3d mode (NEG-M88-03).",
                agent_fix_hint=(
                    "Install native trellis.pipelines, register a runner in "
                    "ReconModelRunnerRegistry, or configure DERVGEN_RECON_WORKER_TRELLIS."
                ),
            )

        torch = importlib.import_module("torch")
        device, model = self._load_strict_model(torch, params=params)
        base_v, faces, uvs = _unit_sphere_template()
        if any(k in inputs for k in ("frames", "keyframes", "images", "frame_shape")):
            frames = _decode_frames_input(inputs)
        else:
            prompt = str(inputs.get("prompt", params.get("prompt", "trellis_default")))
            digest = hashlib.sha256(prompt.encode("utf-8")).digest()
            arr = np.frombuffer(digest, dtype=np.uint8).astype(np.float32)
            tile = np.resize(arr, (1, 16, 16, 3))
            frames = tile.astype(np.uint8)

        with torch.no_grad():
            rgb = _frames_to_nchw_tensor(torch, frames, device)
            verts_t = torch.from_numpy(base_v).to(device=device, dtype=torch.float32)
            deformed_t, pbr_t = model(rgb, verts_t)
            center = torch.tensor([[0.0, 0.9, 0.0]], device=device, dtype=torch.float32)
            norms_t = torch.nn.functional.normalize(deformed_t - center, dim=-1, eps=1e-6)
            vertices = deformed_t.detach().cpu().numpy().astype(np.float32)
            normals = norms_t.detach().cpu().numpy().astype(np.float32)
            pbr_np = pbr_t.detach().cpu().numpy().astype(np.float32)

        topology_hint = str(params.get("topology_hint", "strict"))
        return self._mark_mock_output(
            {
                "vertices": encode_ndarray(vertices),
                "faces": encode_ndarray(faces),
                "normals": encode_ndarray(normals),
                "uvs": encode_ndarray(uvs),
                "topology_policy": topology_hint,
                "open_surface": topology_hint == "open_surface_allowed",
                "confidence": 0.95,
                "pbr_maps": {
                    "albedo": encode_ndarray(pbr_np[..., :3]),
                    "roughness": encode_ndarray(pbr_np[..., 3:4]),
                    "metallic": encode_ndarray(pbr_np[..., 4:5]),
                },
                "weights_loaded": True,
                "device": str(device),
            },
            synthetic_reference=True,
        )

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
            "is_mock": True,
        }


class WhamAdapter(BaseServingAdapter):
    """WHAM world-grounded humanoid kinematics adapter (Track-R Non-Commercial)."""

    meta = AdapterMetadata(
        service_name="wham",
        model_repo="yohanshin/WHAM",
        role="mocap",
        min_vram_gb=16,
    )
    commercial_allowed = False
    license_id = "NonCommercial-Research"
    commercial_safe_alternative = "wham_comm"

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, model = self._load_strict_model(torch, params=params)
        frames = _decode_frames_input(inputs)
        if frames.shape[0] < 2:
            frames = np.repeat(frames, 2, axis=0)
        fps = float(params.get("fps", 30.0))
        num_joints = int(params.get("num_joints", 17))

        with torch.no_grad():
            rgb = _frames_to_nchw_tensor(torch, frames, device)
            jp_t, rot_t, betas_t, foot_t = model(rgb)
            jp_t = jp_t.clone()
            jp_t[:, 0, 1] = jp_t[:, 0, 1] + 0.9
            if num_joints != 17:
                t = jp_t.shape[0]
                jp_out = torch.zeros((t, num_joints, 3), device=device, dtype=torch.float32)
                rot_out = torch.zeros((t, num_joints, 4), device=device, dtype=torch.float32)
                rot_out[:, :, 3] = 1.0
                k = min(num_joints, 17)
                jp_out[:, :k] = jp_t[:, :k]
                rot_out[:, :k] = rot_t[:, :k]
                jp_t, rot_t = jp_out, rot_out
            jp = jp_t.detach().cpu().numpy().astype(np.float32)
            rot = rot_t.detach().cpu().numpy().astype(np.float32)
            betas = [round(float(v), 5) for v in betas_t.detach().cpu().tolist()]
            foot_contact = foot_t.detach().cpu().numpy().astype(np.float32)

        return self._mark_mock_output(
            {
                "joint_positions": encode_ndarray(jp),
                "joint_rotations": encode_ndarray(rot),
                "betas": betas,
                "foot_contact": encode_ndarray(foot_contact),
                "fps": fps,
                "weights_loaded": True,
                "device": str(device),
            },
            synthetic_reference=True,
        )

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
            "is_mock": True,
        }
