"""Service adapters for RFC 0060 / RFC 0093 / RFC 0094 model inference services."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from dervgen_serving._adapters.base import (
    _COUTURE_WEIGHT_EXTENSIONS,
    AdapterMetadata,
    BaseServingAdapter,
    ServiceWeightsUnavailableError,
    _decode_frames_input,
    _frames_to_nchw_tensor,
)
from dervgen_serving.schemas import (
    decode_ndarray,
    encode_ndarray,
)


class MultiHmrAdapter(BaseServingAdapter):
    """Multi-HMR multi-person 3D reconstruction adapter (RFC 0094, Track-R NC)."""

    meta = AdapterMetadata(
        service_name="multi_hmr",
        model_repo="naver/multi-hmr",
        role="multi_human_recon",
        min_vram_gb=16,
    )
    commercial_allowed = False
    license_id = "Naver-NonCommercial"

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, model = self._load_strict_model(torch, params=params)
        frames = _decode_frames_input(inputs)
        if frames.shape[0] < 2:
            frames = np.repeat(frames, 2, axis=0)
        actor_count = max(1, int(params.get("actor_count", 2)))

        with torch.no_grad():
            rgb = _frames_to_nchw_tensor(torch, frames, device)
            actors: list[dict[str, Any]] = []
            for idx in range(actor_count):
                sign = -1.0 if idx % 2 == 0 else 1.0
                code = torch.tensor(
                    [sign, float(idx) / max(1.0, float(actor_count)), 1.0, float(idx % 3) * 0.5],
                    device=device,
                    dtype=torch.float32,
                )
                jp, root_delta = model(rgb, code)
                root_x = sign * 0.35 + float(root_delta[0].item()) * 0.15
                root_y = 0.90 + float(root_delta[1].item()) * 0.05
                root_z = float(root_delta[2].item()) * 0.15
                jp_shifted = jp.clone()
                jp_shifted[:, :, 0] += root_x
                actors.append(
                    {
                        "actor_id": f"actor_{idx}",
                        "root_translation": [root_x, root_y, root_z],
                        "joint_positions": encode_ndarray(
                            jp_shifted.detach().cpu().numpy().astype(np.float32)
                        ),
                    }
                )
        return self._mark_mock_output(
            {
                "actors": actors,
                "actor_count": actor_count,
                "weights_loaded": True,
                "device": str(device),
            },
            synthetic_reference=True,
        )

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
        return {"actors": actors, "actor_count": actor_count, "is_mock": True}


class BuddiAdapter(BaseServingAdapter):
    """BUDDI two-person interaction diffusion prior adapter (RFC 0094, Track-R NC)."""

    meta = AdapterMetadata(
        service_name="buddi",
        model_repo="muelea/BUDDI",
        role="interaction_prior",
        min_vram_gb=16,
    )
    commercial_allowed = False
    license_id = "NonCommercial-Research"

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, model = self._load_strict_model(torch, params=params)
        raw_trans = inputs.get("translations")
        if raw_trans is not None:
            init_t = decode_ndarray(raw_trans, dtype=np.float32).reshape(2, 3)
        else:
            init_t = np.array([[-0.22, 0.0, 0.0], [0.22, 0.0, 0.0]], dtype=np.float32)
        rel = init_t[1] - init_t[0]
        actor_states = np.stack(
            [np.concatenate([init_t[0], rel]), np.concatenate([init_t[1], -rel])], axis=0
        ).astype(np.float32)

        with torch.no_grad():
            st_t = torch.from_numpy(actor_states).to(device=device, dtype=torch.float32)
            deltas = model(st_t)
            refined = torch.from_numpy(init_t).to(device=device, dtype=torch.float32) + deltas * 0.1
            diff = refined[1] - refined[0]
            dist = float(torch.linalg.norm(diff).item())
            if dist < 0.34:
                axis = diff / max(dist, 1e-6)
                pad = 0.5 * (0.34 - dist)
                refined[0] = refined[0] - axis * pad
                refined[1] = refined[1] + axis * pad
            final_dist = float(torch.linalg.norm(refined[1] - refined[0]).item())
            clearance = max(0.0, final_dist - 0.34)
            penetration = max(0.0, (0.34 - dist) / 0.34) * 0.05 if dist < 0.34 else 0.0
            return self._mark_mock_output(
                {
                    "contact_pairs": [
                        {
                            "actor_a_bone": "hand_l",
                            "actor_b_bone": "spine_02",
                            "distance_m": round(clearance, 6),
                        },
                        {
                            "actor_a_bone": "hand_r",
                            "actor_b_bone": "upper_arm_l",
                            "distance_m": round(clearance + 0.001, 6),
                        },
                    ],
                    "interpenetration_ratio": round(penetration, 6),
                    "refined_translations": encode_ndarray(
                        refined.detach().cpu().numpy().astype(np.float32)
                    ),
                    "weights_loaded": True,
                    "device": str(device),
                },
                synthetic_reference=True,
            )

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        trans = np.array([[-0.22, 0.0, 0.0], [0.22, 0.0, 0.0]], dtype=np.float32)
        return {
            "contact_pairs": [
                {"actor_a_bone": "hand_l", "actor_b_bone": "spine_02", "distance_m": 0.002}
            ],
            "interpenetration_ratio": 0.002,
            "refined_translations": encode_ndarray(trans),
            "is_mock": True,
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
        device, model = self._load_strict_model(torch, params=params)
        res = max(8, min(128, int(params.get("resolution", 16))))
        frames = _decode_frames_input(inputs)

        with torch.no_grad():
            rgb = _frames_to_nchw_tensor(torch, frames, device)
            raw_maps = model(rgb)  # (1, 8, H, W)
            per_frame_mse = (
                float(((rgb - rgb.mean(dim=0, keepdim=True)) ** 2).mean().item())
                if rgb.shape[0] > 1
                else 0.0
            )
            psnr_db = (
                40.0 if per_frame_mse <= 1e-8 else float(min(60.0, -10.0 * np.log10(per_frame_mse)))
            )
            resized = torch.nn.functional.interpolate(
                raw_maps, size=(res, res), mode="bilinear", align_corners=False
            )[0].permute(1, 2, 0)
            albedo = torch.sigmoid(resized[..., :3])
            normal = torch.nn.functional.normalize(resized[..., 3:6], dim=-1, eps=1e-6)
            roughness = torch.sigmoid(resized[..., 6:7])
            metallic = torch.sigmoid(resized[..., 7:8])
            return self._mark_mock_output(
                {
                    "pbr_maps": {
                        "albedo": encode_ndarray(albedo.detach().cpu().numpy().astype(np.float32)),
                        "normal": encode_ndarray(normal.detach().cpu().numpy().astype(np.float32)),
                        "roughness": encode_ndarray(
                            roughness.detach().cpu().numpy().astype(np.float32)
                        ),
                        "metallic": encode_ndarray(
                            metallic.detach().cpu().numpy().astype(np.float32)
                        ),
                    },
                    "view_consistency_psnr_db": round(psnr_db, 4),
                    "weights_loaded": True,
                    "device": str(device),
                },
                synthetic_reference=True,
            )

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
            "is_mock": True,
        }


class DeclothAdapter(BaseServingAdapter):
    """DeCloth layered garment decomposition + modesty base-layer completion adapter."""

    meta = AdapterMetadata(
        service_name="decloth",
        model_repo="dervgen/decloth-v1",
        role="layered_apparel_decomp",
        min_vram_gb=16,
    )
    commercial_allowed = False
    license_id = "NonCommercial-Research"
    commercial_safe_alternative = "human_parsing"
    enforce_commercial_firewall = True

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, model = self._load_strict_model(torch, params=params)
        frames = _decode_frames_input(inputs)
        t = int(frames.shape[0])

        with torch.no_grad():
            rgb = _frames_to_nchw_tensor(torch, frames, device)
            mask_logits, underlayer_t = model(rgb)
            garment_masks = (torch.sigmoid(mask_logits[:, 0]) >= 0.5).to(torch.uint8)
            underlayer = underlayer_t[0].permute(1, 2, 0)
            return self._mark_mock_output(
                {
                    "garment_masks": encode_ndarray(garment_masks.detach().cpu().numpy()),
                    "underlayer_albedo": encode_ndarray(
                        underlayer.detach().cpu().numpy().astype(np.float32)
                    ),
                    "modesty_base_layer_preserved": True,
                    "frame_count": t,
                    "weights_loaded": True,
                    "device": str(device),
                },
                synthetic_reference=True,
            )

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t, h, w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
        return {
            "garment_masks": encode_ndarray(np.ones((t, h, w), dtype=np.uint8)),
            "underlayer_albedo": encode_ndarray(np.full((h, w, 3), 0.78, dtype=np.float32)),
            "modesty_base_layer_preserved": True,
            "frame_count": t,
            "is_mock": True,
        }


class CoutureSynthAdapter(BaseServingAdapter):
    """RFC 0120 / SYN-RFC-0073 part-aware couture hero synthesis adapter (PLAN-0195 PR-195-06)."""

    meta = AdapterMetadata(
        service_name="couture_synth",
        model_repo="microsoft/TRELLIS.2-4B",
        role="couture_hero_synthesis",
        min_vram_gb=16,
    )
    license_id = "MIT"
    requires_torch = False

    def _find_couture_weight_files(self) -> list[Path]:
        """Locate real non-empty couture weight checkpoints under env dir or CAS dir."""
        found: list[Path] = []
        search_dirs: list[Path] = []
        weights_dir = os.environ.get("SYNAPSE_COUTURE_WEIGHTS_DIR", "").strip()
        if weights_dir:
            wpath = Path(weights_dir).expanduser()
            if wpath.is_file() and wpath.suffix.lower() in _COUTURE_WEIGHT_EXTENSIONS:
                if wpath.stat().st_size > 0:
                    return [wpath]
            elif wpath.is_dir():
                search_dirs.append(wpath)
        cas_svc_dir = self.cas_dir / self.meta.service_name
        if cas_svc_dir.is_dir():
            search_dirs.append(cas_svc_dir)
        for root in search_dirs:
            for ext in _COUTURE_WEIGHT_EXTENSIONS:
                for cand in sorted(root.rglob(f"*{ext}")):
                    if cand.is_file() and not cand.name.startswith(".") and cand.stat().st_size > 0:
                        found.append(cand)
        if not found:
            cas_blob = self._find_weight_file()
            if cas_blob is not None and cas_blob.stat().st_size > 0:
                found.append(cas_blob)
        return found

    def weights_ready(self) -> bool:
        """Delegate to runtime_ready() so couture worker/weights probes agree."""
        return self.runtime_ready()

    def runtime_ready(self) -> bool:
        """Ready when a couture worker, native runner, or real weight files exist."""
        if os.environ.get("DERVGEN_RECON_WORKER_COUTURE_SYNTH", "").strip():
            return True
        if self._find_couture_weight_files():
            return True
        return self._base_runtime_ready()

    def _invoke_couture_worker(
        self,
        worker_cmd: str,
        inputs: dict[str, Any],
        params: dict[str, Any],
        weight_files: list[Path],
    ) -> dict[str, Any]:
        argv = shlex.split(worker_cmd)
        if not argv:
            raise ServiceWeightsUnavailableError(
                "ERR_MODEL_WEIGHTS_INVALID: empty DERVGEN_RECON_WORKER_COUTURE_SYNTH command."
            )
        req_payload = {
            "service": self.meta.service_name,
            "weights_files": [str(p) for p in weight_files],
            "inputs": inputs,
            "params": {k: v for k, v in params.items() if k != "worker_cmd"},
        }
        proc = subprocess.run(  # noqa: S603
            argv,
            input=json.dumps(req_payload),
            capture_output=True,
            text=True,
            timeout=float(params.get("worker_timeout_sec", 300.0)),
            check=False,
        )
        if proc.returncode != 0:
            err_detail = proc.stderr.strip() or proc.stdout.strip()
            raise ServiceWeightsUnavailableError(
                f"couture_synth isolated worker failed (rc={proc.returncode}): {err_detail[:400]}"
            )
        try:
            out = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise ServiceWeightsUnavailableError(
                f"couture_synth isolated worker emitted invalid JSON: {exc}"
            ) from exc
        if not isinstance(out, dict):
            raise ServiceWeightsUnavailableError(
                "couture_synth isolated worker must return a JSON object."
            )
        return out

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import tempfile

        from synapse.couture.synth import CoutureSynthConfig, run_couture_synth

        from dervgen_serving._studio.dispatch_3d import ReconModelRunnerRegistry

        worker_cmd = os.environ.get("DERVGEN_RECON_WORKER_COUTURE_SYNTH", "").strip()
        weight_files = self._find_couture_weight_files()
        trellis2_runner = ReconModelRunnerRegistry.get_runner("trellis2")

        if not worker_cmd and not weight_files:
            raise ServiceWeightsUnavailableError(
                "couture_synth weights unavailable: materialize real .safetensors/.pt/.pth/.onnx "
                "checkpoints under SYNAPSE_COUTURE_WEIGHTS_DIR or CAS, or configure "
                "DERVGEN_RECON_WORKER_COUTURE_SYNTH."
            )

        roughness_grid: list[list[float]] | None = None
        part_roughness_grids_in: dict[str, list[list[float]]] | None = None
        upstream_meshes: dict[str, Any] | None = None
        inference_backend = ""
        if worker_cmd:
            worker_out = self._invoke_couture_worker(worker_cmd, inputs, params, weight_files)
            raw_r = worker_out.get("roughness_grid")
            if raw_r is not None:
                arr_r = np.asarray(decode_ndarray(raw_r), dtype=np.float32)
                if arr_r.ndim == 3:
                    arr_r = arr_r[..., 0]
                roughness_grid = arr_r.tolist()
            raw_grids = worker_out.get("roughness_grids") or worker_out.get("part_roughness_grids")
            if isinstance(raw_grids, dict):
                part_roughness_grids_in = {}
                for pid_k, g_val in raw_grids.items():
                    arr_g = np.asarray(decode_ndarray(g_val), dtype=np.float32)
                    if arr_g.ndim == 3:
                        arr_g = arr_g[..., 0]
                    part_roughness_grids_in[str(pid_k)] = arr_g.tolist()
            if "vertices" in worker_out and "faces" in worker_out:
                upstream_meshes = {
                    "vertices": np.asarray(
                        decode_ndarray(worker_out["vertices"]), dtype=np.float32
                    ),
                    "faces": np.asarray(decode_ndarray(worker_out["faces"]), dtype=np.int32),
                }
            elif isinstance(worker_out.get("part_meshes"), dict):
                upstream_meshes = {
                    "part_meshes": {
                        str(k): {
                            "vertices": np.asarray(decode_ndarray(v["vertices"]), dtype=np.float32),
                            "faces": np.asarray(decode_ndarray(v["faces"]), dtype=np.int32),
                        }
                        for k, v in worker_out["part_meshes"].items()
                        if isinstance(v, dict) and "vertices" in v and "faces" in v
                    }
                }
            inference_backend = "isolated_worker_couture_synth"
        elif weight_files and trellis2_runner is not None:
            model_dir = weight_files[0].parent
            gen_out = dict(trellis2_runner(model_dir, inputs, params))
            pbr_maps = gen_out.get("pbr_maps")
            if isinstance(pbr_maps, dict) and "roughness" in pbr_maps:
                arr_r = np.asarray(decode_ndarray(pbr_maps["roughness"]), dtype=np.float32)
                if arr_r.ndim == 3:
                    arr_r = arr_r[..., 0]
                roughness_grid = arr_r.tolist()
            if "vertices" in gen_out and "faces" in gen_out:
                upstream_meshes = {
                    "vertices": np.asarray(decode_ndarray(gen_out["vertices"]), dtype=np.float32),
                    "faces": np.asarray(decode_ndarray(gen_out["faces"]), dtype=np.int32),
                }
            inference_backend = "native_couture_trellis2"
        else:
            if self.allow_mock and params.get("allow_mock") is not False:
                return self._mark_mock_output(self._infer_synthetic(inputs, params))
            raise ServiceWeightsUnavailableError(
                "couture_synth inference runtime unavailable: checkpoint files exist, but no real "
                "couture inference worker (DERVGEN_RECON_WORKER_COUTURE_SYNTH) or native TRELLIS.2 "
                "runner is configured; refusing to stamp weights_loaded=True without a real "
                "forward pass (NEG-M88-03).",
                agent_fix_hint=(
                    "Configure DERVGEN_RECON_WORKER_COUTURE_SYNTH or register a real TRELLIS.2 "
                    "runner in ReconModelRunnerRegistry, or start serving with --allow-mock in tests."
                ),
            )

        from dervgen_serving._studio.security import (
            _allowed_input_roots_for_adapter,
            _resolve_safe_image_path,
            _resolve_safe_output_path,
        )

        raw_out_dir = params.get("out_dir")
        if raw_out_dir:
            out_dir = _resolve_safe_output_path(
                str(raw_out_dir),
                _allowed_input_roots_for_adapter(self.cas_dir),
                allow_temp_root=self.allow_mock,
            )
        else:
            out_dir = Path(tempfile.mkdtemp(prefix="couture_synth_"))
        raw_ref = str(inputs.get("ref") or params.get("ref") or "").strip()
        safe_ref = ""
        if raw_ref:
            if raw_ref.startswith(("http://", "https://")):
                from synapse.bridge.http_security import validate_safe_url

                validate_safe_url(raw_ref, allow_loopback=False)
                safe_ref = raw_ref
            elif Path(raw_ref).is_absolute() or ".." in Path(raw_ref).parts or "/" in raw_ref:
                safe_ref = str(
                    _resolve_safe_image_path(
                        raw_ref, _allowed_input_roots_for_adapter(self.cas_dir)
                    )
                )
            else:
                safe_ref = raw_ref
        res = run_couture_synth(
            CoutureSynthConfig(
                category=str(inputs.get("category") or params.get("category") or "blouse"),
                ref=safe_ref,
                out_dir=out_dir,
                asset_id=str(params.get("asset_id", "")),
                generator_backend=str(params.get("generator_backend", "trellis2_4b")),
                delight_enabled=bool(params.get("delight_enabled", True)),
                shoe_last_clearance_mm=float(params.get("shoe_last_clearance_mm", 1.8)),
                seed=int(params.get("seed", 42)),
                dry_run_contract=False,
                roughness_grid=roughness_grid,
                part_roughness_grids=part_roughness_grids_in,
                part_meshes=upstream_meshes,
            )
        )
        mikk_verified = bool(res.microsurface_report.get("mikk_t_space_verified", True))
        enriched_parts: list[dict[str, Any]] = []
        for part in res.parts:
            part_copy = dict(part)
            pid = str(part_copy.get("part_id", ""))
            part_micro = (
                part_copy["microsurface"] if isinstance(part_copy.get("microsurface"), dict) else {}
            )
            if pid and pid in res.part_roughness_grids:
                part_copy["roughness_grid"] = res.part_roughness_grids[pid]
            elif roughness_grid is not None:
                part_copy["roughness_grid"] = roughness_grid
            part_copy["mikk_t_space_verified"] = bool(
                part_micro.get("mikk_t_space_verified", mikk_verified)
            )
            if "tangent_normal_hf_energy" in part_micro:
                part_copy["tangent_normal_hf_energy"] = float(
                    part_micro["tangent_normal_hf_energy"]
                )
            enriched_parts.append(part_copy)

        payload_out: dict[str, Any] = {
            "asset_id": res.asset_id,
            "category": res.category,
            "parts": enriched_parts,
            "roughness_grids": res.part_roughness_grids,
            "mikk_t_space_verified": mikk_verified,
            "bridge_manifest": res.bridge_manifest,
            "microsurface_report": res.microsurface_report,
            "glb_path": res.glb_path,
            "texture_paths": res.texture_paths,
            "provenance": res.provenance,
            "weights_loaded": True,
            "is_mock": False,
            "inference_backend": inference_backend,
        }
        if roughness_grid is not None:
            payload_out["roughness_grid"] = roughness_grid
        return payload_out

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import tempfile

        from synapse.couture.synth import CoutureSynthConfig, run_couture_synth

        out_dir = Path(str(params.get("out_dir") or tempfile.mkdtemp(prefix="couture_synth_mock_")))
        res = run_couture_synth(
            CoutureSynthConfig(
                category=str(inputs.get("category") or params.get("category") or "blouse"),
                ref=str(inputs.get("ref") or params.get("ref") or "mock_ref"),
                out_dir=out_dir,
                delight_enabled=bool(params.get("delight_enabled", True)),
                shoe_last_clearance_mm=float(params.get("shoe_last_clearance_mm", 1.8)),
                seed=int(params.get("seed", 42)),
                dry_run_contract=True,
            )
        )
        return {
            "asset_id": res.asset_id,
            "category": res.category,
            "parts": res.parts,
            "bridge_manifest": res.bridge_manifest,
            "microsurface_report": res.microsurface_report,
            "glb_path": res.glb_path,
            "texture_paths": res.texture_paths,
            "provenance": res.provenance,
            "weights_loaded": False,
            "is_mock": True,
        }


class MotionExtractAdapter(BaseServingAdapter):
    """RFC 0120 video-to-motion & WGP 2.1 performance extraction adapter (PLAN-0195 PR-195-06)."""

    meta = AdapterMetadata(
        service_name="motion_extract",
        model_repo="zju3dv/GVHMR",
        role="video_motion_extract",
        min_vram_gb=16,
    )
    commercial_allowed = False
    license_id = "NonCommercial-Research"
    commercial_safe_alternative = "wham_comm"
    enforce_commercial_firewall = True
    requires_torch = False

    def weights_ready(self) -> bool:
        """Delegate to runtime_ready() so worker-backed motion_extract reports ready consistently."""
        return self.runtime_ready()

    def runtime_ready(self) -> bool:
        """Ready when GVHMR/motion worker is configured or registered."""
        from synapse.mocap.motion_extract import MotionWorkerRegistry

        if (
            os.environ.get("DERVGEN_RECON_WORKER_GVHMR", "").strip()
            or os.environ.get("DERVGEN_RECON_WORKER_MOTION_EXTRACT", "").strip()
            or MotionWorkerRegistry.get("gvhmr") is not None
        ):
            return True
        return self._base_runtime_ready()

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        from synapse.errors import BackendUnavailableError
        from synapse.mocap.motion_extract import (
            MotionExtractionConfig,
            MotionWorkerRegistry,
            extract_video_motion,
        )

        backend = str(params.get("backend", "gvhmr")).strip().lower() or "gvhmr"
        worker_cmd = (
            os.environ.get("DERVGEN_RECON_WORKER_GVHMR", "").strip()
            or os.environ.get("DERVGEN_RECON_WORKER_MOTION_EXTRACT", "").strip()
        )
        registered = MotionWorkerRegistry.get(backend)
        if not worker_cmd and registered is None:
            err = ServiceWeightsUnavailableError(
                "ERR_WORKER_UNAVAILABLE: motion_extract requires configured "
                "DERVGEN_RECON_WORKER_GVHMR / DERVGEN_RECON_WORKER_MOTION_EXTRACT worker "
                "with verified GVHMR weights (NEG-207-08).",
                agent_fix_hint=(
                    "Set DERVGEN_RECON_WORKER_GVHMR='python scripts/workers/gvhmr_worker.py' "
                    "and stage GVHMR checkpoints under $DERVGEN_CAS_ROOT/gvhmr/."
                ),
            )
            err.error_code = "ERR_WORKER_UNAVAILABLE"
            raise err

        video_path = str(inputs.get("video_path") or "").strip()
        if not video_path:
            raise ValueError("ERR_INVALID_INPUT: motion_extract requires non-empty video_path.")

        from dervgen_serving._studio.security import (
            _allowed_input_roots_for_adapter,
            _resolve_safe_image_path,
        )

        safe_vpath = _resolve_safe_image_path(
            video_path, _allowed_input_roots_for_adapter(self.cas_dir)
        )
        try:
            res = extract_video_motion(
                str(safe_vpath),
                config=MotionExtractionConfig(
                    backend=backend,  # type: ignore[arg-type]
                    camera_mode=str(params.get("camera_mode", "auto")),  # type: ignore[arg-type]
                    fps_override=float(params["fps"]) if params.get("fps") else None,
                    apply_zero_slip_ik=bool(params.get("apply_zero_slip_ik", True)),
                    allow_mock=False,
                    worker_cmd_override=worker_cmd or None,
                ),
            )
        except BackendUnavailableError as exc:
            err = ServiceWeightsUnavailableError(
                str(exc),
                agent_fix_hint=(
                    exc.agent_fix_hint
                    or "Verify GVHMR worker command and staged checkpoints under $DERVGEN_CAS_ROOT/gvhmr/."
                ),
            )
            err.error_code = "ERR_WORKER_UNAVAILABLE"
            raise err from exc

        worker_tel = (getattr(res, "telemetry", None) or {}).get("worker") or {}
        if bool(getattr(res, "is_synthetic", False)) or bool(worker_tel.get("is_mock", False)):
            err = ServiceWeightsUnavailableError(
                "ERR_WORKER_UNAVAILABLE: motion_extract rejected mock/synthetic worker output (NEG-207-08).",
                agent_fix_hint="Configure a real weight-backed GVHMR worker without is_mock=True.",
            )
            err.error_code = "ERR_WORKER_UNAVAILABLE"
            raise err

        from dervgen_serving._adapter_helpers import format_motion_extract_output

        return format_motion_extract_output(
            res.kinematics,
            inference_backend=f"isolated_worker_{backend}",
            license_id=self.license_id,
        )

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        from dervgen_serving._adapter_helpers import format_motion_extract_synthetic

        return format_motion_extract_synthetic(params)
