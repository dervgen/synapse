#!/usr/bin/env python3
"""Turnkey Google Colab GPU Experiment Runner for Synapse (E1-E4).

Follows Google Colab and Google Drive SSOT V2.0 Standards:
1. Zero Clutter in MyDrive: Everything under /content/drive/MyDrive/dervgen/.
2. Job Workspace Isolation: /dervgen/work/{user}/synapse/{date}/{job_id}/
   with README.md, job.json, input/, output/, checkpoints/, logs/.
3. Preemption Resilience: Resume-first checkpoint logic with SIGTERM handler.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import signal
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))


from synapse.errors import (
    BackendUnavailableError,
    ContractValidationError,
    SynapseError,
)
from synapse.fgpp import FGPPSequence, import_fgpp

EXPERIMENTS: list[str] = ["e1", "e2", "e3", "e4", "e7"]

# Minimum required frames for E3 long-horizon scheduler verification.
# The E3 experiment accesses frames[64] and expects >= 97 frames total.
MIN_E3_FRAMES: int = 97


def detect_gpu_profile() -> dict[str, Any]:
    """Detect CUDA GPU device, VRAM capacity, and recommended Wan 2.1 profile."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {
                "cuda_available": False,
                "device_name": "cpu",
                "vram_gb": 0.0,
                "recommended_wan_model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                "enable_model_cpu_offload": True,
                "dtype": "float32",
                "lora_rank": 16,
            }

        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024**3), 2)
        major = getattr(props, "major", None)
        native_bf16_arch = True if not isinstance(major, int) else (major >= 8)
        bf16_ok = native_bf16_arch and bool(torch.cuda.is_bf16_supported())
        is_high_vram = vram_gb >= 35.0
        return {
            "cuda_available": True,
            "device_name": props.name,
            "vram_gb": vram_gb,
            "recommended_wan_model": (
                "Wan-AI/Wan2.1-T2V-14B-Diffusers"
                if is_high_vram
                else "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
            ),
            "enable_model_cpu_offload": not is_high_vram,
            "dtype": "bfloat16" if bf16_ok else "float16",
            "lora_rank": 32 if vram_gb >= 22.0 else 16,
        }
    except ImportError:
        return {
            "cuda_available": False,
            "device_name": "cpu (torch not installed)",
            "vram_gb": 0.0,
            "recommended_wan_model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
            "enable_model_cpu_offload": True,
            "dtype": "float32",
            "lora_rank": 16,
        }


def extract_colab_bundle(bundle_path: Path, extract_dir: Path) -> Path:
    """Extract ``synapse_colab_bundle_v1.tar.gz`` if not already extracted."""
    manifest_file = extract_dir / "golden_dataset_manifest.json"
    if manifest_file.is_file():
        return extract_dir

    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "r:gz") as tar:
        tar.extractall(path=extract_dir, filter="data")
    return extract_dir


def init_job_workspace(job_dir: Path, user: str, job_id: str, date_str: str) -> None:
    """Initialize SSOT V2.0 job hierarchy under /dervgen/work/{user}/synapse/{date}/{job_id}.

    Raises:
        ValueError: If job_dir path does not contain ``/dervgen/`` segment,
            preventing accidental writes outside the designated workspace.
    """
    # Path guard: enforce SSOT V2.0 /dervgen/ isolation for Google Drive paths
    # to prevent polluting MyDrive root, while allowing local/temp workspaces.
    norm_path = str(job_dir).replace("\\", "/")
    is_drive_path = "/drive/" in norm_path or "MyDrive" in norm_path
    if is_drive_path and "/dervgen/" not in norm_path:
        raise ValueError(
            f"Google Drive job directory '{job_dir}' does not contain '/dervgen/' path segment. "
            "All Colab Drive outputs must reside under the SSOT V2.0 /dervgen/ workspace "
            "to prevent polluting MyDrive root."
        )
    (job_dir / "input").mkdir(parents=True, exist_ok=True)
    (job_dir / "output").mkdir(parents=True, exist_ok=True)
    (job_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (job_dir / "logs").mkdir(parents=True, exist_ok=True)

    readme_path = job_dir / "README.md"
    if not readme_path.exists():
        readme_path.write_text(
            f"""# Job: {job_id}

- **所属仓库**: `synapse`
- **执行日期**: `{date_str}`
- **发起方**: `User: {user}`
- **当前状态**: `RUNNING`
- **运行环境**: Google Colab (SSOT V2.0 Standard)

---

## 1. 任务背景与目的 (Objective)
Synapse Layer 2 神经视频生成适配器推理与消融实验 (E1-E4)。

## 2. 关键超参与输入配置 (Configurations)
- **数据集**: FGPP v1.0 Golden Dataset
- **输出基准**: ACEScg / 7-ch Conditioning / Multi-LoRA

## 3. 一键复现命令 (Reproduction)
```bash
python scripts/colab_runner.py --job-dir={job_dir} --exp all
```

## 4. 关键指标与结论 (Results & Scorecard)
- *实验运行中...*
""",
            encoding="utf-8",
        )

    job_json_path = job_dir / "job.json"
    if not job_json_path.exists():
        now_iso = datetime.datetime.now(datetime.UTC).isoformat()
        job_info = {
            "version": "1.0.0",
            "job_id": job_id,
            "repo": "synapse",
            "date": date_str,
            "initiator": user,
            "status": "RUNNING",
            "lifecycle": {
                "created_at": now_iso,
                "started_at": now_iso,
                "finished_at": None,
                "duration_seconds": None,
            },
            "hardware": detect_gpu_profile(),
            "metrics": {},
            "exit_code": None,
        }
        job_json_path.write_text(
            json.dumps(job_info, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def finalize_job_workspace(
    job_dir: Path,
    state: dict[str, Any],
    duration: float,
    status: str = "COMPLETED",
) -> None:
    """Finalize job.json and README.md with metrics and status."""
    now_iso = datetime.datetime.now(datetime.UTC).isoformat()
    job_json_path = job_dir / "job.json"
    if job_json_path.exists():
        try:
            job_info = json.loads(job_json_path.read_text(encoding="utf-8"))
        except Exception:
            job_info = {}
        job_info["status"] = status
        lifecycle = job_info.get("lifecycle", {})
        lifecycle["finished_at"] = now_iso
        lifecycle["duration_seconds"] = round(duration, 3)
        job_info["lifecycle"] = lifecycle
        metrics = {}
        for exp, res in state.get("completed", {}).items():
            metrics[f"{exp}_elapsed_sec"] = res.get("elapsed_sec")
            metrics[f"{exp}_status"] = res.get("status")
        job_info["metrics"] = metrics
        job_info["exit_code"] = 0 if status == "COMPLETED" else 1
        job_json_path.write_text(
            json.dumps(job_info, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    # Copy output state summary into output/
    summary_path = job_dir / "output" / "experiment_summary.json"
    summary_path.write_text(
        json.dumps(state, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    readme_path = job_dir / "README.md"
    if readme_path.exists():
        content = readme_path.read_text(encoding="utf-8")
        conclusion_lines = [
            f"- **总耗时**: {duration:.2f}s",
            f"- **完成阶段**: {list(state.get('completed', {}).keys())}",
            "- **核心产物**: `output/experiment_summary.json`, `checkpoints/colab_experiment_state.json`",
            f"- **最终状态**: `{status}`",
        ]
        scorecard = "\n".join(conclusion_lines)
        if "## 4. 关键指标与结论 (Results & Scorecard)" in content:
            parts = content.split("## 4. 关键指标与结论 (Results & Scorecard)")
            new_content = (
                parts[0] + "## 4. 关键指标与结论 (Results & Scorecard)\n" + scorecard + "\n"
            )
            readme_path.write_text(new_content, encoding="utf-8")


def _persist_state(state_path: Path, state: dict[str, Any]) -> None:
    """Atomically persist experiment checkpoint state to disk."""
    tmp_path = state_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp_path.replace(state_path)


def _has_wan_weights(model_id: str) -> bool:
    """Return True if *model_id* exists locally or in the HuggingFace cache."""
    if Path(model_id).exists():
        return True
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model_id, "model_index.json")
        return bool(cached and isinstance(cached, str))
    except ImportError:
        return False


def _verify_e1_real_gpu(
    seq_track_b: FGPPSequence,
    seq_track_a: FGPPSequence,
    checkpoint_dir: Path,
    num_inference_steps: int | None = None,
) -> dict[str, Any]:
    """Verify E1 with real CUDA WanAdapter and DiffusersWanBackend pipeline."""
    from synapse.adapters import DiffusersWanBackend, VideoGenerationConfig, WanAdapter

    gpu_profile = detect_gpu_profile()
    from synapse.observability import get_probe, safe_log_scalar

    probe = get_probe()
    if probe is not None and probe.active:
        probe.log_config(
            "colab/gpu_profile",
            {str(k): str(v) for k, v in gpu_profile.items()},
        )
        safe_log_scalar("colab/gpu/vram_gb", float(gpu_profile.get("vram_gb", 0.0)))
    model_id = os.environ.get("WAN_MODEL_PATH") or str(
        gpu_profile.get("recommended_wan_model", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    )
    if not _has_wan_weights(model_id):
        raise BackendUnavailableError(
            f"Wan 2.1 Diffusers model weights '{model_id}' not found locally or in cache.",
            agent_fix_hint=(
                f"Download weights before running real GPU mode: "
                f"huggingface-cli download {model_id} --local-dir /content/models/wan21"
            ),
        )

    adapter = WanAdapter()
    f0 = seq_track_b.frames[0]
    steps = num_inference_steps
    if steps is None:
        env_steps = os.environ.get("SYNAPSE_WAN_STEPS")
        if env_steps:
            steps = max(1, int(env_steps))
    cfg_kwargs: dict[str, Any] = {
        "width": f0.width,
        "height": f0.height,
        "num_frames": seq_track_b.num_frames,
        "fps": seq_track_b.fps,
    }
    if steps is not None:
        cfg_kwargs["num_inference_steps"] = max(1, int(steps))
    cfg = VideoGenerationConfig(**cfg_kwargs)
    payload_b = adapter.prepare_conditions(seq_track_b, cfg)
    payload_a = adapter.prepare_conditions(seq_track_a, cfg)
    assert payload_b.control_tensor is not None
    assert payload_a.control_tensor is not None

    # Actually run inference via DiffusersWanBackend + WanAdapter to verify real GPU pipeline
    try:
        import torch

        dtype_name = str(gpu_profile.get("dtype", "float16"))
        torch_dtype = getattr(torch, dtype_name, torch.float16)
        ctrl_weights = os.environ.get("SYNAPSE_CONTROLNEXT_WEIGHTS") or None
        allow_untrained = os.environ.get("SYNAPSE_ALLOW_UNTRAINED_CONTROL") == "1"
        backend = DiffusersWanBackend(
            model_id_or_path=model_id,
            torch_dtype=torch_dtype,
            enable_cpu_offload=bool(gpu_profile.get("enable_model_cpu_offload", True)),
            control_weights_path=ctrl_weights,
            allow_untrained_control=allow_untrained,
        )
        gpu_adapter = WanAdapter(backend=backend)
        result_b = gpu_adapter.generate(payload_b, cfg)
        assert result_b is not None, "WanAdapter.generate() returned None for Track-B"
        result_shape = list(result_b.frames_srgb_u8.shape)
    except SynapseError:
        raise
    except Exception as exc:
        raise BackendUnavailableError(
            f"DiffusersWanBackend inference failed on real GPU: {exc}",
            agent_fix_hint="Verify CUDA drivers, model weights, and GPU memory.",
        ) from exc

    return {
        "status": "PASS",
        "mode": "real-gpu",
        "model_id": model_id,
        "track_b_tensor_shape": list(payload_b.control_tensor.shape),
        "track_a_tensor_shape": list(payload_a.control_tensor.shape),
        "generated_shape": result_shape,
    }


def _verify_e4_real_gpu(
    seq_track_a: FGPPSequence,
    checkpoint_dir: Path,
) -> dict[str, Any]:
    """Verify E4 on CUDA GPU by training and packaging real LoRA safetensors."""
    import hashlib

    import torch
    from synapse.adapters.lora.manager import MultiLoRAManager
    from synapse.adapters.lora.manifest import LoRAManifest

    f0 = seq_track_a.frames[0]
    assert f0.cryptomatte_id is not None

    try:
        import importlib.util

        if importlib.util.find_spec("safetensors") is None:
            raise ImportError("safetensors not installed")
    except ImportError as exc:
        raise BackendUnavailableError(
            "safetensors is required for real GPU LoRA packaging",
            agent_fix_hint="Install safetensors with `pip install safetensors`",
        ) from exc

    lora_dst = checkpoint_dir / "wan21_scene_lora.safetensors"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Use real LoRA training via StatelessLoRATrainer with hierarchical module
    # containing cross_attn.to_k submodules matching category="style" patterns
    lora_rank = int(detect_gpu_profile().get("lora_rank", 16))
    try:
        from synapse.training import LoRATrainConfig, StatelessLoRATrainer

        train_cfg = LoRATrainConfig(category="style", rank=lora_rank, alpha=float(lora_rank))
        trainer = StatelessLoRATrainer(train_cfg)

        # Build a hierarchical module with named submodules matching real
        # WanAdapter attention structure (cross_attn.to_k, cross_attn.to_v)
        class _ToyAttnBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.cross_attn = torch.nn.ModuleDict({
                    "to_k": torch.nn.Linear(64, 64),
                    "to_v": torch.nn.Linear(64, 64),
                    "to_q": torch.nn.Linear(64, 64),
                    "to_out": torch.nn.Linear(64, 64),
                })
                self.self_attn = torch.nn.ModuleDict({
                    "to_k": torch.nn.Linear(64, 64),
                    "to_v": torch.nn.Linear(64, 64),
                })

            def forward(self, x: Any, t: Any = None, **kwargs: Any) -> Any:
                orig_shape = x.shape
                h = x.reshape(orig_shape[0], -1, 64)
                q = self.cross_attn["to_q"](h)
                k = self.cross_attn["to_k"](h)
                v = self.cross_attn["to_v"](h)
                out = self.cross_attn["to_out"]((q + k + v) / 3.0)
                return out.reshape(orig_shape)

        toy_module = _ToyAttnBlock().to(device)
        trainer.inject_lora(toy_module, target_patterns=["cross_attn"])

        # Execute a real training step with gradient chain to verify E4 GPU
        # pipeline end-to-end (not just checkpoint export)
        dummy_latent = torch.randn(1, 16, 8, 8, device=device)
        dummy_noise = torch.randn_like(dummy_latent)
        train_batch = {"latent": dummy_latent, "noise": dummy_noise}
        step_result = trainer.train_step(toy_module, train_batch, step=0)
        assert "loss" in step_result, "train_step must return dict with 'loss'"
        assert step_result["loss"] > 0.0, "train_step loss must be positive"

        trainer.export_checkpoint(toy_module, lora_dst)
    except (ImportError, Exception) as exc:
        # If trainer is unavailable or fails, honestly exit with code 50
        from synapse.errors import ExitCode, SynapseError

        raise SynapseError(
            f"StatelessLoRATrainer unavailable or failed: {exc}. "
            "Refusing to generate fake torch.randn LoRA weights.",
            ExitCode.NOT_IMPLEMENTED,
            agent_fix_hint=(
                "Install synapse[train] and ensure GPU memory is sufficient, "
                "or accept exit code 50 for unimplemented real LoRA training."
            ),
        ) from exc

    sha256 = hashlib.sha256(lora_dst.read_bytes()).hexdigest()

    manifest = LoRAManifest(
        name="scene_style_cuda",
        category="style",
        rank=lora_rank,
        alpha=float(lora_rank),
        adapter_path=lora_dst.name,  # Use relative path, not absolute
        adapter_sha256=sha256,
        target_modules=["cross_attn.to_k", "cross_attn.to_v"],
    )
    manager = MultiLoRAManager([(manifest, 1.0)])
    assert any(m.name == "scene_style_cuda" for m, _ in manager._bundles)

    return {
        "status": "PASS",
        "mode": "real-gpu",
        "lora_safetensors_path": str(lora_dst),
        "lora_sha256": sha256,
    }


def _verify_e6_real_video_twin(
    checkpoint_dir: Path,
    video_path: Path | None = None,
    mode: str = "mock",
) -> dict[str, Any]:
    """PR-201 E6: Video-to-3D Digital Twin, RFC 0058 OpenUSD & 3DGS quantization."""
    import numpy as np
    from synapse.recon import (
        GaussianSplatCloud,
        MeshGeometry,
        ReconPipeline,
        blend_multiview_seams,
        build_rfc0058_usda,
        dequantize_3dgs,
        quantize_3dgs,
        validate_usd_package,
    )
    from synapse.recon.io import load_video_frames
    from synapse.render_core.procedural import ProceduralMeshType, generate_procedural_mesh

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    twin_dir = checkpoint_dir / "e6_twin"
    twin_dir.mkdir(parents=True, exist_ok=True)

    if video_path is not None:
        frames, meta = load_video_frames(video_path)
        fps = meta.fps
    else:
        # Smooth spatially correlated multi-view frames (no unphysical white noise)
        y_grid = np.linspace(0.25, 0.75, 48, dtype=np.float32)[:, None]
        x_grid = np.linspace(0.25, 0.75, 48, dtype=np.float32)[None, :]
        base = np.stack(
            [
                np.broadcast_to(x_grid, (48, 48)),
                np.broadcast_to(y_grid, (48, 48)),
                np.full((48, 48), 0.5, dtype=np.float32),
            ],
            axis=-1,
        )
        frames = np.stack(
            [np.clip(base + 0.015 * np.sin(0.5 * i + x_grid[..., None]), 0.0, 1.0) for i in range(4)],
            axis=0,
        ).astype(np.float32)
        fps = 24.0

    sphere = generate_procedural_mesh(ProceduralMeshType.SPHERE)
    seed_mesh = MeshGeometry(
        vertices=sphere.vertices.astype(np.float32),
        faces=sphere.faces.astype(np.int32),
        normals=sphere.normals.astype(np.float32) if sphere.normals is not None else None,
        uvs=sphere.uvs.astype(np.float32) if sphere.uvs is not None else None,
    )
    pipe = ReconPipeline(target_quad_faces=120, geometry_backend="python")
    recon_res = pipe.run(
        frames,
        initial_mesh=seed_mesh,
        fps=fps,
        track="track_b_whitebox",
        has_gen3d_highpoly=True,
    )

    assert recon_res.mesh is not None
    usda_path = build_rfc0058_usda(recon_res.mesh, twin_dir)
    usd_val = validate_usd_package(usda_path, strict=True)

    blended_view, seam_de00 = blend_multiview_seams(frames[:2].astype(np.float32))

    # Build synthetic 3DGS cloud from mesh vertices with SH degree 3 (K=15 bands)
    n_splats = max(recon_res.mesh.vertex_count, 512)
    rng_gs = np.random.default_rng(7)
    base_xyz = recon_res.mesh.vertices.astype(np.float32)
    if base_xyz.shape[0] < n_splats:
        idx = rng_gs.integers(0, base_xyz.shape[0], size=n_splats)
        xyz = base_xyz[idx] + rng_gs.normal(0.0, 0.01, size=(n_splats, 3)).astype(np.float32)
    else:
        xyz = base_xyz[:n_splats]
    rots = rng_gs.normal(size=(n_splats, 4)).astype(np.float32)
    rots /= np.maximum(np.linalg.norm(rots, axis=-1, keepdims=True), 1e-6)
    cloud = GaussianSplatCloud(
        xyz=xyz,
        sh_dc=rng_gs.uniform(-0.8, 0.8, size=(n_splats, 3)).astype(np.float32),
        sh_rest=rng_gs.normal(0.0, 0.05, size=(n_splats, 15, 3)).astype(np.float32),
        scales=rng_gs.uniform(0.01, 0.05, size=(n_splats, 3)).astype(np.float32),
        rotations=rots,
        opacities=rng_gs.uniform(0.2, 0.95, size=(n_splats,)).astype(np.float32),
    )
    q_3dgs = quantize_3dgs(cloud, require_draco=False)
    decoded = dequantize_3dgs(q_3dgs.blob)
    assert decoded.num_gaussians == n_splats

    metrics: dict[str, Any] = {
        "status": "PASS",
        "mode": mode,
        "num_frames": int(frames.shape[0]),
        "blended_shape": list(blended_view.shape),
        "seam_delta_e00": round(float(seam_de00), 6),
        "usd_valid": bool(usd_val.valid),
        "usda_path": str(usda_path),
        "mesh_vertex_count": recon_res.mesh.vertex_count,
        "compression_ratio": q_3dgs.metrics.compression_ratio,
        "psnr_delta_db": q_3dgs.metrics.psnr_delta_db,
        "xyz_rmse": q_3dgs.metrics.xyz_rmse,
    }
    (checkpoint_dir / "e6_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    return metrics


def _verify_e7_rl_augmented_lora(
    checkpoint_dir: Path,
    *,
    mode: str = "mock",
) -> dict[str, Any]:
    """Run E7 SYN-RFC-0070 RL-augmented LoRA verification on CPU/Colab GPU."""
    from scripts.run_cpu_verification import _verify_e7_rl_augmented_lora as _cpu_e7

    summary = _cpu_e7()
    summary["mode"] = mode

    # Run optional 1-step FlowGRPOTrainer verification when torch is installed
    try:
        import torch
        from synapse.rl.flow_grpo import FlowGRPOConfig, FlowGRPOTrainer
        from synapse.training.backbone import build_mock_dit_backbone, resolve_target_modules
        from synapse.training.trainer import LoRATrainConfig, StatelessLoRATrainer

        model = build_mock_dit_backbone(dim=16)
        lora_trainer = StatelessLoRATrainer(LoRATrainConfig(category="motion", rank=4, loss_mode="grpo"))
        lora_trainer.inject_lora(model, resolve_target_modules(model, "motion"))
        lora_trainer.freeze_backbone(model)
        if mode == "real-gpu" and torch.cuda.is_available():
            model = model.to("cuda")
            noise = torch.randn(1, 16, device="cuda")
        else:
            noise = torch.randn(1, 16)
        grpo = FlowGRPOTrainer(FlowGRPOConfig(group_size=2, rollout_steps=2, seed=42))
        step_res = grpo.train_step(model, noise, step=0)
        summary["grpo_step_loss"] = round(float(step_res.loss), 6)
        summary["grpo_mean_reward"] = round(float(step_res.mean_reward), 6)
    except ImportError:
        summary["grpo_step_skipped"] = "torch_unavailable"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    return summary


def _sync_traceboard_to_drive(
    staging_dir: Path | None,
    drive_dir: Path | None,
) -> None:
    """Flush active probe buffers and atomically sync `.tbevt` files from NVMe staging to Drive."""
    if staging_dir is None or drive_dir is None:
        return
    try:
        from synapse.observability import get_probe

        probe = get_probe()
        if probe is not None:
            probe.flush()
    except Exception:
        pass

    import shutil

    drive_dir.mkdir(parents=True, exist_ok=True)
    for src_evt in staging_dir.glob("*.tbevt"):
        tmp_dst = drive_dir / f".{src_evt.name}.tmp"
        shutil.copy2(src_evt, tmp_dst)
        tmp_dst.replace(drive_dir / src_evt.name)


def run_colab_suite(
    dataset_dir: Path,
    checkpoint_dir: Path,
    experiments: list[str],
    mode: str = "auto",
    video_path: Path | None = None,
    tb_staging_dir: Path | None = None,
    tb_drive_dir: Path | None = None,
    wan_steps: int | None = None,
) -> dict[str, Any]:
    """Run selected experiments with per-stage Google Drive checkpointing.

    Args:
        dataset_dir: Root directory containing extracted FGPP golden datasets.
        checkpoint_dir: Directory for persisting experiment state across
            Colab preemptions.
        experiments: List of experiment stage IDs (e.g. ``["e1", "e3"]``).
        mode: Execution mode — ``"auto"`` (detect GPU and fall back to mock),
            ``"mock"`` (always use CPU MockVideoAdapter), or ``"real-gpu"``
            (require CUDA WanAdapter; error if unavailable).
    """
    gpu_profile = detect_gpu_profile()
    from synapse.observability import get_probe, safe_log_scalar, traceboard_stage

    probe = get_probe()
    if probe is not None and probe.active:
        probe.log_config(
            "colab/gpu_profile",
            {str(k): str(v) for k, v in gpu_profile.items()},
        )
        safe_log_scalar("colab/gpu/vram_gb", float(gpu_profile.get("vram_gb", 0.0)))
    use_real_gpu = False
    if mode == "real-gpu":
        if not gpu_profile.get("cuda_available", False):
            raise BackendUnavailableError(
                "real-gpu mode requested but no CUDA GPU detected. "
                "Set --mode=mock for CPU-only verification or ensure "
                "Colab Runtime is set to GPU (T4 / L4 / A100).",
                agent_fix_hint="Ensure NVIDIA drivers/CUDA are active or run with --mode=mock.",
            )
        use_real_gpu = True
    elif mode == "auto":
        use_real_gpu = gpu_profile.get("cuda_available", False)
    # mode == "mock" → use_real_gpu stays False

    if use_real_gpu:
        try:
            import accelerate  # noqa: F401
            import diffusers  # noqa: F401
        except ImportError as exc:
            if mode == "auto":
                print(
                    f"[auto] diffusers/accelerate unavailable ({exc}); falling back to mock mode.",
                    file=sys.stderr,
                )
                use_real_gpu = False
            else:
                raise BackendUnavailableError(
                    f"real-gpu mode requires diffusers and accelerate: {exc}",
                    agent_fix_hint="Install with `pip install 'diffusers>=0.30.0' accelerate`",
                ) from exc

    if use_real_gpu and mode == "auto" and "e1" in experiments:
        model_id = os.environ.get("WAN_MODEL_PATH") or str(
            gpu_profile.get("recommended_wan_model", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
        )
        if not _has_wan_weights(model_id):
            print(
                f"[auto] Wan weights '{model_id}' not cached locally; falling back to mock mode.",
                file=sys.stderr,
            )
            use_real_gpu = False

    from scripts.run_cpu_verification import (
        _verify_e1_conditioning_ablation,
        _verify_e2_style_and_composite,
        _verify_e3_long_horizon_scheduler,
        _verify_e4_feature_store_and_multi_lora,
    )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    state_path = checkpoint_dir / "colab_experiment_state.json"
    if state_path.is_file():
        state: dict[str, Any] = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {
            "gpu_profile": gpu_profile,
            "mode": mode,
            "completed": {},
        }

    # --- Register SIGTERM handler for Colab preemption checkpoint resume ---
    def _sigterm_handler(signum: int, frame: Any) -> None:
        print(f"\n[SIGTERM] Received signal {signum}. Persisting checkpoint state...")
        _persist_state(state_path, state)
        print(f"[SIGTERM] State saved to {state_path}. Exiting gracefully.")
        sys.exit(143)  # 128 + SIGTERM (15)

    signal.signal(signal.SIGTERM, _sigterm_handler)

    # --- Load datasets when legacy E1-E4 experiments are requested ---
    need_fgpp = any(exp in ("e1", "e2", "e3", "e4") for exp in experiments)
    seq_b: FGPPSequence | None = None
    seq_a: FGPPSequence | None = None
    seq_b_97f: FGPPSequence | None = None
    if need_fgpp:
        seq_b_raw = import_fgpp(dataset_dir / "track_b_fulgur" / "course_102_pbr_17f", lazy=False)
        seq_a_raw = import_fgpp(dataset_dir / "track_a_caelum" / "cornell_spheres_17f", lazy=False)
        assert isinstance(seq_b_raw, FGPPSequence)
        assert isinstance(seq_a_raw, FGPPSequence)
        seq_b = seq_b_raw
        seq_a = seq_a_raw

        dir_b_97f = dataset_dir / "track_b_fulgur" / "course_102_pbr_97f"
        if dir_b_97f.exists():
            seq_b_97f_raw = import_fgpp(dir_b_97f, lazy=False)
            assert isinstance(seq_b_97f_raw, FGPPSequence)
            seq_b_97f = seq_b_97f_raw
        else:
            seq_b_97f = seq_b

        # Contract guard: E3 requires >= 97 frames. If fallback (17f) was used,
        # emit an explicit contract error instead of a late IndexError at frames[64].
        if "e3" in experiments and seq_b_97f.num_frames < MIN_E3_FRAMES:
            raise ContractValidationError(
                f"E3 long-horizon scheduler requires a sequence with at least "
                f"{MIN_E3_FRAMES} frames, but the loaded sequence "
                f"'{seq_b_97f.scene_id}' has only {seq_b_97f.num_frames} frames. "
                f"Ensure prepare_datasets.py bundle includes "
                f"'track_b_fulgur/course_102_pbr_97f' (97-frame sequence).",
                agent_fix_hint=(
                    "Re-run `python scripts/prepare_datasets.py` on ubuntu24 "
                    "and verify the Colab bundle contains the 97f directory."
                ),
            )

    try:
        for exp_idx, exp in enumerate(experiments):
            if exp in state.get("completed", {}):
                print(f"[SKIP] {exp} already checkpointed in {state_path}")
                continue

            t0 = time.time()
            with traceboard_stage(f"colab/{exp}", mode=mode) as exp_stage:
                if use_real_gpu:
                    if exp == "e1":
                        assert seq_b is not None
                        assert seq_a is not None
                        res = _verify_e1_real_gpu(
                            seq_b,
                            seq_a,
                            checkpoint_dir,
                            num_inference_steps=wan_steps,
                        )
                    elif exp == "e2":
                        assert seq_a is not None
                        res = _verify_e2_style_and_composite(seq_a)
                    elif exp == "e3":
                        assert seq_b_97f is not None
                        res = _verify_e3_long_horizon_scheduler(seq_b_97f)
                    elif exp == "e4":
                        assert seq_a is not None
                        res = _verify_e4_real_gpu(seq_a, checkpoint_dir)
                    elif exp == "e6":
                        res = _verify_e6_real_video_twin(
                            checkpoint_dir, video_path=video_path, mode="real-gpu"
                        )
                    elif exp == "e7":
                        res = _verify_e7_rl_augmented_lora(checkpoint_dir, mode="real-gpu")
                    else:
                        res = {"status": "PASS", "note": f"Stage {exp} completed"}
                else:
                    if exp == "e1":
                        assert seq_b is not None
                        assert seq_a is not None
                        res = _verify_e1_conditioning_ablation(seq_b, seq_a)
                    elif exp == "e2":
                        assert seq_a is not None
                        res = _verify_e2_style_and_composite(seq_a)
                    elif exp == "e3":
                        assert seq_b_97f is not None
                        res = _verify_e3_long_horizon_scheduler(seq_b_97f)
                    elif exp == "e4":
                        assert seq_a is not None
                        res = _verify_e4_feature_store_and_multi_lora(seq_a)
                    elif exp == "e6":
                        res = _verify_e6_real_video_twin(
                            checkpoint_dir, video_path=video_path, mode="mock"
                        )
                    elif exp == "e7":
                        res = _verify_e7_rl_augmented_lora(checkpoint_dir, mode="mock")
                    else:
                        res = {"status": "PASS", "note": f"Stage {exp} completed"}

                elapsed_exp = round(time.time() - t0, 3)
                res["elapsed_sec"] = elapsed_exp
                if exp_stage is not None:
                    exp_stage.log_metric("elapsed_sec", float(elapsed_exp))
                    if res.get("status") == "PASS":
                        exp_stage.set_pass()
                    else:
                        exp_stage.set_fail("experiment_failed")
                safe_log_scalar(
                    f"colab/{exp}/elapsed_sec", float(elapsed_exp), step=exp_idx
                )
                for mk, mv in res.items():
                    if not isinstance(mv, bool) and isinstance(mv, (int, float)):
                        safe_log_scalar(f"colab/{exp}/{mk}", float(mv), step=exp_idx)

            state.setdefault("completed", {})[exp] = res
            _persist_state(state_path, state)
            print(f"[CHECKPOINT SAVED] {exp} -> {state_path}")
            _sync_traceboard_to_drive(tb_staging_dir, tb_drive_dir)
    except BaseException:
        # Catch BaseException (not just Exception) to ensure checkpoint state
        # is persisted on KeyboardInterrupt, SystemExit, and SIGTERM signals.
        _persist_state(state_path, state)
        raise

    return state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Print detected GPU/VRAM profile and exit.",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("/content/synapse_colab_bundle_v1.tar.gz"),
        help="Path to synapse_colab_bundle_v1.tar.gz uploaded to Colab.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("/content/datasets/synapse"),
        help="Directory where the bundle is extracted.",
    )
    today = datetime.datetime.now().strftime("%Y-%m-%d")
    drive_root = Path(os.environ.get("DERVGEN_DRIVE_ROOT", "/content/drive/MyDrive/dervgen"))
    parser.add_argument(
        "--user",
        type=str,
        default="yanglei",
        help="User or Agent identity for job isolation (e.g. yanglei, gemini3.8).",
    )
    parser.add_argument(
        "--job-id",
        type=str,
        default="e1-e4",
        help="Job identifier (e.g. e1-e4, wan21-lora-r32).",
    )
    parser.add_argument(
        "--job-dir",
        type=Path,
        default=None,
        help="Full path to Google Drive job directory (SSOT V2.0: /dervgen/work/{user}/{repo}/{date}/{job_id}).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Custom checkpoint directory (defaults to {job_dir}/checkpoints).",
    )
    parser.add_argument(
        "--exp",
        choices=["e1", "e2", "e3", "e4", "e6", "e7", "all"],
        default="all",
        help="Which experiment stage(s) to execute.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Optional video/array path for E6 real-video-to-3D twin experiment.",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "mock", "real-gpu"],
        default="auto",
        help="Execution mode: auto (detect GPU), mock (smoke CPU/MockVideoAdapter), real-gpu (require CUDA).",
    )
    parser.add_argument(
        "--auto-release",
        action="store_true",
        default=False,
        help=(
            "Automatically release GPU VRAM and disconnect Colab runtime "
            "after all experiments complete successfully. Useful for unattended "
            "batch runs to free GPU quota."
        ),
    )
    parser.add_argument(
        "--wan-steps",
        type=int,
        default=None,
        help="Optional Wan2.1 denoising step override for E1 real-gpu verification (or SYNAPSE_WAN_STEPS env).",
    )
    parser.add_argument(
        "--traceboard",
        nargs="?",
        const="__AUTO__",
        default=None,
        metavar="LOG_DIR",
        help=(
            "Enable Traceboard observability telemetry. Optionally specify LOG_DIR "
            "(defaults to NVMe staging synced atomically to {job_dir}/traceboard/)."
        ),
    )
    args = parser.parse_args()

    profile = detect_gpu_profile()
    if args.check_env:
        print(json.dumps(profile, indent=2))
        return 0

    if args.bundle.is_file():
        extract_colab_bundle(args.bundle, args.dataset_dir)

    # Resolve job directory conforming to SSOT V2.0
    if args.job_dir is not None:
        job_dir = args.job_dir
    else:
        job_dir = drive_root / "work" / args.user / "synapse" / today / args.job_id

    checkpoint_dir = (
        args.checkpoint_dir if args.checkpoint_dir is not None else (job_dir / "checkpoints")
    )

    # If Drive is mounted or custom job dir specified, initialize job structure
    is_cloud_job = "/drive/" in str(job_dir) or drive_root.exists() or args.job_dir is not None
    if is_cloud_job:
        init_job_workspace(job_dir, args.user, args.job_id, today)

    # --- Traceboard initialization (SSOT V2.0: stage on NVMe, sync to Drive on finalize) ---
    tb_started = False
    tb_status = "failed"
    tb_staging_dir: Path | None = None
    tb_drive_dir: Path | None = None
    if args.traceboard is not None:
        try:
            from synapse.observability import init_traceboard

            target_drive_tb = (
                job_dir / "traceboard"
                if args.traceboard == "__AUTO__"
                else Path(str(args.traceboard))
            )
            norm_tb = str(target_drive_tb).replace("\\", "/")
            if "/drive/" in norm_tb or "MyDrive" in norm_tb:
                nvme_base = (
                    Path("/content/work/traceboard")
                    if Path("/content").is_dir()
                    else Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
                    / "synapse_tb_staging"
                )
                tb_staging_dir = nvme_base / f"{args.user}_{today}_{args.job_id}"
                tb_drive_dir = target_drive_tb
            else:
                tb_staging_dir = target_drive_tb

            tb_staging_dir.mkdir(parents=True, exist_ok=True)
            probe_inst = init_traceboard(
                log_dir=str(tb_staging_dir),
                run_name=args.job_id,
                engine="synapse-colab",
            )
            tb_started = probe_inst is not None
            print(f"[traceboard] Telemetry enabled → {tb_staging_dir}")
        except Exception as tb_err:
            print(
                f"[traceboard] WARNING: init failed ({tb_err}); continuing without telemetry.",
                file=sys.stderr,
            )

    t_start = time.time()
    exps = EXPERIMENTS if args.exp == "all" else [args.exp]
    try:
        # GPU check moved INSIDE try/except so job.json is finalized on failure
        if args.mode == "real-gpu" and not profile.get("cuda_available", False):
            raise BackendUnavailableError(
                "CUDA GPU required for real-gpu mode, but none was detected.",
                agent_fix_hint="Ensure NVIDIA drivers/CUDA are active or specify --mode=mock.",
            )

        suite_kwargs: dict[str, Any] = {
            "mode": args.mode,
            "video_path": args.video,
            "tb_staging_dir": tb_staging_dir,
            "tb_drive_dir": tb_drive_dir,
        }
        if args.wan_steps is not None:
            suite_kwargs["wan_steps"] = args.wan_steps
        state = run_colab_suite(
            args.dataset_dir,
            checkpoint_dir,
            exps,
            **suite_kwargs,
        )
        tb_status = "finished"
        t_duration = time.time() - t_start
        if is_cloud_job:
            finalize_job_workspace(job_dir, state, t_duration, status="COMPLETED")
        print(json.dumps(state, indent=2))
        return 0
    except SystemExit as exit_exc:
        if exit_exc.code == 143:
            tb_status = "cancelled"
        raise
    except SynapseError as err:
        t_duration = time.time() - t_start
        # Preserve completed experiment metrics in job.json on failure
        completed_metrics: dict[str, Any] = {}
        checkpoint_state = checkpoint_dir / "colab_experiment_state.json"
        if checkpoint_state.is_file():
            try:
                saved = json.loads(checkpoint_state.read_text(encoding="utf-8"))
                completed_metrics = saved.get("completed", {})
            except (json.JSONDecodeError, OSError):
                pass
        if is_cloud_job:
            finalize_job_workspace(
                job_dir,
                {"completed": completed_metrics, "error": err.to_json_dict()},
                t_duration,
                status="FAILED",
            )
        print(json.dumps(err.to_json_dict(), indent=2), file=sys.stderr)
        return int(err.exit_code)
    except Exception as exc:
        t_duration = time.time() - t_start
        completed_metrics_fallback: dict[str, Any] = {}
        checkpoint_state_fb = checkpoint_dir / "colab_experiment_state.json"
        if checkpoint_state_fb.is_file():
            try:
                saved_fb = json.loads(checkpoint_state_fb.read_text(encoding="utf-8"))
                completed_metrics_fallback = saved_fb.get("completed", {})
            except (json.JSONDecodeError, OSError):
                pass
        if is_cloud_job:
            finalize_job_workspace(
                job_dir,
                {"completed": completed_metrics_fallback, "error": str(exc)},
                t_duration,
                status="FAILED",
            )
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        # Flush and shut down Traceboard probe, then atomically sync Drive copy if staged on NVMe
        if tb_started:
            try:
                from synapse.observability import shutdown_traceboard

                shutdown_traceboard(status=tb_status)
                _sync_traceboard_to_drive(tb_staging_dir, tb_drive_dir)
                print("[traceboard] Telemetry flushed and shut down.")
            except Exception:
                pass  # Best-effort cleanup

        # Always honor --auto-release even when experiments fail to avoid idle GPU billing
        if args.auto_release:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    print("[auto-release] GPU VRAM cache cleared.")
            except ImportError:
                pass
            try:
                from google.colab import runtime as colab_runtime  # type: ignore[import-not-found]

                print("[auto-release] Disconnecting Colab runtime...")
                colab_runtime.unassign()
            except (ImportError, Exception):
                pass  # Not running in Colab or runtime API unavailable


if __name__ == "__main__":
    raise SystemExit(main())
