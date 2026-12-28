#!/usr/bin/env python3
"""Turnkey Google Colab GPU Experiment Runner for Synapse (E1-E7).

Follows Google Colab and Google Drive SSOT V2.0 Standards:
1. Zero Clutter in MyDrive: Everything under /content/drive/MyDrive/dervgen/.
2. Job Workspace Isolation: /dervgen/work/{user}/synapse/{date}/{job_id}/
   with README.md, job.json, input/, output/, checkpoints/, logs/.
3. Preemption Resilience: Resume-first checkpoint logic with SIGTERM handler.
4. Strict ``real-gpu`` Isolation (PR-M91-02): ZERO mock fallbacks allowed;
   missing CUDA/weights/deps fail closed with Exit Code 30, non-empty
   ``mock_fallbacks_used`` fails closed with Exit Code 40, and unknown
   experiment stages fail closed with Exit Code 50.
"""

from __future__ import annotations

import argparse
import datetime
import importlib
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
    NotImplementedStageError,
    QualityGateError,
    SynapseError,
)
from synapse.fgpp import FGPPSequence, import_fgpp

from scripts._colab_real_gpu import (
    MIN_E3_FRAMES,
    MIN_E4_LORA_STEPS,
    verify_e1_real_gpu,
    verify_e2_real_gpu,
    verify_e3_real_gpu,
    verify_e4_real_gpu,
    verify_e5_real_gpu,
    verify_e6_real_gpu,
    verify_e7_real_gpu,
)

EXPERIMENTS: list[str] = ["e1", "e2", "e3", "e4", "e5", "e6", "e7"]
EXP_CLI_CHOICES: tuple[str, ...] = ("all", "e1", "e2", "e3", "e4", "e5", "e6", "e7")


def detect_gpu_profile() -> dict[str, Any]:
    """Detect CUDA GPU device, VRAM capacity, and recommended Wan 2.1 profile."""
    try:
        torch: Any = importlib.import_module("torch")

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
Synapse Layer 2.5 神经视频生成适配器推理与闭环验证实验 (E1-E7)。

## 2. 关键超参与输入配置 (Configurations)
- **数据集**: FGPP v1.0 Golden Dataset + Orbit Video + Synapse-Bench
- **输出基准**: ACEScg / 7-ch Conditioning / Multi-LoRA / ReconPipeline / Flow-GRPO

## 3. 一键复现命令 (Reproduction)
```bash
python scripts/colab_runner.py --job-dir={job_dir} --mode real-gpu --exp all
```

## 4. 关键指标与结论 (Results & Scorecard)
- *实验运行中...*
""",
            encoding="utf-8",
        )

    job_json_path = job_dir / "job.json"
    if not job_json_path.exists():
        now_iso = datetime.datetime.now(datetime.UTC).isoformat()
        job_info: dict[str, Any] = {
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
            "mock_fallbacks_used": [],
            "exit_code": None,
        }
        job_json_path.write_text(
            json.dumps(job_info, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def audit_real_gpu_report(state: dict[str, Any]) -> None:
    """Fail closed with Exit Code 40 if any mock fallback leaked into a ``real-gpu`` report."""
    if state.get("mode") != "real-gpu":
        return

    found: list[str] = []
    if not isinstance(top_fallbacks := state.get("mock_fallbacks_used"), list):
        found.append("missing_mock_fallbacks_used_field")
    else:
        found.extend(str(item) for item in top_fallbacks if item)
    if state.get("fallback_used") is True:
        found.append("top_level:fallback_used=True")
    completed = state.get("completed", {})
    if isinstance(completed, dict):
        for exp_id, exp_res in completed.items():
            if not isinstance(exp_res, dict):
                continue
            if isinstance(stage_fallbacks := exp_res.get("mock_fallbacks_used"), list):
                found.extend(f"{exp_id}:{item}" for item in stage_fallbacks if item)
            if exp_res.get("fallback_used") is True:
                found.append(f"{exp_id}:fallback_used=True")
            if exp_res.get("mode") in ("mock", "cpu-verify"):
                found.append(f"{exp_id}:mode={exp_res.get('mode')}")
            if exp_res.get("execution_tier") == "mock":
                found.append(f"{exp_id}:execution_tier=mock")

    if found:
        deduped = sorted(set(found))
        raise QualityGateError(
            f"real-gpu audit gate violated: mock fallbacks detected ({deduped}). "
            "real-gpu runs require mock_fallbacks_used == [].",
            agent_fix_hint=(
                "Remove mock fallbacks, provision real CUDA weights/assets, or run with --mode=mock."
            ),
            details={"mock_fallbacks_used": deduped},
        )


def finalize_job_workspace(
    job_dir: Path,
    state: dict[str, Any],
    duration: float,
    status: str = "COMPLETED",
) -> None:
    """Finalize job.json and README.md with metrics, mock audit, and status."""
    if status == "COMPLETED" and state.get("mode") == "real-gpu":
        audit_real_gpu_report(state)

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
        metrics: dict[str, Any] = {}
        for exp, res in state.get("completed", {}).items():
            if isinstance(res, dict):
                metrics[f"{exp}_elapsed_sec"] = res.get("elapsed_sec")
                metrics[f"{exp}_status"] = res.get("status")
        job_info["metrics"] = metrics
        job_info["mock_fallbacks_used"] = list(state.get("mock_fallbacks_used", []))
        err_obj = state.get("error")
        if status == "COMPLETED":
            job_info["exit_code"] = 0
        elif isinstance(err_obj, dict) and isinstance(err_obj.get("exit_code"), int):
            job_info["exit_code"] = int(err_obj["exit_code"])
        else:
            job_info["exit_code"] = 1
        job_json_path.write_text(
            json.dumps(job_info, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    summary_path = job_dir / "output" / "experiment_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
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
            f"- **Mock 回退列表**: `{state.get('mock_fallbacks_used', [])}`",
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


def _validate_experiment_ids(experiments: list[str]) -> None:
    """Reject any unknown or unimplemented experiment stage with Exit Code 50."""
    known = set(EXPERIMENTS)
    unknown = [exp for exp in experiments if exp not in known]
    if unknown:
        raise NotImplementedStageError(
            f"Unknown or unimplemented experiment stage(s): {unknown}. "
            f"Supported stages: {EXPERIMENTS}.",
            agent_fix_hint=(
                f"Specify --exp with one of {list(EXP_CLI_CHOICES)} "
                f"(or implement the missing stage before invoking it)."
            ),
            details={"unknown_stages": unknown, "supported_stages": list(EXPERIMENTS)},
        )


# ---------------------------------------------------------------------------
# Strict real-gpu experiment wrappers (ZERO mocks; delegate to _colab_real_gpu)
# ---------------------------------------------------------------------------


def _verify_e1_real_gpu(
    seq_track_b: FGPPSequence,
    seq_track_a: FGPPSequence,
    checkpoint_dir: Path,
    num_inference_steps: int | None = None,
    wan_model_path: Path | None = None,
) -> dict[str, Any]:
    return verify_e1_real_gpu(
        seq_track_b,
        seq_track_a,
        checkpoint_dir,
        gpu_profile=detect_gpu_profile(),
        has_wan_weights_fn=_has_wan_weights,
        wan_model_path=wan_model_path,
        num_inference_steps=num_inference_steps,
    )


def _verify_e2_real_gpu(
    seq_track_a: FGPPSequence,
    checkpoint_dir: Path,
    *,
    wan_model_path: Path | None = None,
    sam2_url: str | None = None,
    num_inference_steps: int | None = None,
) -> dict[str, Any]:
    return verify_e2_real_gpu(
        seq_track_a,
        checkpoint_dir,
        gpu_profile=detect_gpu_profile(),
        has_wan_weights_fn=_has_wan_weights,
        wan_model_path=wan_model_path,
        sam2_url=sam2_url,
        num_inference_steps=num_inference_steps,
    )


def _verify_e3_real_gpu(
    seq_97f: FGPPSequence,
    checkpoint_dir: Path,
    *,
    wan_model_path: Path | None = None,
    num_inference_steps: int | None = None,
) -> dict[str, Any]:
    return verify_e3_real_gpu(
        seq_97f,
        checkpoint_dir,
        gpu_profile=detect_gpu_profile(),
        has_wan_weights_fn=_has_wan_weights,
        wan_model_path=wan_model_path,
        num_inference_steps=num_inference_steps,
    )


def _verify_e4_real_gpu(
    seq_track_a: FGPPSequence,
    checkpoint_dir: Path,
    *,
    wan_model_path: Path | None = None,
    feature_shards_dir: Path | None = None,
    lora_steps: int = MIN_E4_LORA_STEPS,
) -> dict[str, Any]:
    return verify_e4_real_gpu(
        seq_track_a,
        checkpoint_dir,
        gpu_profile=detect_gpu_profile(),
        has_wan_weights_fn=_has_wan_weights,
        wan_model_path=wan_model_path,
        feature_shards_dir=feature_shards_dir,
        lora_steps=lora_steps,
    )


def _verify_e5_real_gpu(
    checkpoint_dir: Path,
    *,
    wan_model_path: Path | None = None,
    num_inference_steps: int | None = None,
) -> dict[str, Any]:
    return verify_e5_real_gpu(
        checkpoint_dir,
        gpu_profile=detect_gpu_profile(),
        has_wan_weights_fn=_has_wan_weights,
        wan_model_path=wan_model_path,
        num_inference_steps=num_inference_steps,
    )


def _verify_e6_real_gpu(
    checkpoint_dir: Path,
    *,
    video_path: Path | None = None,
) -> dict[str, Any]:
    return verify_e6_real_gpu(
        checkpoint_dir,
        gpu_profile=detect_gpu_profile(),
        video_path=video_path,
    )


def _verify_e7_real_gpu(
    checkpoint_dir: Path,
    *,
    wan_model_path: Path | None = None,
) -> dict[str, Any]:
    return verify_e7_real_gpu(
        checkpoint_dir,
        gpu_profile=detect_gpu_profile(),
        has_wan_weights_fn=_has_wan_weights,
        wan_model_path=wan_model_path,
    )


# ---------------------------------------------------------------------------
# CPU / Mock verification helpers (strictly isolated from real-gpu paths)
# ---------------------------------------------------------------------------


def _verify_e6_mock_twin(
    checkpoint_dir: Path,
    video_path: Path | None = None,
) -> dict[str, Any]:
    """CPU/mock E6 video-to-3D twin smoke check (never called in real-gpu mode)."""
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

    fallbacks: list[str] = ["e6_python_geometry_backend"]
    if video_path is not None:
        frames, meta = load_video_frames(video_path)
        fps = meta.fps
    else:
        fallbacks.append("e6_synthetic_48x48_frames")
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
            [
                np.clip(base + 0.015 * np.sin(0.5 * i + x_grid[..., None]), 0.0, 1.0)
                for i in range(4)
            ],
            axis=0,
        ).astype(np.float32)
        fps = 24.0

    fallbacks.append("e6_procedural_sphere_seed_mesh")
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
        "mode": "mock",
        "execution_tier": "mock",
        "mock_fallbacks_used": fallbacks,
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


def _run_cpu_or_mock_stage(
    exp: str,
    *,
    seq_b: FGPPSequence | None,
    seq_a: FGPPSequence | None,
    seq_b_97f: FGPPSequence | None,
    checkpoint_dir: Path,
    video_path: Path | None,
    effective_mode: str,
) -> dict[str, Any]:
    """Execute a CPU-verify or mock stage by delegating cleanly to ``run_cpu_verification``."""
    import scripts.run_cpu_verification as cpu_ver

    if exp == "e1":
        assert seq_b is not None
        assert seq_a is not None
        res = cpu_ver._verify_e1_conditioning_ablation(seq_b, seq_a)
        fallback_tag = "e1_cpu_mock_video_adapter"
    elif exp == "e2":
        assert seq_a is not None
        res = cpu_ver._verify_e2_style_and_composite(seq_a)
        fallback_tag = "e2_cpu_synthetic_patch"
    elif exp == "e3":
        assert seq_b_97f is not None
        res = cpu_ver._verify_e3_long_horizon_scheduler(seq_b_97f)
        fallback_tag = "e3_cpu_scheduler_only"
    elif exp == "e4":
        assert seq_a is not None
        res = cpu_ver._verify_e4_feature_store_and_multi_lora(seq_a)
        fallback_tag = "e4_cpu_linear_projection_encoder"
    elif exp == "e5":
        res = cpu_ver._verify_e5_whitebox_and_synapse_bench()
        fallback_tag = "e5_cpu_synapse_bench"
    elif exp == "e6":
        cpu_e6_fn = (
            getattr(cpu_ver, "_verify_e6_inverse_digital_twin", None)
            or getattr(cpu_ver, "_verify_e6_native_roundtrip", None)
            or getattr(cpu_ver, "_verify_e6_multiview_recon", None)
        )
        if effective_mode == "cpu-verify" and callable(cpu_e6_fn):
            res = dict(cpu_e6_fn())
            fallback_tag = "e6_cpu_verify"
        else:
            return _verify_e6_mock_twin(checkpoint_dir, video_path=video_path)
    elif exp == "e7":
        res = cpu_ver._verify_e7_rl_augmented_lora()
        fallback_tag = "e7_cpu_rl_closed_loop"
    else:
        raise NotImplementedStageError(
            f"Unknown experiment stage '{exp}' in {effective_mode} mode.",
            agent_fix_hint=f"Use one of {EXPERIMENTS}.",
        )

    out = dict(res)
    out.setdefault("mode", effective_mode)
    out.setdefault("execution_tier", "mock")
    out.setdefault("mock_fallbacks_used", [fallback_tag])
    return out


def _sync_traceboard_to_drive(
    staging_dir: Path | None,
    drive_dir: Path | None,
) -> None:
    """Flush active probe buffers and atomically sync `.tbevt` / `.otlp.jsonl` files to Drive."""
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
    for pattern in ("*.tbevt", "*.otlp.jsonl"):
        for src_evt in staging_dir.glob(pattern):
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
    wan_model_path: Path | None = None,
    feature_shards_dir: Path | None = None,
    sam2_url: str | None = None,
    lora_steps: int = MIN_E4_LORA_STEPS,
) -> dict[str, Any]:
    """Run selected experiments (E1-E7) with per-stage Google Drive checkpointing.

    Args:
        dataset_dir: Root directory containing extracted FGPP golden datasets.
        checkpoint_dir: Directory for persisting experiment state across
            Colab preemptions.
        experiments: List of experiment stage IDs (subset of ``EXPERIMENTS``).
        mode: Execution mode — ``"auto"``, ``"mock"``, ``"cpu-verify"``, or
            ``"real-gpu"`` (strict zero-mock fail-closed CUDA mode).
    """
    _validate_experiment_ids(experiments)

    gpu_profile = detect_gpu_profile()
    from synapse.observability import get_probe, safe_log_scalar, traceboard_stage

    probe = get_probe()
    if probe is not None and probe.active:
        probe.log_config(
            "colab/gpu_profile",
            {str(k): str(v) for k, v in gpu_profile.items()},
        )
        safe_log_scalar("colab/gpu/vram_gb", float(gpu_profile.get("vram_gb", 0.0)))

    mock_fallbacks_used: list[str] = []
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
        if gpu_profile.get("cuda_available", False):
            use_real_gpu = True
        else:
            mock_fallbacks_used.append("auto_fallback_no_cuda")
    elif mode in ("mock", "cpu-verify"):
        mock_fallbacks_used.append(f"explicit_{mode}_mode")
    else:
        raise ContractValidationError(
            f"Unsupported execution mode: {mode!r}.",
            agent_fix_hint="Use --mode with one of: auto, mock, cpu-verify, real-gpu.",
        )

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
                mock_fallbacks_used.append("auto_fallback_missing_diffusers_accelerate")
                use_real_gpu = False
            else:
                raise BackendUnavailableError(
                    f"real-gpu mode requires diffusers and accelerate: {exc}",
                    agent_fix_hint="Install with `pip install 'diffusers>=0.30.0' accelerate`",
                ) from exc

    if (
        use_real_gpu
        and mode == "auto"
        and any(e in ("e1", "e2", "e3", "e4", "e5", "e7") for e in experiments)
    ):
        model_id = (
            str(wan_model_path)
            if wan_model_path is not None
            else (
                os.environ.get("WAN_MODEL_PATH")
                or str(gpu_profile.get("recommended_wan_model", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"))
            )
        )
        if not _has_wan_weights(model_id):
            print(
                f"[auto] Wan weights '{model_id}' not cached locally; falling back to mock mode.",
                file=sys.stderr,
            )
            mock_fallbacks_used.append("auto_fallback_no_wan_weights")
            use_real_gpu = False

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    state_path = checkpoint_dir / "colab_experiment_state.json"
    if state_path.is_file():
        state: dict[str, Any] = json.loads(state_path.read_text(encoding="utf-8"))
        state["mode"] = mode
        existing_fallbacks = state.get("mock_fallbacks_used", [])
        if not isinstance(existing_fallbacks, list):
            existing_fallbacks = []
        state["mock_fallbacks_used"] = sorted(set(existing_fallbacks + mock_fallbacks_used))
    else:
        state = {
            "gpu_profile": gpu_profile,
            "mode": mode,
            "execution_tier": "real_weights" if use_real_gpu else "mock",
            "mock_fallbacks_used": list(mock_fallbacks_used),
            "completed": {},
        }

    def _sigterm_handler(signum: int, frame: Any) -> None:
        _ = frame
        print(f"\n[SIGTERM] Received signal {signum}. Persisting checkpoint state...")
        _persist_state(state_path, state)
        print(f"[SIGTERM] State saved to {state_path}. Exiting gracefully.")
        sys.exit(143)

    signal.signal(signal.SIGTERM, _sigterm_handler)

    # Load FGPP datasets only when E1-E4 are requested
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

    effective_non_gpu_mode = "cpu-verify" if mode == "cpu-verify" else "mock"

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
                            wan_model_path=wan_model_path,
                        )
                    elif exp == "e2":
                        assert seq_a is not None
                        res = _verify_e2_real_gpu(
                            seq_a,
                            checkpoint_dir,
                            wan_model_path=wan_model_path,
                            sam2_url=sam2_url,
                            num_inference_steps=wan_steps,
                        )
                    elif exp == "e3":
                        assert seq_b_97f is not None
                        res = _verify_e3_real_gpu(
                            seq_b_97f,
                            checkpoint_dir,
                            wan_model_path=wan_model_path,
                            num_inference_steps=wan_steps,
                        )
                    elif exp == "e4":
                        assert seq_a is not None
                        res = _verify_e4_real_gpu(
                            seq_a,
                            checkpoint_dir,
                            wan_model_path=wan_model_path,
                            feature_shards_dir=feature_shards_dir,
                            lora_steps=lora_steps,
                        )
                    elif exp == "e5":
                        res = _verify_e5_real_gpu(
                            checkpoint_dir,
                            wan_model_path=wan_model_path,
                            num_inference_steps=wan_steps,
                        )
                    elif exp == "e6":
                        res = _verify_e6_real_gpu(
                            checkpoint_dir,
                            video_path=video_path,
                        )
                    elif exp == "e7":
                        res = _verify_e7_real_gpu(
                            checkpoint_dir,
                            wan_model_path=wan_model_path,
                        )
                    else:
                        raise NotImplementedStageError(
                            f"Unknown experiment stage '{exp}' in real-gpu mode.",
                            agent_fix_hint=f"Supported stages are {EXPERIMENTS}.",
                        )
                else:
                    res = _run_cpu_or_mock_stage(
                        exp,
                        seq_b=seq_b,
                        seq_a=seq_a,
                        seq_b_97f=seq_b_97f,
                        checkpoint_dir=checkpoint_dir,
                        video_path=video_path,
                        effective_mode=effective_non_gpu_mode,
                    )

                elapsed_exp = round(time.time() - t0, 3)
                res["elapsed_sec"] = elapsed_exp
                if exp_stage is not None:
                    exp_stage.log_metric("elapsed_sec", float(elapsed_exp))
                    if res.get("status") == "PASS":
                        exp_stage.set_pass()
                    else:
                        exp_stage.set_fail("experiment_failed")
                safe_log_scalar(f"colab/{exp}/elapsed_sec", float(elapsed_exp), step=exp_idx)
                for mk, mv in res.items():
                    if not isinstance(mv, bool) and isinstance(mv, (int, float)):
                        safe_log_scalar(f"colab/{exp}/{mk}", float(mv), step=exp_idx)

            stage_fallbacks = res.get("mock_fallbacks_used", [])
            if isinstance(stage_fallbacks, list) and stage_fallbacks:
                merged = sorted(
                    set(state.get("mock_fallbacks_used", []))
                    | {str(item) for item in stage_fallbacks if item}
                )
                state["mock_fallbacks_used"] = merged

            state.setdefault("completed", {})[exp] = res
            _persist_state(state_path, state)
            print(f"[CHECKPOINT SAVED] {exp} -> {state_path}")
            if tb_staging_dir is not None:
                from synapse.bench.traceboard_export import export_stage_dict_to_otlp_jsonl

                completed_stages = state.get("completed", {})
                if isinstance(completed_stages, dict):
                    export_stage_dict_to_otlp_jsonl(
                        completed_stages,
                        output_path=tb_staging_dir,
                        run_name="colab-suite",
                        engine="synapse-colab",
                        step=exp_idx,
                        artifact_uris={"colab/checkpoint/json": state_path.resolve().as_uri()},
                    )
            _sync_traceboard_to_drive(tb_staging_dir, tb_drive_dir)
    except BaseException:
        _persist_state(state_path, state)
        raise

    audit_real_gpu_report(state)
    return state


def main(argv: list[str] | None = None) -> int:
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
        default="e1-e7",
        help="Job identifier (e.g. e1-e7, wan21-lora-r32).",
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
        type=str,
        default="all",
        help=f"Which experiment stage(s) to execute. Supported: {', '.join(EXP_CLI_CHOICES)}.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Multi-view / orbit video path for E6 real-video-to-3D twin experiment (required in real-gpu mode).",
    )
    parser.add_argument(
        "--wan-model-path",
        type=Path,
        default=None,
        help="Optional local Diffusers Wan 2.1 model directory (overrides WAN_MODEL_PATH env).",
    )
    parser.add_argument(
        "--feature-shards-dir",
        type=Path,
        default=None,
        help="Optional directory of pre-encoded PR-M88-07 WebDataset .tar feature shards for E4.",
    )
    parser.add_argument(
        "--sam2-url",
        type=str,
        default=None,
        help="Optional Foundary / dervgen_serving SAM2 URL for E2 real-gpu segmentation.",
    )
    parser.add_argument(
        "--lora-steps",
        type=int,
        default=MIN_E4_LORA_STEPS,
        help=f"Number of E4 real-gpu LoRA training steps (minimum {MIN_E4_LORA_STEPS}).",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "mock", "cpu-verify", "real-gpu"],
        default="auto",
        help="Execution mode: auto, mock, cpu-verify, or real-gpu (strict CUDA, zero mocks).",
    )
    parser.add_argument(
        "--auto-release",
        action="store_true",
        default=False,
        help=(
            "Automatically release GPU VRAM and disconnect Colab runtime "
            "after all experiments finish (even on error) to stop GPU billing."
        ),
    )
    parser.add_argument(
        "--wan-steps",
        type=int,
        default=None,
        help="Optional Wan2.1 denoising step override for real-gpu verification (or SYNAPSE_WAN_STEPS env).",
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
    args = parser.parse_args(argv)

    profile = detect_gpu_profile()
    if args.check_env:
        print(json.dumps(profile, indent=2))
        return 0

    if args.bundle.is_file():
        extract_colab_bundle(args.bundle, args.dataset_dir)

    if args.job_dir is not None:
        job_dir = args.job_dir
    else:
        job_dir = drive_root / "work" / args.user / "synapse" / today / args.job_id

    checkpoint_dir = (
        args.checkpoint_dir if args.checkpoint_dir is not None else (job_dir / "checkpoints")
    )

    is_cloud_job = "/drive/" in str(job_dir) or drive_root.exists() or args.job_dir is not None
    if is_cloud_job:
        init_job_workspace(job_dir, args.user, args.job_id, today)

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
    try:
        if args.exp != "all" and args.exp not in EXPERIMENTS:
            raise NotImplementedStageError(
                f"Unknown or unimplemented experiment stage: {args.exp!r}. "
                f"Supported stages: {list(EXP_CLI_CHOICES)}.",
                agent_fix_hint=f"Pass --exp with one of: {', '.join(EXP_CLI_CHOICES)}.",
                details={"requested_exp": args.exp, "supported_choices": list(EXP_CLI_CHOICES)},
            )

        exps = list(EXPERIMENTS) if args.exp == "all" else [args.exp]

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
        if args.wan_model_path is not None:
            suite_kwargs["wan_model_path"] = args.wan_model_path
        if args.feature_shards_dir is not None:
            suite_kwargs["feature_shards_dir"] = args.feature_shards_dir
        if args.sam2_url is not None:
            suite_kwargs["sam2_url"] = args.sam2_url
        if args.lora_steps != MIN_E4_LORA_STEPS:
            suite_kwargs["lora_steps"] = args.lora_steps

        state = run_colab_suite(
            args.dataset_dir,
            checkpoint_dir,
            exps,
            **suite_kwargs,
        )
        audit_real_gpu_report(state)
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
                {
                    "mode": args.mode,
                    "completed": completed_metrics,
                    "error": err.to_json_dict(),
                },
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
                {
                    "mode": args.mode,
                    "completed": completed_metrics_fallback,
                    "error": str(exc),
                },
                t_duration,
                status="FAILED",
            )
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if tb_started:
            try:
                from synapse.observability import shutdown_traceboard

                shutdown_traceboard(status=tb_status)
                print("[traceboard] Telemetry flushed and shut down.")
            except Exception:
                pass
        if tb_staging_dir is not None:
            try:
                _sync_traceboard_to_drive(tb_staging_dir, tb_drive_dir)
            except Exception:
                pass

        if args.auto_release:
            try:
                torch_mod: Any = importlib.import_module("torch")

                if torch_mod.cuda.is_available():
                    torch_mod.cuda.empty_cache()
                    print("[auto-release] GPU VRAM cache cleared.")
            except ImportError:
                pass
            try:
                from google.colab import runtime as colab_runtime

                print("[auto-release] Disconnecting Colab runtime...")
                colab_runtime.unassign()
            except (ImportError, Exception):
                pass


if __name__ == "__main__":
    raise SystemExit(main())
