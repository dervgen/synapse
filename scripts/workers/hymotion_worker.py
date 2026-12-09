#!/usr/bin/env python3
"""Isolated GPU inference worker for Tencent HY-Motion 1.0 (SYN-RFC-0075 / PR-HM03).

Isolates heavy PyTorch / Transformers / Qwen3-8B / CLIP-L / HY-Motion dependencies
out of core ``synapse`` and enforces two-phase sequential VRAM offloading so
``HY-Motion-1.0-Lite`` (0.46B) executes cleanly inside Colab L4's 22.5 GB safe VRAM
budget (``NEG-HM05``):

  Phase 1: Load ``Qwen3-8B`` (4096D) + ``CLIP-ViT-L/14`` (768D) -> encode prompt ->
           immediately move encoders to CPU, delete references, ``torch.cuda.empty_cache()``.
  Phase 2: Load HY-Motion DiT (0.46B / 1.0B) -> run 50-step Euler Flow Matching ODE ->
           denormalize ``o6dp (T, 201)`` -> write JSON response envelope.

Fails closed with ExitCode 30 when CUDA, upstream ``hymotion``, or CAS weights are missing.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Any

EXIT_CONTRACT_ERROR = 10
EXIT_ASSET_MISSING = 20
EXIT_BACKEND_UNAVAILABLE = 30


def _resolve_cas_layout(cas_dir: Path, variant: str) -> dict[str, Path]:
    sub = "HY-Motion-1.0-Lite" if variant == "lite" else "HY-Motion-1.0"
    return {
        "dit_dir": cas_dir / "hy_motion_1_0" / sub,
        "stats_dir": cas_dir / "hy_motion_1_0" / "stats",
        "qwen3_dir": cas_dir / "qwen3_8b",
        "clip_dir": cas_dir / "clip_vit_large_patch14",
    }


def _noop_wooden_mesh(*_args: Any, **_kwargs: Any) -> None:
    """Disable upstream WoodenMesh instantiation inside MotionFlowMatching (NEG-HM04)."""
    return None


def _fail(code: int, message: str) -> int:
    sys.stderr.write(f"[hymotion_worker] ERROR (exit={code}): {message}\n")
    return int(code)


def run_worker(request_path: Path, response_path: Path) -> int:
    """Execute one isolated HY-Motion inference job with two-phase sequential VRAM offload."""
    if not request_path.is_file():
        return _fail(EXIT_ASSET_MISSING, f"Request file not found: {request_path}")

    req: dict[str, Any] = json.loads(request_path.read_text(encoding="utf-8"))
    prompt = str(req.get("prompt", "")).strip()
    num_frames = int(req.get("num_frames", 120))
    if not prompt or num_frames < 20 or num_frames > 360:
        return _fail(
            EXIT_CONTRACT_ERROR,
            f"Invalid prompt or num_frames={num_frames} (expected 20..360; NEG-HM06).",
        )

    variant = str(req.get("variant", "lite")).strip().lower()
    cas_dir = Path(str(req.get("cas_dir") or os.environ.get("DERVGEN_CAS_DIR", "")))
    use_hf = bool(req.get("use_hf_models", False))
    sequential_offload = bool(req.get("sequential_offload", True))
    layout = _resolve_cas_layout(cas_dir, variant)

    if not use_hf:
        missing = [f"{k}={p}" for k, p in layout.items() if not p.exists()]
        if missing:
            return _fail(
                EXIT_BACKEND_UNAVAILABLE,
                "Offline CAS weights missing (USE_HF_MODELS=0): " + ", ".join(missing),
            )

    try:
        import importlib

        torch: Any = importlib.import_module("torch")
    except Exception as exc:
        return _fail(EXIT_BACKEND_UNAVAILABLE, f"PyTorch unavailable in worker env: {exc}")

    if not torch.cuda.is_available():
        return _fail(EXIT_BACKEND_UNAVAILABLE, "CUDA GPU unavailable for HY-Motion inference.")

    try:
        hymotion: Any = importlib.import_module("hymotion")
    except Exception as exc:
        return _fail(
            EXIT_BACKEND_UNAVAILABLE,
            f"Upstream 'hymotion' package unavailable in worker env: {exc}",
        )

    # Phase 1 + Phase 2 sequential offload execution via real upstream MotionFlowMatching
    # (proven on Colab NVIDIA L4: 15.897 GB Phase 1 -> 0.010 GB offload -> 1.846 GB Phase 2)
    # or fallback to legacy T2MRuntime if exposed by a custom wrapper package.
    torch.cuda.reset_peak_memory_stats()
    cfg_yml = layout["dit_dir"] / "config.yml"
    ckpt_file = layout["dit_dir"] / "latest.ckpt"
    if cfg_yml.is_file() and ckpt_file.is_file():
        yaml_mod: Any = importlib.import_module("yaml")
        loaders_mod: Any = importlib.import_module("hymotion.utils.loaders")
        md_mod: Any = importlib.import_module("hymotion.pipeline.motion_diffusion")
        with cfg_yml.open("r", encoding="utf-8") as f_cfg:
            hm_cfg: dict[str, Any] = yaml_mod.safe_load(f_cfg)

        # Phase 1: Qwen3-8B (bf16) + CLIP-ViT-L/14 text encoding -> immediate CPU offload
        os.environ["USE_HF_MODELS"] = "1" if use_hf else "0"
        text_encoder = loaders_mod.load_object(
            hm_cfg["train_pipeline_args"]["text_encoder_module"],
            hm_cfg["train_pipeline_args"]["text_encoder_cfg"],
        ).to("cuda")
        with torch.no_grad():
            vtxt, ctxt, ctxt_len = text_encoder.encode(text=[prompt])
            hs_cpu = {
                "text_vec_raw": vtxt.detach().float().to("cpu"),
                "text_ctxt_raw": ctxt.detach().float().to("cpu"),
                "text_ctxt_raw_length": ctxt_len.detach().to("cpu"),
            }
        torch.cuda.synchronize()
        p1_peak_gb = float(torch.cuda.max_memory_allocated()) / float(1024**3)
        if sequential_offload:
            text_encoder.to("cpu")
            del text_encoder
            gc.collect()
            torch.cuda.empty_cache()

        # Phase 2: HY-Motion DiT (build_text_encoder=False, WoodenMesh disabled per NEG-HM04)
        torch.cuda.reset_peak_memory_stats()
        md_mod.WoodenMesh = _noop_wooden_mesh
        pipe_args = dict(hm_cfg["train_pipeline_args"])
        pipe_args["mean_std_dir"] = str(layout["stats_dir"])
        pipeline = loaders_mod.load_object(
            hm_cfg["train_pipeline"],
            pipe_args,
            network_module=hm_cfg["network_module"],
            network_module_args=hm_cfg["network_module_args"],
        )
        pipeline.load_in_demo(str(ckpt_file), build_text_encoder=False, allow_empty_ckpt=False)
        pipeline.body_model = None
        pipeline = pipeline.to("cuda").eval()
        hs_gpu = {k: v.to("cuda") for k, v in hs_cpu.items()}
        with torch.no_grad():
            out_dict = pipeline.generate(
                text=prompt,
                seed_input=[int(req.get("seed", 42))],
                duration_slider=float(num_frames) / 30.0,
                cfg_scale=float(req.get("cfg_scale", 5.0)),
                hidden_state_dict=hs_gpu,
                length=num_frames,
            )
        torch.cuda.synchronize()
        p2_peak_gb = float(torch.cuda.max_memory_allocated()) / float(1024**3)
        peak_vram_gb = max(p1_peak_gb, p2_peak_gb)
        o6dp_out = out_dict["latent_denorm"][0].detach().cpu().float().numpy()
        del pipeline, hs_gpu
        gc.collect()
        torch.cuda.empty_cache()
    else:
        runtime_cls = getattr(hymotion, "T2MRuntime", None)
        if runtime_cls is None:
            return _fail(
                EXIT_BACKEND_UNAVAILABLE,
                "Neither config.yml/latest.ckpt nor hymotion.T2MRuntime found in worker env.",
            )
        runtime = runtime_cls(
            model_dir=str(layout["dit_dir"]),
            qwen_dir=str(layout["qwen3_dir"]),
            clip_dir=str(layout["clip_dir"]),
            stats_dir=str(layout["stats_dir"]),
            disable_prompt_engineering=bool(req.get("disable_prompt_engineering", True)),
            sequential_offload=sequential_offload,
        )
        o6dp_out = runtime.generate_o6dp(
            prompt=prompt,
            num_frames=num_frames,
            seed=int(req.get("seed", 42)),
            cfg_scale=float(req.get("cfg_scale", 5.0)),
            num_steps=int(req.get("num_steps", 50)),
        )
        peak_vram_gb = float(torch.cuda.max_memory_allocated()) / float(1024**3)
        del runtime
        gc.collect()
        torch.cuda.empty_cache()

    import numpy as np
    from dervgen_serving.schemas import encode_ndarray

    arr = np.asarray(o6dp_out, dtype=np.float32)
    payload = {
        "o6dp": encode_ndarray(arr),
        "inference_backend": f"hymotion_worker_{variant}_cuda",
        "peak_vram_gb": round(peak_vram_gb, 3),
        "sequential_offload": sequential_offload,
    }
    response_path.parent.mkdir(parents=True, exist_ok=True)
    response_path.write_text(json.dumps(payload), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated HY-Motion 1.0 GPU inference worker")
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--response", required=True, type=Path)
    args = parser.parse_args(argv)
    return run_worker(args.request, args.response)


if __name__ == "__main__":
    raise SystemExit(main())
