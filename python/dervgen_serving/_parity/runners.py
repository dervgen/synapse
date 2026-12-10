"""Offline-library vs loopback HTTP ``dervgen-serving`` parity & CUDA VRAM LRU stress suite.

Implements PLAN-M91 PR-M91-03:
- Offline in-process library inference vs loopback HTTP ``dervgen-serving`` numerical parity
  across all 5 required service families:
  1. ``sam2``: foreground mask IoU >= 0.995
  2. ``dinov2_embed``: L2-normalized embedding cosine similarity >= 0.9999
  3. ``trellis2_4b`` (route ``/v1/trellis2``): exported mesh Chamfer distance <= 0.5 mm
     (0.0005 m) and vertex-count relative delta <= 1%
  4. ``diffusion_renderer`` / ``open_delight``: 4D ``albedo`` / ``normal`` / ``depth``
     PSNR >= 42.0 dB
  5. ``gvhmr_motion`` / ``wham_comm``: world-space root trajectory & joint rotation
     error < 1e-3 rad
- Real CUDA VRAM LRU eviction & zero-leak stress test (``run_cuda_vram_lru_stress``):
  rotates 4+ heavy models across ``--vram-cycles`` (default 3) via loopback HTTP,
  asserting real ``VRAMBudgetManager`` evictions + ``torch.cuda.empty_cache()``,
  zero ``CUDA OutOfMemoryError``, and resident ``torch.cuda.memory_allocated()`` drift
  < 128 MiB.
- Strict fail-closed behavior in ``--mode real-gpu``: exits with code ``30``
  (``ExitCode.BACKEND_UNAVAILABLE``) and structured ``agent_fix_hint`` whenever CUDA or
  real upstream serving weights/packages are unavailable. Never substitutes synthetic
  parity scores for real GPU execution.
- Explicit ``--mode dry-run`` contract & wiring verification mode (clearly tagged
  ``"mode": "dry-run"`` and ``"real_gpu_verified": false``) exercising loopback HTTP
  server startup/health/schema, all 5 parity evaluators, and ``VRAMBudgetManager``
  multi-cycle eviction math on CPU.
"""

from __future__ import annotations

import gc
import importlib
import importlib.util
from pathlib import Path
from typing import Any, Literal

import numpy as np
from synapse.errors import (
    BackendUnavailableError,
    ContractValidationError,
)

from dervgen_serving._parity.loopback import (
    LoopbackServerHandle,
    _assert_non_mock_http_response,
    _extract_motion_parity_components,
    _is_cuda_oom_http_error,
    _make_probe_rgb_frame,
    _make_probe_video_clip,
    _seed_everything,
    compute_motion_parity_error,
    evaluate_vram_leak_drift,
    http_post_json,
    probe_cuda_runtime,
    run_loopback_serving_server,
)
from dervgen_serving._parity.metrics import (
    VRAM_MAX_DRIFT_MIB,
    compute_aov_psnr_db,
    compute_cosine_similarity,
    compute_mesh_parity_metrics,
)
from dervgen_serving.schemas import decode_ndarray, encode_ndarray
from dervgen_serving.server import ServingEngine
from dervgen_serving.studio_adapters import ReconModelRunnerRegistry
from dervgen_serving.vram_manager import VRAMBudgetManager


def _run_real_dinov2_parity(
    handle: LoopbackServerHandle,
    *,
    seed: int,
) -> dict[str, Any]:
    torch = importlib.import_module("torch")
    adapter = handle.engine.adapters["dinov2_embed"]
    source = getattr(adapter, "_find_dinov2_weights_source", lambda: None)()
    if source is None:
        raise BackendUnavailableError(
            "Real DINOv2 ViT-B/14 weights unavailable for real-gpu parity.",
            agent_fix_hint=(
                "Set SYNAPSE_DINOV2_WEIGHTS_DIR or mount facebook/dinov2-base under "
                f"{handle.engine.cas_dir / 'dinov2_embed'}."
            ),
        )

    from synapse.recon.donor_probe_router import (
        _extract_cls_features_from_output,
        _load_dinov2_vitb14_model,
        _prepare_dinov2_batch,
    )

    frame_f32 = _make_probe_rgb_frame(height=224, width=224, seed=seed).astype(np.float32) / 255.0
    _seed_everything(seed)
    device, vit = _load_dinov2_vitb14_model(torch, source)
    try:
        batch = _prepare_dinov2_batch(torch, [frame_f32])
        with torch.no_grad():
            raw_out = vit(batch.to(device))
            feats = _extract_cls_features_from_output(torch, raw_out)
            ref_vec = feats[0].detach().float().cpu().numpy().astype(np.float32)
        ref_vec = ref_vec / float(np.linalg.norm(ref_vec))
    finally:
        del vit
        VRAMBudgetManager._default_cuda_cleanup()

    _seed_everything(seed)
    payload = {
        "inputs": {"image": encode_ndarray(frame_f32)},
        "params": {},
    }
    status, body = http_post_json(handle.host, handle.port, "/v1/dinov2_embed", payload)
    outputs = _assert_non_mock_http_response("dinov2_embed", status, body)
    http_vec = np.asarray(outputs["embedding_768"], dtype=np.float32)
    metric = compute_cosine_similarity(ref_vec, http_vec)
    return {
        "family_id": "dinov2_embed",
        "http_service": "dinov2_embed",
        "real_gpu_verified": metric.passed,
        "passed": metric.passed,
        "metrics": metric.to_dict(),
        "inference_backend": outputs.get("inference_backend", "unknown"),
    }


def _run_real_trellis2_parity(
    handle: LoopbackServerHandle,
    *,
    seed: int,
) -> dict[str, Any]:
    svc_dir = handle.engine.cas_dir / "trellis2"
    model_dir = svc_dir if svc_dir.is_dir() else None
    if not ReconModelRunnerRegistry.is_native_runtime_available("trellis2", model_dir=model_dir):
        raise BackendUnavailableError(
            "Real TRELLIS.2-4B native package/worker unavailable for real-gpu parity.",
            agent_fix_hint=(
                "Install 'trellis' and mount microsoft/TRELLIS.2 weights under "
                f"{svc_dir}, or set DERVGEN_RECON_WORKER_TRELLIS2."
            ),
        )

    frame = _make_probe_rgb_frame(height=256, width=256, seed=seed)
    inputs = {"image": encode_ndarray(frame)}
    params: dict[str, Any] = {"seed": seed, "strict_real_3d": True}

    _seed_everything(seed)
    ref_out = ReconModelRunnerRegistry.run_real_3d("trellis2", model_dir, inputs, params)
    ref_verts = decode_ndarray(ref_out["vertices"], dtype=np.float32)
    VRAMBudgetManager._default_cuda_cleanup()

    _seed_everything(seed)
    status, body = http_post_json(
        handle.host,
        handle.port,
        "/v1/trellis2",
        {"inputs": inputs, "params": params},
    )
    outputs = _assert_non_mock_http_response("trellis2", status, body)
    http_verts = decode_ndarray(outputs["vertices"], dtype=np.float32)
    metric = compute_mesh_parity_metrics(ref_verts, http_verts)
    return {
        "family_id": "trellis2_4b",
        "http_service": "trellis2",
        "real_gpu_verified": metric.passed,
        "passed": metric.passed,
        "metrics": metric.to_dict(),
        "inference_backend": outputs.get("inference_backend", "unknown"),
    }


def _resolve_active_service_from_candidates(
    cas_dir: Path,
    candidates: tuple[str, ...],
) -> tuple[str | None, Path | None]:
    for name in candidates:
        svc_dir = cas_dir / name
        model_dir = svc_dir if svc_dir.is_dir() else None
        if ReconModelRunnerRegistry.is_native_runtime_available(name, model_dir=model_dir):
            return name, model_dir
    return None, None


def _run_real_diffusion_renderer_parity(
    handle: LoopbackServerHandle,
    *,
    seed: int,
) -> dict[str, Any]:
    active_svc, model_dir = _resolve_active_service_from_candidates(
        handle.engine.cas_dir,
        ("diffusion_renderer", "open_delight", "delight_open"),
    )
    if active_svc is None:
        raise BackendUnavailableError(
            "Real DiffusionRenderer / OpenDelight runtime unavailable for real-gpu parity.",
            agent_fix_hint=(
                "Configure DERVGEN_RECON_WORKER_DIFFUSION_RENDERER or "
                "DERVGEN_RECON_WORKER_DELIGHT_OPEN / native weights under "
                f"{handle.engine.cas_dir}."
            ),
        )

    clip = _make_probe_video_clip(num_frames=4, height=128, width=128, seed=seed)
    inputs = {"frames": encode_ndarray(clip)}
    params: dict[str, Any] = {
        "mode": "inverse",
        "seed": seed,
        "strict_real_3d": True,
        "allow_non_commercial": True,
    }

    _seed_everything(seed)
    ref_out = ReconModelRunnerRegistry.run_real_3d(active_svc, model_dir, inputs, params)
    ref_aovs = {
        "albedo": decode_ndarray(ref_out["albedo"], dtype=np.float32),
        "normal": decode_ndarray(ref_out.get("normal", ref_out.get("normals")), dtype=np.float32),
        "depth": decode_ndarray(ref_out["depth"], dtype=np.float32),
    }
    VRAMBudgetManager._default_cuda_cleanup()

    _seed_everything(seed)
    status, body = http_post_json(
        handle.host,
        handle.port,
        f"/v1/{active_svc}",
        {"inputs": inputs, "params": params},
    )
    outputs = _assert_non_mock_http_response(active_svc, status, body)
    http_aovs = {
        "albedo": decode_ndarray(outputs["albedo"], dtype=np.float32),
        "normal": decode_ndarray(outputs.get("normal", outputs.get("normals")), dtype=np.float32),
        "depth": decode_ndarray(outputs["depth"], dtype=np.float32),
    }
    metric = compute_aov_psnr_db(ref_aovs, http_aovs)
    return {
        "family_id": "diffusion_renderer",
        "http_service": active_svc,
        "real_gpu_verified": metric.passed,
        "passed": metric.passed,
        "metrics": metric.to_dict(),
        "inference_backend": outputs.get("inference_backend", "unknown"),
    }


def _run_real_motion_parity(
    handle: LoopbackServerHandle,
    *,
    seed: int,
) -> dict[str, Any]:
    active_svc, model_dir = _resolve_active_service_from_candidates(
        handle.engine.cas_dir,
        ("gvhmr_motion", "wham_comm"),
    )
    if active_svc is None:
        raise BackendUnavailableError(
            "Real GVHMR / WHAM-Comm runtime unavailable for real-gpu parity.",
            agent_fix_hint=(
                "Configure DERVGEN_RECON_WORKER_GVHMR_MOTION / DERVGEN_RECON_WORKER_WHAM_COMM "
                f"or mount native weights under {handle.engine.cas_dir}."
            ),
        )

    clip = _make_probe_video_clip(num_frames=8, height=128, width=128, seed=seed)
    inputs = {"frames": encode_ndarray(clip)}
    params: dict[str, Any] = {
        "seed": seed,
        "strict_real_3d": True,
        "allow_non_commercial": True,
    }

    _seed_everything(seed)
    ref_out = ReconModelRunnerRegistry.run_real_3d(active_svc, model_dir, inputs, params)
    ref_root, ref_rot = _extract_motion_parity_components(ref_out)
    VRAMBudgetManager._default_cuda_cleanup()

    _seed_everything(seed)
    status, body = http_post_json(
        handle.host,
        handle.port,
        f"/v1/{active_svc}",
        {"inputs": inputs, "params": params},
    )
    outputs = _assert_non_mock_http_response(active_svc, status, body)
    http_root, http_rot = _extract_motion_parity_components(outputs)
    metric = compute_motion_parity_error(ref_root, http_root, ref_rot, http_rot)
    return {
        "family_id": "gvhmr_motion",
        "http_service": active_svc,
        "real_gpu_verified": metric.passed,
        "passed": metric.passed,
        "metrics": metric.to_dict(),
        "inference_backend": outputs.get("inference_backend", "unknown"),
    }


# ---------------------------------------------------------------------------
# CUDA VRAM LRU eviction & zero-leak stress test
# ---------------------------------------------------------------------------


def _drain_unpinned_vram_slots(engine: ServingEngine) -> None:
    """Evict all idle (unpinned) slots in ``engine.vram_manager`` for post-cycle leak probing."""
    mgr = engine.vram_manager
    with mgr._lock:
        idle = [mid for mid, slot in list(mgr._vram_slots.items()) if slot.active_refs == 0]
        for mid in idle:
            mgr._evict_from_vram_locked(mid)


def run_cuda_vram_lru_stress(
    *,
    mode: Literal["real-gpu", "dry-run"] = "real-gpu",
    host: str = "127.0.0.1",
    port: int = 0,
    cas_dir: Path | None = None,
    vram_cycles: int = 3,
    vram_budget_gb: float | None = None,
    seed: int = 42,
    active_handle: LoopbackServerHandle | None = None,
) -> dict[str, Any]:
    """Run multi-cycle 4+ heavy model rotation stress test for VRAMBudgetManager LRU eviction.

    In ``real-gpu`` mode:
      - Requires ``torch.cuda.is_available()`` (fails closed with ExitCode 30 otherwise).
      - Rotates 4+ real heavy models through loopback HTTP ``dervgen-serving`` for
        ``vram_cycles`` (default 3), forcing real LRU evictions + ``torch.cuda.empty_cache()``.
      - Asserts zero ``CUDA OutOfMemoryError`` and resident ``torch.cuda.memory_allocated()``
        drift < 128 MiB across cycles and post-drain.
    In ``dry-run`` mode:
      - Exercises ``VRAMBudgetManager`` eviction math and leak-drift evaluation on CPU
        (explicitly tagged ``"real_gpu_verified": false``).
    """
    if vram_cycles < 1:
        raise ContractValidationError(
            f"--vram-cycles must be >= 1, got {vram_cycles}",
            agent_fix_hint="Pass --vram-cycles 3 (or higher).",
        )

    if mode == "dry-run":
        budget = float(vram_budget_gb) if vram_budget_gb is not None else 14.5
        cleanup_calls = 0

        def _dry_cleanup() -> None:
            nonlocal cleanup_calls
            cleanup_calls += 1

        mgr = VRAMBudgetManager(max_vram_gb=budget, cuda_cleanup_hook=_dry_cleanup)
        rotation: list[tuple[str, float, bool]] = [
            ("sam2", 12.0, True),
            ("dinov2_embed", 3.0, True),
            ("trellis2_4b", 12.5, True),
            ("diffusion_renderer", 14.0, True),
            ("gvhmr_motion", 10.0, True),
        ]
        for _cycle in range(vram_cycles):
            for model_id, req_gb, allow_offload in rotation:
                with mgr.pin_model(model_id, req_gb, allow_offload=allow_offload):
                    pass

        eval_res = evaluate_vram_leak_drift(
            baseline_allocated_bytes=0,
            final_allocated_bytes=0,
            eviction_count=mgr.eviction_count(),
            empty_cache_calls=cleanup_calls,
            cycles_completed=vram_cycles,
            min_cycles=min(3, vram_cycles),
            max_drift_mib=VRAM_MAX_DRIFT_MIB,
            oom_errors=0,
        )
        return {
            "mode": "dry-run",
            "real_gpu_verified": False,
            "vram_budget_gb": budget,
            "models_rotated": [m for m, _, _ in rotation],
            "vram_snapshot": mgr.snapshot(),
            **eval_res.to_dict(),
        }

    # --- real-gpu mode ---
    import sys

    def _hook(name: str, default: Any) -> Any:
        for mod_name in ("scripts.run_serving_parity_suite", "dervgen_serving.parity"):
            mod = sys.modules.get(mod_name)
            cand = getattr(mod, name, None) if mod is not None else None
            if cand is not None and cand is not default:
                return cand
        return default

    probe_fn = _hook("probe_cuda_runtime", probe_cuda_runtime)
    resolve_fn = _hook(
        "_resolve_active_service_from_candidates",
        _resolve_active_service_from_candidates,
    )
    drain_fn = _hook("_drain_unpinned_vram_slots", _drain_unpinned_vram_slots)
    post_fn = _hook("http_post_json", http_post_json)

    cuda_info = probe_fn()
    if not cuda_info["cuda_available"]:
        raise BackendUnavailableError(
            f"CUDA GPU unavailable for real-gpu VRAM LRU stress test ({cuda_info['device_name']}).",
            agent_fix_hint=(
                "Run on a CUDA GPU node (Colab T4/L4/A100 or win-dev), or use "
                "--mode dry-run for CPU contract/wiring verification."
            ),
            details={"cuda": cuda_info},
        )

    torch = importlib.import_module("torch")

    def _execute_on_handle(handle: LoopbackServerHandle) -> dict[str, Any]:
        # Build 4+ real service payloads for rotation.
        frame = _make_probe_rgb_frame(height=128, width=128, seed=seed)
        frame_f32 = frame.astype(np.float32) / 255.0
        clip = _make_probe_video_clip(num_frames=4, height=128, width=128, seed=seed)

        dr_svc, _ = resolve_fn(
            handle.engine.cas_dir, ("diffusion_renderer", "open_delight", "delight_open")
        )
        mot_svc, _ = resolve_fn(handle.engine.cas_dir, ("gvhmr_motion", "wham_comm"))

        rotation_calls: list[tuple[str, dict[str, Any]]] = [
            (
                "sam2",
                {
                    "inputs": {
                        "frames": encode_ndarray(frame[None, ...]),
                        "prompts": [{"point": [64, 64], "label": 1}],
                    },
                    "params": {"multimask_output": False},
                },
            ),
            (
                "dinov2_embed",
                {"inputs": {"image": encode_ndarray(frame_f32)}, "params": {}},
            ),
            (
                "trellis2",
                {
                    "inputs": {"image": encode_ndarray(frame)},
                    "params": {"seed": seed, "strict_real_3d": True},
                },
            ),
            (
                dr_svc or "diffusion_renderer",
                {
                    "inputs": {"frames": encode_ndarray(clip)},
                    "params": {
                        "mode": "inverse",
                        "seed": seed,
                        "strict_real_3d": True,
                        "allow_non_commercial": True,
                    },
                },
            ),
            (
                mot_svc or "gvhmr_motion",
                {
                    "inputs": {"frames": encode_ndarray(clip)},
                    "params": {
                        "seed": seed,
                        "strict_real_3d": True,
                        "allow_non_commercial": True,
                    },
                },
            ),
        ]

        # Enforce a tight enough VRAM budget on large GPUs so LRU eviction is genuinely exercised.
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        baseline_bytes = int(torch.cuda.memory_allocated())
        per_cycle_allocated_mib: list[float] = []
        oom_errors = 0
        cycles_done = 0

        for _cycle in range(vram_cycles):
            for svc_name, req_payload in rotation_calls:
                try:
                    status, body = post_fn(handle.host, handle.port, f"/v1/{svc_name}", req_payload)
                    if _is_cuda_oom_http_error(status, body):
                        oom_errors += 1
                        VRAMBudgetManager._default_cuda_cleanup()
                        err_msg = (
                            body.get("error_message")
                            or body.get("message")
                            or f"HTTP {status} CUDA OOM"
                        )
                        raise BackendUnavailableError(
                            f"HTTP /v1/{svc_name} encountered CUDA OOM across serving boundary "
                            f"(status={status}, oom_errors={oom_errors}): {err_msg}",
                            agent_fix_hint=(
                                "Lower --vram-budget-gb or reduce concurrent model footprint so "
                                "VRAMBudgetManager evicts cleanly without CUDA OOM."
                            ),
                            details={
                                "service": svc_name,
                                "http_status": status,
                                "oom_errors": oom_errors,
                                "cuda_oom": True,
                                "response": body,
                            },
                        )
                    _assert_non_mock_http_response(svc_name, status, body)
                except torch.cuda.OutOfMemoryError:
                    oom_errors += 1
                    VRAMBudgetManager._default_cuda_cleanup()
            cycles_done += 1
            torch.cuda.synchronize()
            per_cycle_allocated_mib.append(
                round(float(torch.cuda.memory_allocated()) / float(1024 * 1024), 3)
            )

        drain_fn(handle.engine)
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        final_bytes = int(torch.cuda.memory_allocated())
        peak_bytes = int(torch.cuda.max_memory_allocated())

        eviction_cnt = handle.engine.vram_manager.eviction_count()
        # Use direct hook counter only so broken CUDA cleanup hooks are never masked.
        cleanup_calls = handle.empty_cache_calls

        eval_res = evaluate_vram_leak_drift(
            baseline_allocated_bytes=baseline_bytes,
            final_allocated_bytes=final_bytes,
            eviction_count=eviction_cnt,
            empty_cache_calls=cleanup_calls,
            cycles_completed=cycles_done,
            min_cycles=min(3, vram_cycles),
            max_drift_mib=VRAM_MAX_DRIFT_MIB,
            oom_errors=oom_errors,
        )
        return {
            "mode": "real-gpu",
            "real_gpu_verified": eval_res.passed,
            "device_name": cuda_info["device_name"],
            "vram_budget_gb": handle.engine.vram_manager.max_vram_gb,
            "models_rotated": [s for s, _ in rotation_calls],
            "per_cycle_allocated_mib": per_cycle_allocated_mib,
            "peak_allocated_mib": round(float(peak_bytes) / float(1024 * 1024), 3),
            "vram_snapshot": handle.engine.vram_manager.snapshot(),
            **eval_res.to_dict(),
        }

    if active_handle is not None:
        return _execute_on_handle(active_handle)

    with run_loopback_serving_server(
        host=host,
        port=port,
        cas_dir=cas_dir,
        allow_mock=False,
        vram_budget_gb=vram_budget_gb,
    ) as handle:
        return _execute_on_handle(handle)
