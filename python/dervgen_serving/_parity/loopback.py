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

import contextlib
import http.client
import importlib
import importlib.util
import json
import math
import socket
import threading
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from synapse.errors import (
    BackendUnavailableError,
)

from dervgen_serving._parity.metrics import (
    MOTION_MAX_ERROR_RAD,
    VRAM_MAX_DRIFT_MIB,
    MotionParityResult,
    VramLeakEvaluation,
    _joint_rotation_errors_rad,
    _so3_geodesic_angle_rad,
    compute_mask_iou,
)
from dervgen_serving.schemas import decode_ndarray, encode_ndarray
from dervgen_serving.server import ServingEngine, ServingHTTPServer
from dervgen_serving.vram_manager import VRAMBudgetManager, resolve_gpu_budget_profile


def compute_motion_parity_error(
    ref_root_traj: np.ndarray,
    http_root_traj: np.ndarray,
    ref_joint_rot: np.ndarray,
    http_joint_rot: np.ndarray,
    *,
    max_error_rad: float = MOTION_MAX_ERROR_RAD,
) -> MotionParityResult:
    """Evaluate world-space root trajectory & joint rotation parity (strict ``< max_error_rad``)."""
    rt_ref = np.asarray(ref_root_traj, dtype=np.float64)
    rt_http = np.asarray(http_root_traj, dtype=np.float64)
    jr_ref = np.asarray(ref_joint_rot, dtype=np.float64)
    jr_http = np.asarray(http_joint_rot, dtype=np.float64)

    if rt_ref.size == 0 or rt_http.size == 0 or jr_ref.size == 0 or jr_http.size == 0:
        return MotionParityResult(
            max_root_trajectory_error=float("inf"),
            mean_root_trajectory_error=float("inf"),
            max_joint_rotation_error_rad=float("inf"),
            mean_joint_rotation_error_rad=float("inf"),
            combined_max_error=float("inf"),
            threshold_rad=max_error_rad,
            passed=False,
            reason="Empty root trajectory or joint rotation array.",
        )
    if rt_ref.shape != rt_http.shape or jr_ref.shape != jr_http.shape:
        return MotionParityResult(
            max_root_trajectory_error=float("inf"),
            mean_root_trajectory_error=float("inf"),
            max_joint_rotation_error_rad=float("inf"),
            mean_joint_rotation_error_rad=float("inf"),
            combined_max_error=float("inf"),
            threshold_rad=max_error_rad,
            passed=False,
            reason=(
                f"Shape mismatch: root ref={rt_ref.shape} vs http={rt_http.shape}, "
                f"joint ref={jr_ref.shape} vs http={jr_http.shape}."
            ),
        )
    if not (
        bool(np.all(np.isfinite(rt_ref)))
        and bool(np.all(np.isfinite(rt_http)))
        and bool(np.all(np.isfinite(jr_ref)))
        and bool(np.all(np.isfinite(jr_http)))
    ):
        return MotionParityResult(
            max_root_trajectory_error=float("inf"),
            mean_root_trajectory_error=float("inf"),
            max_joint_rotation_error_rad=float("inf"),
            mean_joint_rotation_error_rad=float("inf"),
            combined_max_error=float("inf"),
            threshold_rad=max_error_rad,
            passed=False,
            reason="Motion arrays contain NaN or Inf values.",
        )

    if rt_ref.ndim == 3 and rt_ref.shape[-2:] == (4, 4):
        pos_errs = np.linalg.norm(rt_ref[:, :3, 3] - rt_http[:, :3, 3], axis=-1)
        rot_errs = _so3_geodesic_angle_rad(rt_ref[:, :3, :3], rt_http[:, :3, :3])
        root_errs = np.maximum(pos_errs, rot_errs)
    elif rt_ref.ndim == 2 and rt_ref.shape[-1] == 3:
        root_errs = np.linalg.norm(rt_ref - rt_http, axis=-1)
    else:
        return MotionParityResult(
            max_root_trajectory_error=float("inf"),
            mean_root_trajectory_error=float("inf"),
            max_joint_rotation_error_rad=float("inf"),
            mean_joint_rotation_error_rad=float("inf"),
            combined_max_error=float("inf"),
            threshold_rad=max_error_rad,
            passed=False,
            reason=f"Unsupported root trajectory shape {rt_ref.shape}; expected (T, 3) or (T, 4, 4).",
        )

    try:
        joint_errs = _joint_rotation_errors_rad(jr_ref, jr_http)
    except ValueError as exc:
        return MotionParityResult(
            max_root_trajectory_error=float(np.max(root_errs)),
            mean_root_trajectory_error=float(np.mean(root_errs)),
            max_joint_rotation_error_rad=float("inf"),
            mean_joint_rotation_error_rad=float("inf"),
            combined_max_error=float("inf"),
            threshold_rad=max_error_rad,
            passed=False,
            reason=str(exc),
        )

    max_root = float(np.max(root_errs))
    mean_root = float(np.mean(root_errs))
    max_joint = float(np.max(joint_errs))
    mean_joint = float(np.mean(joint_errs))
    combined = max(max_root, max_joint)

    failures: list[str] = []
    if not (math.isfinite(max_root) and max_root < max_error_rad):
        failures.append(f"Root trajectory error {max_root:.6g} >= threshold {max_error_rad:.6g}")
    if not (math.isfinite(max_joint) and max_joint < max_error_rad):
        failures.append(
            f"Joint rotation error {max_joint:.6g} rad >= threshold {max_error_rad:.6g} rad"
        )
    return MotionParityResult(
        max_root_trajectory_error=max_root,
        mean_root_trajectory_error=mean_root,
        max_joint_rotation_error_rad=max_joint,
        mean_joint_rotation_error_rad=mean_joint,
        combined_max_error=combined,
        threshold_rad=max_error_rad,
        passed=len(failures) == 0,
        reason="; ".join(failures),
    )


def evaluate_vram_leak_drift(
    baseline_allocated_bytes: int,
    final_allocated_bytes: int,
    *,
    eviction_count: int,
    empty_cache_calls: int,
    cycles_completed: int,
    min_cycles: int = 3,
    max_drift_mib: float = VRAM_MAX_DRIFT_MIB,
    oom_errors: int = 0,
) -> VramLeakEvaluation:
    """Evaluate CUDA VRAM LRU eviction & zero-leak drift (strict ``drift_mib < max_drift_mib``)."""
    mib = float(1024 * 1024)
    baseline_mib = float(baseline_allocated_bytes) / mib
    final_mib = float(final_allocated_bytes) / mib
    signed_drift_mib = final_mib - baseline_mib
    drift_mib = max(0.0, signed_drift_mib)

    failures: list[str] = []
    if oom_errors > 0:
        failures.append(f"Observed {oom_errors} CUDA OutOfMemoryError(s)")
    if cycles_completed < min_cycles:
        failures.append(f"Completed {cycles_completed} cycle(s) < required {min_cycles}")
    if eviction_count < 1:
        failures.append("VRAMBudgetManager triggered 0 evictions during multi-model rotation")
    if empty_cache_calls < 1:
        failures.append("CUDA empty_cache cleanup hook was never invoked")
    if not math.isfinite(drift_mib) or drift_mib >= max_drift_mib:
        failures.append(f"Resident VRAM drift {drift_mib:.2f} MiB >= limit {max_drift_mib:.2f} MiB")

    return VramLeakEvaluation(
        baseline_allocated_mib=round(baseline_mib, 3),
        final_allocated_mib=round(final_mib, 3),
        drift_mib=round(drift_mib, 3),
        signed_drift_mib=round(signed_drift_mib, 3),
        max_drift_mib=max_drift_mib,
        eviction_count=eviction_count,
        empty_cache_calls=empty_cache_calls,
        cycles_completed=cycles_completed,
        min_cycles=min_cycles,
        oom_errors=oom_errors,
        passed=len(failures) == 0,
        reason="; ".join(failures),
    )


# ---------------------------------------------------------------------------
# CUDA probe & loopback HTTP helpers
# ---------------------------------------------------------------------------


def probe_cuda_runtime() -> dict[str, Any]:
    """Safely detect PyTorch CUDA availability and GPU metadata."""
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return {
            "torch_installed": False,
            "cuda_available": False,
            "device_name": "cpu (torch missing)",
            "vram_gb": 0.0,
        }
    if not bool(torch.cuda.is_available()):
        return {
            "torch_installed": True,
            "cuda_available": False,
            "device_name": "cpu",
            "vram_gb": 0.0,
        }
    props = torch.cuda.get_device_properties(0)
    return {
        "torch_installed": True,
        "cuda_available": True,
        "device_name": str(props.name),
        "vram_gb": round(float(props.total_memory) / float(1024**3), 2),
    }


def pick_free_port(host: str = "127.0.0.1") -> int:
    """Reserve and return an available ephemeral TCP port on ``host``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def http_get_json(
    host: str,
    port: int,
    path: str,
    *,
    timeout: float = 15.0,
) -> tuple[int, dict[str, Any]]:
    """Send a loopback HTTP GET request and parse its JSON response object."""
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path, headers={"Accept": "application/json"})
        resp = conn.getresponse()
        raw = resp.read()
        data = json.loads(raw.decode("utf-8")) if raw else {}
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object from GET {path}, got {type(data).__name__}")
        return int(resp.status), data
    finally:
        conn.close()


def http_post_json(
    host: str,
    port: int,
    path: str,
    payload: dict[str, Any],
    *,
    timeout: float = 300.0,
) -> tuple[int, dict[str, Any]]:
    """Send a loopback HTTP POST JSON request and parse its JSON response object."""
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(
            "POST",
            path,
            body=body,
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "Accept": "application/json",
                "Content-Length": str(len(body)),
            },
        )
        resp = conn.getresponse()
        raw = resp.read()
        data = json.loads(raw.decode("utf-8")) if raw else {}
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object from POST {path}, got {type(data).__name__}")
        return int(resp.status), data
    finally:
        conn.close()


@dataclass
class LoopbackServerHandle:
    """Running loopback ``dervgen-serving`` HTTP server + instrumentation counters."""

    host: str
    port: int
    server: ServingHTTPServer
    engine: ServingEngine
    _cleanup_counter: dict[str, int] = field(default_factory=lambda: {"calls": 0})

    @property
    def empty_cache_calls(self) -> int:
        """Live count of ``VRAMBudgetManager`` CUDA cleanup hook invocations."""
        return int(self._cleanup_counter.get("calls", 0))


@contextlib.contextmanager
def run_loopback_serving_server(
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    cas_dir: Path | None = None,
    allow_mock: bool = False,
    vram_budget_gb: float | None = None,
    gpu_profile: str | None = None,
) -> Iterator[LoopbackServerHandle]:
    """Start a local loopback ``dervgen-serving`` HTTP server and tear it down cleanly."""
    bound_port = int(port) if int(port) > 0 else pick_free_port(host)
    cleanup_counter: dict[str, int] = {"calls": 0}

    resolved_profile, default_budget = resolve_gpu_budget_profile(gpu_profile)
    if vram_budget_gb is not None:
        budget_gb = float(vram_budget_gb)
    elif default_budget > 32.0:
        # Cap budget at 32 GiB on 40G/80G A100 nodes when unpinned so 5-model rotation
        # (sum ~69 GiB, max single 24 GiB) always exercises genuine LRU eviction.
        budget_gb = 32.0
    else:
        budget_gb = default_budget

    engine_ref: list[ServingEngine] = []

    def _on_evict(service_name: str) -> None:
        if engine_ref:
            engine_ref[0]._evict_adapter_handle(service_name)

    def _counted_cuda_cleanup() -> None:
        cleanup_counter["calls"] += 1
        VRAMBudgetManager._default_cuda_cleanup()

    vram_mgr = VRAMBudgetManager(
        max_vram_gb=budget_gb,
        cuda_cleanup_hook=_counted_cuda_cleanup,
        on_evict=_on_evict,
    )
    engine = ServingEngine(
        cas_dir=cas_dir,
        allow_mock=allow_mock,
        commercial_only=False,
        allow_non_commercial=True,
        vram_manager=vram_mgr,
        gpu_profile=resolved_profile if vram_budget_gb is None else "custom",
    )
    engine_ref.append(engine)
    server = ServingHTTPServer((host, bound_port), engine)
    actual_port = int(server.server_address[1])
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.05},
        name="serving-parity-loopback",
        daemon=True,
    )
    thread.start()

    handle = LoopbackServerHandle(
        host=host,
        port=actual_port,
        server=server,
        engine=engine,
        _cleanup_counter=cleanup_counter,
    )

    deadline = time.monotonic() + 10.0
    healthy = False
    while time.monotonic() < deadline:
        try:
            status, body = http_get_json(host, actual_port, "/healthz", timeout=2.0)
            if status == 200 and body.get("status") == "ok":
                healthy = True
                break
        except OSError:
            time.sleep(0.05)

    if not healthy:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        raise BackendUnavailableError(
            f"Loopback dervgen-serving failed health check on {host}:{actual_port}.",
            agent_fix_hint="Verify loopback networking on 127.0.0.1 and check port availability.",
        )

    try:
        yield handle
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# Deterministic probe inputs & real-GPU offline-vs-HTTP parity execution
# ---------------------------------------------------------------------------


def _make_probe_rgb_frame(height: int = 128, width: int = 128, seed: int = 42) -> np.ndarray:
    """Create a deterministic structured RGB uint8 probe image with clear foreground geometry."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    cy, cx = height * 0.5, width * 0.5
    rad = min(height, width) * 0.28
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    fg = dist <= rad

    img = np.full((height, width, 3), 24.0, dtype=np.float32)
    img[..., 0] += 30.0 * (xx / max(1.0, float(width - 1)))
    img[..., 2] += 30.0 * (yy / max(1.0, float(height - 1)))
    img[fg, 0] = 210.0 - 40.0 * (dist[fg] / max(rad, 1.0))
    img[fg, 1] = 165.0 + 35.0 * np.cos(dist[fg] / max(rad, 1.0) * math.pi)
    img[fg, 2] = 95.0 + 60.0 * (1.0 - dist[fg] / max(rad, 1.0))
    noise = rng.normal(0.0, 2.0, size=img.shape).astype(np.float32)
    return np.asarray(np.clip(img + noise, 0.0, 255.0), dtype=np.uint8)


def _make_probe_video_clip(
    num_frames: int = 4,
    height: int = 128,
    width: int = 128,
    seed: int = 42,
) -> np.ndarray:
    """Create a deterministic ``(T, H, W, 3)`` uint8 clip for 4D AOV & motion parity tests."""
    base = _make_probe_rgb_frame(height=height, width=width, seed=seed)
    frames = [np.roll(base, shift=idx * 2, axis=1) for idx in range(num_frames)]
    return np.stack(frames, axis=0).astype(np.uint8)


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    try:
        torch = importlib.import_module("torch")
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _extract_motion_parity_components(
    outputs: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(root_trajectory, joint_rotations)`` from a motion serving payload."""
    if "camera_gravity_poses" in outputs:
        root_traj = decode_ndarray(outputs["camera_gravity_poses"], dtype=np.float64)
    elif "root_trajectory" in outputs:
        root_traj = decode_ndarray(outputs["root_trajectory"], dtype=np.float64)
    elif "smplx_world_motion" in outputs:
        motion = decode_ndarray(outputs["smplx_world_motion"], dtype=np.float64)
        root_traj = motion[:, 0, :3]
    else:
        raise KeyError("Motion output missing root trajectory / camera_gravity_poses.")

    if "joint_rotations" in outputs:
        joint_rot = decode_ndarray(outputs["joint_rotations"], dtype=np.float64)
    elif "body_pose" in outputs:
        joint_rot = decode_ndarray(outputs["body_pose"], dtype=np.float64)
        if joint_rot.ndim == 2 and joint_rot.shape[-1] % 3 == 0:
            joint_rot = joint_rot.reshape(joint_rot.shape[0], -1, 3)
    elif "smplx_world_motion" in outputs:
        motion = decode_ndarray(outputs["smplx_world_motion"], dtype=np.float64)
        # Convert joint displacements relative to root into deterministic axis-angle proxies
        # when upstream worker only exports world joint coordinates.
        rel = motion[:, 1:, :3] - motion[:, :1, :3]
        norms = np.maximum(np.linalg.norm(rel, axis=-1, keepdims=True), 1e-6)
        joint_rot = rel / norms
    else:
        raise KeyError("Motion output missing joint_rotations / body_pose / smplx_world_motion.")
    return root_traj, joint_rot


_CUDA_OOM_INDICATORS: tuple[str, ...] = (
    "OutOfMemoryError",
    "CUDA out of memory",
    "CUDNN_STATUS_ALLOC_FAILED",
)


def _is_cuda_oom_http_error(status: int, body: Mapping[str, Any]) -> bool:
    """Return True when an HTTP 5xx error response carries a CUDA OOM indicator."""
    if status < 500:
        return False
    fragments: list[str] = []
    for key in ("error_message", "message", "error", "detail"):
        val = body.get(key)
        if isinstance(val, str) and val:
            fragments.append(val)
    if not fragments:
        try:
            fragments.append(json.dumps(dict(body), default=str))
        except Exception:
            fragments.append(str(body))
    haystack = " ".join(fragments)
    haystack_lower = haystack.lower()
    return any((ind in haystack) or (ind.lower() in haystack_lower) for ind in _CUDA_OOM_INDICATORS)


def _assert_non_mock_http_response(
    service: str, status: int, body: dict[str, Any]
) -> dict[str, Any]:
    if status != 200 or body.get("status") != "ok":
        err_msg = body.get("error_message") or body.get("message") or f"HTTP {status}"
        raise BackendUnavailableError(
            f"HTTP /v1/{service} failed in real-gpu mode (status={status}): {err_msg}",
            agent_fix_hint=(
                f"Materialize real weights/runtime for '{service}' and verify "
                "dervgen-serving --check-weights exits 0 before running real-gpu parity."
            ),
            details={"service": service, "http_status": status, "response": body},
        )
    outputs = body.get("outputs")
    if not isinstance(outputs, dict):
        raise BackendUnavailableError(
            f"HTTP /v1/{service} returned malformed outputs payload.",
            agent_fix_hint=f"Inspect adapter '{service}' response contract.",
        )
    if bool(outputs.get("is_mock", False)) or bool(outputs.get("synthetic_reference", False)):
        raise BackendUnavailableError(
            f"HTTP /v1/{service} returned synthetic/mock output during real-gpu parity check.",
            agent_fix_hint=(
                f"Disable DERVGEN_SERVING_ALLOW_MOCK and mount real weights for '{service}'."
            ),
            details={"service": service, "inference_backend": outputs.get("inference_backend")},
        )
    return outputs


def _run_real_sam2_parity(
    handle: LoopbackServerHandle,
    *,
    seed: int,
) -> dict[str, Any]:
    torch = importlib.import_module("torch")
    adapter = handle.engine.adapters["sam2"]
    ckpt_path = getattr(adapter, "_find_sam2_checkpoint", lambda: None)()
    if ckpt_path is None or importlib.util.find_spec("sam2") is None:
        raise BackendUnavailableError(
            "Real Meta SAM2 package or checkpoint unavailable for real-gpu parity.",
            agent_fix_hint=(
                "Install 'sam2' and set SYNAPSE_SAM2_CHECKPOINT (or mount weights under "
                f"{handle.engine.cas_dir / 'sam2'})."
            ),
        )

    build_mod = importlib.import_module("sam2.build_sam")
    pred_mod = importlib.import_module("sam2.sam2_image_predictor")
    frame = _make_probe_rgb_frame(height=128, width=128, seed=seed)
    prompts = [{"point": [64, 64], "label": 1}]
    model_cfg = adapter._infer_sam2_cfg_name(ckpt_path, {})  # type: ignore[attr-defined]

    _seed_everything(seed)
    sam2_model = build_mod.build_sam2(model_cfg, str(ckpt_path), device="cuda")
    predictor = pred_mod.SAM2ImagePredictor(sam2_model)
    try:
        with torch.inference_mode():
            predictor.set_image(frame)
            pred_masks, pred_scores, _ = predictor.predict(
                point_coords=np.asarray([[64.0, 64.0]], dtype=np.float32),
                point_labels=np.asarray([1], dtype=np.int32),
                multimask_output=False,
            )
        ps = np.asarray(pred_scores, dtype=np.float32).reshape(-1)
        best = int(np.argmax(ps)) if ps.size > 0 else 0
        ref_mask = np.asarray(np.asarray(pred_masks)[best] > 0.5, dtype=np.bool_)[None, ...]
    finally:
        del predictor, sam2_model
        VRAMBudgetManager._default_cuda_cleanup()

    _seed_everything(seed)
    payload = {
        "inputs": {"frames": encode_ndarray(frame[None, ...]), "prompts": prompts},
        "params": {"multimask_output": False},
    }
    status, body = http_post_json(handle.host, handle.port, "/v1/sam2", payload)
    outputs = _assert_non_mock_http_response("sam2", status, body)
    http_mask = decode_ndarray(outputs["masks"])
    metric = compute_mask_iou(ref_mask, http_mask)
    return {
        "family_id": "sam2",
        "http_service": "sam2",
        "real_gpu_verified": metric.passed,
        "passed": metric.passed,
        "metrics": metric.to_dict(),
        "inference_backend": outputs.get("inference_backend", "unknown"),
    }
