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

import argparse
import json
import math
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from synapse.errors import (
    BackendUnavailableError,
    ExitCode,
    QualityGateError,
    SynapseError,
)

from dervgen_serving._parity.loopback import (
    _run_real_sam2_parity,
    compute_motion_parity_error,
    http_get_json,
    probe_cuda_runtime,
    run_loopback_serving_server,
)
from dervgen_serving._parity.metrics import (
    PARITY_SPEC_BY_ID,
    compute_aov_psnr_db,
    compute_cosine_similarity,
    compute_mask_iou,
    compute_mesh_parity_metrics,
)
from dervgen_serving._parity.runners import (
    _run_real_diffusion_renderer_parity,
    _run_real_dinov2_parity,
    _run_real_motion_parity,
    _run_real_trellis2_parity,
    run_cuda_vram_lru_stress,
)


def _run_dry_run_suite(
    *,
    host: str,
    port: int,
    cas_dir: Path | None,
    vram_cycles: int,
    vram_budget_gb: float | None,
    seed: int,
) -> dict[str, Any]:
    """Run CPU contract/wiring verification without pretending to be real GPU parity."""
    probe_fn = probe_cuda_runtime
    for mod_name in ("scripts.run_serving_parity_suite", "dervgen_serving.parity"):
        mod = sys.modules.get(mod_name)
        cand = getattr(mod, "probe_cuda_runtime", None) if mod is not None else None
        if cand is not None and cand is not probe_cuda_runtime:
            probe_fn = cand
            break

    cuda_info = probe_fn()
    with run_loopback_serving_server(
        host=host,
        port=port,
        cas_dir=cas_dir,
        allow_mock=False,
        vram_budget_gb=vram_budget_gb,
    ) as handle:
        health_status, health_body = http_get_json(handle.host, handle.port, "/healthz")
        models_status, models_body = http_get_json(handle.host, handle.port, "/v1/models")
        registered = set(health_body.get("services", []))

        required_routes = (
            "sam2",
            "dinov2_embed",
            "trellis2",
            "diffusion_renderer",
            "open_delight",
            "gvhmr_motion",
            "wham_comm",
        )
        missing_routes = [r for r in required_routes if r not in registered]

        # Deterministic pure-math evaluator contract checks (clearly marked non-GPU).
        rng = np.random.default_rng(seed)
        mask_a = np.zeros((1, 64, 64), dtype=np.bool_)
        mask_a[:, 12:52, 12:52] = True
        sam2_res = compute_mask_iou(mask_a, mask_a.copy())

        emb = rng.standard_normal(768).astype(np.float64)
        emb /= np.linalg.norm(emb)
        dinov2_res = compute_cosine_similarity(emb, emb + 1e-6 * rng.standard_normal(768))

        verts = rng.uniform(-0.5, 0.5, size=(512, 3)).astype(np.float64)
        trellis_res = compute_mesh_parity_metrics(verts, verts + 1e-5)

        albedo = rng.uniform(0.05, 0.95, size=(2, 32, 32, 3)).astype(np.float32)
        normals = np.zeros((2, 32, 32, 3), dtype=np.float32)
        normals[..., 2] = 1.0
        depth = rng.uniform(0.5, 4.0, size=(2, 32, 32)).astype(np.float32)
        aov_res = compute_aov_psnr_db(
            {"albedo": albedo, "normal": normals, "depth": depth},
            {
                "albedo": np.clip(albedo + 1e-4, 0.0, 1.0),
                "normal": normals,
                "depth": depth + 1e-4,
            },
        )

        root_traj = np.cumsum(np.full((8, 3), 0.02, dtype=np.float64), axis=0)
        joint_rot = rng.uniform(-0.4, 0.4, size=(8, 22, 3)).astype(np.float64)
        motion_res = compute_motion_parity_error(
            root_traj,
            root_traj + 1e-5,
            joint_rot,
            joint_rot + 1e-5,
        )

        vram_report = run_cuda_vram_lru_stress(
            mode="dry-run",
            vram_cycles=vram_cycles,
            vram_budget_gb=vram_budget_gb,
            seed=seed,
        )

        services_report: dict[str, dict[str, Any]] = {
            "sam2": {
                "family_id": "sam2",
                "http_service": "sam2",
                "route_registered": "sam2" in registered,
                "contract_self_test": True,
                "real_gpu_verified": False,
                "passed": sam2_res.passed and ("sam2" in registered),
                "thresholds": PARITY_SPEC_BY_ID["sam2"].thresholds,
                "metrics": sam2_res.to_dict(),
            },
            "dinov2_embed": {
                "family_id": "dinov2_embed",
                "http_service": "dinov2_embed",
                "route_registered": "dinov2_embed" in registered,
                "contract_self_test": True,
                "real_gpu_verified": False,
                "passed": dinov2_res.passed and ("dinov2_embed" in registered),
                "thresholds": PARITY_SPEC_BY_ID["dinov2_embed"].thresholds,
                "metrics": dinov2_res.to_dict(),
            },
            "trellis2_4b": {
                "family_id": "trellis2_4b",
                "http_service": "trellis2",
                "route_registered": "trellis2" in registered,
                "contract_self_test": True,
                "real_gpu_verified": False,
                "passed": trellis_res.passed and ("trellis2" in registered),
                "thresholds": PARITY_SPEC_BY_ID["trellis2_4b"].thresholds,
                "metrics": trellis_res.to_dict(),
            },
            "diffusion_renderer": {
                "family_id": "diffusion_renderer",
                "http_service": "diffusion_renderer",
                "alternate_http_services": ["open_delight", "delight_open"],
                "route_registered": (
                    "diffusion_renderer" in registered and "open_delight" in registered
                ),
                "contract_self_test": True,
                "real_gpu_verified": False,
                "passed": (
                    aov_res.passed
                    and ("diffusion_renderer" in registered)
                    and ("open_delight" in registered)
                ),
                "thresholds": PARITY_SPEC_BY_ID["diffusion_renderer"].thresholds,
                "metrics": aov_res.to_dict(),
            },
            "gvhmr_motion": {
                "family_id": "gvhmr_motion",
                "http_service": "gvhmr_motion",
                "alternate_http_services": ["wham_comm"],
                "route_registered": ("gvhmr_motion" in registered and "wham_comm" in registered),
                "contract_self_test": True,
                "real_gpu_verified": False,
                "passed": (
                    motion_res.passed
                    and ("gvhmr_motion" in registered)
                    and ("wham_comm" in registered)
                ),
                "thresholds": PARITY_SPEC_BY_ID["gvhmr_motion"].thresholds,
                "metrics": motion_res.to_dict(),
            },
        }

        all_ok = (
            health_status == 200
            and models_status == 200
            and not missing_routes
            and all(bool(item["passed"]) for item in services_report.values())
            and bool(vram_report["passed"])
        )
        return {
            "status": "ok" if all_ok else "error",
            "exit_code": int(ExitCode.OK if all_ok else ExitCode.CIRCUIT_BREAKER),
            "mode": "dry-run",
            "real_gpu_verified": False,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "cuda": cuda_info,
            "server": {
                "host": handle.host,
                "port": handle.port,
                "health_http_status": health_status,
                "models_http_status": models_status,
                "models_count": int(models_body.get("count", 0)),
                "required_routes_present": len(missing_routes) == 0,
                "missing_routes": missing_routes,
            },
            "services": services_report,
            "vram_lru_stress": vram_report,
        }


def run_serving_parity_suite(
    *,
    mode: Literal["real-gpu", "dry-run"] = "real-gpu",
    host: str = "127.0.0.1",
    port: int = 0,
    cas_dir: Path | None = None,
    vram_cycles: int = 3,
    vram_budget_gb: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute the offline-vs-HTTP serving parity suite and VRAM LRU stress test."""
    if mode == "dry-run":
        return _run_dry_run_suite(
            host=host,
            port=port,
            cas_dir=cas_dir,
            vram_cycles=vram_cycles,
            vram_budget_gb=vram_budget_gb,
            seed=seed,
        )

    probe_fn = probe_cuda_runtime
    for mod_name in ("scripts.run_serving_parity_suite", "dervgen_serving.parity"):
        mod = sys.modules.get(mod_name)
        cand = getattr(mod, "probe_cuda_runtime", None) if mod is not None else None
        if cand is not None and cand is not probe_cuda_runtime:
            probe_fn = cand
            break

    cuda_info = probe_fn()
    if not cuda_info["cuda_available"]:
        raise BackendUnavailableError(
            f"real-gpu parity suite requires CUDA GPU, but detected {cuda_info['device_name']}.",
            agent_fix_hint=(
                "Run scripts/run_serving_parity_suite.py --mode real-gpu on a CUDA GPU node "
                "(Colab T4/L4/A100 or win-dev) with mounted CAS weights, or use --mode dry-run "
                "for CPU contract/wiring verification."
            ),
            details={"mode": "real-gpu", "cuda": cuda_info},
        )

    with run_loopback_serving_server(
        host=host,
        port=port,
        cas_dir=cas_dir,
        allow_mock=False,
        vram_budget_gb=vram_budget_gb,
    ) as handle:
        health_status, health_body = http_get_json(handle.host, handle.port, "/healthz")
        services_report: dict[str, dict[str, Any]] = {
            "sam2": _run_real_sam2_parity(handle, seed=seed),
            "dinov2_embed": _run_real_dinov2_parity(handle, seed=seed),
            "trellis2_4b": _run_real_trellis2_parity(handle, seed=seed),
            "diffusion_renderer": _run_real_diffusion_renderer_parity(handle, seed=seed),
            "gvhmr_motion": _run_real_motion_parity(handle, seed=seed),
        }
        vram_report = run_cuda_vram_lru_stress(
            mode="real-gpu",
            vram_cycles=vram_cycles,
            vram_budget_gb=vram_budget_gb,
            seed=seed,
            active_handle=handle,
        )

        failed_services = [k for k, v in services_report.items() if not bool(v["passed"])]
        vram_passed = bool(vram_report["passed"])
        all_passed = not failed_services and vram_passed

        report: dict[str, Any] = {
            "status": "ok" if all_passed else "error",
            "exit_code": int(ExitCode.OK if all_passed else ExitCode.CIRCUIT_BREAKER),
            "mode": "real-gpu",
            "real_gpu_verified": all_passed,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "cuda": cuda_info,
            "server": {
                "host": handle.host,
                "port": handle.port,
                "health_http_status": health_status,
                "version": health_body.get("version", ""),
            },
            "services": services_report,
            "vram_lru_stress": vram_report,
        }
        if not all_passed:
            raise QualityGateError(
                f"Serving parity/VRAM gate failed: failed_services={failed_services}, "
                f"vram_passed={vram_passed}",
                agent_fix_hint=(
                    "Inspect per-service parity metrics and VRAM drift in details; align "
                    "preprocessing/dtype/seed between offline library and HTTP serving adapter."
                ),
                details=report,
            )
        return report


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively convert NaN/Inf/Path/NumPy values into strict RFC 8259 JSON values."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _write_report_file(output_path: Path, payload: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_json_value(payload)
    output_path.write_text(json.dumps(clean, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_serving_parity_suite.py",
        description="Offline-library vs loopback HTTP dervgen-serving parity & CUDA VRAM LRU suite.",
    )
    parser.add_argument(
        "--mode",
        choices=("real-gpu", "dry-run"),
        default="real-gpu",
        help="Execution mode: 'real-gpu' (strict CUDA + real weights) or 'dry-run' (CPU contract/wiring).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit pure machine-readable JSON to stdout.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Loopback bind host for dervgen-serving (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Loopback TCP port for dervgen-serving (default: 0 -> ephemeral free port).",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional file path to write JSON report.",
    )
    parser.add_argument(
        "--vram-cycles",
        type=int,
        default=3,
        help="Number of multi-model rotation cycles for VRAM LRU stress (default: 3).",
    )
    parser.add_argument(
        "--vram-budget-gb",
        type=float,
        default=None,
        help="Optional VRAMBudgetManager max_vram_gb override.",
    )
    parser.add_argument(
        "--cas-dir",
        default="",
        help="Optional override for serving CAS weight directory.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed shared across offline and HTTP runs (default: 42).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning deterministic Synapse ExitCode."""
    args = _build_arg_parser().parse_args(argv)
    cas_path = Path(args.cas_dir) if args.cas_dir else None
    output_path = Path(args.output) if args.output else None

    try:
        report = run_serving_parity_suite(
            mode=args.mode,
            host=args.host,
            port=int(args.port),
            cas_dir=cas_path,
            vram_cycles=int(args.vram_cycles),
            vram_budget_gb=args.vram_budget_gb,
            seed=int(args.seed),
        )
        exit_code = int(report.get("exit_code", ExitCode.OK))
    except SynapseError as exc:
        report = exc.to_json_dict()
        report["mode"] = str(args.mode)
        report["real_gpu_verified"] = False
        exit_code = int(exc.exit_code)
    except Exception as exc:
        report = {
            "status": "error",
            "exit_code": int(ExitCode.BACKEND_UNAVAILABLE),
            "error_type": type(exc).__name__,
            "mode": str(args.mode),
            "real_gpu_verified": False,
            "message": str(exc),
            "agent_fix_hint": (
                "Inspect unexpected exception in serving parity suite and verify runtime setup."
            ),
        }
        exit_code = int(ExitCode.BACKEND_UNAVAILABLE)

    if output_path is not None:
        _write_report_file(output_path, report)

    if args.json:
        sys.stdout.write(json.dumps(_sanitize_json_value(report), indent=2, allow_nan=False) + "\n")
    else:
        status_label = str(report.get("status", "unknown")).upper()
        sys.stdout.write(
            f"[serving-parity] mode={args.mode} status={status_label} "
            f"real_gpu_verified={report.get('real_gpu_verified', False)} "
            f"exit_code={exit_code}\n"
        )
        if report.get("status") != "ok":
            sys.stdout.write(f"  message: {report.get('message', '')}\n")
            if report.get("agent_fix_hint"):
                sys.stdout.write(f"  agent_fix_hint: {report['agent_fix_hint']}\n")
    sys.stdout.flush()
    return exit_code
