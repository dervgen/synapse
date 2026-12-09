#!/usr/bin/env python3
"""HY-Motion 1.0 6-category evaluation runner (CPU fast contract gate & Colab L4/A100 GPU SOP).

Implements PR-HM07 (``SYN-RFC-0075`` / ``PLAN-HY-MOTION-INTEGRATION.md``):
- ``--mode cpu-fast``: pure-CPU deterministic end-to-end contract verification covering
  ``NEG-HM01`` firewall, ``o6dp`` 201D codec + zero-slip IK, 65-bone ``ComposableHuman`` GLB
  export, 6-category SSAE decomposition (honestly marked unmeasured ``N/A`` unless a VLM
  endpoint is provided), and ``MotionBench-v1.1`` HTML report generation.
- ``--mode gpu-colab``: real-weight Colab L4 (24 GB) / A100 evaluation enforcing
  ``USE_HF_MODELS=0``, CAS weight verification (ExitCode 20 on missing), CUDA availability
  (ExitCode 30 on missing), territory/MAU opt-in (ExitCode 10 on violation), compute-storage
  separation under ``MyDrive/dervgen/work/{user}/synapse/``, and optional ``runtime.unassign()``.
"""

from __future__ import annotations

import argparse
import getpass
import importlib
import json
import os
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.bench.motion_bench import ClipEvalOutcome, MotionBenchScorecard
from synapse.bench.motion_report import render_motion_bench_html
from synapse.bench.motion_ssae_eval import evaluate_t2m_roundtrip_clip
from synapse.errors import (
    AssetNotFoundError,
    BackendUnavailableError,
    ContractValidationError,
    SynapseError,
)
from synapse.metrics.motion_ssae import SsaeCategory, aggregate_ssae_scores
from synapse.orchestration.provider_router import ProviderRouter
from synapse.recon.composable_human import export_hymotion_composable_glb
from synapse.recon.hymotion_client import (
    TextToMotionConfig,
    generate_text_to_motion,
)

STANDARD_6_CATEGORY_PROMPTS: tuple[tuple[SsaeCategory, str, float], ...] = (
    ("daily", "Stand up from rest and then wave with the right hand.", 3.0),
    ("fitness", "Perform a controlled squat then jump upward and land cleanly.", 3.0),
    ("game", "Crouch low then sidestep to the left in an alert stance.", 3.0),
    ("locomotion", "Walk forward steadily then turn left smoothly.", 3.0),
    ("social", "Bow politely then raise the left arm to greet.", 3.0),
    ("sports", "Step forward then swing the right arm in a tennis forehand.", 3.0),
)


def _probe_cuda_gpu() -> dict[str, Any]:
    """Probe PyTorch CUDA runtime safely without requiring torch in core CPU mode."""
    try:
        torch_mod: Any = importlib.import_module("torch")
        if not torch_mod.cuda.is_available():
            return {"cuda_available": False, "device_name": "cpu", "vram_gb": 0.0}
        props = torch_mod.cuda.get_device_properties(0)
        return {
            "cuda_available": True,
            "device_name": str(props.name),
            "vram_gb": round(float(props.total_memory) / (1024.0**3), 2),
        }
    except Exception:
        return {"cuda_available": False, "device_name": "cpu", "vram_gb": 0.0}


def _default_output_dir(mode: str) -> Path:
    date_str = datetime.now(UTC).strftime("%Y-%m-%d")
    user = getpass.getuser() or "dervgen"
    colab_drive = Path("/content/drive/MyDrive/dervgen")
    if mode == "gpu-colab" and colab_drive.is_dir():
        return colab_drive / "work" / user / "synapse" / date_str / "hymotion_eval"
    return Path(tempfile.gettempdir()) / f"synapse_hymotion_eval_{date_str}"


def _verify_gpu_colab_cas(cas_dir: Path, model_id: str) -> dict[str, Any]:
    """Verify required offline CAS weights exist for gpu-colab mode (fail-closed ExitCode 20)."""
    variant_dir = "HY-Motion-1.0-Lite" if model_id == "hy_motion_1_0_lite" else "HY-Motion-1.0"
    required_paths = {
        "stats_mean": cas_dir / "hy_motion_1_0" / "stats" / "Mean.npy",
        "stats_std": cas_dir / "hy_motion_1_0" / "stats" / "Std.npy",
        "dit_dir": cas_dir / "hy_motion_1_0" / variant_dir,
        "qwen3_8b": cas_dir / "qwen3_8b",
        "clip_l": cas_dir / "clip_vit_large_patch14",
    }
    missing = [
        f"{key}:{path}"
        for key, path in required_paths.items()
        if not (path.is_file() if key.startswith("stats_") else path.is_dir())
    ]
    if missing:
        raise AssetNotFoundError(
            f"Missing required HY-Motion CAS assets under '{cas_dir}': {missing}",
            agent_fix_hint=(
                "Run scripts/fetch_hymotion_assets.py --verify --cas-dir <dir> and mount "
                "offline CAS weights before executing --mode gpu-colab."
            ),
        )
    return {k: str(v) for k, v in required_paths.items()}


def _maybe_unassign_colab_runtime() -> bool:
    """Release Colab runtime when running inside Google Colab with --auto-unassign."""
    try:
        colab_runtime: Any = importlib.import_module("google.colab.runtime")
        colab_runtime.unassign()
        return True
    except Exception:
        return False


def run_hymotion_evaluation(
    *,
    mode: str = "cpu-fast",
    model_id: Literal["hy_motion_1_0", "hy_motion_1_0_lite"] = "hy_motion_1_0_lite",
    territory: str = "US",
    allow_restricted_community: bool = False,
    mau_estimate: int | None = None,
    serving_url: str | None = None,
    cas_dir: Path | None = None,
    output_dir: Path | None = None,
    require_ssae: bool = False,
    judge_model: str = "gemini-4-hydrogen",
    max_prompts: int = 6,
) -> dict[str, Any]:
    """Execute the 6-category HY-Motion evaluation harness in ``cpu-fast`` or ``gpu-colab`` mode."""
    if mode not in {"cpu-fast", "gpu-colab"}:
        raise ContractValidationError(
            f"Unsupported mode {mode!r}; expected 'cpu-fast' or 'gpu-colab'.",
            agent_fix_hint="Pass --mode cpu-fast or --mode gpu-colab.",
        )

    # 1. Policy pre-check via ProviderRouter (enforces EU-27/UK/KR, MAU <= 1M, opt-in)
    router = ProviderRouter()
    route = router.resolve(
        model_id,
        commercial_only=False,
        allow_restricted_community=allow_restricted_community,
        territory=territory,
        mau_estimate=mau_estimate,
    )

    gpu_info = _probe_cuda_gpu()
    cas_verified: dict[str, Any] | None = None
    if mode == "gpu-colab":
        if not gpu_info["cuda_available"]:
            raise BackendUnavailableError(
                "HY-Motion --mode gpu-colab requires an active CUDA GPU (L4/A100); none detected.",
                agent_fix_hint="Run on Google Colab L4/A100 or use --mode cpu-fast on CPU hosts.",
            )
        resolved_cas = cas_dir or Path(os.environ.get("DERVGEN_CAS_DIR", "/content/cas_hymotion"))
        cas_verified = _verify_gpu_colab_cas(resolved_cas, model_id)
        if not serving_url and not os.environ.get("DERVGEN_SERVING_URL", "").strip():
            raise BackendUnavailableError(
                "HY-Motion --mode gpu-colab requires --serving-url or DERVGEN_SERVING_URL.",
                agent_fix_hint="Start dervgen_serving sidecar with DERVGEN_RECON_WORKER_HY_MOTION and pass --serving-url.",
            )

    out_root = output_dir or _default_output_dir(mode)
    out_root.mkdir(parents=True, exist_ok=True)
    stats_dir = (
        (cas_dir or Path(os.environ.get("DERVGEN_CAS_DIR", ""))) / "hy_motion_1_0" / "stats"
        if mode == "gpu-colab"
        else None
    )

    t_start = time.perf_counter()
    clip_records: list[dict[str, Any]] = []
    outcomes: list[ClipEvalOutcome] = []
    ssae_results_objs: list[Any] = []
    peak_vram_gb: float = 0.0

    selected = STANDARD_6_CATEGORY_PROMPTS[
        : max(1, min(len(STANDARD_6_CATEGORY_PROMPTS), max_prompts))
    ]
    for idx, (category, prompt_text, duration_sec) in enumerate(selected, start=1):
        clip_dir = out_root / f"clip_{idx:02d}_{category}"
        clip_dir.mkdir(parents=True, exist_ok=True)

        cfg = TextToMotionConfig(
            model_id=model_id,
            duration_sec=duration_sec,
            seed=42 + idx,
            serving_url=serving_url or os.environ.get("DERVGEN_SERVING_URL") or None,
            stats_dir=stats_dir,
            commercial_only=False,
            allow_restricted_community=allow_restricted_community,
            territory=territory,
            mau_estimate=mau_estimate,
            allow_mock=(mode == "cpu-fast"),
            output_dir=clip_dir,
        )
        t0 = time.perf_counter()
        gen = generate_text_to_motion(prompt_text, config=cfg)
        elapsed_s = round(time.perf_counter() - t0, 3)

        glb_path = clip_dir / "composable_human.glb"
        glb_info = export_hymotion_composable_glb(gen.kinematics, glb_path)

        eval_res = evaluate_t2m_roundtrip_clip(
            prompt_text,
            category,
            gen.kinematics,
            prompt_id=f"hm_{idx:02d}_{category}",
            reextracted_v2m_kinematics=gen.kinematics if mode == "cpu-fast" else None,
            judge=None,
            judge_model=judge_model,
            require_ssae=require_ssae,
            allow_cpu_preview=True,
        )
        clip_vram = float(gen.telemetry.get("peak_vram_gb", 0.0) or 0.0)
        peak_vram_gb = max(peak_vram_gb, clip_vram)

        outcomes.append(
            ClipEvalOutcome(
                clip_id=f"hm_{idx:02d}_{category}",
                clip_name=prompt_text[:48],
                tier="tier_h_t2m_roundtrip",
                report=eval_res["report"],
                extract_sec_per_60f=elapsed_s,
                peak_vram_gb=clip_vram if clip_vram > 0.0 else None,
            )
        )
        clip_records.append(
            {
                "clip_id": f"hm_{idx:02d}_{category}",
                "category": category,
                "prompt": prompt_text,
                "frame_count": gen.kinematics.frame_count,
                "elapsed_sec": elapsed_s,
                "peak_vram_gb": clip_vram if clip_vram > 0.0 else None,
                "foot_sliding_cm": eval_res["report"].foot_sliding_cm,
                "max_bone_length_drift_mm": eval_res["report"].max_bone_length_drift_mm,
                "ssae": eval_res["ssae"],
                "glb_animated_joints": glb_info["animated_joint_count"],
                "glb_path": str(glb_path),
                "commercial_allowed": eval_res["commercial_allowed"],
                "license": eval_res["license"],
            }
        )
        # Re-read lightweight SsaeScoreResult for aggregation
        from synapse.metrics.motion_ssae import SsaeScoreResult

        ssae_d = eval_res["ssae"]
        ssae_results_objs.append(
            SsaeScoreResult(
                prompt_id=str(ssae_d["prompt_id"]),
                category=category,
                score_0_100=ssae_d["score_0_100"],
                passed_checks=int(ssae_d["passed_checks"]),
                total_checks=int(ssae_d["total_checks"]),
                check_verdicts=dict(ssae_d["check_verdicts"]),
                judge_model=ssae_d["judge_model"],
                is_measured=bool(ssae_d["is_measured"]),
                notes=str(ssae_d["notes"]),
            )
        )

    scorecard = MotionBenchScorecard(
        manifest_version="1.1.0",
        suite_mode="fast" if mode == "cpu-fast" else "gpu-nightly",
        backend=model_id,
        renderer="fulgur",
        git_sha=os.environ.get("GIT_SHA", "local"),
        timestamp_utc=datetime.now(UTC).isoformat(),
        outcomes=outcomes,
    )
    scorecard.recompute_aggregates()

    html_report = render_motion_bench_html(scorecard)
    html_path = out_root / "hymotion_eval_report.html"
    html_path.write_text(html_report, encoding="utf-8")

    summary: dict[str, Any] = {
        "status": "ok" if scorecard.passed else "failed",
        "mode": mode,
        "model_id": model_id,
        "territory": territory.upper(),
        "license_id": route.license_id,
        "commercial_allowed": route.commercial_allowed,
        "gpu": gpu_info,
        "cas_verified": cas_verified,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "total_elapsed_sec": round(time.perf_counter() - t_start, 3),
        "clip_count": len(clip_records),
        "ssae_summary": aggregate_ssae_scores(ssae_results_objs),
        "aggregate_metrics": scorecard.aggregate_metrics,
        "hard_violations": scorecard.hard_violations,
        "output_dir": str(out_root),
        "html_report": str(html_path),
        "clips": clip_records,
    }
    json_path = out_root / "hymotion_eval_report.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["json_report"] = str(json_path)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run HY-Motion 1.0 6-category evaluation (cpu-fast or gpu-colab)."
    )
    parser.add_argument("--mode", choices=("cpu-fast", "gpu-colab"), default="cpu-fast")
    parser.add_argument(
        "--model",
        choices=("hy_motion_1_0", "hy_motion_1_0_lite"),
        default="hy_motion_1_0_lite",
    )
    parser.add_argument("--territory", default="US")
    parser.add_argument("--allow-restricted-community", action="store_true")
    parser.add_argument("--mau-estimate", type=int, default=None)
    parser.add_argument("--serving-url", default=None)
    parser.add_argument("--cas-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--require-ssae", action="store_true")
    parser.add_argument("--judge-model", default="gemini-4-hydrogen")
    parser.add_argument("--max-prompts", type=int, default=6)
    parser.add_argument("--auto-unassign", action="store_true")
    parser.add_argument("--json", action="store_true", dest="json_output")
    args = parser.parse_args(argv)

    try:
        result = run_hymotion_evaluation(
            mode=args.mode,
            model_id=args.model,
            territory=args.territory,
            allow_restricted_community=args.allow_restricted_community,
            mau_estimate=args.mau_estimate,
            serving_url=args.serving_url,
            cas_dir=args.cas_dir,
            output_dir=args.output_dir,
            require_ssae=args.require_ssae,
            judge_model=args.judge_model,
            max_prompts=args.max_prompts,
        )
        if args.json_output:
            print(json.dumps(result))
        else:
            print(
                f"HY-Motion eval [{result['mode']}] {result['status']}: "
                f"{result['clip_count']} clips -> {result['html_report']}"
            )
        return 0 if result["status"] == "ok" else 40
    except SynapseError as exc:
        err_payload = {
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "exit_code": int(exc.exit_code),
            "agent_fix_hint": exc.agent_fix_hint,
        }
        if args.json_output:
            print(json.dumps(err_payload))
        else:
            print(f"ERROR ({int(exc.exit_code)}): {exc}", file=sys.stderr)
        return int(exc.exit_code)
    finally:
        if args.auto_unassign and args.mode == "gpu-colab":
            _maybe_unassign_colab_runtime()


if __name__ == "__main__":
    raise SystemExit(main())
