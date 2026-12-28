"""GPU-less E1-E7 Full CPU Baseline Verification Runner on ubuntu24.

Executes real quantitative CPU/headless verification against the exported
Golden FGPP datasets (``fulgur`` Track-B & ``caelum-core`` Track-A),
``Synapse-Bench`` (50 scenarios), ``@aether//geo`` multi-view reconstruction,
and the ``SYN-RFC-0070`` RL + RSI closed loop:

- **E1**: FGPP 7-channel conditioning ablation (E1-A..E1-D), log-depth
  normalisation, and ``MockVideoAdapter`` Clean vs Defect-Injected quantitative
  metrics (``psnr_db``, ``silhouette_iou``, ``flicker_score``,
  ``temporal_warp_error``, ``depth_rmse_m``, ``normal_angular_error_deg``).
- **E2**: ACEScg intrinsic style extraction + soft-shoulder highlight rolloff
  and 16px surgical boundary ring CIE LAB matching + Laplacian blending.
- **E3**: 97-frame causal sliding window (W=97, S=64, overlap=33), sigmoid
  latent fusion, physical anchor pinning (t=0, 48, 96), and DiscontinuityDetector
  shot-cut reset.
- **E4**: WebDataset FeatureStore shard packing + round-trip verification,
  spec-compliant ``.safetensors`` weight writing + ``MultiLoRAManager`` SHA-256
  integrity/tamper checking, Gram-Schmidt orthogonalisation, and Cryptomatte
  multi-entity spatial attention mask orthogonality (0% leakage).
- **E5**: Track-B whitebox coarseness floor (>= 1500 vertices + articulated
  limbs), 50-scenario ``Synapse-Bench`` catalogue check, and live
  ``BenchPipelineRunner`` execution across a T1-T5 representative subset
  (>= 10 scenarios including ``t5_spatia_corridor_200f_memory``).
- **E6**: Multi-view Video-to-3D ``ReconPipeline`` roundtrip (preferring native
  ``@aether//geo`` when installed, fail-closed via ``--require-aether-geo``),
  verifying Clean vs Corrupted Chamfer differential ratio >= 3.0x.
- **E7**: Real ``CompositeRewardModel`` + ``AnalyticalPhysicsEvaluator`` +
  ``RewardHackingDetector`` + ``RLRSIClosedLoopOrchestrator`` over all 50
  ``Synapse-Bench`` scenarios with negative ExitCode 60 / ExitCode 61 checks.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import tarfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from synapse.bench import (
    list_scenarios,
)
from synapse.bridge.aether_bridge import has_aether_geo, has_aether_metrics
from synapse.errors import (
    ExitCode,
    SynapseError,
)
from synapse.fgpp import (
    FGPPSequence,
    import_fgpp,
)
from synapse.pipeline._verification.e1_to_e3 import (
    DEFAULT_DATASET_ROOT,
    _check_manifest_sha256,
    _resolve_git_sha,
    _verify_e1_conditioning_ablation,
    _verify_e2_style_and_composite,
    _verify_e3_long_horizon_scheduler,
)
from synapse.pipeline._verification.e4_to_e6 import (
    _verify_e4_feature_store_and_multi_lora,
    _verify_e5_whitebox_and_synapse_bench,
    _verify_e6_inverse_digital_twin,
)
from synapse.pipeline._verification.e7_rl import (
    _verify_e7_rl_augmented_lora,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Root directory of exported Golden FGPP datasets.",
    )
    parser.add_argument(
        "--report-out",
        "--output-dir",
        type=Path,
        default=Path("data/manifests/ubuntu24_cpu_verification_report.json"),
        dest="report_out",
        help="Path to write JSON verification report.",
    )
    parser.add_argument(
        "--exp",
        choices=["all", "e1", "e2", "e3", "e4", "e5", "e6", "e7"],
        default="all",
        help="Select verification experiment stage (default: all covers E1-E7).",
    )
    parser.add_argument(
        "--require-aether-geo",
        action="store_true",
        default=False,
        help="Fail closed (exit 30) if native @aether//geo extension is not available for E6.",
    )
    parser.add_argument(
        "--traceboard",
        nargs="?",
        const="__AUTO__",
        default=None,
        metavar="LOG_DIR",
        help=(
            "Enable Traceboard observability telemetry. Optionally specify LOG_DIR "
            "(defaults to <report-out parent>/traceboard)."
        ),
    )
    args = parser.parse_args()

    report_out: Path = args.report_out
    if report_out.is_dir():
        report_out = report_out / "cpu_verification_report.json"

    # --- Traceboard & RFC 0170 OTLP JSONL initialization (opt-in via --traceboard [LOG_DIR]) ---
    tb_started = False
    tb_status = "failed"
    tb_log_dir: Path | None = None
    if args.traceboard is not None:
        tb_log_dir = (
            report_out.parent / "traceboard"
            if args.traceboard == "__AUTO__"
            else Path(str(args.traceboard))
        )
        tb_log_dir.mkdir(parents=True, exist_ok=True)
        try:
            from synapse.observability import init_traceboard

            probe_inst = init_traceboard(
                log_dir=str(tb_log_dir),
                run_name="cpu-verification",
                engine="synapse-cpu-verify",
            )
            tb_started = probe_inst is not None
            sys.stdout.write((f"[traceboard] Telemetry enabled → {tb_log_dir}") + "\n")
        except Exception as tb_err:
            sys.stderr.write(
                (
                    f"[traceboard] WARNING: init failed ({tb_err}); "
                    "continuing with OTLP JSONL telemetry."
                )
                + "\n"
            )

    t0 = time.time()
    try:
        need_fgpp = args.exp in ("all", "e1", "e2", "e3", "e4")
        sha_results: dict[str, dict[str, Any]] = {}
        sha_checked_total = 0
        sha_failures_total = 0
        seq_b_17f: FGPPSequence | None = None
        seq_b_97f: FGPPSequence | None = None
        seq_a_17f: FGPPSequence | None = None

        if need_fgpp:
            dir_b_17f = args.dataset_root / "track_b_fulgur" / "course_102_pbr_17f"
            dir_b_97f = args.dataset_root / "track_b_fulgur" / "course_102_pbr_97f"
            dir_a_17f = args.dataset_root / "track_a_caelum" / "cornell_spheres_17f"

            bundle_tar = args.dataset_root / "synapse_colab_bundle_v1.tar.gz"
            if not dir_b_17f.exists() and bundle_tar.is_file():
                sys.stdout.write((f"Extracting {bundle_tar} -> {args.dataset_root} ...") + "\n")
                with tarfile.open(bundle_tar, "r:gz") as tar:
                    tar.extractall(path=args.dataset_root, filter="data")

            for label, ddir in [
                ("track_b_17f", dir_b_17f),
                ("track_b_97f", dir_b_97f),
                ("track_a_17f", dir_a_17f),
            ]:
                sha_res = _check_manifest_sha256(ddir)
                sha_results[label] = sha_res
                sha_checked_total += int(sha_res["checked"])
                sha_failures_total += int(sha_res["failed"])
                if sha_res["checked"] > 0:
                    sys.stdout.write(
                        (
                            f"  [SHA-256] {label}: {sha_res['passed']}/{sha_res['checked']} passed"
                            + (
                                f", MISMATCHES: {sha_res['mismatches']}"
                                if sha_res["failed"]
                                else ""
                            )
                        )
                        + "\n"
                    )

            if sha_checked_total == 0:
                sys.stderr.write(
                    (
                        "ERROR: 0 EXR files had SHA-256 entries in metadata.json. "
                        "Re-run scripts/prepare_datasets.py to generate per-frame SHA-256 checksums."
                    )
                    + "\n"
                )
                return int(ExitCode.RESOURCE_MISSING)

            if sha_failures_total > 0:
                sys.stderr.write(
                    (
                        f"ERROR: {sha_failures_total} SHA-256 checksum mismatch(es) detected. "
                        "EXR files may be corrupted or regenerated without updating the manifest."
                    )
                    + "\n"
                )
                return int(ExitCode.RESOURCE_MISSING)

            sys.stdout.write(
                (" ".join(["Loading Golden FGPP sequences from", str(args.dataset_root)])) + "\n"
            )
            import_fgpp_fn = import_fgpp
            for mod_name in ("scripts.run_cpu_verification", "synapse.pipeline.verification"):
                mod = sys.modules.get(mod_name)
                candidate = getattr(mod, "import_fgpp", None) if mod is not None else None
                if candidate is not None and candidate is not import_fgpp:
                    import_fgpp_fn = candidate
                    break
            seq_b_17f_raw = import_fgpp_fn(dir_b_17f, lazy=False)
            seq_b_97f_raw = import_fgpp_fn(dir_b_97f, lazy=False)
            seq_a_17f_raw = import_fgpp_fn(dir_a_17f, lazy=False)
            assert isinstance(seq_b_17f_raw, FGPPSequence)
            assert isinstance(seq_b_97f_raw, FGPPSequence)
            assert isinstance(seq_a_17f_raw, FGPPSequence)
            seq_b_17f = seq_b_17f_raw
            seq_b_97f = seq_b_97f_raw
            seq_a_17f = seq_a_17f_raw

        from synapse.observability import safe_log_scalar, traceboard_stage

        experiments_map: dict[str, dict[str, Any]] = {}
        experiment_status: dict[str, str] = {}
        stage_specs: list[tuple[str, str, Callable[[], dict[str, Any]]]] = []

        if args.exp in ("all", "e1"):
            assert seq_b_17f is not None
            assert seq_a_17f is not None
            b17, a17 = seq_b_17f, seq_a_17f
            stage_specs.append(
                (
                    "e1",
                    "E1_fgpp_conditioning_ablation",
                    lambda: _verify_e1_conditioning_ablation(b17, a17),
                )
            )
        if args.exp in ("all", "e2"):
            assert seq_a_17f is not None
            a17_2 = seq_a_17f
            stage_specs.append(
                (
                    "e2",
                    "E2_acescg_style_and_surgical_composite",
                    lambda: _verify_e2_style_and_composite(a17_2),
                )
            )
        if args.exp in ("all", "e3"):
            assert seq_b_97f is not None
            b97 = seq_b_97f
            stage_specs.append(
                (
                    "e3",
                    "E3_causal_sliding_window_and_shot_cut",
                    lambda: _verify_e3_long_horizon_scheduler(b97),
                )
            )
        if args.exp in ("all", "e4"):
            assert seq_a_17f is not None
            a17_4 = seq_a_17f
            stage_specs.append(
                (
                    "e4",
                    "E4_feature_store_and_cryptomatte_lora",
                    lambda: _verify_e4_feature_store_and_multi_lora(a17_4),
                )
            )
        if args.exp in ("all", "e5"):
            e5_fn = _verify_e5_whitebox_and_synapse_bench
            for mod_name in ("scripts.run_cpu_verification", "synapse.pipeline.verification"):
                mod = sys.modules.get(mod_name)
                candidate = (
                    getattr(mod, "_verify_e5_whitebox_and_synapse_bench", None)
                    if mod is not None
                    else None
                )
                if candidate is not None and candidate is not _verify_e5_whitebox_and_synapse_bench:
                    e5_fn = candidate
                    break
            stage_specs.append(
                (
                    "e5",
                    "E5_whitebox_floor_and_synapse_bench",
                    e5_fn,
                )
            )
        if args.exp in ("all", "e6"):
            require_geo = bool(args.require_aether_geo)
            stage_specs.append(
                (
                    "e6",
                    "E6_inverse_digital_twin_roundtrip",
                    lambda: _verify_e6_inverse_digital_twin(require_aether_geo=require_geo),
                )
            )
        if args.exp in ("all", "e7"):
            stage_specs.append(
                (
                    "e7",
                    "E7_rl_augmented_lora_closed_loop",
                    _verify_e7_rl_augmented_lora,
                )
            )

        for exp_idx, (short_key, exp_name, runner_fn) in enumerate(stage_specs):
            sys.stdout.write((f"[{exp_name}] Verifying ...") + "\n")
            with traceboard_stage(f"cpu_verify/{exp_name}") as stage:
                exp_res = runner_fn()
                experiments_map[exp_name] = exp_res
                status_str = str(exp_res.get("status", "FAIL"))
                experiment_status[short_key] = status_str
                passed = status_str == "PASS"
                safe_log_scalar(
                    f"cpu_verify/{exp_name}/passed",
                    1.0 if passed else 0.0,
                    step=exp_idx,
                )
                if stage is not None:
                    if passed:
                        stage.set_pass()
                    else:
                        stage.set_fail("experiment_failed")

        elapsed_sec = round(time.time() - t0, 3)
        all_passed = bool(experiments_map) and all(
            v.get("status") == "PASS" for v in experiments_map.values()
        )
        total_bench_scenarios = len(list_scenarios())

        report: dict[str, Any] = {
            "environment": os.environ.get("SYNAPSE_VERIFY_ENV", "cpu_headless"),
            "git_sha": _resolve_git_sha(),
            "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat().replace("+00:00", "Z"),
            "elapsed_sec": elapsed_sec,
            "all_passed": all_passed,
            "aether_geo_native": has_aether_geo(),
            "aether_metrics_native": has_aether_metrics(),
            "sha256_checked": bool(sha_checked_total > 0 and sha_failures_total == 0),
            "sha256_files_checked": sha_checked_total,
            "sha256_verification": sha_results,
            "synapse_bench_total_scenarios": total_bench_scenarios,
            "experiment_status": experiment_status,
            "experiments": experiments_map,
        }

        report_out.parent.mkdir(parents=True, exist_ok=True)
        if tb_log_dir is not None:
            from synapse.bench.traceboard_export import export_stage_dict_to_otlp_jsonl

            otlp_path = export_stage_dict_to_otlp_jsonl(
                experiments_map,
                output_path=tb_log_dir,
                run_name="cpu-verification",
                engine="synapse-cpu-verify",
                artifact_uris={"verify/report/json": report_out.resolve().as_uri()},
            )
            report["otlp_jsonl"] = str(otlp_path)
        report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

        safe_log_scalar("cpu_verify/elapsed_sec", elapsed_sec)
        safe_log_scalar("cpu_verify/all_passed", 1.0 if all_passed else 0.0)
        tb_status = "finished" if all_passed else "failed"

        banner = (
            "ALL E1-E7 CPU BASELINE VERIFICATIONS PASSED!"
            if args.exp == "all"
            else f"{args.exp.upper()} CPU VERIFICATION PASSED!"
        )
        sys.stdout.write((f"{banner} Report -> {report_out}") + "\n")
        return 0 if all_passed else int(ExitCode.CIRCUIT_BREAKER)
    except SynapseError as err:
        sys.stderr.write((f"ERROR ({type(err).__name__}, exit={int(err.exit_code)}): {err}") + "\n")
        return int(err.exit_code)
    finally:
        if tb_started:
            try:
                from synapse.observability import shutdown_traceboard

                shutdown_traceboard(status=tb_status)
            except Exception:
                pass  # Best-effort telemetry
