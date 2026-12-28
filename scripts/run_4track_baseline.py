#!/usr/bin/env python3
"""Reproducible 4-track Synapse-Bench baseline runner & leaderboard generator (PR-TD05 / M90).

Runs Synapse-Bench scenarios across deterministic mock reference adapters
(``mock_clean``, ``mock_perturbed``) and/or real video adapters (``wan21``,
``vace``, ``kling``, ``seedance``, ``veo``), then emits per-model run JSONs
and an aggregated ``4track.v2`` ``leaderboard.json`` / ``leaderboard.html``
via :func:`synapse.bench.compare.compare_runs`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.adapters.mock import DefectInjectionConfig, MockVideoAdapter
from synapse.bench._four_track_probes import (
    MONOCULAR_PHOTOMETRIC_PROBE_MODE,
    SYNTHETIC_SELF_PROBE_MODE,
    evaluate_synthetic_kinematics_and_volume_probe,
    evaluate_track1_geometry_probe,
    evaluate_video_albedo_probe,
    evaluate_video_depth_probe,
)
from synapse.bench.compare import aggregate_four_track_scores, compare_runs
from synapse.bench.report import render_comparison_html
from synapse.bench.traceboard_export import export_reports_to_otlp_jsonl
from synapse.bridge.http_json import resolve_gemini_api_key
from synapse.errors import (
    AssetNotFoundError,
    BackendUnavailableError,
    ContractValidationError,
    ExitCode,
    QualityGateError,
    SynapseError,
)
from synapse.pipeline.bench_runner import BenchPipelineRunner

SYNTHETIC_GEOMETRY_PROBE_MODE = SYNTHETIC_SELF_PROBE_MODE
DEFAULT_ADAPTERS: tuple[str, ...] = ("mock_clean", "mock_perturbed")


@dataclass(frozen=True)
class _AdapterSpec:
    """Resolved adapter configuration for a single 4-track baseline run."""

    label: str
    adapter: Any
    is_mock: bool
    geom_noise_m: float | None


def _resolve_git_sha() -> str:
    """Return Git HEAD SHA from ``SYNAPSE_GIT_SHA`` env var or local git, else 'unknown'."""
    env_sha = os.environ.get("SYNAPSE_GIT_SHA", "").strip()
    if env_sha:
        return env_sha
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _has_cuda_gpu() -> tuple[bool, str]:
    """Check whether PyTorch CUDA is available without importing torch if absent."""
    if importlib.util.find_spec("torch") is None:
        return False, ""
    try:
        import torch  # type: ignore[import-not-found,unused-ignore]

        if torch.cuda.is_available():
            return True, str(torch.cuda.get_device_name(0))
    except (ImportError, RuntimeError, AttributeError):
        return False, ""
    return False, ""


def _resolve_hardware(*, probe_gpu: bool = False) -> str:
    """Return a concise host/GPU hardware descriptor for baseline provenance."""
    if probe_gpu:
        has_gpu, gpu_name = _has_cuda_gpu()
        if has_gpu and gpu_name:
            return f"cuda ({gpu_name})"
    sys_name = platform.system() or "unknown"
    arch = platform.machine() or "unknown"
    return f"cpu ({sys_name} {arch})"


def _validate_4k_plus_1_frames(num_frames: int) -> None:
    """Enforce video temporal contract T = 4k + 1 (T >= 5, e.g. 5, 9, 17, 33)."""
    if isinstance(num_frames, bool) or num_frames < 5 or (num_frames - 1) % 4 != 0:
        raise ContractValidationError(
            f"num_frames must satisfy T = 4k + 1 with T >= 5 (e.g. 5, 9, 17), got {num_frames}.",
            agent_fix_hint="Pass a valid 4k+1 frame count >= 5 (e.g. --num-frames 5).",
        )


def _evaluate_track1_geometry(perturbation_m: float, seed: int) -> dict[str, Any]:
    """Synthetic self-comparison Track-1 geometric probe on built-in primitive meshes.

    Delegates to :func:`synapse.bench._four_track_probes.evaluate_track1_geometry_probe`
    so ``uv_stretch`` is always evaluated alongside ``chamfer_mm``, ``f_score_1mm``,
    and ``is_watertight``.
    """
    return evaluate_track1_geometry_probe(perturbation_m=perturbation_m, seed=seed)


class _DepthCapturingAdapter:
    """Transparent adapter observer capturing (fgpp_sequence, video_result) for Track-4 depth probe."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._last_fgpp: Any = None
        self.captured_pairs: list[tuple[Any, Any]] = []

    @property
    def adapter_id(self) -> str:
        return str(getattr(self._inner, "adapter_id", "unknown"))

    def prepare_conditions(self, fgpp_sequence: Any, config: Any) -> Any:
        self._last_fgpp = fgpp_sequence
        return self._inner.prepare_conditions(fgpp_sequence, config)

    def generate(self, payload: Any, config: Any) -> Any:
        result = self._inner.generate(payload, config)
        if self._last_fgpp is not None:
            self.captured_pairs.append((self._last_fgpp, result))
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _compute_depth_probe_from_captures(
    captured_pairs: Sequence[tuple[Any, Any]],
) -> dict[str, Any] | None:
    """Evaluate Track-4 monocular photometric depth RMSE across captured scenario pairs."""
    rmse_vals: list[float] = []
    for fgpp_seq, video_res in captured_pairs:
        frames = getattr(video_res, "frames_srgb_u8", None)
        fgpp_frames = getattr(fgpp_seq, "frames", None)
        if frames is None or not fgpp_frames:
            continue
        gt_depths: list[np.ndarray] = []
        valid_masks: list[np.ndarray] = []
        for frame in fgpp_frames:
            d = getattr(frame, "depth", None)
            if d is None:
                continue
            d_arr = np.asarray(d, dtype=np.float64)
            gt_depths.append(d_arr)
            cm = getattr(frame, "cryptomatte_id", None)
            if cm is not None and np.any(np.asarray(cm) > 0):
                valid_masks.append((d_arr > 0.0) & (np.asarray(cm) > 0))
            else:
                valid_masks.append(d_arr > 0.0)
        if not gt_depths:
            continue
        try:
            res = evaluate_video_depth_probe(
                np.asarray(frames, dtype=np.float64) / 255.0,
                gt_depths,
                valid_masks=valid_masks,
            )
            rmse_vals.append(float(res["depth_rmse_m"]))
        except ContractValidationError:
            continue
    if not rmse_vals:
        return None
    return {
        "depth_probe_mode": MONOCULAR_PHOTOMETRIC_PROBE_MODE,
        "depth_rmse_m": round(float(np.mean(rmse_vals)), 6),
    }


def _compute_albedo_probe_from_captures(
    captured_pairs: Sequence[tuple[Any, Any]],
) -> dict[str, Any] | None:
    """Evaluate Track-4 photometric albedo DeltaE00 across captured scenario pairs when missing."""
    de_vals: list[float] = []
    for fgpp_seq, video_res in captured_pairs:
        frames = getattr(video_res, "frames_srgb_u8", None)
        fgpp_frames = getattr(fgpp_seq, "frames", None)
        if frames is None or not fgpp_frames:
            continue
        gt_albedos: list[np.ndarray] = []
        valid_masks: list[np.ndarray] = []
        for frame in fgpp_frames:
            bc = getattr(frame, "base_color", None)
            if bc is None:
                continue
            bc_arr = np.asarray(bc, dtype=np.float64)
            gt_albedos.append(bc_arr)
            cm = getattr(frame, "cryptomatte_id", None)
            if cm is not None and np.any(np.asarray(cm) > 0):
                valid_masks.append(np.asarray(cm) > 0)
            else:
                valid_masks.append(np.ones(bc_arr.shape[:2], dtype=bool))
        if not gt_albedos:
            continue
        try:
            res = evaluate_video_albedo_probe(
                np.asarray(frames, dtype=np.float64) / 255.0,
                gt_albedos,
                valid_masks=valid_masks,
            )
            de_vals.append(float(res["albedo_delta_e00"]))
        except ContractValidationError:
            continue
    if not de_vals:
        return None
    return {
        "albedo_probe_mode": MONOCULAR_PHOTOMETRIC_PROBE_MODE,
        "albedo_delta_e00": round(float(np.mean(de_vals)), 6),
    }


def _build_adapter_spec(
    raw_name: str,
    *,
    wan_model_path: str | Path | None = None,
    serving_url: str | None = None,
) -> _AdapterSpec:
    """Resolve a CLI adapter token to an executable adapter or fail closed (Exit 10/30)."""
    token = raw_name.strip().lower()
    if token in ("mock_clean", "mock"):
        return _AdapterSpec(
            label="mock_clean",
            adapter=MockVideoAdapter(),
            is_mock=True,
            geom_noise_m=0.0,
        )
    if token in ("mock_perturbed", "mock_perturbed_baseline"):
        return _AdapterSpec(
            label="mock_perturbed_baseline",
            adapter=MockVideoAdapter(
                defects=[
                    DefectInjectionConfig(
                        silhouette_shift_px=2,
                        flicker_amplitude=0.12,
                        kelvin_shift=900.0,
                    )
                ]
            ),
            is_mock=True,
            geom_noise_m=0.012,
        )

    url = (serving_url or "").strip()
    model_path_str = str(wan_model_path).strip() if wan_model_path is not None else ""

    if token in ("wan21", "wan", "wan2.1"):
        from synapse.adapters.wan import FoundaryHttpTransport, WanAdapter

        if url:
            return _AdapterSpec(
                label="wan21",
                adapter=WanAdapter(backend=FoundaryHttpTransport(endpoint_url=url)),
                is_mock=False,
                geom_noise_m=None,
            )
        if not model_path_str or not Path(model_path_str).exists():
            raise BackendUnavailableError(
                f"Real adapter 'wan21' requires local weights via --wan-model-path or a live --serving-url "
                f"(got wan_model_path={model_path_str!r}).",
                agent_fix_hint=(
                    "Run on a CUDA GPU node with --wan-model-path /path/to/Wan2.1-Diffusers "
                    "or pass --serving-url http://127.0.0.1:8080/v1/generate."
                ),
            )
        has_gpu, _ = _has_cuda_gpu()
        if not has_gpu or importlib.util.find_spec("diffusers") is None:
            raise BackendUnavailableError(
                "Real adapter 'wan21' requires CUDA GPU + torch + diffusers for local inference.",
                agent_fix_hint="Run on a Colab/CUDA GPU node or pass --serving-url.",
            )
        from synapse.adapters.wan_diffusers import DiffusersWanBackend

        return _AdapterSpec(
            label="wan21",
            adapter=WanAdapter(backend=DiffusersWanBackend(model_id_or_path=model_path_str)),
            is_mock=False,
            geom_noise_m=None,
        )

    if token in ("vace", "wan21_vace"):
        from synapse.adapters.vace import DiffusersVaceBackend, FoundaryVaceBackend, VaceAdapter

        if url:
            return _AdapterSpec(
                label="vace",
                adapter=VaceAdapter(backend=FoundaryVaceBackend(endpoint_url=url)),
                is_mock=False,
                geom_noise_m=None,
            )
        if not model_path_str or not Path(model_path_str).exists():
            raise BackendUnavailableError(
                f"Real adapter 'vace' requires local weights via --wan-model-path or a live --serving-url "
                f"(got wan_model_path={model_path_str!r}).",
                agent_fix_hint=(
                    "Pass --wan-model-path /path/to/Wan2.1-VACE or --serving-url http://127.0.0.1:8080/v1/vace."
                ),
            )
        has_gpu, _ = _has_cuda_gpu()
        if not has_gpu or importlib.util.find_spec("diffusers") is None:
            raise BackendUnavailableError(
                "Real adapter 'vace' requires CUDA GPU + torch + diffusers for local inference.",
                agent_fix_hint="Run on a Colab/CUDA GPU node or pass --serving-url.",
            )
        return _AdapterSpec(
            label="vace",
            adapter=VaceAdapter(backend=DiffusersVaceBackend(model_path=model_path_str)),
            is_mock=False,
            geom_noise_m=None,
        )

    if token in ("kling", "seedance", "veo"):
        from synapse.adapters import cloud as _cloud

        env_prefix = token.upper()
        api_url = url or os.environ.get(f"{env_prefix}_API_URL", "").strip()
        api_token = os.environ.get(f"{env_prefix}_API_TOKEN", "").strip() or (
            resolve_gemini_api_key().api_key if token == "veo" else ""
        )
        if not api_url or not api_token:
            raise BackendUnavailableError(
                f"Cloud adapter '{token}' requires endpoint URL and API credentials "
                f"({env_prefix}_API_URL / --serving-url and {env_prefix}_API_TOKEN).",
                agent_fix_hint=(
                    f"Export {env_prefix}_API_URL and {env_prefix}_API_TOKEN (or pass --serving-url)."
                ),
            )
        transport = _cloud.HttpCloudTransport(
            provider=token, api_token=api_token, endpoint_url=api_url
        )
        adapter_cls: Any = {
            "kling": _cloud.KlingAdapter,
            "seedance": _cloud.SeedanceAdapter,
            "veo": _cloud.VeoAdapter,
        }[token]
        return _AdapterSpec(
            label=token,
            adapter=adapter_cls(transport=transport),
            is_mock=False,
            geom_noise_m=None,
        )

    raise ContractValidationError(
        f"Unknown adapter '{raw_name}'. Expected mock_clean, mock_perturbed, wan21, vace, kling, seedance, or veo.",
        agent_fix_hint="Pass --adapters with valid comma-separated adapter IDs.",
    )


def _extract_proxy_flag(reports: Sequence[Any], key: str) -> bool | None:
    """Aggregate a boolean proxy-metric flag (0.0/1.0) across scenario reports."""
    seen = [float(r.metrics[key]) for r in reports if key in r.metrics]
    if not seen:
        return None
    return any(v > 0.5 for v in seen)


_SUPPLEMENT_TRACK1_KEYS: tuple[str, ...] = (
    "chamfer_mm",
    "f_score_1mm",
    "is_watertight",
    "uv_stretch",
)
_SUPPLEMENT_TRACK3_KEYS: tuple[str, ...] = (
    "foot_sliding_cm",
    "bone_length_drift_pct",
    "volume_breathing_pct",
)


def _load_supplement_track_metrics(
    paths: Sequence[str | Path],
    *,
    allowed_keys: tuple[str, ...],
    track_label: str,
) -> tuple[dict[str, float], list[str]]:
    """Load verified supplemental track metrics from one or more sealed baseline JSON files.

    Fails closed with ``AssetNotFoundError`` (Exit 20) if any file is missing, or
    ``ContractValidationError`` (Exit 10) if JSON is malformed or yields zero usable metrics.
    """
    merged: dict[str, float] = {}
    sources: list[str] = []
    for raw_p in paths:
        p = Path(raw_p)
        if not p.is_file():
            raise AssetNotFoundError(
                f"Supplemental {track_label} baseline file not found: {p}",
                agent_fix_hint=(
                    f"Pass an existing baseline JSON path via --supplement-{track_label}-baseline."
                ),
            )
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ContractValidationError(
                f"Invalid JSON in supplemental {track_label} baseline '{p}': {exc}",
                agent_fix_hint="Provide a valid sealed baseline JSON file.",
            ) from exc
        if not isinstance(data, dict):
            raise ContractValidationError(
                f"Supplemental {track_label} baseline '{p}' must be a JSON object.",
                agent_fix_hint="Provide a baseline JSON object containing 'metrics' or 'aggregate_metrics'.",
            )

        candidate_maps: list[dict[str, Any]] = []
        for subkey in ("metrics", "aggregate_metrics"):
            sub = data.get(subkey)
            if isinstance(sub, dict):
                candidate_maps.append(sub)
        comm = data.get("commercial_subset_v1")
        if isinstance(comm, dict) and isinstance(comm.get("aggregate_metrics"), dict):
            candidate_maps.append(comm["aggregate_metrics"])
        candidate_maps.append(data)

        extracted: dict[str, float] = {}
        for m_key in allowed_keys:
            for cmap in candidate_maps:
                val = cmap.get(m_key)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and np.isfinite(val):
                    extracted[m_key] = round(float(val), 6)
                    break
            if m_key not in extracted and m_key == "is_watertight":
                for cmap in candidate_maps:
                    val = cmap.get("watertight_rate")
                    if (
                        isinstance(val, (int, float))
                        and not isinstance(val, bool)
                        and np.isfinite(val)
                    ):
                        extracted[m_key] = round(float(val), 6)
                        break
            if m_key not in extracted and m_key == "bone_length_drift_pct":
                for cmap in candidate_maps:
                    val = cmap.get("max_bone_length_drift_mm")
                    if (
                        isinstance(val, (int, float))
                        and not isinstance(val, bool)
                        and np.isfinite(val)
                    ):
                        ref_bone_mm: float | None = None
                        for ref_map in (cmap, *candidate_maps):
                            for len_key in (
                                "mean_bone_length_mm",
                                "reference_bone_length_mm",
                                "bone_length_mm",
                            ):
                                cand = ref_map.get(len_key)
                                if (
                                    isinstance(cand, (int, float))
                                    and not isinstance(cand, bool)
                                    and np.isfinite(cand)
                                    and float(cand) > 0.0
                                ):
                                    ref_bone_mm = float(cand)
                                    break
                            if ref_bone_mm is not None:
                                break
                            cand_m = ref_map.get("mean_bone_length_m")
                            if (
                                isinstance(cand_m, (int, float))
                                and not isinstance(cand_m, bool)
                                and np.isfinite(cand_m)
                                and float(cand_m) > 0.0
                            ):
                                ref_bone_mm = float(cand_m) * 1000.0
                                break
                        # Anatomically realistic adult humanoid mean bone segment length (~280 mm)
                        denom_mm = ref_bone_mm if ref_bone_mm is not None else 280.0
                        extracted[m_key] = round((float(val) / denom_mm) * 100.0, 6)
                        break

        if not extracted:
            raise ContractValidationError(
                f"Supplemental {track_label} baseline '{p}' contained none of {list(allowed_keys)}.",
                agent_fix_hint=(
                    f"Supply a baseline JSON exposing at least one of {list(allowed_keys)}."
                ),
            )
        merged.update(extracted)
        sources.append(str(p))
    return merged, sources


def generate_four_track_baseline(
    *,
    output_dir: Path,
    seed: int = 42,
    resolution: int = 32,
    num_frames: int = 5,
    limit: int | None = None,
    adapters: Sequence[str] | None = None,
    wan_model_path: str | Path | None = None,
    serving_url: str | None = None,
    strict_neural_features: bool = False,
    strict_coverage: bool = True,
    supplement_track1_baselines: Sequence[str | Path] = (),
    supplement_track3_baselines: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Execute Synapse-Bench across selected adapters and emit ``4track.v2`` artifacts."""
    _validate_4k_plus_1_frames(num_frames)
    t0 = time.monotonic()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    supp_t1_metrics, supp_t1_sources = _load_supplement_track_metrics(
        supplement_track1_baselines,
        allowed_keys=_SUPPLEMENT_TRACK1_KEYS,
        track_label="track1",
    )
    supp_t3_metrics, supp_t3_sources = _load_supplement_track_metrics(
        supplement_track3_baselines,
        allowed_keys=_SUPPLEMENT_TRACK3_KEYS,
        track_label="track3",
    )
    suite_composition: dict[str, Any] = {}
    if supp_t1_sources:
        suite_composition["track1_3d_assets_supplements"] = supp_t1_sources
    if supp_t3_sources:
        suite_composition["track3_kinematics_supplements"] = supp_t3_sources

    adapter_tokens = list(adapters) if adapters else list(DEFAULT_ADAPTERS)
    if not adapter_tokens:
        raise ContractValidationError(
            "At least one adapter must be specified via --adapters.",
            agent_fix_hint="Pass e.g. --adapters mock_clean,mock_perturbed or --adapters wan21.",
        )

    resolved_specs = [
        _build_adapter_spec(
            tok,
            wan_model_path=wan_model_path,
            serving_url=serving_url,
        )
        for tok in adapter_tokens
    ]
    any_real_adapter = any(not s.is_mock for s in resolved_specs)

    git_sha = _resolve_git_sha()
    timestamp_utc = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    hardware = _resolve_hardware(probe_gpu=any_real_adapter or strict_neural_features)

    run_files: list[Path] = []
    otlp_files: list[Path] = []
    run_labels: list[str] = []
    run_payloads: dict[str, dict[str, Any]] = {}
    gate_summary: dict[str, dict[str, Any]] = {}
    scenario_count = 0
    fvd_proxy_flags: list[bool] = []

    for spec in resolved_specs:
        observed_adapter = _DepthCapturingAdapter(spec.adapter)
        runner = BenchPipelineRunner(
            observed_adapter,
            gate_profile="track_b_video",
            strict_neural_features=strict_neural_features,
        )
        if limit is not None:
            from synapse.bench.scenario import list_scenarios

            selected = list_scenarios()[:limit]
            reports = [
                runner.run_scenario(
                    s.id,
                    seed=seed,
                    resolution=(resolution, resolution),
                    num_frames=num_frames,
                )
                for s in selected
            ]
        else:
            reports = runner.run_all(
                seed=seed,
                resolution=(resolution, resolution),
                num_frames=num_frames,
            )

        if strict_neural_features:
            backend_errs = [
                r.error
                for r in reports
                if r.error
                and any(
                    tok in r.error
                    for tok in ("DINOv2", "VGG", "LPIPS", "R3D-18", "FVD", "torch", "weights")
                )
            ]
            if backend_errs:
                raise BackendUnavailableError(
                    f"strict_neural_features=True failed for '{spec.label}': {backend_errs[0]}",
                    agent_fix_hint=(
                        "Install synapse[gpu] with cached DINOv2, VGG16 LPIPS, and torchvision R3D-18 weights."
                    ),
                )

        scenario_count = len(reports)
        scenarios_passed = sum(
            1
            for r in reports
            if r.error is None and r.gate_verdict is not None and bool(r.gate_verdict.passed)
        )
        scenarios_failed = scenario_count - scenarios_passed
        gate_pass_rate = round(scenarios_passed / scenario_count, 6) if scenario_count > 0 else 0.0
        gate_summary[spec.label] = {
            "gate_pass_rate": gate_pass_rate,
            "scenarios_passed": scenarios_passed,
            "scenarios_failed": scenarios_failed,
        }

        fvd_is_proxy = _extract_proxy_flag(reports, "fvd_is_proxy")
        if fvd_is_proxy is not None:
            fvd_proxy_flags.append(fvd_is_proxy)
        dino_is_proxy = _extract_proxy_flag(reports, "dino_is_proxy")
        lpips_vgg_is_proxy = _extract_proxy_flag(reports, "lpips_vgg_is_proxy")

        is_real_gpu_tier = (
            (not spec.is_mock)
            and hardware.lower().startswith("cuda")
            and fvd_is_proxy is False
            and dino_is_proxy is False
            and lpips_vgg_is_proxy is False
            and gate_pass_rate > 0.0
        )
        run_provenance_tier = (
            "Tier-S" if spec.is_mock else ("Tier-G" if is_real_gpu_tier else "Tier-C")
        )

        payload: dict[str, Any] = {
            "adapter_id": spec.label,
            "is_mock": spec.is_mock,
            "provenance_tier": run_provenance_tier,
            "git_sha": git_sha,
            "timestamp_utc": timestamp_utc,
            "hardware": hardware,
            "fvd_is_proxy": fvd_is_proxy,
            "dino_is_proxy": dino_is_proxy,
            "lpips_vgg_is_proxy": lpips_vgg_is_proxy,
            "strict_neural_features": bool(strict_neural_features),
            "seed": int(seed),
            "resolution": [int(resolution), int(resolution)],
            "num_frames": int(num_frames),
            "scenario_count": scenario_count,
            "scenarios_passed": scenarios_passed,
            "scenarios_failed": scenarios_failed,
            "gate_pass_rate": gate_pass_rate,
            "reports": [r.to_dict() for r in reports],
        }
        extra_metrics: dict[str, Any] = {}
        if spec.is_mock and spec.geom_noise_m is not None:
            payload["geometry_probe_mode"] = SYNTHETIC_GEOMETRY_PROBE_MODE
            payload["kinematics_probe_mode"] = SYNTHETIC_GEOMETRY_PROBE_MODE
            extra_metrics.update(_evaluate_track1_geometry(spec.geom_noise_m, seed=seed))
            extra_metrics.update(
                evaluate_synthetic_kinematics_and_volume_probe(
                    perturbation_m=spec.geom_noise_m,
                    num_frames=num_frames,
                    seed=seed,
                )
            )
        elif not spec.is_mock and (supp_t1_metrics or supp_t3_metrics):
            extra_metrics.update(supp_t1_metrics)
            extra_metrics.update(supp_t3_metrics)
            payload["suite_composition"] = dict(suite_composition)

        has_native_depth = any(
            isinstance(r.metrics, dict) and "depth_rmse_m" in r.metrics for r in reports
        )
        if not has_native_depth:
            depth_probe = _compute_depth_probe_from_captures(observed_adapter.captured_pairs)
            if depth_probe is not None:
                payload["depth_probe_mode"] = depth_probe["depth_probe_mode"]
                extra_metrics.update(depth_probe)

        has_native_albedo = any(
            isinstance(r.metrics, dict) and "albedo_delta_e00" in r.metrics for r in reports
        )
        if not has_native_albedo:
            albedo_probe = _compute_albedo_probe_from_captures(observed_adapter.captured_pairs)
            if albedo_probe is not None:
                payload["albedo_probe_mode"] = albedo_probe["albedo_probe_mode"]
                extra_metrics.update(albedo_probe)

        if extra_metrics:
            payload["metrics"] = extra_metrics

        run_path = out_dir / f"{spec.label}.json"
        run_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
        otlp_path = export_reports_to_otlp_jsonl(
            reports,
            output_path=out_dir / f"{spec.label}.otlp.jsonl",
            run_name=f"synapse-4track-{spec.label}",
            engine="synapse-bench",
            artifact_uris={"bench/run_report/json": run_path.resolve().as_uri()},
        )
        run_files.append(run_path)
        otlp_files.append(otlp_path)
        run_labels.append(spec.label)
        run_payloads[spec.label] = payload

    if len(run_files) >= 2:
        comparison = compare_runs(
            run_files,
            labels=run_labels,
            strict_coverage=strict_coverage,
        )
    else:
        comparison = aggregate_four_track_scores(
            run_payloads,
            strict_coverage=strict_coverage,
        )

    if strict_coverage and comparison.incomplete:
        missing_by_model = comparison.missing_metrics_by_model()
        raise QualityGateError(
            f"4-track strict coverage gate failed: coverage_ratio={comparison.coverage_ratio:.6f}, "
            f"missing_metrics={comparison.missing_metrics}, per_model={missing_by_model}.",
            agent_fix_hint=(
                "Enable full 4-track metric probes (geometry, kinematics, depth) for every evaluated "
                "adapter, or pass --allow-partial to explicitly permit incomplete metric coverage."
            ),
        )

    overall_fvd_proxy: bool | None = any(fvd_proxy_flags) if fvd_proxy_flags else None
    all_mock = all(s.is_mock for s in resolved_specs)

    comp_dict = comparison.to_dict()
    comp_dict["provenance_tier"] = (
        "Tier-G"
        if comparison.real_overall_winner is not None
        else ("Tier-S" if all_mock else "Tier-C")
    )
    comp_dict["scenario_count"] = scenario_count
    comp_dict["num_frames"] = int(num_frames)
    comp_dict["git_sha"] = git_sha
    comp_dict["timestamp_utc"] = timestamp_utc
    comp_dict["hardware"] = hardware
    comp_dict["fvd_is_proxy"] = overall_fvd_proxy
    if all_mock:
        comp_dict["geometry_probe_mode"] = SYNTHETIC_GEOMETRY_PROBE_MODE
        comp_dict["kinematics_probe_mode"] = SYNTHETIC_GEOMETRY_PROBE_MODE
    comp_dict["depth_probe_mode"] = MONOCULAR_PHOTOMETRIC_PROBE_MODE
    if suite_composition:
        comp_dict["suite_composition"] = dict(suite_composition)
    comp_dict["gate_summary"] = gate_summary
    comp_dict["elapsed_sec"] = round(time.monotonic() - t0, 4)

    leaderboard_json = out_dir / "leaderboard.json"
    leaderboard_html = out_dir / "leaderboard.html"
    leaderboard_json.write_text(json.dumps(comp_dict, indent=2, allow_nan=False), encoding="utf-8")
    render_comparison_html(comparison, output_path=leaderboard_html)

    primary_label = "mock_clean" if "mock_clean" in gate_summary else run_labels[0]
    primary_gate = gate_summary.get(
        primary_label,
        {"gate_pass_rate": 0.0, "scenarios_passed": 0, "scenarios_failed": scenario_count},
    )
    return {
        "status": "ok",
        "exit_code": int(ExitCode.OK),
        "schema_version": comparison.schema_version,
        "scenario_count": scenario_count,
        "num_frames": int(num_frames),
        "is_mock": all_mock,
        "adapters": list(run_labels),
        "git_sha": git_sha,
        "timestamp_utc": timestamp_utc,
        "hardware": hardware,
        "fvd_is_proxy": overall_fvd_proxy,
        "geometry_probe_mode": SYNTHETIC_GEOMETRY_PROBE_MODE if all_mock else None,
        "kinematics_probe_mode": SYNTHETIC_GEOMETRY_PROBE_MODE if all_mock else None,
        "depth_probe_mode": MONOCULAR_PHOTOMETRIC_PROBE_MODE,
        "strict_coverage": bool(strict_coverage),
        "coverage_ratio": comparison.coverage_ratio,
        "incomplete": comparison.incomplete,
        "measured_metrics": list(comparison.measured_metrics),
        "missing_metrics": list(comparison.missing_metrics),
        "overall_winner": comparison.overall_winner,
        "real_overall_winner": comparison.real_overall_winner,
        "mock_reference_winner": comparison.mock_reference_winner,
        "track_winners": comparison.track_winners,
        "mock_reference_track_winners": comparison.mock_reference_track_winners,
        "gate_summary": gate_summary,
        "gate_pass_rate": primary_gate["gate_pass_rate"],
        "scenarios_passed": primary_gate["scenarios_passed"],
        "scenarios_failed": primary_gate["scenarios_failed"],
        "run_files": [str(p) for p in run_files],
        "otlp_files": [str(p) for p in otlp_files],
        "leaderboard_json": str(leaderboard_json),
        "leaderboard_html": str(leaderboard_html),
        "suite_composition": dict(suite_composition),
        "elapsed_sec": comp_dict["elapsed_sec"],
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for generating reproducible 4-track Synapse-Bench baseline artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "baselines" / "synapse_bench_4track",
        help="Directory to write per-model run JSONs and leaderboard artifacts.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--resolution",
        type=int,
        default=32,
        help="Square frame resolution for baseline evaluation (default: 32).",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=5,
        help="Frames per scenario for baseline evaluation, must be 4k+1 >= 5 (default: 5).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional scenario count cap (default: all 50 built-in scenarios).",
    )
    parser.add_argument(
        "--adapters",
        default="mock_clean,mock_perturbed",
        help=(
            "Comma-separated adapter IDs (default: mock_clean,mock_perturbed). "
            "Supports real adapters: wan21, vace, kling, seedance, veo."
        ),
    )
    parser.add_argument(
        "--wan-model-path",
        type=Path,
        default=None,
        help="Local Diffusers weights directory for wan21/vace adapters.",
    )
    parser.add_argument(
        "--serving-url",
        default=None,
        help="HTTP inference endpoint URL for wan21/vace/cloud adapters.",
    )
    parser.add_argument(
        "--strict-neural-features",
        action="store_true",
        default=False,
        help="Require pretrained neural backbones (DINOv2, VGG16 LPIPS, R3D-18 FVD); fail closed Exit 30.",
    )
    parser.add_argument(
        "--strict-coverage",
        action="store_true",
        default=True,
        help="Require 14/14 4-track metric coverage (default: enabled; fail closed Exit 40).",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        default=False,
        help="Explicitly allow partial 4-track coverage (< 14/14 metrics) without Exit 40.",
    )
    parser.add_argument(
        "--supplement-track1-baseline",
        action="append",
        default=[],
        help=(
            "Sealed Track-1 3D geometry baseline JSON (e.g. benchmarks/recon_bench/baseline_v1.json) "
            "for composite real video+3D suite evaluation (repeatable; records suite_composition)."
        ),
    )
    parser.add_argument(
        "--supplement-track3-baseline",
        action="append",
        default=[],
        help=(
            "Sealed Track-3 kinematics baseline JSON (e.g. benchmarks/motion_bench/baseline_v1.json, "
            "benchmarks/dynamic_4d_bench/baseline_v1.json) for composite real suite evaluation (repeatable)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit summary JSON only to stdout.",
    )
    args = parser.parse_args(argv)

    adapters_list = [tok.strip() for tok in str(args.adapters).split(",") if tok.strip()]
    effective_strict_coverage = bool(args.strict_coverage) and not bool(args.allow_partial)

    try:
        res = generate_four_track_baseline(
            output_dir=args.output_dir,
            seed=args.seed,
            resolution=args.resolution,
            num_frames=args.num_frames,
            limit=args.limit,
            adapters=adapters_list,
            wan_model_path=args.wan_model_path,
            serving_url=args.serving_url,
            strict_neural_features=bool(args.strict_neural_features),
            strict_coverage=effective_strict_coverage,
            supplement_track1_baselines=args.supplement_track1_baseline,
            supplement_track3_baselines=args.supplement_track3_baseline,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(
                f"[4-Track Baseline] schema={res['schema_version']} "
                f"scenarios={res['scenario_count']} "
                f"real_winner={res['real_overall_winner']} "
                f"mock_ref_winner={res['mock_reference_winner']} "
                f"gate_pass_rate={res['gate_pass_rate']:.2%} "
                f"out={res['leaderboard_json']}"
            )
        return int(ExitCode.OK)
    except SynapseError as exc:
        if args.json:
            print(json.dumps(exc.to_json_dict(), indent=2))
        else:
            print(f"Error [{exc.exit_code}]: {exc}", file=sys.stderr)
        return int(exc.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
