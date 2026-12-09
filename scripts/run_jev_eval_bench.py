#!/usr/bin/env python3
"""CLI entrypoint for RFC 0106 Jev-Eval-Bench (5 blind splits / 6 dimensions)."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.bench.jev_eval_bench import (
    JevEvalBundle,
    evaluate_jev_eval_bench,
    write_jev_eval_report,
)
from synapse.errors import (
    AssetNotFoundError,
    ContractValidationError,
    ExitCode,
    SynapseError,
)

JEV_BASELINE_SCHEMA_VERSION = "jev_eval_bench.baseline.v1"

_HIGHER_IS_BETTER_METRICS: tuple[str, ...] = (
    "macro_auroc",
    "worst_probe_auroc",
    "gradient_spearman_rho",
    "gradient_pair_accuracy",
    "macro_zoom_global_recall",
    "macro_zoom_roi_recall",
    "macro_zoom_recall_lift",
    "goodhart_trap_detection_rate",
    "agent_forge_spearman_rho",
)
_LOWER_IS_BETTER_METRICS: tuple[str, ...] = (
    "ece_10bin",
    "brier_score",
)


def _resolve_git_sha() -> str:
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


def _resolve_hardware() -> str:
    sys_name = platform.system() or "unknown"
    arch = platform.machine() or "unknown"
    return f"cpu ({sys_name} {arch})"


def _build_baseline_payload(
    report_dict: dict[str, Any],
    *,
    git_sha: str,
    timestamp_utc: str,
    hardware: str,
    is_mock: bool,
) -> dict[str, Any]:
    return {
        "schema_version": JEV_BASELINE_SCHEMA_VERSION,
        "git_sha": git_sha,
        "timestamp_utc": timestamp_utc,
        "hardware": hardware,
        "is_mock": is_mock,
        "model_id": report_dict.get("model_id", "unknown"),
        "calibration_sha256": report_dict.get("calibration_sha256", ""),
        "production_eligible": bool(report_dict.get("production_eligible", False)),
        "metrics": dict(report_dict.get("metrics", {})),
    }


def _compare_jev_baseline(
    report_dict: dict[str, Any],
    baseline_path: Path,
    *,
    tol: float = 1e-6,
) -> dict[str, Any]:
    if not baseline_path.is_file():
        raise AssetNotFoundError(
            f"Jev-Eval-Bench baseline file not found: {baseline_path}",
            agent_fix_hint="Generate a baseline first with --write-baseline <path>.",
        )
    try:
        raw = json.loads(baseline_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ContractValidationError(
            f"Invalid JSON in Jev-Eval-Bench baseline '{baseline_path}': {exc}",
            agent_fix_hint="Regenerate the baseline JSON with --write-baseline.",
        ) from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("metrics"), dict):
        raise ContractValidationError(
            f"Malformed Jev-Eval-Bench baseline '{baseline_path}': missing 'metrics' object.",
            agent_fix_hint="Regenerate the baseline JSON with --write-baseline.",
        )

    base_m: dict[str, Any] = raw["metrics"]
    cur_m: dict[str, Any] = report_dict.get("metrics", {})
    regressions: list[dict[str, Any]] = []

    for key in _HIGHER_IS_BETTER_METRICS:
        if key in base_m and base_m[key] is not None and key in cur_m and cur_m[key] is not None:
            b_val = float(base_m[key])
            c_val = float(cur_m[key])
            if c_val < b_val - tol:
                regressions.append(
                    {
                        "metric": key,
                        "direction": "higher_is_better",
                        "baseline": b_val,
                        "current": c_val,
                    }
                )

    for key in _LOWER_IS_BETTER_METRICS:
        if key in base_m and base_m[key] is not None and key in cur_m and cur_m[key] is not None:
            b_val = float(base_m[key])
            c_val = float(cur_m[key])
            if c_val > b_val + tol:
                regressions.append(
                    {
                        "metric": key,
                        "direction": "lower_is_better",
                        "baseline": b_val,
                        "current": c_val,
                    }
                )

    return {
        "baseline_path": str(baseline_path),
        "baseline_schema_version": raw.get("schema_version"),
        "passed": len(regressions) == 0,
        "regressions": regressions,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run RFC 0106 Jev-Eval-Bench blind evaluation and emit jev_eval_report_v1.json."
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        required=True,
        help="Path to JevEvalBundle JSON file containing all 5 blind splits.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path for jev_eval_report_v1.json.",
    )
    parser.add_argument(
        "--write-baseline",
        type=Path,
        default=None,
        help="Write a standardized provenance baseline JSON to this path.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Compare against a baseline JSON; fail closed with Exit 40 on regression.",
    )
    parser.add_argument(
        "--allow-non-production",
        action="store_true",
        default=False,
        help="Disable NEG-106-02 strict promotion guard (local diagnostics only).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit pure JSON output to stdout (Synapse CLI contract).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if not args.bundle.is_file():
            raise AssetNotFoundError(
                f"Jev-Eval-Bench bundle file not found: {args.bundle}",
                agent_fix_hint="Pass --bundle benchmarks/jev_eval_bench/blind_eval_bundle_v1.json.",
            )
        git_sha = _resolve_git_sha()
        timestamp_utc = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        hardware = _resolve_hardware()

        raw = args.bundle.read_text(encoding="utf-8")
        bundle = JevEvalBundle.model_validate_json(raw)
        report = evaluate_jev_eval_bench(
            bundle,
            strict_promotion=not args.allow_non_production,
            raise_on_fail=False,
        )
        if args.output is not None:
            write_jev_eval_report(report, args.output)

        is_mock = not bool(bundle.production_eligible)
        payload: dict[str, Any] = report.model_dump()
        payload["git_sha"] = git_sha
        payload["timestamp_utc"] = timestamp_utc
        payload["hardware"] = hardware
        payload["is_mock"] = is_mock

        passed = bool(report.passed)

        if args.write_baseline is not None:
            baseline_payload = _build_baseline_payload(
                payload,
                git_sha=git_sha,
                timestamp_utc=timestamp_utc,
                hardware=hardware,
                is_mock=is_mock,
            )
            args.write_baseline.parent.mkdir(parents=True, exist_ok=True)
            args.write_baseline.write_text(
                json.dumps(baseline_payload, indent=2) + "\n",
                encoding="utf-8",
            )
            payload["baseline_written"] = str(args.write_baseline)

        if args.baseline is not None:
            cmp_res = _compare_jev_baseline(payload, args.baseline)
            payload["baseline_comparison"] = cmp_res
            if not cmp_res["passed"]:
                passed = False
                payload["passed"] = False

        print(json.dumps(payload, indent=2))
        return int(ExitCode.OK) if passed else int(ExitCode.CIRCUIT_BREAKER)
    except SynapseError as exc:
        print(json.dumps(exc.to_json_dict(), indent=2), file=sys.stderr)
        return int(exc.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
