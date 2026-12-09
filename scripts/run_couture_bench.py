#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""CLI runner for Couture-Bench (SYN-RFC-0073 ``G-CHS-01 .. G-CHS-06``).

Deterministic exit codes:
    0  — All 6 hard gates passed across all evaluated assets (and no baseline regression)
    10 — Contract validation or G-CHS-06 commercial SPDX license violation
    20 — Missing manifest, missing baseline/GLB/roughness asset, or SHA-256 mismatch
    30 — Requested native geometry backend (aether_geo) unavailable
    40 — One or more G-CHS-01..05 quality gates or baseline regression checks failed
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.couture.bench import run_couture_bench
from synapse.errors import (
    AssetNotFoundError,
    ContractValidationError,
    ExitCode,
    SynapseError,
)

DEFAULT_MANIFEST = REPO_ROOT / "benchmarks" / "couture_bench" / "manifest_v1.json"
COUTURE_BASELINE_SCHEMA_VERSION = "couture_bench.baseline.v1"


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
) -> dict[str, Any]:
    total = int(report_dict.get("total_assets", 0))
    passed_assets = int(report_dict.get("passed_assets", 0))
    pass_rate = round(passed_assets / total, 6) if total > 0 else 0.0
    return {
        "schema_version": COUTURE_BASELINE_SCHEMA_VERSION,
        "git_sha": git_sha,
        "timestamp_utc": timestamp_utc,
        "hardware": hardware,
        "is_mock": False,
        "mode": report_dict.get("mode", "replay"),
        "commercial_only": bool(report_dict.get("commercial_only", True)),
        "geometry_backend": str(report_dict.get("geometry_backend", "auto")),
        "metrics": {
            "pass_rate": pass_rate,
            "passed_assets": passed_assets,
            "total_assets": total,
            "gate_pass_counts": dict(report_dict.get("gate_pass_counts", {})),
        },
    }


def _compare_couture_baseline(
    report_dict: dict[str, Any],
    baseline_path: Path,
) -> dict[str, Any]:
    if not baseline_path.is_file():
        raise AssetNotFoundError(
            f"Couture-Bench baseline file not found: {baseline_path}",
            agent_fix_hint="Generate a baseline first with --write-baseline <path>.",
        )
    try:
        raw = json.loads(baseline_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ContractValidationError(
            f"Invalid JSON in Couture-Bench baseline '{baseline_path}': {exc}",
            agent_fix_hint="Regenerate the baseline JSON with --write-baseline.",
        ) from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("metrics"), dict):
        raise ContractValidationError(
            f"Malformed Couture-Bench baseline '{baseline_path}': missing 'metrics' object.",
            agent_fix_hint="Regenerate the baseline JSON with --write-baseline.",
        )

    base_m: dict[str, Any] = raw["metrics"]
    total = int(report_dict.get("total_assets", 0))
    passed_assets = int(report_dict.get("passed_assets", 0))
    cur_pass_rate = round(passed_assets / total, 6) if total > 0 else 0.0

    regressions: list[dict[str, Any]] = []
    if "pass_rate" in base_m:
        base_rate = float(base_m["pass_rate"])
        if cur_pass_rate < base_rate - 1e-6:
            regressions.append(
                {"metric": "pass_rate", "baseline": base_rate, "current": cur_pass_rate}
            )
    if "passed_assets" in base_m:
        base_passed = int(base_m["passed_assets"])
        if passed_assets < base_passed:
            regressions.append(
                {"metric": "passed_assets", "baseline": base_passed, "current": passed_assets}
            )
    base_gates = base_m.get("gate_pass_counts")
    cur_gates = report_dict.get("gate_pass_counts", {})
    if isinstance(base_gates, dict):
        for gid, base_cnt in base_gates.items():
            cur_cnt = int(cur_gates.get(gid, 0))
            if cur_cnt < int(base_cnt):
                regressions.append(
                    {
                        "metric": f"gate_pass_counts.{gid}",
                        "baseline": int(base_cnt),
                        "current": cur_cnt,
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
        description="Run SYN-RFC-0073 Couture-Bench (G-CHS-01..06) batch evaluation."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Path to Couture-Bench manifest JSON (default: benchmarks/couture_bench/manifest_v1.json).",
    )
    parser.add_argument(
        "--mode",
        choices=("fast", "replay"),
        default="replay",
        help="Evaluation mode: fast (3 multi-part categories) or replay (all 7 categories).",
    )
    parser.add_argument(
        "--commercial-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enforce G-CHS-06 commercial-safe SPDX license allowlist (default: True).",
    )
    parser.add_argument(
        "--geometry-backend",
        choices=("auto", "native", "python"),
        default="auto",
        help="Geometry validation backend for G-CHS-01 (default: auto).",
    )
    parser.add_argument(
        "--skip-sha256",
        action="store_true",
        default=False,
        help="Skip SHA-256 verification on fixture files (diagnostics only).",
    )
    parser.add_argument(
        "--categories",
        default=None,
        help="Optional comma-separated category subset (e.g. footwear,blouse).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to write couture_bench_scorecard.json.",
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
        "--json",
        action="store_true",
        default=False,
        help="Emit pure JSON scorecard to stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cats = (
        [c.strip() for c in str(args.categories).split(",") if c.strip()]
        if args.categories
        else None
    )
    try:
        git_sha = _resolve_git_sha()
        timestamp_utc = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        hardware = _resolve_hardware()

        report = run_couture_bench(
            manifest_path=args.manifest,
            mode=cast(Literal["fast", "replay"], args.mode),
            commercial_only=bool(args.commercial_only),
            output_dir=args.output_dir,
            geometry_backend=cast(Literal["auto", "native", "python"], args.geometry_backend),
            verify_sha256=not bool(args.skip_sha256),
            categories=cats,
            raise_on_fail=False,
        )
        payload = report.to_dict()
        payload["git_sha"] = git_sha
        payload["timestamp_utc"] = timestamp_utc
        payload["hardware"] = hardware
        payload["is_mock"] = False

        exit_code = int(report.exit_code)

        if args.write_baseline is not None:
            baseline_payload = _build_baseline_payload(
                payload,
                git_sha=git_sha,
                timestamp_utc=timestamp_utc,
                hardware=hardware,
            )
            args.write_baseline.parent.mkdir(parents=True, exist_ok=True)
            args.write_baseline.write_text(
                json.dumps(baseline_payload, indent=2) + "\n",
                encoding="utf-8",
            )
            payload["baseline_written"] = str(args.write_baseline)

        if args.baseline is not None:
            cmp_res = _compare_couture_baseline(payload, args.baseline)
            payload["baseline_comparison"] = cmp_res
            if not cmp_res["passed"]:
                payload["passed"] = False
                if exit_code == int(ExitCode.OK):
                    exit_code = int(ExitCode.CIRCUIT_BREAKER)
                payload["exit_code"] = exit_code

        if args.json:
            sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        else:
            status = "PASS" if payload["passed"] else "FAIL"
            sys.stdout.write(
                f"[Couture-Bench {report.mode}] {status}: "
                f"{report.passed_assets}/{report.total_assets} assets passed "
                f"(backend={report.geometry_backend}, exit_code={exit_code}).\n"
            )
            if report.failed_gate_ids:
                sys.stderr.write(f"Failed gates: {', '.join(report.failed_gate_ids)}\n")
        return exit_code
    except SynapseError as exc:
        err_payload = exc.to_json_dict()
        if args.json:
            sys.stdout.write(json.dumps(err_payload, indent=2) + "\n")
        else:
            sys.stderr.write(f"Error [{int(exc.exit_code)}]: {exc}\n")
        return int(exc.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
