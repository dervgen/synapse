"""Slice-0 Dual Pilot Runner & 46-Case RFC 0124 Golden Benchmark Suites.

Implements ``DESIGN-0124-03 §4`` and ``PLAN-0192 §3 (Slice-0 S0-1..6) & §4``:
- ``run_slice0_pilots()`` -> :class:`Slice0Report` covering ``S0-1..6`` (Pilot A Bordeaux ->
  Champagne flute ``M1-A`` with real ``DualEllipseRevolveCalibrator`` + ``preserve_min_clearance``
  + Tier 2 optical parity; Pilot B 3-view neutral head -> smile +15% ``M1-C`` with
  ``/meshes/head/rest_positions`` frozen ``disp === 0.0 mm`` + feathered 7-region attribution
  Top-1 nose + commercial SPDX Exit 10 + negative mutations).
- ``build_rfc0124_benchmark_catalog()`` & ``run_benchmark_suite()`` -> **46 cases**:
  1. ``Glassware-Morph-Bench`` (12 cases)
  2. ``Face-Expr-3View-Bench`` (16 cases, synthetic/authorized digital humans only, ``pii_free=True``)
  3. ``Character-Morph-Bench`` (18 cases: hands, feet, hair, including explicit AI noisy &
     ``NEG-124-06..10`` anti-cheat negative cases with ``100%`` blocking rate).
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from synapse.errors import BackendUnavailableError
from synapse.morph.attribution import (
    build_canonical_7region_masks,
)
from synapse.morph.controller import (
    MAX_ACTIVE_DOMAIN_PROFILES,
    ForgeKitRouteExecutor,
    MorphRunResult,
    SimulatedForgeKitExecutor,
)
from synapse.morph.mcp_executor import (
    resolve_forgekit_mcp_command,
)
from synapse.morph.perception import (
    inspect_glb_for_sanitizer,
    inspect_photos_for_sanitizer,
    load_photo_view,
)
from synapse.morph.schemas import (
    EXIT_BACKEND_UNAVAILABLE,
    ImageInspectionSignal,
    MeshInspectionSignal,
    MorphTargetSpec,
    OmniMorphExitError,
)

ExecutionMode = Literal["simulated", "live_mcp"]

BenchmarkSuiteName = Literal[
    "Glassware-Morph-Bench",
    "Face-Expr-3View-Bench",
    "Character-Morph-Bench",
]

SpdxBucket = Literal["permissive", "research_only"]

BENCHMARK_SUITE_NAMES: tuple[BenchmarkSuiteName, ...] = (
    "Glassware-Morph-Bench",
    "Face-Expr-3View-Bench",
    "Character-Morph-Bench",
)

EXPECTED_CASE_COUNTS: dict[BenchmarkSuiteName, int] = {
    "Glassware-Morph-Bench": 12,
    "Face-Expr-3View-Bench": 16,
    "Character-Morph-Bench": 18,
}

TIER_GIT_MAX_MIB: float = 15.0

_REPO_ROOT: Path = Path(__file__).resolve().parents[3]

_FIXTURES_REL_ROOT: str = "data/fixtures/omnimorph_v1"

_FIXTURES_ROOT: Path = _REPO_ROOT / _FIXTURES_REL_ROOT


def _fixture_uri(rel_path: str) -> str:
    """Return a repo-relative POSIX fixture path rooted under ``data/fixtures/omnimorph_v1``."""
    return f"{_FIXTURES_REL_ROOT}/{rel_path.lstrip('/')}"


def resolve_omnimorph_fixture_path(uri: str) -> Path:
    """Resolve a repo-relative OmniMorph fixture path via ``_FIXTURES_ROOT``."""
    p = Path(uri)
    if p.is_absolute():
        return p
    prefix = f"{_FIXTURES_REL_ROOT}/"
    if uri.startswith(prefix):
        return _FIXTURES_ROOT / uri[len(prefix) :]
    return _REPO_ROOT / p


def list_slice0_fixture_uris() -> tuple[str, ...]:
    """Return all fixture URIs referenced by Slice-0 Dual Pilots and negative checks."""
    return (
        _fixture_uri("meshes/bordeaux_master.glb"),
        _fixture_uri("images/champagne_flute_rolled.png"),
        _fixture_uri("images/champagne_flute_mask.png"),
        _fixture_uri("meshes/dervgen_head_v1_neutral.glb"),
        _fixture_uri("images/head_front_0deg.png"),
        _fixture_uri("images/head_3q_35deg.png"),
        _fixture_uri("images/head_side_70deg.png"),
        _fixture_uri("meshes/base_right_hand.glb"),
        _fixture_uri("images/ai_6finger.png"),
    )


def _champagne_flute_profile() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Normalized Champagne flute 1D profile ``(y_norm, r)`` for Pilot A calibration."""
    knots_y = np.array(
        [0.00, 0.03, 0.06, 0.10, 0.44, 0.50, 0.62, 0.78, 0.92, 1.00],
        dtype=np.float64,
    )
    knots_r = np.array(
        [0.145, 0.142, 0.048, 0.018, 0.018, 0.045, 0.095, 0.105, 0.098, 0.088],
        dtype=np.float64,
    )
    y_grid = np.linspace(0.0, 1.0, 64, dtype=np.float64)
    r_grid = np.interp(y_grid, knots_y, knots_r)
    return y_grid, r_grid


def _synthesize_synthetic_face_with_region_perturbation(
    *,
    size: int = 96,
    perturbed_region: str | None = None,
    magnitude: float = 1.0,
) -> tuple[NDArray[np.float64], dict[str, NDArray[np.bool_]], NDArray[np.float64]]:
    """Synthesize a deterministic, 100% PII-free procedural digital-human portrait.

    Optional ``perturbed_region`` injects a localized contrast/shading geometry perturbation
    inside that canonical region for real feathered 7-region occlusion attribution testing.
    """
    h = w = size
    masks = build_canonical_7region_masks(h, w)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    yn = yy / float(h - 1)
    xn = xx / float(w - 1)

    face_oval = ((xn - 0.50) / 0.34) ** 2 + ((yn - 0.52) / 0.42) ** 2 <= 1.0
    img = np.full((h, w, 3), np.array([0.15, 0.17, 0.21], dtype=np.float64))

    shade = 0.88 + 0.12 * np.cos((xn - 0.50) * math.pi * 2.2) * np.cos((yn - 0.48) * math.pi * 1.6)
    skin = np.stack([0.76 * shade, 0.57 * shade, 0.46 * shade], axis=-1)
    img[face_oval] = skin[face_oval]

    img[masks["forehead"]] *= 1.03
    img[masks["brows"]] = np.array([0.24, 0.17, 0.13], dtype=np.float64)
    img[masks["eyes"]] = np.array([0.86, 0.85, 0.84], dtype=np.float64)
    iris_l = ((xn - 0.37) / 0.032) ** 2 + ((yn - 0.42) / 0.028) ** 2 <= 1.0
    iris_r = ((xn - 0.63) / 0.032) ** 2 + ((yn - 0.42) / 0.028) ** 2 <= 1.0
    img[iris_l | iris_r] = np.array([0.14, 0.12, 0.11], dtype=np.float64)
    img[masks["mouth"]] = np.array([0.66, 0.34, 0.33], dtype=np.float64)
    lip_line = masks["mouth"] & (np.abs(yn - 0.71) < 0.011)
    img[lip_line] = np.array([0.36, 0.18, 0.18], dtype=np.float64)
    img[masks["cheeks"]] = np.clip(
        img[masks["cheeks"]] + np.array([0.05, -0.02, -0.02]),
        0.0,
        1.0,
    )
    img[masks["jawline"]] *= 0.86

    # Baseline nasal bridge shading
    nose_m = masks["nose"]
    bridge = np.exp(-(((xn - 0.50) / 0.022) ** 2)) * np.exp(-(((yn - 0.51) / 0.085) ** 2))
    side_shadow = np.exp(-(((xn - 0.455) / 0.018) ** 2)) * np.exp(-(((yn - 0.54) / 0.075) ** 2))
    delta_nose = 0.18 * bridge - 0.16 * side_shadow
    img[nose_m] = np.clip(img[nose_m] + delta_nose[nose_m, None], 0.0, 1.0)

    if perturbed_region is not None and perturbed_region in masks:
        rm = masks[perturbed_region]
        # Inject strong localized structural/shading anomaly exclusively in perturbed_region
        ridge = np.sin((yn - 0.40) * 32.0) * 0.30 * magnitude
        asym = np.where(xn > 0.50, -0.28, 0.26) * magnitude
        delta = np.stack(
            [
                asym + ridge,
                -0.8 * asym + 0.6 * ridge,
                0.5 * asym - 0.7 * ridge,
            ],
            axis=-1,
        )
        img[rm] = np.clip(img[rm] + delta[rm], 0.0, 1.0)

    mean_face = np.full((h, w, 3), np.array([0.15, 0.17, 0.21], dtype=np.float64))
    mean_face[face_oval] = np.array([0.70, 0.53, 0.43], dtype=np.float64)
    return np.clip(img, 0.0, 1.0), masks, mean_face


@dataclass(frozen=True)
class Slice0CheckResult:
    """One Slice-0 Go/No-Go gate readout (``S0-1`` .. ``S0-6``)."""

    check_id: str
    title: str
    passed: bool
    metrics: dict[str, Any]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "title": self.title,
            "passed": self.passed,
            "metrics": dict(self.metrics),
            "summary": self.summary,
        }


def _resolve_execution_mode(
    *,
    simulate: bool,
    executor_mode: ExecutionMode | None,
) -> tuple[bool, ExecutionMode]:
    """Normalize ``simulate`` and ``executor_mode`` into ``(effective_simulate, label)``."""
    if executor_mode is not None:
        if executor_mode not in ("simulated", "live_mcp"):
            raise ValueError(
                f"Invalid executor_mode {executor_mode!r}; expected 'simulated' or 'live_mcp'."
            )
        return (executor_mode == "simulated"), executor_mode
    eff_sim = bool(simulate)
    return eff_sim, ("simulated" if eff_sim else "live_mcp")


def _resolve_live_mcp_command_or_raise(
    mcp_command: Sequence[str] | None,
    *,
    safe_root: Path,
) -> list[str]:
    """Resolve live ``forgekit-mcp`` stdio command or fail closed with ``BackendUnavailableError(30)``."""
    try:
        cmd = resolve_forgekit_mcp_command(mcp_command, safe_root=safe_root)
    except OmniMorphExitError as exc:
        raise BackendUnavailableError(
            str(exc),
            agent_fix_hint=exc.agent_fix_hint
            or "Build @dervgen/forgekit-mcp-server and set FORGEKIT_MCP_CLI, or pass simulate=True.",
            details=exc.diagnostics,
        ) from exc

    exe = cmd[0] if cmd else ""
    if not exe or (not Path(exe).is_file() and shutil.which(exe) is None):
        raise BackendUnavailableError(
            f"Live forgekit-mcp command executable not found: {exe!r}.",
            agent_fix_hint=(
                "Provide a valid forgekit-mcp binary via mcp_command / FORGEKIT_MCP_CLI, "
                "or pass simulate=True for offline contract verification."
            ),
            details={"command": cmd},
        )
    return cmd


def _check_live_executor_health_or_raise(executor: ForgeKitRouteExecutor) -> None:
    """Verify live MCP executor health, converting exit-30 errors to ``BackendUnavailableError``."""
    try:
        executor.check_backend_health()
    except BackendUnavailableError:
        raise
    except OmniMorphExitError as exc:
        if exc.exit_code_int == EXIT_BACKEND_UNAVAILABLE:
            raise BackendUnavailableError(
                str(exc),
                agent_fix_hint=exc.agent_fix_hint
                or "Verify forgekit-mcp stdio server starts cleanly and responds to tools/list.",
                details=exc.diagnostics,
            ) from exc
        raise


def _collect_live_sanitizer_signals(
    spec: MorphTargetSpec,
    *,
    base_dir: Path,
    mesh_signals: dict[str, MeshInspectionSignal] | None = None,
    image_signals: dict[str, ImageInspectionSignal] | None = None,
    target_size: int = 128,
) -> tuple[dict[str, MeshInspectionSignal] | None, dict[str, ImageInspectionSignal] | None]:
    """Extract real file-backed ``ReferenceSanitizer`` signals from on-disk ``.glb`` / ``.png`` fixtures."""
    resolved_mesh_sigs = mesh_signals
    if resolved_mesh_sigs is None and spec.base_asset_uri:
        base_cand = resolve_omnimorph_fixture_path(spec.base_asset_uri)
        if base_cand.is_file():
            resolved_mesh_sigs = {spec.base_asset_uri: inspect_glb_for_sanitizer(base_cand)}

    resolved_img_sigs = image_signals
    if resolved_img_sigs is None and spec.image_refs:
        views = []
        for iref in spec.image_refs:
            img_cand = resolve_omnimorph_fixture_path(iref.image_uri)
            if img_cand.is_file():
                views.append(load_photo_view(iref, base_dir=base_dir, target_size=target_size))
        if views:
            resolved_img_sigs = inspect_photos_for_sanitizer(views)

    return resolved_mesh_sigs, resolved_img_sigs


def _executor_profile_stats(executor: ForgeKitRouteExecutor) -> tuple[int, int]:
    """Return ``(max_concurrent_profiles_seen, lru_profile_count)`` for simulated or live executors."""
    if isinstance(executor, SimulatedForgeKitExecutor):
        return executor.max_concurrent_profiles_seen, len(executor.lru_profiles)
    active = getattr(executor, "_active_profiles", ())
    active_count = len(active) if isinstance(active, (list, tuple, set)) else 0
    return max(1, min(active_count, MAX_ACTIVE_DOMAIN_PROFILES)), active_count


@dataclass(frozen=True)
class Slice0Report:
    """Complete Slice-0 Dual Pilot Go/No-Go report (``S0-1..6``)."""

    checks: tuple[Slice0CheckResult, ...]
    pilot_a_result: MorphRunResult
    pilot_b_result: MorphRunResult
    all_passed: bool
    execution_mode: ExecutionMode = "simulated"

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_mode": self.execution_mode,
            "all_passed": self.all_passed,
            "passed_count": sum(1 for c in self.checks if c.passed),
            "total_checks": len(self.checks),
            "checks": [c.to_dict() for c in self.checks],
            "pilot_a": self.pilot_a_result.to_dict(),
            "pilot_b": self.pilot_b_result.to_dict(),
        }
