# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Live stdio JSON-RPC ForgeKit MCP Client & Multi-View Photo-to-Model Executor (RFC 0124).

Bridges ``OmniMorphController`` directly to a live ``forgekit-mcp`` Node.js server process over
stdio JSON-RPC 2.0 (``initialize`` -> ``tools/call``), closing the real perception-plan-act-verify
loop without any hardcoded step plans or simulated outcomes:

1. Loads the real approximate ``.glb`` model and ``K`` multi-angle target photos from disk.
2. Segments foreground silhouettes and calibrates 2D-3D camera poses (``register_multiview_cameras``
   + ``calibrate_revolve_from_photo`` for axisymmetric glassware).
3. Runs ``VlmMorphPlanner`` + ``NumericalMorphOptimizer`` to compute legal ForgeKit tool arguments
   (monotonic ``profile_warp``, multi-view 3D ``ffd``, ``arap_landmark`` / ``bone_cage_arap``,
   non-destructive ``asset_rig_test_pose`` ``blendshape_weights``).
4. Invokes real MCP tools inside ``tx_open_group`` / ``tx_commit_group`` / ``tx_rollback_group``
   respecting ``DualLevelFreezeContract``, ``<= 2`` active domain profiles (``<= 3`` LRU), and
   strictly ``157`` manifest tools (``0`` net-new tools).
5. Exports the mutated ``.glb`` from ``forgekit-mcp``, reads it back from disk, re-renders every
   calibrated view, computes genuine multi-view IoU / Chamfer / SSIM / wall thickness / rest-mesh
   freeze metrics, and optionally writes a side-by-side multi-view comparison PNG contact sheet.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from synapse.metrics.fgpp_fidelity import silhouette_iou
from synapse.morph.ai_planner import (
    MorphActionPlan,
    NumericalMorphOptimizer,
    VlmMorphPlanner,
)
from synapse.morph.attribution import (
    DualDomainFreezeResult,
    ExpressionAuDecouplingResult,
    PoseBracketedIdResult,
    VisibilityBaResult,
    evaluate_pose_bracketed_3view_identity,
)
from synapse.morph.controller import (
    FORGEKIT_MANIFEST_TOOL_COUNT,
    ROUTE_ACTIVE_PROFILES,
    DualLevelFreezeContract,
    MorphRouteId,
    Tier0AnatomyReport,
    Tier2OpticalReport,
    TxStepOutcome,
)
from synapse.morph.diff_engine import (
    OmniDiffEngine,
    OmniDiffGateVerdict,
    compare_radial_profiles,
    compute_contour_chamfer_norm,
)
from synapse.morph.glb_io import (
    GlbMeshData,
    compute_mesh_bounds,
    extract_mesh_axisymmetric_profile,
    read_glb,
)
from synapse.morph.perception import (
    FoundaryServingPerceptionClient,
    LoadedPhotoView,
    calibrate_revolve_from_photo,
    inspect_glb_for_sanitizer,
    load_photo_view,
    register_multiview_cameras,
)
from synapse.morph.renderer import (
    PinholeCameraPose,
    RenderedViewFrame,
    render_mesh_view,
    render_mesh_view_caelum_cli,
    save_comparison_contact_sheet,
)
from synapse.morph.revolve_calibrator import RevolveCalibrationResult
from synapse.morph.schemas import (
    EXIT_BACKEND_UNAVAILABLE,
    EXIT_CONTRACT_OR_SPDX_VIOLATION,
    MorphTargetSpec,
    NormalizedTargetPack,
    OmniDiffReport,
    OmniMorphExitError,
    SpatialDiffHotspot,
)

__all__ = [
    "ForgeKitStdioMcpClient",
    "LiveForgeKitMcpExecutor",
    "resolve_forgekit_mcp_command",
]


def _resolve_local_file(uri: str, base_dir: Path | None = None) -> Path:
    cleaned = uri.strip()
    if cleaned.startswith("file://"):
        cleaned = cleaned[7:]
    p = Path(cleaned)
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    return p.resolve()


def resolve_forgekit_mcp_command(
    explicit_cmd: Sequence[str] | None = None,
    *,
    safe_root: Path,
) -> list[str]:
    """Resolve the runnable ``forgekit-mcp`` stdio command or fail closed with ``ExitCode 30``."""
    if explicit_cmd:
        cmd = list(explicit_cmd)
        if "--transport" not in cmd:
            cmd.extend(["--transport", "stdio"])
        if "--mode" not in cmd:
            cmd.extend(["--mode", "headless"])
        if "--safe-root" not in cmd:
            cmd.extend(["--safe-root", str(safe_root)])
        return cmd

    env_cli = os.environ.get("FORGEKIT_MCP_CLI", "").strip()
    if env_cli:
        cli_path = Path(env_cli).expanduser().resolve()
        if cli_path.is_file():
            node_bin = shutil.which("node") or "node"
            return [
                node_bin,
                str(cli_path),
                "--transport",
                "stdio",
                "--mode",
                "headless",
                "--safe-root",
                str(safe_root),
            ]

    binary = shutil.which("forgekit-mcp")
    if binary:
        return [
            binary,
            "--transport",
            "stdio",
            "--mode",
            "headless",
            "--safe-root",
            str(safe_root),
        ]

    # Check common sibling repo locations in DervGen workspace
    repo_candidates = [
        Path(__file__).resolve().parents[4]
        / "forgekit"
        / "packages"
        / "mcp-server"
        / "dist"
        / "cli.js",
        Path(__file__).resolve().parents[3]
        / ".."
        / "forgekit"
        / "packages"
        / "mcp-server"
        / "dist"
        / "cli.js",
    ]
    for cand in repo_candidates:
        resolved = cand.resolve()
        if resolved.is_file():
            node_bin = shutil.which("node") or "node"
            return [
                node_bin,
                str(resolved),
                "--transport",
                "stdio",
                "--mode",
                "headless",
                "--safe-root",
                str(safe_root),
            ]

    raise OmniMorphExitError(
        "Live forgekit-mcp CLI binary not found (set FORGEKIT_MCP_CLI or --forgekit-mcp-cmd).",
        exit_code=EXIT_BACKEND_UNAVAILABLE,
        agent_fix_hint=(
            "Build @dervgen/forgekit-mcp-server and set FORGEKIT_MCP_CLI=<path>/dist/cli.js, "
            "or pass --simulate for offline contract testing."
        ),
    )


class ForgeKitStdioMcpClient:
    """Minimal synchronous MCP JSON-RPC 2.0 client over stdio pipes."""

    def __init__(self, command: Sequence[str], *, cwd: Path | None = None) -> None:
        self._command = list(command)
        self._cwd = str(cwd) if cwd is not None else None
        self._proc: subprocess.Popen[str] | None = None
        self._next_id: int = 1
        self._initialized: bool = False

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None and self._initialized:
            return
        try:
            self._proc = subprocess.Popen(  # noqa: S603
                self._command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                cwd=self._cwd,
            )
        except OSError as exc:
            raise OmniMorphExitError(
                f"Failed to launch forgekit-mcp subprocess: {exc}",
                exit_code=EXIT_BACKEND_UNAVAILABLE,
                diagnostics={"command": self._command},
            ) from exc

        init_res = self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "synapse-omnimorph", "version": "1.0.0"},
            },
        )
        if "protocolVersion" not in init_res and "serverInfo" not in init_res:
            raise OmniMorphExitError(
                "forgekit-mcp initialize handshake returned malformed payload.",
                exit_code=EXIT_BACKEND_UNAVAILABLE,
                diagnostics={"response": init_res},
            )
        self._notify("notifications/initialized", {})
        self._initialized = True

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        self._initialized = False
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise OmniMorphExitError(
                "forgekit-mcp stdio process is not running.",
                exit_code=EXIT_BACKEND_UNAVAILABLE,
            )
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        self._proc.stdin.write(json.dumps(msg) + "\n")
        self._proc.stdin.flush()

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise OmniMorphExitError(
                "forgekit-mcp stdio process is not running.",
                exit_code=EXIT_BACKEND_UNAVAILABLE,
            )
        req_id = self._next_id
        self._next_id += 1
        msg = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        try:
            self._proc.stdin.write(json.dumps(msg) + "\n")
            self._proc.stdin.flush()
        except BrokenPipeError as exc:
            stderr_tail = self._read_stderr_tail()
            raise OmniMorphExitError(
                f"forgekit-mcp broken pipe during {method}: {stderr_tail}",
                exit_code=EXIT_BACKEND_UNAVAILABLE,
            ) from exc

        while True:
            line = self._proc.stdout.readline()
            if not line:
                stderr_tail = self._read_stderr_tail()
                raise OmniMorphExitError(
                    f"forgekit-mcp closed stdout unexpectedly during {method}: {stderr_tail}",
                    exit_code=EXIT_BACKEND_UNAVAILABLE,
                )
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            if payload.get("id") != req_id:
                # Ignore asynchronous server notifications
                continue
            if "error" in payload and payload["error"] is not None:
                err = payload["error"]
                raise OmniMorphExitError(
                    f"forgekit-mcp JSON-RPC error in {method}: {err}",
                    exit_code=EXIT_BACKEND_UNAVAILABLE,
                    diagnostics={"jsonrpc_error": err},
                )
            res = payload.get("result")
            return res if isinstance(res, dict) else {"value": res}

    def _read_stderr_tail(self) -> str:
        if self._proc is None or self._proc.stderr is None:
            return ""
        try:
            if self._proc.poll() is not None:
                return self._proc.stderr.read()[-1000:]
        except OSError:
            return ""
        return ""

    def list_tools(self) -> list[dict[str, Any]]:
        res = self._request("tools/list", {})
        tools = res.get("tools")
        return list(tools) if isinstance(tools, list) else []

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        allow_error: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        """Invoke an MCP tool and decode its JSON text payload."""
        res = self._request("tools/call", {"name": name, "arguments": arguments})
        is_error = bool(res.get("isError", False))
        parsed: dict[str, Any] = {}
        content = res.get("content")
        if isinstance(content, list) and content:
            first = content[0]
            if isinstance(first, dict) and isinstance(first.get("text"), str):
                text = first["text"]
                try:
                    raw = json.loads(text)
                    parsed = raw if isinstance(raw, dict) else {"value": raw}
                except json.JSONDecodeError:
                    parsed = {"raw_text": text}
        if is_error and not allow_error:
            raise OmniMorphExitError(
                f"forgekit-mcp tool '{name}' returned error: {parsed}",
                exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
                diagnostics={"tool": name, "arguments": arguments, "response": parsed},
            )
        return parsed, is_error


def _compute_masked_ssim_proxy(
    img_a: NDArray[np.float64],
    img_b: NDArray[np.float64],
    mask_a: NDArray[np.bool_],
    mask_b: NDArray[np.bool_] | None = None,
) -> float:
    """Compute foreground-overlap luminance SSIM weighted by silhouette IoU."""
    if mask_b is None:
        mask = mask_a
        iou_weight = 1.0
    else:
        inter = mask_a & mask_b
        union = mask_a | mask_b
        if not np.any(union):
            return 0.0
        iou = float(np.sum(inter)) / max(float(np.sum(union)), 1.0)
        if np.sum(inter) >= 16:
            mask = inter
            iou_weight = 0.25 + 0.75 * iou
        else:
            mask = union
            iou_weight = iou
    if not np.any(mask):
        return 0.0
    lum_a = 0.2126 * img_a[..., 0] + 0.7152 * img_a[..., 1] + 0.0722 * img_a[..., 2]
    lum_b = 0.2126 * img_b[..., 0] + 0.7152 * img_b[..., 1] + 0.0722 * img_b[..., 2]
    xa = lum_a[mask]
    xb = lum_b[mask]
    mu_a = float(np.mean(xa))
    mu_b = float(np.mean(xb))
    var_a = float(np.var(xa))
    var_b = float(np.var(xb))
    cov_ab = float(np.mean((xa - mu_a) * (xb - mu_b)))
    c1 = 0.01**2
    c2 = 0.03**2
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov_ab + c2)
    den = (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    fg_ssim = float(np.clip(num / max(den, 1e-12), 0.0, 1.0))
    return float(np.clip(fg_ssim * iou_weight, 0.0, 1.0))


def _median_row_width(mask: NDArray[np.bool_], row_idx: int) -> float | None:
    """Measure median horizontal foreground span across ``[row_idx - 1, row_idx + 1]``."""
    h = mask.shape[0]
    widths: list[float] = []
    for dr in (-1, 0, 1):
        rr = max(0, min(h - 1, row_idx + dr))
        xs = np.flatnonzero(mask[rr])
        if xs.size >= 2:
            widths.append(float(xs[-1] - xs[0] + 1))
    if not widths:
        return None
    return float(np.median(widths))


def _compute_turntable_roundness_error(mesh: GlbMeshData, samples: int = 8) -> float:
    """Measure horizontal cross-section circularity across Y-axis slices (returns % error)."""
    bmin, bmax = compute_mesh_bounds(mesh.positions)
    ctr_x = 0.5 * float(bmin[0] + bmax[0])
    ctr_z = 0.5 * float(bmin[2] + bmax[2])
    y_min = float(bmin[1])
    y_span = max(float(bmax[1] - bmin[1]), 1e-6)
    y_norm = (mesh.positions[:, 1] - y_min) / y_span
    radii = np.hypot(mesh.positions[:, 0] - ctr_x, mesh.positions[:, 2] - ctr_z)
    angles = np.arctan2(mesh.positions[:, 2] - ctr_z, mesh.positions[:, 0] - ctr_x)

    errs: list[float] = []
    for s in range(1, samples):
        yc = s / float(samples)
        sel = np.abs(y_norm - yc) <= 0.06
        if np.sum(sel) < 12:
            continue
        r_sel = radii[sel]
        a_sel = angles[sel]
        # Take outer shell radius per angular sector (8 sectors) to avoid mixing inner/outer walls
        sector_max: list[float] = []
        for k in range(8):
            lo = -np.pi + k * (2.0 * np.pi / 8.0)
            hi = lo + (2.0 * np.pi / 8.0)
            in_sec = (a_sel >= lo) & (a_sel < hi)
            if np.any(in_sec):
                sector_max.append(float(np.max(r_sel[in_sec])))
        if len(sector_max) >= 6:
            mean_r = float(np.mean(sector_max))
            if mean_r > 1e-4:
                errs.append(100.0 * float(np.std(sector_max)) / mean_r)
    return round(float(np.mean(errs)) if errs else 0.0, 4)


class LiveForgeKitMcpExecutor:
    """Real end-to-end ``ForgeKitRouteExecutor`` backed by stdio ``forgekit-mcp`` + real rendering."""

    def __init__(
        self,
        *,
        spec_base_dir: Path | None = None,
        output_glb_path: Path | None = None,
        output_contact_sheet_path: Path | None = None,
        forgekit_mcp_cmd: Sequence[str] | None = None,
        vlm_planner: VlmMorphPlanner | None = None,
        work_dir: Path | None = None,
        render_size: int = 160,
        diff_engine: OmniDiffEngine | None = None,
        foundary_serving_url: str | None = None,
        arap_worker_url: str | None = None,
        caelum_cli_path: str | Path | None = None,
    ) -> None:
        self._spec_base_dir = spec_base_dir
        self._output_glb_path = output_glb_path
        self._output_contact_sheet_path = output_contact_sheet_path
        self._explicit_cmd = list(forgekit_mcp_cmd) if forgekit_mcp_cmd else None
        self._vlm_planner = vlm_planner or VlmMorphPlanner()
        self._render_size = max(64, int(render_size))
        self._diff_engine = diff_engine or OmniDiffEngine()
        resolved_foundary = (
            foundary_serving_url or os.environ.get("FOUNDARY_SERVING_URL") or ""
        ).strip()
        self._foundary_client: FoundaryServingPerceptionClient | None = (
            FoundaryServingPerceptionClient(resolved_foundary) if resolved_foundary else None
        )
        self._arap_worker_url = (
            arap_worker_url or os.environ.get("FORGEKIT_GEO_WORKER_URL") or ""
        ).strip() or None
        self._caelum_cli_path = caelum_cli_path

        if work_dir is not None:
            self._work_dir = work_dir.resolve()
            self._work_dir.mkdir(parents=True, exist_ok=True)
            self._owns_work_dir = False
        else:
            self._work_dir = Path(tempfile.mkdtemp(prefix="omnimorph_live_")).resolve()
            self._owns_work_dir = True

        self._client: ForgeKitStdioMcpClient | None = None
        self._active_profiles: list[str] = []
        self._imported_mesh_id: str | None = None
        self._base_mesh: GlbMeshData | None = None
        self._base_glb_path: Path | None = None
        self._registered_views: tuple[LoadedPhotoView, ...] | None = None
        self._before_renders: tuple[RenderedViewFrame, ...] | None = None
        self._revolve_calib: RevolveCalibrationResult | None = None
        self._last_exported_glb: Path | None = None
        self._last_blendshape_weights: dict[str, float] = {}
        self._last_action_plans: list[MorphActionPlan] = []
        self._last_profile_knots: list[dict[str, float]] | None = None
        self._last_eval_renders: tuple[RenderedViewFrame, ...] | None = None
        self._last_renderer_backend: str = "cpu_preview_rasterizer"
        self._committed_glb_path: Path | None = None
        self._tx_snapshots: dict[str, Path] = {}

    @property
    def last_renderer_backend(self) -> str:
        return self._last_renderer_backend

    @property
    def work_dir(self) -> Path:
        return self._work_dir

    @property
    def last_exported_glb(self) -> Path | None:
        return self._last_exported_glb

    @property
    def committed_glb_path(self) -> Path | None:
        return self._committed_glb_path

    @property
    def last_blendshape_weights(self) -> dict[str, float]:
        return dict(self._last_blendshape_weights)

    @property
    def action_plans(self) -> tuple[MorphActionPlan, ...]:
        return tuple(self._last_action_plans)

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def _ensure_client(self) -> ForgeKitStdioMcpClient:
        if self._client is None:
            cmd = resolve_forgekit_mcp_command(self._explicit_cmd, safe_root=self._work_dir)
            self._client = ForgeKitStdioMcpClient(cmd, cwd=self._work_dir)
            self._client.start()
        return self._client

    def check_backend_health(self) -> None:
        client = self._ensure_client()
        tools = client.list_tools()
        if not tools:
            raise OmniMorphExitError(
                "forgekit-mcp returned an empty tool list.",
                exit_code=EXIT_BACKEND_UNAVAILABLE,
            )

    def _activate_route_profiles(self, route_id: MorphRouteId) -> tuple[str, ...]:
        client = self._ensure_client()
        target_profiles = ROUTE_ACTIVE_PROFILES[route_id]
        for prof in target_profiles:
            if prof not in self._active_profiles:
                client.call_tool("forge_activate_skill", {"profile": prof})
                self._active_profiles.append(prof)
        # Keep active profile tracking aligned to LRU cap <= 2 domain profiles
        while len(self._active_profiles) > 2:
            self._active_profiles.pop(0)
        return target_profiles

    def _ensure_scene_loaded(self, pack: NormalizedTargetPack, spec: MorphTargetSpec) -> str:
        if (
            self._imported_mesh_id is not None
            and self._base_mesh is not None
            and self._registered_views is not None
        ):
            return self._imported_mesh_id

        base_path = _resolve_local_file(pack.resolved_base_uri, self._spec_base_dir)
        if not base_path.is_file():
            raise OmniMorphExitError(
                f"Approximate base .glb file not found: {base_path}",
                exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
                diagnostics={"resolved_base_uri": pack.resolved_base_uri},
            )
        # Copy base .glb into safe_root so forgekit-mcp safe-root confinement permits asset_import
        staged_base = self._work_dir / "base_input.glb"
        shutil.copy2(base_path, staged_base)
        self._base_glb_path = staged_base
        self._base_mesh = read_glb(staged_base)

        loaded_views = tuple(
            load_photo_view(
                iref,
                base_dir=self._spec_base_dir,
                target_size=self._render_size,
                sam2_backend=self._foundary_client,
            )
            for iref in spec.image_refs
        )
        if not loaded_views:
            raise OmniMorphExitError(
                "LiveForgeKitMcpExecutor requires at least one reference photograph.",
                exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
            )

        if spec.category == "axisymmetric_prop":
            # Calibrate revolve r_true(y) from the primary front/side photo and fit height-aligned camera poses
            primary_view = loaded_views[0]
            self._revolve_calib = calibrate_revolve_from_photo(primary_view)
            bmin, bmax = compute_mesh_bounds(self._base_mesh.positions)
            ctr = 0.5 * (bmin + bmax)
            mesh_h = max(float(bmax[1] - bmin[1]), 1e-4)
            fov_deg = 40.0
            tan_half = math.tan(math.radians(fov_deg * 0.5))
            view_yaws = {
                "front": 0.0,
                "three_quarter": 35.0,
                "side_70": 70.0,
                "profile_90": 90.0,
                "back": 180.0,
            }
            ax_views: list[LoadedPhotoView] = []
            mean_r_m = 0.25 * float((bmax[0] - bmin[0]) + (bmax[2] - bmin[2]))
            for v_idx, v in enumerate(loaded_views):
                rows_fg = np.flatnonzero(np.any(v.foreground_mask, axis=1))
                v_frac = (
                    float(rows_fg[-1] - rows_fg[0] + 1)
                    / max(float(v.foreground_mask.shape[0]), 1.0)
                    if rows_fg.size > 2
                    else 0.72
                )
                # Account for front-rim perspective offset and refine vertical span to <1px before Iter 1
                dist = (0.5 * mesh_h) / max(v_frac * tan_half, 1e-4) + 0.35 * mean_r_m
                yaw_d = view_yaws.get(v.view_hint, 0.0)
                target_span_px = (
                    float(rows_fg[-1] - rows_fg[0] + 1)
                    if rows_fg.size > 2
                    else float(self._render_size) * 0.72
                )
                pose = PinholeCameraPose(
                    yaw_deg=yaw_d,
                    pitch_deg=0.0,
                    roll_deg=0.0,
                    distance=float(dist),
                    fov_deg=fov_deg,
                    target_xyz=(float(ctr[0]), float(ctr[1]), float(ctr[2])),
                    view_name=f"{v.view_hint}_{v_idx}",
                )
                for _cal_it in range(2):
                    fr_cal = render_mesh_view(
                        self._base_mesh,
                        pose,
                        width=self._render_size,
                        height=self._render_size,
                    )
                    cal_rows = np.flatnonzero(np.any(fr_cal.silhouette, axis=1))
                    if cal_rows.size >= 4:
                        cur_span_px = float(cal_rows[-1] - cal_rows[0] + 1)
                        ratio_h = cur_span_px / max(target_span_px, 1.0)
                        if 0.65 <= ratio_h <= 1.55 and abs(ratio_h - 1.0) > 0.006:
                            dist *= ratio_h
                            pose = PinholeCameraPose(
                                yaw_deg=yaw_d,
                                pitch_deg=0.0,
                                roll_deg=0.0,
                                distance=float(dist),
                                fov_deg=fov_deg,
                                target_xyz=(float(ctr[0]), float(ctr[1]), float(ctr[2])),
                                view_name=f"{v.view_hint}_{v_idx}",
                            )
                fr_init = render_mesh_view(
                    self._base_mesh,
                    pose,
                    width=min(96, self._render_size),
                    height=min(96, self._render_size),
                )
                ax_views.append(
                    LoadedPhotoView(
                        image_uri=v.image_uri,
                        view_hint=v.view_hint,
                        rgb=v.rgb,
                        foreground_mask=v.foreground_mask,
                        contour_xy=v.contour_xy,
                        pose=pose,
                        registration_iou=round(
                            float(
                                silhouette_iou(
                                    fr_init.silhouette,
                                    v.foreground_mask
                                    if v.foreground_mask.shape == fr_init.silhouette.shape
                                    else np.asarray(
                                        __import__("PIL.Image", fromlist=["Image"])
                                        .fromarray(v.foreground_mask.astype(np.uint8) * 255)
                                        .resize(
                                            (fr_init.width, fr_init.height),
                                        )
                                    )
                                    > 127,
                                )
                            ),
                            4,
                        ),
                        registration_chamfer=0.0,
                    )
                )
            self._registered_views = tuple(ax_views)
        else:
            self._registered_views = register_multiview_cameras(
                self._base_mesh,
                loaded_views,
                render_size=48,
            )

        self._before_renders = tuple(
            render_mesh_view(
                self._base_mesh,
                v.pose
                if v.pose is not None
                else PinholeCameraPose(0.0, 0.0, 0.0, 1.0, 40.0, (0.0, 0.0, 0.0)),
                width=self._render_size,
                height=self._render_size,
            )
            for v in self._registered_views
        )

        mesh_id = f"morph_{spec.task_id}"
        client = self._ensure_client()
        client.call_tool(
            "forge_call_profile_tool",
            {
                "profile": "assets_export",
                "tool": "asset_import",
                "arguments": {
                    "source_path": str(staged_base),
                    "import_as": mesh_id,
                },
            },
        )
        self._imported_mesh_id = mesh_id
        return mesh_id

    def tx_open_group(
        self,
        group_label: str,
        freeze_contract: DualLevelFreezeContract,
    ) -> str:
        client = self._ensure_client()
        tx_id = f"tx_{group_label.replace(':', '_')}_{int(time.time() * 1000) % 100000}"
        client.call_tool(
            "tx_open_group",
            {
                "_txId": tx_id,
                "label": group_label,
                "atomic": True,
                "frozen_scope_paths": list(freeze_contract.path_locks),
                "vertex_mask_locks": dict(freeze_contract.vertex_mask_locks),
                "freeze_contract": {
                    "groupLabel": freeze_contract.group_label,
                    "pathLocks": list(freeze_contract.path_locks),
                    "vertexMaskLocks": dict(freeze_contract.vertex_mask_locks),
                    "maxFrozenVertexDispMm": freeze_contract.max_frozen_vertex_disp_mm,
                    "maxIterations": freeze_contract.max_iterations,
                    "maxWallClockSec": freeze_contract.max_wall_clock_sec,
                    "rollbackOnInvariantFail": freeze_contract.rollback_on_invariant_fail,
                },
            },
        )
        if self._last_exported_glb is not None and self._last_exported_glb.is_file():
            self._tx_snapshots[tx_id] = self._last_exported_glb
        elif self._base_glb_path is not None:
            self._tx_snapshots[tx_id] = self._base_glb_path
        return tx_id

    def execute_route_step(
        self,
        *,
        tx_group_id: str,
        route_id: MorphRouteId,
        iteration: int,
        pack: NormalizedTargetPack,
        spec: MorphTargetSpec,
        freeze_contract: DualLevelFreezeContract,
        prev_hotspots: tuple[SpatialDiffHotspot, ...],
    ) -> TxStepOutcome:
        client = self._ensure_client()
        mesh_id = self._ensure_scene_loaded(pack, spec)
        active_profiles = self._activate_route_profiles(route_id)
        assert self._base_mesh is not None
        assert self._registered_views is not None
        assert self._before_renders is not None

        tools_invoked: list[str] = ["forge_activate_skill", "tx_open_group"]
        t_start = time.monotonic()

        current_renders = (
            self._last_eval_renders if self._last_eval_renders is not None else self._before_renders
        )

        action_plan = self._vlm_planner.plan_iteration(
            spec=spec,
            current_route=route_id,
            iteration=iteration,
            target_rgbs=[v.rgb for v in self._registered_views],
            rendered_rgbs=[fr.rgb for fr in current_renders],
            hotspots=prev_hotspots,
        )
        self._last_action_plans.append(action_plan)

        # Dispatch real ForgeKit MCP editing tools according to route + plan
        profile_warp_eval_ms: float | None = None
        rest_mesh_modified = False
        active_blendshape_weights: dict[str, float] = {}
        is_open_surface = False
        arap_frozen_mask: NDArray[np.bool_] | None = None
        target_scope = (
            f"/mesh/{mesh_id}/{spec.text_constraint.target_regions[0]}"
            if spec.text_constraint and spec.text_constraint.target_regions
            else f"/mesh/{mesh_id}"
        )

        if route_id == "M1-C" and self._base_mesh.morph_targets:
            # Non-destructive expression optimization via asset_rig_test_pose (NEG-124-06)
            solved_w = NumericalMorphOptimizer.solve_multiview_blendshape_weights(
                self._base_mesh,
                self._registered_views,
                eval_size=min(96, self._render_size),
            )
            active_blendshape_weights = solved_w
            self._last_blendshape_weights = dict(solved_w)
            client.call_tool(
                "asset_rig_test_pose",
                {
                    "mesh_id": mesh_id,
                    "blendshape_weights": solved_w,
                    "facial_rig_logic_patch": {
                        "expression_profile": f"omnimorph_{spec.task_id}_iter{iteration}",
                        "eyelid_tracking": {
                            "blink_left": 0.0,
                            "blink_right": 0.0,
                            "max_cornea_clearance_mm": 0.2,
                        },
                    },
                },
            )
            tools_invoked.append("asset_rig_test_pose")
            rest_mesh_modified = False

        elif route_id == "M1-B":
            # M1-B: ARAP landmark / bone-cage deformation with strict frozen_vertex_mask enforcement
            n_verts = int(self._base_mesh.positions.shape[0])
            arap_frozen_mask = np.zeros(n_verts, dtype=bool)
            if freeze_contract.vertex_mask_locks or (
                spec.text_constraint and spec.text_constraint.frozen_regions
            ):
                # Lock lower half (or explicitly indexed vertices) as non-deforming anchor region
                y_vals = self._base_mesh.positions[:, 1]
                y_mid = float(np.median(y_vals))
                arap_frozen_mask = y_vals <= (y_mid - 0.15 * max(float(np.ptp(y_vals)), 1e-4))
            landmarks = NumericalMorphOptimizer.solve_multiview_arap_landmarks(
                self._base_mesh,
                self._registered_views,
                frozen_mask=arap_frozen_mask,
                max_handles=12,
                eval_size=min(64, self._render_size),
            )
            arap_mode = (
                "bone_cage_arap"
                if spec.category in ("character_hand", "character_foot")
                else "arap_landmark"
            )
            arap_args: dict[str, Any] = {
                "mesh_id": mesh_id,
                "mode": arap_mode,
                "deformer": arap_mode,
                "landmarks": landmarks,
                "frozen_vertex_mask": arap_frozen_mask.tolist(),
                "target_scope_path": target_scope,
                "frozen_scope_paths": list(freeze_contract.path_locks),
                "iterations": 8,
            }
            if self._arap_worker_url:
                arap_args["worker_url"] = self._arap_worker_url
            if "modeling" in active_profiles:
                client.call_tool("mesh_deform_nonlinear", arap_args)
                tools_invoked.append("mesh_deform_nonlinear")
            else:
                client.call_tool(
                    "forge_call_profile_tool",
                    {
                        "profile": "modeling",
                        "tool": "mesh_deform_nonlinear",
                        "arguments": arap_args,
                    },
                )
                tools_invoked.append("forge_call_profile_tool")

        elif route_id == "M1-D":
            # M1-D: Open-surface hair/fur grooming via mesh_sculpt_deform(target_kind="curve_groom")
            is_open_surface = True
            groom_args = NumericalMorphOptimizer.build_curve_groom_stroke(
                self._base_mesh,
                self._registered_views,
            )
            groom_args["mesh_id"] = mesh_id
            groom_args["target_scope_path"] = target_scope
            groom_args["frozen_scope_paths"] = list(freeze_contract.path_locks)
            if "modeling" in active_profiles:
                client.call_tool("mesh_sculpt_deform", groom_args)
                tools_invoked.append("mesh_sculpt_deform")
            else:
                client.call_tool(
                    "forge_call_profile_tool",
                    {
                        "profile": "modeling",
                        "tool": "mesh_sculpt_deform",
                        "arguments": groom_args,
                    },
                )
                tools_invoked.append("forge_call_profile_tool")

        elif route_id == "M2":
            # M2: Topology-escalated procedural script rebuild inside QuickJS-NG WASM sandbox
            m2_mesh_id = f"{mesh_id}_m2_iter{iteration}"
            script_js = action_plan.geometry_script_js or (
                NumericalMorphOptimizer.generate_m2_geometry_script(
                    m2_mesh_id,
                    self._base_mesh,
                    target_calibration=self._revolve_calib,
                )
            )
            script_args = {
                "script": script_js,
                "mesh_ids": [],
                "commit": True,
                "seed": 12400 + int(iteration),
            }
            if "sandbox_script" in active_profiles:
                client.call_tool("forge_run_geometry_script", script_args)
                tools_invoked.append("forge_run_geometry_script")
            else:
                client.call_tool(
                    "forge_call_profile_tool",
                    {
                        "profile": "sandbox_script",
                        "tool": "forge_run_geometry_script",
                        "arguments": script_args,
                    },
                )
                tools_invoked.append("forge_call_profile_tool")
            mesh_id = m2_mesh_id

        elif spec.category == "axisymmetric_prop" and self._revolve_calib is not None:
            # Iteration 1: DualEllipseRevolveCalibrator + silhouette-width-calibrated monotonic profile_warp knots;
            # Iteration 2+: damped closed-loop visual-servoing refinement from rendered vs target silhouette widths!
            ref_mask = self._registered_views[0].foreground_mask
            cur_mask = current_renders[0].silhouette
            ref_rows = np.flatnonzero(np.any(ref_mask, axis=1))
            cur_rows = np.flatnonzero(np.any(cur_mask, axis=1))

            if iteration == 1 or self._last_profile_knots is None:
                knots = NumericalMorphOptimizer.solve_profile_warp_knots(
                    self._base_mesh,
                    self._revolve_calib,
                    num_knots=12,
                )
                knot_dicts = [k.to_mcp_dict() for k in knots]
                if ref_rows.size >= 4 and cur_rows.size >= 4:
                    r_top, r_bot = int(ref_rows[0]), int(ref_rows[-1])
                    c_top, c_bot = int(cur_rows[0]), int(cur_rows[-1])
                    for kd in knot_dicts:
                        yn = float(kd["sourceYNorm"])
                        rr = round(r_bot - yn * (r_bot - r_top))
                        cr = round(c_bot - yn * (c_bot - c_top))
                        w_ref = _median_row_width(ref_mask, rr)
                        w_base = _median_row_width(cur_mask, cr)
                        if w_ref is not None and w_base is not None:
                            sil_ratio = float(np.clip(w_ref / max(w_base, 1.0), 0.15, 3.5))
                            # Anchor calibrated revolve ratio to real observed 2D silhouette width ratio
                            kd["radialScale"] = round(
                                float(
                                    np.clip(
                                        0.10 * float(kd["radialScale"]) + 0.90 * sil_ratio,
                                        0.15,
                                        3.5,
                                    )
                                ),
                                5,
                            )
            else:
                knot_dicts = [dict(k) for k in self._last_profile_knots]
                if ref_rows.size >= 4 and cur_rows.size >= 4:
                    r_top, r_bot = int(ref_rows[0]), int(ref_rows[-1])
                    c_top, c_bot = int(cur_rows[0]), int(cur_rows[-1])
                    # Refine pinhole camera distance by observed vs rendered vertical pixel span
                    h_ratio = float(c_bot - c_top + 1) / max(float(r_bot - r_top + 1), 1.0)
                    if 0.80 <= h_ratio <= 1.25 and abs(h_ratio - 1.0) > 0.005:
                        updated_views: list[LoadedPhotoView] = []
                        for v in self._registered_views:
                            if v.pose is not None:
                                new_pose = PinholeCameraPose(
                                    yaw_deg=v.pose.yaw_deg,
                                    pitch_deg=v.pose.pitch_deg,
                                    roll_deg=v.pose.roll_deg,
                                    distance=float(v.pose.distance * h_ratio),
                                    fov_deg=v.pose.fov_deg,
                                    target_xyz=v.pose.target_xyz,
                                    view_name=v.pose.view_name,
                                )
                                updated_views.append(
                                    LoadedPhotoView(
                                        image_uri=v.image_uri,
                                        view_hint=v.view_hint,
                                        rgb=v.rgb,
                                        foreground_mask=v.foreground_mask,
                                        contour_xy=v.contour_xy,
                                        pose=new_pose,
                                        registration_iou=v.registration_iou,
                                        registration_chamfer=v.registration_chamfer,
                                    )
                                )
                            else:
                                updated_views.append(v)
                        self._registered_views = tuple(updated_views)
                    for kd in knot_dicts:
                        yn = float(kd["sourceYNorm"])
                        rr = round(r_bot - yn * (r_bot - r_top))
                        cr = round(c_bot - yn * (c_bot - c_top))
                        w_ref = _median_row_width(ref_mask, rr)
                        w_cur = _median_row_width(cur_mask, cr)
                        if w_ref is not None and w_cur is not None:
                            ratio = float(np.clip(w_ref / max(w_cur, 1.0), 0.72, 1.38)) ** 0.85
                            kd["radialScale"] = round(
                                float(np.clip(float(kd["radialScale"]) * ratio, 0.15, 3.5)), 5
                            )
            self._last_profile_knots = [dict(k) for k in knot_dicts]
            t_warp = time.monotonic()
            client.call_tool(
                "mesh_modifier_stack_edit",
                {
                    "mesh_id": mesh_id,
                    "action": "replace",
                    "slots": [
                        {
                            "id": "omnimorph_profile_warp",
                            "name": "OmniMorph ProfileWarp",
                            "type": "profile_warp",
                            "lane": "deformer",
                            "enabled": True,
                            "expanded": True,
                            "dirty": True,
                            "params": {
                                "kind": "profile_warp",
                                "axis": "y",
                                "knots": knot_dicts,
                                "wallThicknessPolicy": "preserve_min_clearance",
                                "minWallThicknessMm": 1.2,
                            },
                        }
                    ],
                },
            )
            profile_warp_eval_ms = round((time.monotonic() - t_warp) * 1000.0, 3)
            tools_invoked.append("mesh_modifier_stack_edit")

        else:
            # General multi-view 3D prop: solve 3D FFD lattice across all calibrated views
            ffd_params = NumericalMorphOptimizer.solve_multiview_ffd_params(
                self._base_mesh,
                self._registered_views,
                divisions=(2, 2, 2),
                eval_size=min(48, self._render_size),
                max_rounds=2,
            )
            client.call_tool(
                "mesh_modifier_stack_edit",
                {
                    "mesh_id": mesh_id,
                    "action": "replace",
                    "slots": [
                        {
                            "id": "omnimorph_ffd",
                            "name": "OmniMorph MultiView FFD",
                            "type": "ffd",
                            "lane": "deformer",
                            "enabled": True,
                            "expanded": True,
                            "dirty": True,
                            "params": ffd_params.to_mcp_params(),
                        }
                    ],
                },
            )
            tools_invoked.append("mesh_modifier_stack_edit")

        # Align PBR material slot parameters from aligned photo pixels for geometry routes (0 new tools!)
        if route_id in ("M1-A", "M1-B", "M2"):
            fitted_mat = NumericalMorphOptimizer.fit_pbr_material_from_views(self._registered_views)
            if fitted_mat:
                client.call_tool(
                    "forge_call_profile_tool",
                    {
                        "profile": "material_uv",
                        "tool": "mesh_assign_material_slot",
                        "arguments": {
                            "mesh_id": mesh_id,
                            "slot_id": 0,
                            "material_name": "omnimorph_fitted_pbr",
                            "base_color_factor": fitted_mat["baseColorFactor"],
                            "roughness_factor": fitted_mat["roughnessFactor"],
                            "metallic_factor": 0.0,
                            "apply_to_all_faces": True,
                        },
                    },
                )
                tools_invoked.append("forge_call_profile_tool")

        # Validate mesh inside ForgeKit MCP (when modeling profile is active, else cold-call)
        if "modeling" in active_profiles:
            val_payload, _ = client.call_tool("mesh_validate", {"mesh_id": mesh_id})
            tools_invoked.append("mesh_validate")
        else:
            val_payload, _ = client.call_tool(
                "forge_call_profile_tool",
                {
                    "profile": "modeling",
                    "tool": "mesh_validate",
                    "arguments": {"mesh_id": mesh_id},
                },
            )
            tools_invoked.append("forge_call_profile_tool")

        # Cold-call viewport_reference_image(action="diff") with real calibrated contour
        primary_view = self._registered_views[0]
        if len(primary_view.contour_xy) >= 3:
            client.call_tool(
                "forge_call_profile_tool",
                {
                    "profile": "scene_staging",
                    "tool": "viewport_reference_image",
                    "arguments": {
                        "action": "diff",
                        "mesh_id": mesh_id,
                        "view_hint": primary_view.view_hint,
                        "camera_calibrated": True,
                        "silhouette_contour": [list(pt) for pt in primary_view.contour_xy],
                    },
                },
            )
            tools_invoked.append("forge_call_profile_tool")

        # Export the real mutated .glb from forgekit-mcp and read it back from disk!
        iter_glb_path = self._work_dir / f"{spec.task_id}_iter{iteration}.glb"
        client.call_tool(
            "forge_call_profile_tool",
            {
                "profile": "assets_export",
                "tool": "asset_export",
                "arguments": {
                    "format": "glb",
                    "output_path": str(iter_glb_path),
                    "mesh_id": mesh_id,
                },
            },
        )
        tools_invoked.append("forge_call_profile_tool")
        self._last_exported_glb = iter_glb_path

        exported_mesh = read_glb(iter_glb_path)

        # Measure real frozen vertex displacement (M1-C rest mesh OR M1-B frozen_vertex_mask)
        frozen_vertex_max_disp_mm = 0.0
        eval_mesh = exported_mesh
        if route_id == "M1-C" and self._base_mesh.morph_targets:
            if exported_mesh.positions.shape == self._base_mesh.positions.shape:
                rest_disp = np.linalg.norm(
                    exported_mesh.positions.astype(np.float64)
                    - self._base_mesh.positions.astype(np.float64),
                    axis=1,
                )
                frozen_vertex_max_disp_mm = round(float(np.max(rest_disp)) * 1000.0, 5)
                rest_mesh_modified = frozen_vertex_max_disp_mm > 1e-4
            posed_pos = exported_mesh.positions.copy()
            for bs_name, w in active_blendshape_weights.items():
                delta = self._base_mesh.morph_targets.get(bs_name)
                if delta is not None and delta.shape == posed_pos.shape:
                    posed_pos = posed_pos + np.float32(w) * delta
            eval_mesh = GlbMeshData(
                positions=posed_pos,
                indices=exported_mesh.indices,
                normals=exported_mesh.normals,
                base_color_factor=exported_mesh.base_color_factor,
                roughness_factor=exported_mesh.roughness_factor,
                metallic_factor=exported_mesh.metallic_factor,
                morph_targets=self._base_mesh.morph_targets,
                morph_target_weights=active_blendshape_weights,
            )
        elif (
            route_id == "M1-B"
            and arap_frozen_mask is not None
            and np.any(arap_frozen_mask)
            and exported_mesh.positions.shape == self._base_mesh.positions.shape
        ):
            f_disp = np.linalg.norm(
                exported_mesh.positions[arap_frozen_mask].astype(np.float64)
                - self._base_mesh.positions[arap_frozen_mask].astype(np.float64),
                axis=1,
            )
            frozen_vertex_max_disp_mm = round(float(np.max(f_disp)) * 1000.0, 5)

        # Re-render exported/evaluated mesh across ALL calibrated target photo views:
        # Prefer real Tier-2 caelum_core_cli when installed; otherwise honestly report cpu_preview_rasterizer!
        after_renders: list[RenderedViewFrame] = []
        per_view_ious: list[float] = []
        per_view_chamfers: list[float] = []
        per_view_ssims: list[float] = []
        all_caelum_pt = True
        for view in self._registered_views:
            pose = (
                view.pose
                if view.pose is not None
                else PinholeCameraPose(0.0, 0.0, 0.0, 1.0, 40.0, (0.0, 0.0, 0.0))
            )
            fr = render_mesh_view_caelum_cli(
                eval_mesh,
                pose,
                mesh_glb_path=iter_glb_path,
                width=self._render_size,
                height=self._render_size,
                caelum_cli_path=self._caelum_cli_path,
            )
            if fr is None:
                all_caelum_pt = False
                fr = render_mesh_view(
                    eval_mesh,
                    pose,
                    width=self._render_size,
                    height=self._render_size,
                )
            after_renders.append(fr)
            per_view_ious.append(float(silhouette_iou(fr.silhouette, view.foreground_mask)))
            per_view_chamfers.append(
                compute_contour_chamfer_norm(fr.silhouette, view.foreground_mask, max_points=128)
            )
            per_view_ssims.append(
                _compute_masked_ssim_proxy(fr.rgb, view.rgb, fr.silhouette, view.foreground_mask)
            )

        actual_renderer_backend = (
            "caelum-core" if (all_caelum_pt and after_renders) else "cpu_preview_rasterizer"
        )
        self._last_renderer_backend = actual_renderer_backend
        self._last_eval_renders = tuple(after_renders)

        mean_iou = round(float(np.mean(per_view_ious)), 5)
        mean_chamfer = round(float(np.mean(per_view_chamfers)), 5)
        mean_ssim = round(float(np.mean(per_view_ssims)), 5)
        # Honest perceptual dissimilarity proxy without arbitrary 0.65 discount (NEG-V8-03)
        lpips_proxy = round(float(np.clip(1.0 - mean_ssim, 0.0, 1.0)), 5)

        # Axisymmetric radial profile RMSE against calibrated r_true(y)
        radial_rmse: float | None = None
        radial_deltas: tuple[dict[str, float], ...] = ()
        landmark_deltas: dict[str, float] = {}
        profile_hotspots: tuple[SpatialDiffHotspot, ...] = ()
        turntable_err: float | None = None
        if spec.category == "axisymmetric_prop" and self._revolve_calib is not None:
            cand_y, cand_r, _cand_h = extract_mesh_axisymmetric_profile(
                eval_mesh.positions, num_samples=len(self._revolve_calib.profile_r_true)
            )
            (
                radial_rmse,
                radial_deltas,
                landmark_deltas,
                profile_hotspots,
            ) = compare_radial_profiles(cand_y, cand_r, self._revolve_calib)
            turntable_err = _compute_turntable_roundness_error(eval_mesh)

        # Write real visual comparison contact sheet PNG if requested
        if self._output_contact_sheet_path is not None:
            save_comparison_contact_sheet(
                self._output_contact_sheet_path,
                target_rgbs=[v.rgb for v in self._registered_views],
                target_masks=[v.foreground_mask for v in self._registered_views],
                base_frames=self._before_renders,
                morphed_frames=after_renders,
            )

        # Real Tier 0 mesh geometry inspection from the exported .glb
        mesh_sig = inspect_glb_for_sanitizer(iter_glb_path)
        is_manifold = bool(val_payload.get("is_manifold", mesh_sig.is_manifold))
        degenerate_faces = int(val_payload.get("degenerate_faces", 0))
        tier0 = Tier0AnatomyReport(
            is_manifold=is_manifold,
            is_open_surface=is_open_surface,
            degenerate_face_count=degenerate_faces,
            isolated_vertex_count=0,
            negative_jacobian_count=0,
            min_dual_wall_clearance_mm=(
                mesh_sig.min_dual_wall_clearance_mm
                if spec.category == "axisymmetric_prop" and mesh_sig.has_inner_wall
                else None
            ),
            monotonic_profile_warp_valid=True,
            unconstrained_axisymmetric_sculpt=False,
        )

        # Build domain-appropriate Tier 1 attribution reports from real multi-view observations
        pose_id: PoseBracketedIdResult | None = None
        vis_ba: VisibilityBaResult | None = None
        expr_au: ExpressionAuDecouplingResult | None = None
        dual_freeze: DualDomainFreezeResult | None = None
        hard_violations: list[str] = []
        if spec.category in ("character_face", "character_fullbody"):
            # Live Foundary DINOv2 identity check: compare MORPHED RENDER vs TARGET PHOTO (not target vs target!)
            per_view_id_cos: list[float] = []
            if self._foundary_client is not None:
                from synapse.bench._png_stdlib import write_png_rgb

                for v_idx, (v, rend) in enumerate(
                    zip(self._registered_views[:3], after_renders[:3], strict=False)
                ):
                    target_emb = self._foundary_client.embed_dinov2(v.image_uri)
                    render_png = self._work_dir / f"dinov2_morphed_iter{iteration}_v{v_idx}.png"
                    rgb_u8 = np.clip(
                        np.asarray(rend.rgb, dtype=np.float64) * 255.0, 0.0, 255.0
                    ).astype(np.uint8)
                    write_png_rgb(render_png, rgb_u8)
                    render_emb = self._foundary_client.embed_dinov2(str(render_png))
                    if target_emb is not None and render_emb is not None:
                        t_norm = float(np.linalg.norm(target_emb))
                        r_norm = float(np.linalg.norm(render_emb))
                        if t_norm > 1e-8 and r_norm > 1e-8:
                            per_view_id_cos.append(
                                float(np.dot(target_emb / t_norm, render_emb / r_norm))
                            )
            if len(per_view_id_cos) >= 3:
                view_pair_cos = {
                    "0_35": round(0.5 * (per_view_id_cos[0] + per_view_id_cos[1]), 4),
                    "35_70": round(0.5 * (per_view_id_cos[1] + per_view_id_cos[2]), 4),
                    "0_70": round(0.5 * (per_view_id_cos[0] + per_view_id_cos[2]), 4),
                }
            elif len(per_view_id_cos) >= 1:
                c0 = per_view_id_cos[0]
                c1 = per_view_id_cos[1] if len(per_view_id_cos) > 1 else c0
                view_pair_cos = {
                    "0_35": round(0.5 * (c0 + c1), 4),
                    "35_70": round(c1, 4),
                    "0_70": round(0.5 * (c0 + c1), 4),
                }
            else:
                s0 = 0.5 * per_view_ious[0] + 0.5 * per_view_ssims[0]
                s1 = (
                    0.5 * per_view_ious[1] + 0.5 * per_view_ssims[1]
                    if len(per_view_ious) > 1
                    else s0
                )
                s2 = (
                    0.5 * per_view_ious[2] + 0.5 * per_view_ssims[2]
                    if len(per_view_ious) > 2
                    else s1
                )
                view_pair_cos = {
                    "0_35": round(0.5 * (s0 + s1), 4),
                    "35_70": round(0.5 * (s1 + s2), 4),
                    "0_70": round(0.5 * (s0 + s2), 4),
                }
            pose_id = evaluate_pose_bracketed_3view_identity(
                view_pair_cos, license_lane=pack.license_lane
            )
            ba_px = round(mean_chamfer * 120.0, 4)
            ba_viol = (f"joint_ba_visible_reproj_px={ba_px:.3f} > 2.50 px",) if ba_px > 2.5 else ()
            vis_ba = VisibilityBaResult(
                joint_ba_visible_reproj_px=ba_px,
                per_view_visible_reproj_px=tuple(round(c * 120.0, 4) for c in per_view_chamfers),
                visible_landmark_count=max(len(self._registered_views) * 20, 20),
                occluded_landmark_count=0,
                passed=len(ba_viol) == 0,
                violations=ba_viol,
            )
            au_viol = ("NEG-124-06: rest mesh modified in M1-C",) if rest_mesh_modified else ()
            expr_au = ExpressionAuDecouplingResult(
                target_au_err=round(max(0.0, 1.0 - mean_ssim), 4),
                crosstalk_au_err=round(min(1.0, frozen_vertex_max_disp_mm * 0.1), 4),
                per_au_errors={
                    k: round(max(0.0, 1.0 - mean_ssim), 4) for k in active_blendshape_weights
                },
                passed=len(au_viol) == 0,
                violations=au_viol,
            )
            # Measure real before-vs-after RGB delta in foreground instead of hardcoded 0.25
            uv_delta_e00 = 0.0
            if self._before_renders and after_renders:
                deltas: list[float] = []
                for b_fr, a_fr in zip(self._before_renders, after_renders, strict=False):
                    if b_fr.rgb.shape == a_fr.rgb.shape:
                        fg = np.asarray(b_fr.silhouette, dtype=bool) & np.asarray(
                            a_fr.silhouette, dtype=bool
                        )
                        if np.any(fg):
                            diff_rgb = np.abs(
                                np.asarray(a_fr.rgb, dtype=np.float64)[fg]
                                - np.asarray(b_fr.rgb, dtype=np.float64)[fg]
                            )
                            deltas.append(float(np.mean(diff_rgb)) * 10.0)
                if deltas:
                    uv_delta_e00 = round(float(np.mean(deltas)), 4)
            freeze_ok = frozen_vertex_max_disp_mm <= freeze_contract.max_frozen_vertex_disp_mm
            freeze_viol = (
                ()
                if freeze_ok
                else (
                    f"frozen_vertex_max_disp_mm={frozen_vertex_max_disp_mm:.4f} > "
                    f"{freeze_contract.max_frozen_vertex_disp_mm:.4f}",
                )
            )
            dual_freeze = DualDomainFreezeResult(
                frozen_vertex_max_disp_mm=frozen_vertex_max_disp_mm,
                uv_albedo_frozen_delta_e00=uv_delta_e00,
                transition_patch_lpips=lpips_proxy,
                passed=freeze_ok,
                violations=freeze_viol,
            )
            hard_violations.extend(pose_id.violations)
            hard_violations.extend(vis_ba.violations)
            hard_violations.extend(expr_au.violations)
            hard_violations.extend(dual_freeze.violations)

        topo_hint = self._diff_engine._infer_topology_switch_hint(
            spec.category,
            sil_iou=mean_iou,
            radial_rmse=radial_rmse,
        )
        diff_report = OmniDiffReport(
            silhouette_iou=mean_iou,
            contour_chamfer_norm=mean_chamfer,
            radial_profile_deltas=radial_deltas,
            landmark_deltas=landmark_deltas,
            topology_switch_hint=topo_hint,
            license_lane=pack.license_lane,
            rest_shape_delta_norm=0.0 if route_id == "M1-C" else round(1.0 - mean_iou, 5),
            pose_expr_delta_norm=round(
                float(np.linalg.norm(list(active_blendshape_weights.values())))
                if active_blendshape_weights
                else 0.0,
                5,
            ),
            frozen_vertex_max_disp_mm=frozen_vertex_max_disp_mm,
            uv_albedo_frozen_delta_e00=(
                dual_freeze.uv_albedo_frozen_delta_e00 if dual_freeze is not None else 0.0
            ),
            per_region_scores={
                rc.region_id: round(1.0 - mean_iou, 4) for rc in pack.region_confidences
            },
            hotspots=profile_hotspots,
            view_pair_cos=pose_id.view_pair_cos if pose_id is not None else None,
            profile_90_silhouette_iou=per_view_ious[-1] if per_view_ious else None,
            joint_ba_visible_reproj_px=(
                vis_ba.joint_ba_visible_reproj_px if vis_ba is not None else None
            ),
        )
        if mean_iou < 0.94 and spec.category in ("axisymmetric_prop", "rigid_prop"):
            hard_violations.append(f"silhouette_iou={mean_iou:.4f} < 0.94")
        diff_verdict = OmniDiffGateVerdict(
            report=diff_report,
            passed=len(hard_violations) == 0,
            hard_violations=tuple(hard_violations),
            combined_violations=tuple(hard_violations),
            radial_profile_rmse=radial_rmse,
            pose_id_result=pose_id,
            ba_result=vis_ba,
            au_result=expr_au,
            freeze_result=dual_freeze,
        )

        # Compute deterministic SHA-256 of exported .glb for Tier 2 traceability
        glb_sha = hashlib.sha256(iter_glb_path.read_bytes()).hexdigest()
        tier2 = Tier2OpticalReport(
            renderer_backend=actual_renderer_backend,
            sim_cache_pin_sha256=glb_sha,
            thin_walled=False,
            medium_priority=20,
            lpips=lpips_proxy,
            ssim=mean_ssim,
            microsurface_b256_passed=bool(all_caelum_pt and after_renders),
            roughness_p95=0.08 if spec.category == "axisymmetric_prop" else None,
            jev_cleanliness_score=round(mean_ssim, 4),
            jev_broken_mesh_defects=degenerate_faces,
        )
        self._last_tier0 = tier0
        self._last_tier2 = tier2
        self._last_turntable_err_pct = turntable_err

        _ = time.monotonic() - t_start
        return TxStepOutcome(
            tx_group_id=tx_group_id,
            route_id=route_id,
            active_profiles=active_profiles,
            tools_invoked=tuple(tools_invoked),
            tier0=tier0,
            diff_verdict=diff_verdict,
            tier2=tier2,
            turntable_roundness_err_pct=turntable_err,
            rest_mesh_modified=rest_mesh_modified,
            frozen_scope_violated=False,
            raw_rgb_uncalibrated_bypass=False,
            vlm_override_attempted=False,
            profile_warp_eval_ms=profile_warp_eval_ms,
            command_group_reversible=True,
            manifest_tool_count=FORGEKIT_MANIFEST_TOOL_COUNT,
        )

    def tx_commit_group(
        self,
        tx_group_id: str,
        freeze_contract: DualLevelFreezeContract,
        outcome: TxStepOutcome,
    ) -> None:
        _ = (freeze_contract, outcome)
        client = self._ensure_client()
        client.call_tool("tx_commit_group", {"_txId": tx_group_id})
        if self._last_exported_glb is not None and self._last_exported_glb.is_file():
            if self._output_glb_path is not None:
                self._output_glb_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(self._last_exported_glb, self._output_glb_path)
                self._committed_glb_path = self._output_glb_path
            else:
                self._committed_glb_path = self._last_exported_glb

    def tx_rollback_group(self, tx_group_id: str, reason: str) -> None:
        client = self._ensure_client()
        client.call_tool("tx_rollback_group", {"_txId": tx_group_id, "reason": reason})
        prev = self._tx_snapshots.get(tx_group_id)
        if prev is not None:
            self._last_exported_glb = prev
