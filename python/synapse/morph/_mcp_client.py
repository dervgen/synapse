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

import json
import os
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from synapse.morph._controller_gates import (
    FORGEKIT_MANIFEST_TOOL_COUNT as FORGEKIT_MANIFEST_TOOL_COUNT,
)
from synapse.morph.glb_io import (
    GlbMeshData,
    compute_mesh_bounds,
)
from synapse.morph.schemas import (
    EXIT_BACKEND_UNAVAILABLE,
    EXIT_CONTRACT_OR_SPDX_VIOLATION,
    OmniMorphExitError,
)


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
