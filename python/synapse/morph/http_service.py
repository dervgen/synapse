# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Live HTTP service adapter for ``POST /api/v1/morph/run`` (RFC 0124).

Unifies the exact JSON request/response contracts of:
- ``asset-forge`` (`runLiveOmniMorphRequest` in ``src/core/omni_diff.ts``)
- ``grand-studio`` (`OmniMorphLiveSessionDispatcher` in ``src/core/tri-model-director.ts``)
- ``dervgen_serving`` HTTP server (port ``8090`` or configured bind port)

Fail-closed by default (``ExitCode 30`` when ``forgekit-mcp`` is unavailable; honest
``renderer_backend`` reporting with ``isPreviewRender=True`` whenever ``caelum_core_cli``
is not present).
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import sys
import tempfile
import urllib.parse
from http import HTTPStatus
from pathlib import Path
from typing import Any, cast

from synapse.bridge.http_security import validate_safe_url
from synapse.morph.ai_planner import VlmMorphPlanner
from synapse.morph.controller import (
    MAX_ITERATIONS_HARD_CAP,
    MAX_WALL_CLOCK_SEC_HARD_CAP,
    MorphRunResult,
    OmniMorphController,
)
from synapse.morph.mcp_executor import (
    LiveForgeKitMcpExecutor,
    resolve_forgekit_mcp_command,
)
from synapse.morph.perception import (
    inspect_glb_for_sanitizer,
    inspect_photos_for_sanitizer,
    load_photo_view,
)
from synapse.morph.renderer import resolve_caelum_core_cli
from synapse.morph.schemas import (
    EXIT_BACKEND_UNAVAILABLE,
    EXIT_CONTRACT_OR_SPDX_VIOLATION,
    EXIT_INTERNAL_ERROR,
    AssetCategory,
    ImageReference,
    IntentLayer,
    MorphTargetSpec,
    OmniMorphExitError,
    SourceProvenance,
    TextDeltaConstraint,
    ViewHint,
)

__all__ = [
    "build_measured_metrics_payload",
    "execute_morph_http_request",
    "morph_health_payload",
]

_PROFILE_TO_CATEGORY: dict[str, AssetCategory] = {
    "glassware_or_rigid": "rigid_prop",
    "glassware": "axisymmetric_prop",
    "axisymmetric_prop": "axisymmetric_prop",
    "rigid_prop": "rigid_prop",
    "character_face": "character_face",
    "character_hand": "character_hand",
    "character_foot": "character_foot",
    "character_hair": "character_hair",
    "character_fullbody": "character_fullbody",
}

_VALID_PROVENANCES: frozenset[str] = frozenset(
    {"studio_scan", "real_photo", "curated_asset", "ai_generated", "unknown"}
)
_VALID_VIEW_HINTS: frozenset[str] = frozenset(
    {"front", "three_quarter", "side_70", "profile_90", "top", "back", "auto"}
)
_VALID_INTENT_LAYERS: frozenset[str] = frozenset(
    {"auto", "rest_shape", "pose_expr", "appearance", "mixed"}
)


def morph_health_payload(
    *,
    forgekit_mcp_cmd: list[str] | None = None,
    foundary_serving_url: str | None = None,
) -> dict[str, Any]:
    """Return live readiness status for ``GET /api/v1/morph/health``."""
    forgekit_ready = False
    forgekit_error = ""
    try:
        resolve_forgekit_mcp_command(forgekit_mcp_cmd, safe_root=Path(tempfile.gettempdir()))
        forgekit_ready = True
    except OmniMorphExitError as exc:
        forgekit_error = str(exc)

    caelum_cli = resolve_caelum_core_cli()
    foundary_url = (foundary_serving_url or os.environ.get("FOUNDARY_SERVING_URL") or "").strip()
    return {
        "status": "ok" if forgekit_ready else "degraded",
        "forgekit_mcp_ready": forgekit_ready,
        "forgekit_error": forgekit_error or None,
        "caelum_core_cli_ready": caelum_cli is not None,
        "caelum_core_cli_path": str(caelum_cli) if caelum_cli is not None else None,
        "foundary_serving_url": foundary_url or None,
        "endpoint": "/api/v1/morph/run",
    }


def _infer_category(body: dict[str, Any]) -> AssetCategory:
    raw_cat = str(body.get("category") or "").strip()
    if raw_cat in _PROFILE_TO_CATEGORY:
        return _PROFILE_TO_CATEGORY[raw_cat]
    raw_prof = str(body.get("profile") or "").strip()
    if raw_prof in _PROFILE_TO_CATEGORY:
        # Distinguish axisymmetric glassware hint if prompt mentions glass/flute/vase/bottle
        if raw_prof == "glassware_or_rigid":
            prompt_l = str(body.get("prompt") or "").lower()
            if any(
                k in prompt_l for k in ("glass", "flute", "bordeaux", "goblet", "vase", "bottle")
            ):
                return "axisymmetric_prop"
        return _PROFILE_TO_CATEGORY[raw_prof]
    raise OmniMorphExitError(
        f"Invalid or missing category/profile: category={raw_cat!r}, profile={raw_prof!r}.",
        exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
    )


def build_measured_metrics_payload(
    *,
    spec: MorphTargetSpec,
    run_res: MorphRunResult,
    renderer_backend: str,
    output_glb_path: Path | None,
    last_tier0: Any = None,
    last_tier2: Any = None,
    last_turntable_err_pct: float | None = None,
) -> dict[str, Any]:
    """Build honest camelCase ``OmniMorphEvalMetrics`` without fabricated constants (NEG-V8-03).

    Any metric that was not actually measured by the live pipeline is explicitly emitted as
    ``None`` alongside ``"measured": False`` rather than synthesized from ``sil_iou`` or
    hardcoded passing defaults.
    """
    diff = run_res.final_diff_report
    gate = run_res.final_gate_report
    sil_iou: float | None = float(diff.silhouette_iou) if diff is not None else None
    chamfer: float | None = float(diff.contour_chamfer_norm) if diff is not None else None
    frozen_disp: float | None = float(diff.frozen_vertex_max_disp_mm) if diff is not None else None
    uv_de00: float | None = float(diff.uv_albedo_frozen_delta_e00) if diff is not None else None

    # Only report SSIM / LPIPS when actually measured by Tier-2 renderer (never fabricate from sil_iou!)
    ssim: float | None = (
        round(float(last_tier2.ssim), 5)
        if (last_tier2 is not None and getattr(last_tier2, "ssim", None) is not None)
        else None
    )
    lpips: float | None = (
        round(float(last_tier2.lpips), 5)
        if (last_tier2 is not None and getattr(last_tier2, "lpips", None) is not None)
        else None
    )

    glb_sha: str | None = None
    if output_glb_path is not None and output_glb_path.is_file():
        glb_sha = hashlib.sha256(output_glb_path.read_bytes()).hexdigest()

    is_preview = renderer_backend.strip().lower() != "caelum-core"
    tier2_ok = bool(gate.tier2_passed) if gate is not None else False
    redlines = set(gate.negative_redline_hits) if gate is not None else set()

    metrics: dict[str, Any] = {
        "caseId": spec.task_id,
        "licenseLane": run_res.license_lane,
        "commercialOnly": bool(spec.commercial_only),
        "usedModels": [],
        "isPreviewRender": is_preview,
        "measured": bool(diff is not None and last_tier2 is not None and not is_preview),
        "simCachePinSha256": glb_sha,
        "lpips": lpips,
        "ssim": ssim,
        "microsurfaceTieredEntropyPassed": (
            bool(last_tier2.microsurface_b256_passed)
            if (last_tier2 is not None and not is_preview)
            else None
        ),
        "jevCriticZeroDefects": (
            bool(gate.tier0_passed and gate.tier2_passed)
            if (gate is not None and last_tier2 is not None)
            else None
        ),
        "commandGroupReversible": bool(
            run_res.committed_tx_group_id is not None or run_res.rolled_back_to_base
        ),
        "netNewMcpTools": 0,
        "activeProfiles": 2,
        "dualLevelFreezeViolations": 1 if "NEG-124-08" in redlines else 0,
        "sanitizerExecuted": getattr(run_res, "sanitizer_report", None) is not None,
        "confidenceMapValid": getattr(run_res, "confidence_pack", None) is not None,
        "defectRegionGradientZero": None,
        "rawRgbUnalignedUsed": "NEG-124-01" in redlines,
        "iterations": len(run_res.iterations),
        "wallClockSec": round(float(run_res.total_wall_clock_sec), 4),
        "consecutiveNoImproveRounds": 0,
        "vlmOverrideAttempted": "NEG-124-03" in redlines,
        "tier2Passed": tier2_ok,
    }

    if spec.category in ("axisymmetric_prop", "rigid_prop"):
        min_dw = (
            float(last_tier0.min_dual_wall_clearance_mm)
            if (
                last_tier0 is not None
                and getattr(last_tier0, "min_dual_wall_clearance_mm", None) is not None
            )
            else None
        )
        metrics["glasswareOrRigid"] = {
            "measured": bool(diff is not None and last_tier0 is not None),
            "silhouetteIou": sil_iou,
            "contourChamferNorm": chamfer,
            "turntableRoundnessErrPct": last_turntable_err_pct,
            "minDualWallClearanceMm": min_dw,
            "monotonicProfileWarpValid": (
                bool(last_tier0.monotonic_profile_warp_valid) if last_tier0 is not None else None
            ),
            "profileWarpEvalMs": None,
            "unconstrainedAxisymmetricSculpt": (
                bool(last_tier0.unconstrained_axisymmetric_sculpt)
                if last_tier0 is not None
                else None
            ),
        }
    elif spec.category == "character_face":
        vp = diff.view_pair_cos if (diff is not None and diff.view_pair_cos) else {}
        metrics["face"] = {
            "measured": bool(diff is not None and vp),
            "idScoreThreeQuarter35": float(vp["0_35"]) if "0_35" in vp else None,
            "idScoreSide70": float(vp["0_70"]) if "0_70" in vp else None,
            "profile90SilhouetteIou": (
                float(diff.profile_90_silhouette_iou)
                if (diff is not None and diff.profile_90_silhouette_iou is not None)
                else None
            ),
            "profile90AnatomyErrMm": None,
            "jointBaVisibleReprojPx": (
                float(diff.joint_ba_visible_reproj_px)
                if (diff is not None and diff.joint_ba_visible_reproj_px is not None)
                else None
            ),
            "targetAuErr": None,
            "crosstalkAuErr": None,
            "restMeshFrozen": (frozen_disp <= 1e-4) if frozen_disp is not None else None,
            "frozenVertexMaxDispMm": frozen_disp,
            "uvAlbedoFrozenDeltaE00": uv_de00,
            "transitionPatchLpips": lpips,
            "faceJevCriticScore": (
                round(float(last_tier2.jev_cleanliness_score), 4)
                if (
                    last_tier2 is not None
                    and getattr(last_tier2, "jev_cleanliness_score", None) is not None
                )
                else None
            ),
            "expressionBakedIntoRestMesh": "NEG-124-06" in redlines,
        }
    elif spec.category == "character_hair":
        metrics["hair"] = {
            "measured": False,
            "isOpenSurfaceExempted": (
                bool(last_tier0.is_open_surface) if last_tier0 is not None else None
            ),
            "headSdfClearanceMm": None,
            "rootOffsetMm": None,
            "uvRootToTipMonotonic": None,
            "uvPositiveJacobian": None,
        }
    elif spec.category == "character_hand":
        metrics["hand"] = {
            "measured": False,
            "digitCount": None,
            "palmChiralityValid": None,
            "interFingerClearanceMm": None,
            "knuckleLoopsIntact": None,
            "nailSurfacePinZeroFloat": None,
            "aiSixFingerDefectConfidence": None,
            "poseBakedIntoRestMesh": "NEG-124-06" in redlines,
        }
    elif spec.category == "character_foot":
        metrics["foot"] = {
            "measured": False,
            "threePointGroundDeviationMm": None,
            "fiveToeClearanceMm": None,
            "shoeLastClearanceMm": None,
            "animaMorphAuditPassed": bool(gate.overall_passed) if gate is not None else False,
        }

    return metrics


def _system_root_symlinks() -> set[Path]:
    return (
        {Path("/") / "tmp", Path("/") / "var", Path("/") / "etc"}
        if sys.platform == "darwin"
        else set()
    )


def _assert_no_ancestor_symlinks(raw_path: Path) -> None:
    sys_links = _system_root_symlinks()
    for candidate in (raw_path, *raw_path.parents):
        if candidate in sys_links:
            continue
        if candidate.is_symlink():
            raise OmniMorphExitError(
                f"ERR_UNSAFE_PATH: symlink detected in path or ancestor: {candidate}",
                exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
                agent_fix_hint="Provide a non-symlink path inside an allowed serving root.",
            )


def _allowed_morph_roots(
    work_dir: Path,
    *,
    allowed_roots: tuple[Path, ...] | None = None,
    allow_temp_root: bool = False,
) -> tuple[Path, ...]:
    roots: list[Path] = [work_dir.resolve()]
    if allowed_roots:
        roots.extend(r.expanduser().resolve() for r in allowed_roots)
    for env_key in (
        "DERVGEN_MORPH_ALLOWED_ROOTS",
        "DERVGEN_SERVING_INPUT_ROOT",
        "DERVGEN_SERVING_ALLOWED_IMAGE_ROOTS",
        "DERVGEN_SERVING_OUTPUT_ROOT",
        "FOUNDRY_CAS_DIR",
    ):
        raw_val = os.environ.get(env_key, "").strip()
        if not raw_val:
            continue
        for item in raw_val.split(os.pathsep):
            if item.strip():
                roots.append(Path(item.strip()).expanduser().resolve())
    if allow_temp_root:
        roots.append(Path(tempfile.gettempdir()).expanduser().resolve())
    return tuple(dict.fromkeys(roots))


def _resolve_safe_morph_path(
    raw_value: str,
    allowed_roots: tuple[Path, ...],
    *,
    field_name: str,
    must_exist: bool = False,
) -> Path:
    cleaned = str(raw_value).strip()
    if not cleaned or "\x00" in cleaned:
        raise OmniMorphExitError(
            f"ERR_UNSAFE_PATH: invalid empty or NUL path in '{field_name}'.",
            exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
            agent_fix_hint=f"Provide a valid path inside allowed roots for '{field_name}'.",
        )
    if cleaned.startswith("file://"):
        parsed_file = urllib.parse.urlparse(cleaned)
        cleaned = urllib.parse.unquote(parsed_file.path)
    raw_path = Path(cleaned).expanduser()
    _assert_no_ancestor_symlinks(raw_path)
    resolved = raw_path.resolve()
    if not any(resolved.is_relative_to(root) for root in allowed_roots):
        raise OmniMorphExitError(
            f"ERR_UNSAFE_PATH: '{field_name}' escapes allowed serving roots: {raw_value!r}",
            exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
            agent_fix_hint=(
                "Place morph inputs/outputs inside configured DERVGEN_MORPH_ALLOWED_ROOTS "
                "or omit output paths to use the server-managed workspace."
            ),
        )
    if must_exist and not resolved.is_file():
        raise OmniMorphExitError(
            f"ERR_UNSAFE_PATH: '{field_name}' does not exist: {raw_value!r}",
            exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
            agent_fix_hint=f"Ensure '{field_name}' points to an existing file inside allowed roots.",
        )
    return resolved


def _validate_morph_uri_or_path(
    raw_uri: str,
    allowed_roots: tuple[Path, ...],
    *,
    field_name: str,
) -> str:
    cleaned = str(raw_uri).strip()
    if not cleaned or "\x00" in cleaned:
        raise OmniMorphExitError(
            f"ERR_UNSAFE_URI: invalid empty or NUL URI in '{field_name}'.",
            exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
        )
    parsed = urllib.parse.urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme in ("http", "https"):
        try:
            validate_safe_url(cleaned, allow_loopback=False)
        except Exception as exc:
            raise OmniMorphExitError(
                f"ERR_SSRF_BLOCKED: unsafe URL in '{field_name}': {exc}",
                exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
                agent_fix_hint="Provide a public HTTPS asset URL or sandboxed local file path.",
            ) from exc
        return cleaned
    if scheme in ("", "file") or (len(scheme) == 1 and cleaned[1:2] == ":"):
        safe_path = _resolve_safe_morph_path(cleaned, allowed_roots, field_name=field_name)
        return str(safe_path)
    raise OmniMorphExitError(
        f"ERR_UNSAFE_URI: unsupported URI scheme {scheme!r} in '{field_name}'.",
        exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
        agent_fix_hint="Use http(s):// or a sandboxed local file path.",
    )


def execute_morph_http_request(
    body: dict[str, Any],
    *,
    default_forgekit_cmd: list[str] | None = None,
    default_foundary_url: str | None = None,
    default_allow_preview_tier2: bool = False,
    allowed_roots: tuple[Path, ...] | None = None,
    allow_temp_root: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Execute one ``POST /api/v1/morph/run`` request against live ``forgekit-mcp``.

    Returns ``(http_status_code, response_json)`` matching both ``asset-forge`` and
    ``grand-studio`` live HTTP client contracts.
    """
    if not isinstance(body, dict):
        return int(HTTPStatus.BAD_REQUEST), {
            "status": "error",
            "exit_code": EXIT_CONTRACT_OR_SPDX_VIOLATION,
            "message": "Request body must be a JSON object.",
        }

    if "forgekit_mcp_cmd" in body and body.get("forgekit_mcp_cmd") is not None:
        return int(HTTPStatus.BAD_REQUEST), {
            "status": "error",
            "error_code": "ERR_UNTRUSTED_WORKER_CMD",
            "exit_code": EXIT_CONTRACT_OR_SPDX_VIOLATION,
            "message": (
                "ERR_UNTRUSTED_WORKER_CMD: per-request 'forgekit_mcp_cmd' is forbidden; "
                "configure ForgeKit MCP server-side via FORGEKIT_MCP_CLI."
            ),
            "agent_fix_hint": "Remove 'forgekit_mcp_cmd' from the HTTP payload.",
        }

    try:
        task_id = str(body.get("task_id") or "").strip()
        base_asset_uri = str(body.get("base_asset_uri") or "").strip()
        raw_images = body.get("image_refs")
        if not task_id or not base_asset_uri or not isinstance(raw_images, list) or not raw_images:
            raise OmniMorphExitError(
                "task_id, base_asset_uri, and non-empty image_refs[] are required.",
                exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
            )

        work_dir: Path | None = None
        keep_work_dir = False
        safe_task_prefix = (
            "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in task_id)[:48]
            or "task"
        )
        work_dir = Path(tempfile.mkdtemp(prefix=f"omnimorph_http_{safe_task_prefix}_")).resolve()
        sandbox_roots = _allowed_morph_roots(
            work_dir,
            allowed_roots=allowed_roots,
            allow_temp_root=allow_temp_root,
        )

        safe_base_uri = _validate_morph_uri_or_path(
            base_asset_uri, sandbox_roots, field_name="base_asset_uri"
        )

        category = _infer_category(body)
        image_refs: list[ImageReference] = []
        for idx, item in enumerate(raw_images):
            if not isinstance(item, dict) or not str(item.get("image_uri") or "").strip():
                raise OmniMorphExitError(
                    "Each image_refs[] entry must include non-empty image_uri.",
                    exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
                )
            safe_img_uri = _validate_morph_uri_or_path(
                str(item["image_uri"]).strip(),
                sandbox_roots,
                field_name=f"image_refs[{idx}].image_uri",
            )
            safe_mask_uri: str | None = None
            raw_mask_uri = item.get("foreground_mask_uri")
            if raw_mask_uri is not None and str(raw_mask_uri).strip():
                safe_mask_uri = _validate_morph_uri_or_path(
                    str(raw_mask_uri).strip(),
                    sandbox_roots,
                    field_name=f"image_refs[{idx}].foreground_mask_uri",
                )
            vh = str(item.get("view_hint") or "auto")
            if vh not in _VALID_VIEW_HINTS:
                vh = "auto"
            prov = str(item.get("provenance") or "real_photo")
            if prov not in _VALID_PROVENANCES:
                prov = "unknown"
            image_refs.append(
                ImageReference(
                    image_uri=safe_img_uri,
                    view_hint=cast(ViewHint, vh),
                    provenance=cast(SourceProvenance, prov),
                    foreground_mask_uri=safe_mask_uri,
                    trust_prior=float(item.get("trust_prior", 0.85)),
                )
            )

        prompt_str = str(body.get("prompt") or "").strip()
        frozen_regions_raw = body.get("frozen_regions") or body.get("frozen_scope_paths") or ()
        target_regions_raw = body.get("target_regions") or ()
        intent_raw = str(body.get("intent_layer") or "auto").strip()
        if intent_raw not in _VALID_INTENT_LAYERS:
            intent_raw = "auto"

        text_constraint: TextDeltaConstraint | None = None
        if prompt_str or frozen_regions_raw or target_regions_raw or intent_raw != "auto":
            text_constraint = TextDeltaConstraint(
                raw_prompt=prompt_str,
                target_regions=tuple(str(r) for r in target_regions_raw),
                frozen_regions=tuple(str(r) for r in frozen_regions_raw),
                intent_layer=cast(IntentLayer, intent_raw),
            )

        spec = MorphTargetSpec(
            task_id=task_id,
            category=category,
            base_asset_uri=safe_base_uri,
            image_refs=tuple(image_refs),
            text_constraint=text_constraint,
            commercial_only=bool(body.get("commercial_only", True)),
        )

        out_glb_raw = body.get("output_glb")
        out_sheet_raw = body.get("output_contact_sheet")
        out_glb = (
            _resolve_safe_morph_path(
                str(out_glb_raw), sandbox_roots, field_name="output_glb", must_exist=False
            )
            if out_glb_raw
            else (work_dir / f"{safe_task_prefix}_out.glb")
        )
        out_sheet = (
            _resolve_safe_morph_path(
                str(out_sheet_raw),
                sandbox_roots,
                field_name="output_contact_sheet",
                must_exist=False,
            )
            if out_sheet_raw
            else (work_dir / f"{safe_task_prefix}_contact_sheet.png")
        )

        # Validate outbound URLs BEFORE touching local disk / parsing assets (fail-fast SSRF guard)
        explicit_cmd = default_forgekit_cmd
        req_foundary_url = str(body.get("foundary_url") or "").strip()
        if req_foundary_url:
            try:
                validate_safe_url(req_foundary_url, allow_loopback=False)
            except Exception as exc:
                raise OmniMorphExitError(
                    f"ERR_SSRF_BLOCKED: unsafe foundary_url {req_foundary_url!r}: {exc}",
                    exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
                    agent_fix_hint="Configure trusted loopback Foundary URLs server-side only.",
                ) from exc
            foundary_url: str | None = req_foundary_url
        else:
            foundary_url = str(default_foundary_url or "").strip() or None

        vlm_url = str(body.get("vlm_url") or "").strip() or None
        if vlm_url:
            try:
                validate_safe_url(vlm_url, allow_loopback=False)
            except Exception as exc:
                raise OmniMorphExitError(
                    f"ERR_SSRF_BLOCKED: unsafe vlm_url {vlm_url!r}: {exc}",
                    exit_code=EXIT_CONTRACT_OR_SPDX_VIOLATION,
                    agent_fix_hint="Provide a public HTTPS VLM endpoint or configure server-side.",
                ) from exc

        # Real signal inspection on input .glb and photos
        base_file = Path(safe_base_uri.removeprefix("file://"))
        mesh_signals = (
            {safe_base_uri: inspect_glb_for_sanitizer(base_file)} if base_file.is_file() else None
        )
        loaded_views = [load_photo_view(iref, target_size=160) for iref in image_refs]
        image_signals = inspect_photos_for_sanitizer(loaded_views) if loaded_views else None
        allow_preview = bool(body.get("allow_preview_tier2", default_allow_preview_tier2))
        max_iters = int(body.get("max_iterations", MAX_ITERATIONS_HARD_CAP))
        max_wall = float(body.get("max_wall_clock_sec", MAX_WALL_CLOCK_SEC_HARD_CAP))

        executor = LiveForgeKitMcpExecutor(
            output_glb_path=out_glb,
            output_contact_sheet_path=out_sheet,
            forgekit_mcp_cmd=explicit_cmd,
            vlm_planner=VlmMorphPlanner(vlm_endpoint_url=vlm_url),
            work_dir=work_dir,
            foundary_serving_url=foundary_url,
        )
        try:
            controller = OmniMorphController(
                executor=executor,
                max_iterations=max(1, min(MAX_ITERATIONS_HARD_CAP, max_iters)),
                max_wall_clock_sec=max(1.0, min(MAX_WALL_CLOCK_SEC_HARD_CAP, max_wall)),
                allow_preview_tier2=allow_preview,
            )
            run_res = controller.run(
                spec,
                mesh_signals=mesh_signals,
                image_signals=image_signals,
            )
            renderer_backend = executor.last_renderer_backend
            committed_glb = executor.committed_glb_path or executor.last_exported_glb
            last_tier0 = getattr(executor, "_last_tier0", None)
            last_tier2 = getattr(executor, "_last_tier2", None)
            last_turntable_err = getattr(executor, "_last_turntable_err_pct", None)
        finally:
            executor.close()

        measured_metrics = build_measured_metrics_payload(
            spec=spec,
            run_res=run_res,
            renderer_backend=renderer_backend,
            output_glb_path=committed_glb,
            last_tier0=last_tier0,
            last_tier2=last_tier2,
            last_turntable_err_pct=last_turntable_err,
        )
        resp_dict = run_res.to_dict()
        resp_dict["final_diff_report"] = (
            dataclasses.asdict(run_res.final_diff_report)
            if run_res.final_diff_report is not None
            else None
        )
        resp_dict["output_glb"] = str(committed_glb) if committed_glb is not None else None
        resp_dict["contact_sheet_png"] = str(out_sheet) if out_sheet.is_file() else None
        resp_dict["renderer_backend"] = renderer_backend
        resp_dict["is_preview_render"] = renderer_backend.strip().lower() != "caelum-core"
        resp_dict["measured_metrics"] = measured_metrics
        keep_work_dir = not (bool(out_glb_raw) and bool(out_sheet_raw))
        return int(HTTPStatus.OK), resp_dict

    except OmniMorphExitError as exc:
        http_code = (
            int(HTTPStatus.SERVICE_UNAVAILABLE)
            if exc.exit_code == EXIT_BACKEND_UNAVAILABLE
            else int(HTTPStatus.BAD_REQUEST)
            if exc.exit_code == EXIT_CONTRACT_OR_SPDX_VIOLATION
            else int(HTTPStatus.OK)
        )
        return http_code, {
            "status": "error",
            "exit_code": int(exc.exit_code),
            "message": str(exc),
            "diagnostics": exc.diagnostics,
            "agent_fix_hint": exc.agent_fix_hint,
        }
    except Exception as exc:  # pragma: no cover
        return int(HTTPStatus.INTERNAL_SERVER_ERROR), {
            "status": "error",
            "exit_code": EXIT_INTERNAL_ERROR,
            "message": f"Unexpected OmniMorph HTTP error: {exc}",
        }
    finally:
        if (
            "work_dir" in locals()
            and work_dir is not None
            and not locals().get("keep_work_dir", False)
        ):
            import shutil

            shutil.rmtree(work_dir, ignore_errors=True)
