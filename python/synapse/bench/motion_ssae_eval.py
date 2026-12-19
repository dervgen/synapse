"""Tier-3 Clean-Room SSAE multimodal visual judge and Text-to-Motion roundtrip evaluator.

Implements PR-HM06 (``SYN-RFC-0075`` / ``DESIGN_HY_MOTION_INTEGRATION.md §6``):
- Zero GCS (``gs://``) uploads: uniformly samples 8 frames into a local ``2x4`` PNG contact
  sheet stamped with frame timestamps and character ``L`` / ``R`` chirality markers, encoded
  as Base64 via pure-stdlib PNG compression.
- Resolves multimodal VLM judge endpoints strictly through :class:`ProviderRouter`
  (``require_gpu_slot=False``, ``execution_plane="cloud_http"``) and fails closed with
  :class:`~synapse.errors.BackendUnavailableError` (ExitCode 30) when credentials or endpoint
  are absent.
- Supports T2M -> V2M bidirectional roundtrip evaluation combining SSAE semantic alignment,
  foot sliding, bone-length drift, and optional V2M ``PA-MPJPE`` / ``WA-MPJPE``.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from synapse.bridge.http_json import http_json_request, resolve_gemini_api_key
from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.metrics.motion_fidelity import (
    MotionFidelityReport,
    evaluate_motion_fidelity,
)
from synapse.metrics.motion_ssae import (
    SsaeCategory,
    SsaePromptSpec,
    SsaeScoreResult,
    VlmJudgeCallable,
    build_unmeasured_ssae_result,
    decompose_motion_prompt_to_ssae,
    parse_ssae_judge_response,
    score_ssae_verdicts,
)
from synapse.orchestration.provider_router import ProviderRouter
from synapse.recon._human_glb_io import _encode_png_bytes_stdlib
from synapse.recon.types import MocapKinematics

# Minimal 3x5 pixel bitmap glyphs for stamping frame timestamps & L/R markers (zero PIL/cv2).
_GLYPHS_3X5: dict[str, tuple[str, ...]] = {
    "0": ("111", "101", "101", "101", "111"),
    "1": ("010", "110", "010", "010", "111"),
    "2": ("111", "001", "111", "100", "111"),
    "3": ("111", "001", "111", "001", "111"),
    "4": ("101", "101", "111", "001", "001"),
    "5": ("111", "100", "111", "001", "111"),
    "6": ("111", "100", "111", "101", "111"),
    "7": ("111", "001", "001", "010", "010"),
    "8": ("111", "101", "111", "101", "111"),
    "9": ("111", "101", "111", "001", "111"),
    ".": ("000", "000", "000", "000", "010"),
    "s": ("011", "100", "010", "001", "110"),
    "t": ("010", "111", "010", "010", "011"),
    "=": ("000", "111", "000", "111", "000"),
    "L": ("100", "100", "100", "100", "111"),
    "R": ("110", "101", "110", "101", "101"),
    "#": ("101", "111", "101", "111", "101"),
    " ": ("000", "000", "000", "000", "000"),
}


def _stamp_text(
    img: np.ndarray,
    text: str,
    x0: int,
    y0: int,
    color: tuple[int, int, int] = (248, 250, 252),
    bg: tuple[int, int, int] = (15, 23, 42),
) -> None:
    h, w, _ = img.shape
    box_w = len(text) * 4 + 2
    box_h = 7
    y1 = min(h, max(0, y0 + box_h))
    x1 = min(w, max(0, x0 + box_w))
    if y0 < h and x0 < w:
        img[max(0, y0) : y1, max(0, x0) : x1, :] = bg
    cx = x0 + 1
    for ch in text:
        glyph = _GLYPHS_3X5.get(ch, _GLYPHS_3X5[" "])
        for gy, row in enumerate(glyph):
            py = y0 + 1 + gy
            if not (0 <= py < h):
                continue
            for gx, bit in enumerate(row):
                px = cx + gx
                if bit == "1" and 0 <= px < w:
                    img[py, px, :] = color
        cx += 4


def _resize_rgb_nearest(frame: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ContractValidationError(
            f"Expected RGB frame of shape (H, W, 3), got {arr.shape}.",
            agent_fix_hint="Provide rendered RGB frames as uint8 (H, W, 3) arrays.",
        )
    rgb = arr[..., :3]
    if np.issubdtype(rgb.dtype, np.floating):
        scale = 255.0 if float(np.max(rgb)) <= 1.0 else 1.0
        rgb_u8 = np.clip(np.round(rgb.astype(np.float64) * scale), 0.0, 255.0).astype(np.uint8)
    else:
        rgb_u8 = np.clip(rgb, 0, 255).astype(np.uint8)

    src_h, src_w, _ = rgb_u8.shape
    ys = np.linspace(0, max(src_h - 1, 0), target_h).astype(np.int64)
    xs = np.linspace(0, max(src_w - 1, 0), target_w).astype(np.int64)
    return np.ascontiguousarray(rgb_u8[np.ix_(ys, xs)], dtype=np.uint8)


def build_motion_contact_sheet_png(
    frames: Sequence[np.ndarray],
    *,
    fps: float = 30.0,
    grid_rows: int = 2,
    grid_cols: int = 4,
    tile_width: int = 160,
    tile_height: int = 120,
) -> bytes:
    """Uniformly sample ``grid_rows * grid_cols`` frames into a timestamped ``2x4`` PNG sheet.

    Stamps each tile with its chronological index/timestamp (``#k t=0.0s``) plus explicit
    ``L`` (left) and ``R`` (right) corner chirality badges so multimodal VLMs can judge
    temporal order and left/right handedness without GCS video uploads.
    """
    if not frames:
        raise ContractValidationError(
            "Cannot build SSAE contact sheet from an empty frame list.",
            agent_fix_hint="Provide rendered RGB frames or enable allow_cpu_preview=True.",
        )
    if fps <= 0.0:
        raise ContractValidationError(f"fps must be > 0, got {fps}.")

    n_slots = grid_rows * grid_cols
    n_src = len(frames)
    sample_indices = np.linspace(0, n_src - 1, n_slots).round().astype(np.int64).tolist()

    canvas = np.full(
        (grid_rows * tile_height, grid_cols * tile_width, 3),
        15,
        dtype=np.uint8,
    )

    for slot_i, frame_idx in enumerate(sample_indices):
        r = slot_i // grid_cols
        c = slot_i % grid_cols
        tile = _resize_rgb_nearest(frames[int(frame_idx)], tile_height, tile_width)
        t_sec = float(frame_idx) / float(fps)
        _stamp_text(tile, f"#{slot_i + 1} t={t_sec:.1f}s", 2, 2)
        # Viewer-left / viewer-right badges (cyan L, coral R)
        _stamp_text(tile, "L", 2, tile_height - 9, color=(56, 189, 248))
        _stamp_text(tile, "R", tile_width - 8, tile_height - 9, color=(248, 113, 113))
        # Thin 1px border separating tiles
        tile[0, :, :] = (51, 65, 85)
        tile[:, 0, :] = (51, 65, 85)

        y0 = r * tile_height
        x0 = c * tile_width
        canvas[y0 : y0 + tile_height, x0 : x0 + tile_width, :] = tile

    return _encode_png_bytes_stdlib(canvas)


def _draw_segment(
    img: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: tuple[int, int, int],
) -> None:
    h, w, _ = img.shape
    steps = max(int(max(abs(x1 - x0), abs(y1 - y0))) + 1, 2)
    xs = np.linspace(x0, x1, steps).round().astype(np.int64)
    ys = np.linspace(y0, y1, steps).round().astype(np.int64)
    valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    img[ys[valid], xs[valid], :] = color


def render_kinematics_preview_frames(
    kinematics: MocapKinematics,
    *,
    num_frames: int = 8,
    width: int = 160,
    height: int = 120,
) -> list[np.ndarray]:
    """Render pure-NumPy orthographic wireframe preview frames of 3D joints (CPU fallback)."""
    jp = np.asarray(kinematics.joint_positions, dtype=np.float64)
    if jp.ndim != 3 or jp.shape[0] < 1:
        raise ContractValidationError(
            "MocapKinematics.joint_positions must be non-empty (T, J, 3)."
        )

    t_total, n_j, _ = jp.shape
    parents = (
        list(kinematics.parent_indices)
        if len(kinematics.parent_indices) == n_j
        else [-1, *list(range(n_j - 1))]
    )
    idxs = np.linspace(0, t_total - 1, max(1, num_frames)).round().astype(np.int64)

    # Center camera around mean X/Z root position and fit [0..2.2 m] height
    mean_xz = np.mean(jp[:, 0, [0, 2]], axis=0)
    span = max(float(np.ptp(jp[:, :, 0])), float(np.ptp(jp[:, :, 1])), 1.8)
    scale = 0.78 * min(width, height) / max(span, 0.5)

    frames: list[np.ndarray] = []
    for f_i in idxs:
        canvas = np.full((height, width, 3), (18, 24, 38), dtype=np.uint8)
        # Ground horizon line at y=0
        gy = round(height * 0.86)
        if 0 <= gy < height:
            canvas[gy, :, :] = (51, 65, 85)

        pts = jp[int(f_i)]
        px = width * 0.5 + (pts[:, 0] - mean_xz[0]) * scale
        py = gy - pts[:, 1] * scale

        for j in range(n_j):
            p = int(parents[j])
            if 0 <= p < n_j:
                j_name = (
                    kinematics.joint_names[j].lower() if j < len(kinematics.joint_names) else ""
                )
                if "left" in j_name or j_name.endswith("_l"):
                    col = (56, 189, 248)  # cyan for character-left
                elif "right" in j_name or j_name.endswith("_r"):
                    col = (248, 113, 113)  # coral for character-right
                else:
                    col = (226, 232, 240)
                _draw_segment(canvas, float(px[p]), float(py[p]), float(px[j]), float(py[j]), col)
        frames.append(canvas)
    return frames


HttpTransportCallable = Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]


def _default_http_transport(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_sec: float,
) -> dict[str, Any]:
    try:
        return http_json_request(
            url,
            payload=payload,
            headers=headers,
            timeout_sec=timeout_sec,
            allow_loopback=True,
        )
    except ContractValidationError as exc:
        raise BackendUnavailableError(
            f"VLM SSAE judge endpoint invalid response at {url}: {exc}",
            agent_fix_hint="Verify VLM judge endpoint URL, API key, and model availability.",
        ) from exc


def _extract_judge_text_from_http_body(body: Mapping[str, Any]) -> str:
    """Extract raw JSON answer string from OpenAI-compatible or Gemini API payloads."""
    if "verdicts" in body:
        return json.dumps(body)
    choices = body.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message") if isinstance(choices[0], Mapping) else None
        if isinstance(msg, Mapping) and isinstance(msg.get("content"), str):
            return str(msg["content"])
    candidates = body.get("candidates")
    if isinstance(candidates, list) and candidates:
        content = candidates[0].get("content") if isinstance(candidates[0], Mapping) else None
        parts = content.get("parts") if isinstance(content, Mapping) else None
        if isinstance(parts, list) and parts and isinstance(parts[0], Mapping):
            txt = parts[0].get("text")
            if isinstance(txt, str):
                return txt
    raise ContractValidationError(
        "Unrecognized VLM judge HTTP response payload structure.",
        agent_fix_hint="Return OpenAI choices[].message.content, Gemini candidates[].content.parts[].text, or {'verdicts': {...}}.",
    )


@dataclass
class HttpVlmSsaeJudge:
    """ProviderRouter-backed multimodal HTTP VLM judge for SSAE (zero GCS, Fail-Closed 30)."""

    judge_model: str = "gemini-4-hydrogen"
    timeout_seconds: float = 45.0
    api_key_env_var: str | None = None
    router: ProviderRouter | None = None
    transport: HttpTransportCallable | None = None

    def resolve_endpoint(self) -> tuple[str, str]:
        """Resolve cloud HTTP endpoint via ``ProviderRouter`` (preferring ``DERVGEN_AI_GATEWAY_URL``)."""
        from synapse.bridge.http_json import resolve_ai_gateway_url

        rtr = self.router or ProviderRouter()
        decision = rtr.resolve(self.judge_model, require_gpu_slot=False)
        if decision.execution_plane != "cloud_http":
            raise ContractValidationError(
                f"SSAE judge_model '{self.judge_model}' must route to cloud_http, "
                f"got {decision.execution_plane!r}.",
                agent_fix_hint="Use a multimodal cloud VLM such as 'gemini-4-hydrogen' or 'gemini-4-pro'.",
            )
        hint = decision.endpoint_hint or ""
        primary_env = (
            hint.removeprefix("env:") if hint.startswith("env:") else "DERVGEN_AI_GATEWAY_URL"
        )
        legacy_hint = getattr(decision, "legacy_endpoint_hint", "") or ""
        legacy_env = (
            legacy_hint.removeprefix("env:")
            if legacy_hint.startswith("env:")
            else "DERVGEN_GEMINI_ENDPOINT"
        )
        legacy_vars = tuple(
            v for v in (primary_env, legacy_env) if v and v != "DERVGEN_AI_GATEWAY_URL"
        )
        endpoint_url, resolved_env = resolve_ai_gateway_url(
            "/chat/completions",
            legacy_env_vars=legacy_vars,
        )
        if not endpoint_url:
            raise BackendUnavailableError(
                f"SSAE VLM judge endpoint env var '{primary_env}' (or '{legacy_env}') is not set for '{self.judge_model}'.",
                agent_fix_hint=f"Export {primary_env}=http://... (or {legacy_env}=https://...) and token/API key before running live SSAE.",
            )
        return endpoint_url, resolved_env or primary_env

    def _resolve_api_key(self, *, prefer_gateway_token: bool = False) -> str | None:
        from synapse.bridge.http_json import resolve_ai_gateway_token

        if prefer_gateway_token and not self.api_key_env_var:
            gw_tok = resolve_ai_gateway_token()
            if gw_tok:
                return gw_tok
        env_order = (
            (self.api_key_env_var,)
            if self.api_key_env_var
            else ("DERVGEN_GEMINI_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY")
        )
        cred = resolve_gemini_api_key(env_order=env_order)
        if cred.api_key:
            return cred.api_key
        if not self.api_key_env_var:
            return resolve_ai_gateway_token() or None
        return None

    def __call__(self, spec: SsaePromptSpec, contact_sheet_png: bytes) -> str:
        endpoint_url, resolved_env = self.resolve_endpoint()
        b64_png = base64.b64encode(contact_sheet_png).decode("ascii")
        checks_block = "\n".join(
            f"- {chk.check_id} ({chk.aspect}): {chk.question}" for chk in spec.checks
        )
        prompt_msg = (
            "You are a strict 3D motion semantic alignment evaluator (SSAE).\n"
            "Inspect the 2x4 chronological keyframe contact sheet (timestamps #1..#8, L/R markers).\n"
            f"Original motion prompt ({spec.category}): {spec.prompt_text}\n"
            "Answer EVERY check with strictly 'Yes' or 'No' inside a JSON object:\n"
            '{"verdicts": {"<check_id>": "Yes" | "No"}}\n'
            f"Checks:\n{checks_block}"
        )
        payload: dict[str, Any] = {
            "model": self.judge_model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_msg},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64_png}"},
                        },
                    ],
                }
            ],
        }
        headers = {"Content-Type": "application/json"}
        api_key = self._resolve_api_key(
            prefer_gateway_token=(resolved_env == "DERVGEN_AI_GATEWAY_URL")
        )
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        send = self.transport or _default_http_transport
        body = send(endpoint_url, payload, headers, float(self.timeout_seconds))
        return _extract_judge_text_from_http_body(body)


def _compute_max_bone_length_drift_mm(kinematics: MocapKinematics) -> float:
    jp = np.asarray(kinematics.joint_positions, dtype=np.float64)
    if jp.ndim != 3 or jp.shape[0] < 2:
        return 0.0
    n_j = jp.shape[1]
    parents = list(kinematics.parent_indices)
    if len(parents) != n_j:
        return 0.0
    max_drift_m = 0.0
    for j, p in enumerate(parents):
        if 0 <= p < n_j:
            lengths = np.linalg.norm(jp[:, j, :] - jp[:, p, :], axis=-1)
            drift = float(np.max(lengths) - np.min(lengths))
            if drift > max_drift_m:
                max_drift_m = drift
    return round(max_drift_m * 1000.0, 5)


def evaluate_t2m_roundtrip_clip(
    prompt_text: str,
    category: SsaeCategory,
    generated_kinematics: MocapKinematics,
    *,
    prompt_id: str | None = None,
    rendered_frames: Sequence[np.ndarray] | None = None,
    reextracted_v2m_kinematics: MocapKinematics | None = None,
    judge: VlmJudgeCallable | None = None,
    judge_model: str = "gemini-4-hydrogen",
    require_ssae: bool = False,
    allow_cpu_preview: bool = False,
) -> dict[str, Any]:
    """Run T2M semantic (SSAE) + kinematic + optional V2M roundtrip evaluation on one clip.

    - Never fabricates an SSAE score when no VLM judge runs (``score_0_100=None``,
      ``is_measured=False``).
    - Automatically propagates ``HY-Motion`` provenance as ``commercial_allowed=False``
      so ``MotionBenchManifest.select_clips(commercial_only=True)`` excludes it.
    """
    spec = decompose_motion_prompt_to_ssae(prompt_text, category, prompt_id=prompt_id)

    frames_list: list[np.ndarray]
    if rendered_frames is not None:
        frames_list = list(rendered_frames)
    elif allow_cpu_preview:
        frames_list = render_kinematics_preview_frames(generated_kinematics, num_frames=8)
    else:
        frames_list = []

    contact_sheet_png: bytes | None = (
        build_motion_contact_sheet_png(frames_list, fps=float(generated_kinematics.fps))
        if frames_list
        else None
    )

    ssae_result: SsaeScoreResult
    active_judge: VlmJudgeCallable | None = judge
    if active_judge is None and require_ssae:
        active_judge = HttpVlmSsaeJudge(judge_model=judge_model)

    if active_judge is not None:
        if contact_sheet_png is None:
            raise ContractValidationError(
                "SSAE VLM judge requires rendered RGB frames or allow_cpu_preview=True.",
                agent_fix_hint="Pass rendered_frames from fulgur/caelum or set allow_cpu_preview=True.",
            )
        raw_resp = active_judge(spec, contact_sheet_png)
        verdicts = parse_ssae_judge_response(raw_resp, spec)
        ssae_result = score_ssae_verdicts(spec, verdicts, judge_model=judge_model)
    else:
        ssae_result = build_unmeasured_ssae_result(
            spec, reason="No VLM judge configured; SSAE marked unmeasured (N/A)."
        )

    bone_drift_mm = _compute_max_bone_length_drift_mm(generated_kinematics)
    foot_slide_cm = round(float(generated_kinematics.clamped_foot_slip_cm_s), 4)

    # Optional V2M roundtrip fidelity (e.g. rendered T2M video -> gvhmr / wham_comm)
    pa_mpjpe_mm: float | None = None
    wa_mpjpe_mm: float | None = None
    composite_score: float | None = None
    if reextracted_v2m_kinematics is not None:
        fid = evaluate_motion_fidelity(
            reextracted_v2m_kinematics.joint_positions,
            fps=float(generated_kinematics.fps),
            foot_sliding_cm=foot_slide_cm,
            gt_joints_3d=generated_kinematics.joint_positions,
            pred_quats_xyzw=reextracted_v2m_kinematics.joint_rotations_xyzw,
            gt_quats_xyzw=generated_kinematics.joint_rotations_xyzw,
            parent_indices=generated_kinematics.parent_indices,
            foot_contacts=generated_kinematics.foot_contacts,
            max_bone_length_drift_mm=bone_drift_mm,
        )
        pa_mpjpe_mm = fid.pa_mpjpe_mm
        wa_mpjpe_mm = fid.wa_mpjpe_mm
        composite_score = fid.composite_score

    report = MotionFidelityReport(
        frame_count=int(generated_kinematics.frame_count),
        pa_mpjpe_mm=pa_mpjpe_mm,
        wa_mpjpe_mm=wa_mpjpe_mm,
        foot_sliding_cm=foot_slide_cm,
        max_bone_length_drift_mm=bone_drift_mm,
        ssae_score=ssae_result.score_0_100,
        composite_score=composite_score,
        gates_passed=(foot_slide_cm <= 0.5 and bone_drift_mm <= 0.02),
    )

    is_hymotion = bool(
        generated_kinematics.provenance and "hy_motion" in generated_kinematics.provenance.lower()
    )
    license_id = generated_kinematics.license_id or (
        "Tencent-HY-Motion-1.0-Community" if is_hymotion else "Apache-2.0"
    )
    commercial_allowed = not is_hymotion and license_id in {
        "Apache-2.0",
        "MIT",
        "CC0-1.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "CC-BY-4.0",
    }

    return {
        "prompt_id": spec.prompt_id,
        "category": spec.category,
        "tier": "tier_h_t2m_roundtrip",
        "source_type": "text_to_motion",
        "license": license_id,
        "commercial_allowed": commercial_allowed,
        "provenance": generated_kinematics.provenance,
        "contact_sheet_png_bytes": len(contact_sheet_png) if contact_sheet_png is not None else 0,
        "ssae": ssae_result.to_dict(),
        "report": report,
        "report_dict": report.to_dict(),
    }


__all__ = [
    "HttpTransportCallable",
    "HttpVlmSsaeJudge",
    "build_motion_contact_sheet_png",
    "evaluate_t2m_roundtrip_clip",
    "render_kinematics_preview_frames",
]
