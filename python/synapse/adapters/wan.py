"""Tier-1 Whitebox Wan 2.1 video model adapter.

Implements the ``WanAdapter`` — a whitebox adapter that converts FGPP
multi-channel sequences into ControlNeXt-compatible condition tensors
(camera-space normals, log-normalised depth, soft-knee inverse-tonemapped
radiance) and submits them to a configurable backend transport for Wan 2.1
video generation.

Transport backends:
* ``FoundaryHttpTransport`` — ships payloads to a ``foundary`` container
  over HTTP with W3C ``traceparent`` header support.
* ``LocalCallableBackend`` — synchronous in-process callable, perfect
  for unit-test injection.

LoRA manager integration wired in PR-42: ``MultiLoRAManager`` is lazily
constructed when ``lora_manifests`` are provided, and applied/restored
around each ``generate()`` call when Cryptomatte IDs are present.
"""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from synapse.adapters.base import (
    AdapterTier,
    PreparedConditionPayload,
    VideoGenerationConfig,
    VideoModelAdapter,
    VideoResult,
    register_adapter,
)
from synapse.errors import BackendUnavailableError

if TYPE_CHECKING:
    import torch.nn as nn

    from synapse.adapters.lora.manager import MultiLoRAManager
    from synapse.adapters.lora.manifest import LoRAManifest
    from synapse.fgpp.frame import FGPPFrame, FGPPSequence


from synapse.adapters._wan_transports import (
    _BACKGROUND_NORMAL as _BACKGROUND_NORMAL,
)
from synapse.adapters._wan_transports import (
    _FLOW_BIAS_GAMMA_MAX as _FLOW_BIAS_GAMMA_MAX,
)
from synapse.adapters._wan_transports import (
    _RADIANCE_NORM_MAX as _RADIANCE_NORM_MAX,
)
from synapse.adapters._wan_transports import (
    FoundaryHttpTransport as FoundaryHttpTransport,
)
from synapse.adapters._wan_transports import (
    LocalCallableBackend as LocalCallableBackend,
)
from synapse.adapters._wan_transports import (
    WanBackendTransport as WanBackendTransport,
)
from synapse.adapters._wan_transports import (
    _build_control_tensor as _build_control_tensor,
)
from synapse.adapters._wan_transports import (
    _encode_depth as _encode_depth,
)
from synapse.adapters._wan_transports import (
    _generate_traceparent as _generate_traceparent,
)
from synapse.adapters._wan_transports import (
    _json_sanitize_extra as _json_sanitize_extra,
)
from synapse.adapters._wan_transports import (
    _serialize_reanchor_requests as _serialize_reanchor_requests,
)
from synapse.adapters._wan_transports import (
    _world_normal_to_camera as _world_normal_to_camera,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# WanAdapter
# ---------------------------------------------------------------------------


@register_adapter
class WanAdapter(VideoModelAdapter):
    """Tier-1 whitebox adapter for Wan 2.1 (ControlNeXt-conditioned).

    Converts FGPP multi-channel sequences into ControlNeXt-compatible
    condition tensors (camera-space normals, log-normalised depth,
    soft-knee inverse-tonemapped radiance) and submits them to a
    configurable ``WanBackendTransport``.

    Args:
        backend: Transport backend for inference submission.  Defaults
            to ``None`` (must be set before calling ``generate``).
        gamma_flow_bias: Soft flow bias gamma for latent optical flow.
            Clamped to ``[0.0, 2.5]``.  ``0.0`` means no bias.
        lora_manifests: Optional list of ``(LoRAManifest, scale)`` tuples.
            When provided, a ``MultiLoRAManager`` is constructed lazily
            and applied around each ``generate()`` call when Cryptomatte
            IDs are available on the FGPP conditions payload.
    """

    def __init__(
        self,
        backend: WanBackendTransport | None = None,
        gamma_flow_bias: float = 0.0,
        lora_manifests: list[tuple[LoRAManifest, float]] | None = None,
        *,
        test_synthetic: bool = False,
    ) -> None:
        self._backend = backend
        self._gamma_flow_bias = float(np.clip(gamma_flow_bias, 0.0, _FLOW_BIAS_GAMMA_MAX))
        self._lora_manager: MultiLoRAManager | None = None
        if lora_manifests is not None:
            from synapse.adapters.lora.manager import MultiLoRAManager  # lazy

            self._lora_manager = MultiLoRAManager(
                lora_bundles=lora_manifests,
                test_synthetic=test_synthetic,
            )

    # -- properties ----------------------------------------------------------

    @property
    def adapter_id(self) -> str:
        return "wan2.1"

    @property
    def tier(self) -> AdapterTier:
        return "whitebox"

    @property
    def gamma_flow_bias(self) -> float:
        """Current latent flow bias gamma value."""
        return self._gamma_flow_bias

    # -- public interface ----------------------------------------------------

    def prepare_conditions(
        self,
        fgpp_sequence: FGPPSequence,
        config: VideoGenerationConfig,
    ) -> PreparedConditionPayload:
        """Transform an FGPP sequence into ControlNeXt condition tensors.

        Processing pipeline per frame:
        1. **Depth** — ``CameraLinearDepth.Z`` is log-normalised to
           [0, 1] via ``linear_to_log_normalized_depth``.
        2. **Normals** — ``WorldNormal.XYZ`` rotated from world to
           camera space using the frame's ``view_matrix[:3,:3]``.
           Background pixels (zero normal) → ``[0, 0, 1]``.
        3. **Radiance** — ``DirectRadiance.RGB`` passed through
           ``soft_knee_forward_tonemap`` then normalised to [0, 1] by
           ``_RADIANCE_NORM_MAX`` (4.0).
        4. Per-frame control tensors are stacked into
           ``[C_cond, T, H, W]``.

        Real ``cryptomatte_id`` from the FGPP sequence is passed
        through to the payload for downstream spatial masking.

        Args:
            fgpp_sequence: Source ``FGPPSequence``.
            config: Generation configuration.

        Returns:
            ``PreparedConditionPayload`` with ``control_tensor`` shaped
            ``[C_cond, T, H, W]`` (C_cond = 7: 1 depth + 3 normal +
            3 radiance).
        """
        from synapse.style.aces_color import soft_knee_forward_tonemap

        n_frames = len(fgpp_sequence.frames)
        if n_frames == 0:
            return PreparedConditionPayload()

        first = fgpp_sequence.frames[0]
        h, w = first.height, first.width

        per_frame_tensors: list[np.ndarray] = []
        cryptomatte_maps: list[np.ndarray] = []

        for frame in fgpp_sequence.frames:
            # 1. Depth — log-normalised, preserving float64 precision
            _depth_norm_f64, depth_norm = _encode_depth(
                frame.depth,
                frame.camera.z_near,
                frame.camera.z_far,
            )

            # 2. Normals — world → camera
            if frame.world_normal is not None:
                wn = frame.world_normal.astype(np.float32)
            else:
                wn = np.zeros((h, w, 3), dtype=np.float32)
            cam_normals = _world_normal_to_camera(
                wn,
                frame.camera.view_matrix,
            )

            # 3. Radiance — linear HDR forward soft-knee compression + normalise
            if frame.direct_radiance is not None:
                rad = frame.direct_radiance.astype(np.float64)
            else:
                rad = np.zeros((h, w, 3), dtype=np.float64)
            rad_tonemapped = soft_knee_forward_tonemap(rad)
            # Normalise to [0, 1]
            rad_norm = np.clip(
                rad_tonemapped / _RADIANCE_NORM_MAX,
                0.0,
                1.0,
            ).astype(np.float32)

            # 4. Stack into [C, H, W]
            control = _build_control_tensor(
                depth_norm,
                cam_normals,
                rad_norm,
            )
            per_frame_tensors.append(control)

            # Collect Cryptomatte IDs for passthrough
            if frame.cryptomatte_id is not None:
                cryptomatte_maps.append(frame.cryptomatte_id)

        # Stack into [T, C, H, W] then transpose to [C, T, H, W]
        stacked = np.stack(per_frame_tensors, axis=0)  # [T, C, H, W]
        condition_tensor = np.transpose(
            stacked,
            (1, 0, 2, 3),
        )  # [C, T, H, W]

        # 48-frame physical anchor indexing (RFC 0044 §3.2)
        physical_anchor_indices = [
            i
            for i, f in enumerate(fgpp_sequence.frames)
            if i % 48 == 0 or getattr(f, "is_physical_anchor", False)
        ]

        # Build metadata for flow bias / occlusion / anchors
        flow_meta: dict[str, Any] = {
            "flow_bias_gamma": self._gamma_flow_bias,
            "occlusion_mask": None,
            "physical_anchor_indices": physical_anchor_indices,
            "anchor_interval": 48,
        }

        # Build Cryptomatte passthrough if available
        cryptomatte_id_tensor: np.ndarray | None = None
        if len(cryptomatte_maps) == n_frames:
            cryptomatte_id_tensor = np.stack(
                cryptomatte_maps,
                axis=0,
            )  # [T, H, W]

        return PreparedConditionPayload(
            control_tensor=condition_tensor,
            cryptomatte_id=cryptomatte_id_tensor,
            fgpp_frames=list(fgpp_sequence.frames),
            extra=flow_meta,
        )

    def reanchor_physical_frame(
        self,
        frame: FGPPFrame,
        frame_index: int = 0,
    ) -> np.ndarray:
        """Extract ground-truth physical conditioning slice for an anchor frame.

        Re-anchors depth, camera normals, and radiance directly from the physical
        FGPP ground-truth frame, eliminating drift.

        Preserves ``depth_norm_f64`` as ``float64`` until the final
        quantisation/serialisation boundary.

        Args:
            frame: Source FGPPFrame with depth, normals, and radiance.
            frame_index: Frame index in the sequence.

        Returns:
            ``[7, H, W]`` float32 ControlNeXt condition tensor.
        """
        from synapse.style.aces_color import soft_knee_forward_tonemap

        h, w = frame.height, frame.width

        # 1. Depth (float64 calculation -> float32 tensor)
        _depth_norm_f64, depth_norm = _encode_depth(
            frame.depth,
            frame.camera.z_near,
            frame.camera.z_far,
        )

        # 2. Camera Normals
        if frame.world_normal is not None:
            wn = frame.world_normal.astype(np.float32)
        else:
            wn = np.zeros((h, w, 3), dtype=np.float32)
        cam_normals = _world_normal_to_camera(wn, frame.camera.view_matrix)

        # 3. Radiance (linear HDR forward soft-knee compression)
        if frame.direct_radiance is not None:
            rad = frame.direct_radiance.astype(np.float64)
        else:
            rad = np.zeros((h, w, 3), dtype=np.float64)
        rad_tonemapped = soft_knee_forward_tonemap(rad)
        rad_norm = np.clip(
            rad_tonemapped / _RADIANCE_NORM_MAX,
            0.0,
            1.0,
        ).astype(np.float32)

        return _build_control_tensor(depth_norm, cam_normals, rad_norm)

    def generate(
        self,
        conditions: PreparedConditionPayload,
        config: VideoGenerationConfig,
        model: nn.Module | None = None,
        fgpp_frames: list[FGPPFrame] | None = None,
    ) -> VideoResult:
        """Generate video frames via the configured backend transport.

        When a ``MultiLoRAManager`` is active (i.e. ``lora_manifests``
        were provided at construction time) **and** the supplied FGPP
        frames contain ``cryptomatte_id`` data, the manager's spatial
        masks are built and weights are applied to *model* before
        inference.  ``restore_base_weights`` is called in a ``finally``
        block to guarantee cleanup even on errors.

        For each anchor frame in the sequence, ``reanchor_physical_frame``
        is called to inject ground-truth conditioning.

        Args:
            conditions: Output of ``prepare_conditions()``.
            config: Generation configuration.
            model: Optional ``torch.nn.Module`` for LoRA weight injection.
                Required when ``_lora_manager`` is active and frames have
                Cryptomatte IDs.  If ``None``, falls back to
                ``self._backend.model`` when the backend exposes one.
            fgpp_frames: Optional list of ``FGPPFrame`` objects from which
                Cryptomatte entity ID maps are extracted for spatial masking.
                If ``None``, falls back to ``conditions.fgpp_frames``.

        Returns:
            ``VideoResult`` with sRGB uint8 frames.

        Raises:
            RuntimeError: If no backend transport has been configured.
        """
        if self._backend is None:
            raise BackendUnavailableError(
                "WanAdapter has no backend transport configured. "
                "Pass a WanBackendTransport to the constructor.",
                agent_fix_hint="Pass a valid WanBackendTransport to the constructor.",
            )

        # --- Consume conditions.fgpp_frames if caller didn't pass explicit frames ---
        if fgpp_frames is None and conditions.fgpp_frames:
            fgpp_frames = list(conditions.fgpp_frames)

        # --- Fall back to backend.model for LoRA hook attachment ---
        if model is None:
            backend_model = getattr(self._backend, "model", None)
            if backend_model is not None:
                model = backend_model

        # --- Enforce 16px resolution alignment (never collapse < 16px toy grids to 0) ---
        effective_height = (
            max(16, config.height - (config.height % 16))
            if config.height >= 16
            else max(1, config.height)
        )
        effective_width = (
            max(16, config.width - (config.width % 16))
            if config.width >= 16
            else max(1, config.width)
        )
        if effective_height != config.height or effective_width != config.width:
            config = VideoGenerationConfig(
                seed=config.seed,
                fps=config.fps,
                width=effective_width,
                height=effective_height,
                num_frames=config.num_frames,
                guidance_scale=config.guidance_scale,
                num_inference_steps=config.num_inference_steps,
                extra=dict(config.extra),
            )

        # Defensively copy control_tensor before re-anchoring to avoid in-place mutation
        working_control = conditions.control_tensor
        if working_control is not None:
            working_control = working_control.copy()
            # Keep control spatial dimensions synchronized with aligned config
            if (
                working_control.ndim == 4
                and (
                    working_control.shape[2] != config.height
                    or working_control.shape[3] != config.width
                )
                and (
                    working_control.shape[2] >= config.height
                    and working_control.shape[3] >= config.width
                )
            ):
                working_control = working_control[:, :, : config.height, : config.width].copy()

        # Apply reanchoring for physical anchor frames
        if fgpp_frames and conditions.extra.get("physical_anchor_indices"):
            for anchor_idx in conditions.extra["physical_anchor_indices"]:
                if anchor_idx < len(fgpp_frames):
                    reanchored = self.reanchor_physical_frame(
                        fgpp_frames[anchor_idx],
                        frame_index=anchor_idx,
                    )
                    if working_control is not None and anchor_idx < working_control.shape[1]:
                        if reanchored.shape[1:] != working_control.shape[2:]:
                            reanchored = reanchored[
                                :, : working_control.shape[2], : working_control.shape[3]
                            ]
                        working_control[:, anchor_idx] = reanchored

        conditions_to_use = PreparedConditionPayload(
            control_tensor=working_control,
            keyframe_images=list(conditions.keyframe_images),
            text_prompt=conditions.text_prompt,
            negative_prompt=conditions.negative_prompt,
            cryptomatte_id=conditions.cryptomatte_id,
            extra=dict(conditions.extra),
        )

        # Compute latent flow operator if gamma_flow_bias > 0
        if self.gamma_flow_bias > 0:
            mv = conditions_to_use.extra.get("motion_vectors")
            depth = conditions_to_use.depth
            if depth is None:
                depth = conditions_to_use.extra.get("depth")
            if depth is None and fgpp_frames:
                depth_maps = [f.depth for f in fgpp_frames if getattr(f, "depth", None) is not None]
                if len(depth_maps) == len(fgpp_frames):
                    depth = np.stack(depth_maps, axis=0)
            if mv is None and fgpp_frames:
                mv_maps = [
                    m for f in fgpp_frames if (m := getattr(f, "motion_vector", None)) is not None
                ]
                if len(mv_maps) == len(fgpp_frames):
                    mv = np.stack(mv_maps, axis=0)

            if (
                mv is not None
                and depth is not None
                and isinstance(mv, np.ndarray)
                and isinstance(depth, np.ndarray)
            ):
                from synapse.adapters.scheduler import compute_latent_flow_operator

                try:
                    flow_op = compute_latent_flow_operator(mv, depth)
                    flow_meta = conditions_to_use.extra.setdefault("flow_meta", {})
                    flow_meta["occlusion_mask"] = flow_op
                except Exception as exc:
                    import logging

                    logging.getLogger(__name__).warning(
                        "compute_latent_flow_operator failed: %s",
                        exc,
                    )

        # Determine whether LoRA application is needed this call
        cryptomatte_ids: np.ndarray | None = None
        target_entity_ids: set[int] | None = None

        if self._lora_manager is not None and model is not None:
            if fgpp_frames:
                crypt_maps = [f.cryptomatte_id for f in fgpp_frames if f.cryptomatte_id is not None]
                if crypt_maps:
                    cryptomatte_ids = np.stack(crypt_maps, axis=0)
            elif conditions_to_use.cryptomatte_id is not None:
                cryptomatte_ids = conditions_to_use.cryptomatte_id

            if cryptomatte_ids is not None:
                target_ids_extra = conditions_to_use.extra.get("target_entity_ids")
                if target_ids_extra is not None:
                    target_entity_ids = set(target_ids_extra)
                else:
                    target_entity_ids = {int(v) for v in np.unique(cryptomatte_ids) if int(v) != 0}

        total_frames = config.num_frames
        if working_control is not None:
            total_frames = max(total_frames, working_control.shape[1])
        if fgpp_frames:
            total_frames = max(total_frames, len(fgpp_frames))

        window_size = int(config.extra.get("window_frames", 97))
        stride = int(config.extra.get("stride_frames", 64))
        overlap = int(config.extra.get("overlap_frames", 33))
        disc_threshold = float(config.extra.get("discontinuity_threshold", 0.65))
        collected_reanchor_requests: list[dict[str, Any]] = []

        if total_frames > window_size or fgpp_frames:
            from synapse.adapters.scheduler import (
                CausalWindowPlan,
                ConditionScheduler,
                DiscontinuityDetector,
                cross_dissolve_pixels,
                inject_spatial_memory_control,
            )

            enable_spatial_mem = (
                bool(config.extra.get("enable_spatial_memory", False))
                if total_frames > window_size
                else False
            )
            raw_spatial_mem = (
                config.extra.get("spatial_memory") if total_frames > window_size else None
            )
            ext_spatial_mem: Any | None
            if isinstance(raw_spatial_mem, bool):
                if raw_spatial_mem:
                    from synapse.adapters.spatial_memory import SpatialMemory

                    enable_spatial_mem = True
                    ext_spatial_mem = SpatialMemory()
                else:
                    enable_spatial_mem = False
                    ext_spatial_mem = None
            else:
                ext_spatial_mem = raw_spatial_mem
            plan = CausalWindowPlan(
                window_frames=window_size,
                stride_frames=stride,
                overlap_frames=overlap,
                total_frames=total_frames,
            )
            detector = DiscontinuityDetector(threshold=disc_threshold)
            scheduler = ConditionScheduler(
                plan=plan,
                detector=detector,
                spatial_memory=ext_spatial_mem,
                enable_spatial_memory=enable_spatial_mem,
            )

            class _SeqWrapper:
                def __init__(self, f_list: list[FGPPFrame]) -> None:
                    self.frames = f_list

            scheduled_windows = scheduler.schedule(_SeqWrapper(fgpp_frames or []))
            collected_reanchor_requests = _serialize_reanchor_requests(scheduled_windows)

            if total_frames > window_size and len(scheduled_windows) > 1:
                accumulated_frames: np.ndarray | None = None
                prev_window_tail: list[np.ndarray] = []

                for w_idx, sw in enumerate(scheduled_windows):
                    w = sw.window
                    orig_w_num_frames = w.end - w.start
                    w_num_frames = orig_w_num_frames
                    pad_frames = 0

                    # Align tail (last) window frame count UP to 4k+1 via pad+crop
                    # for Wan 2.1 causal VAE compatibility without dropping tail frames.
                    if w_idx == len(scheduled_windows) - 1 and w_num_frames > 1:
                        remainder = (w_num_frames - 1) % 4
                        if remainder != 0:
                            pad_frames = 4 - remainder
                            w_num_frames = orig_w_num_frames + pad_frames

                    sub_control = (
                        working_control[:, w.start : w.start + orig_w_num_frames]
                        if working_control is not None
                        else None
                    )
                    if sub_control is not None and pad_frames > 0 and sub_control.shape[1] > 0:
                        pad_ctrl = np.repeat(sub_control[:, -1:], pad_frames, axis=1)
                        sub_control = np.concatenate([sub_control, pad_ctrl], axis=1)

                    sub_crypt = (
                        conditions_to_use.cryptomatte_id[w.start : w.start + orig_w_num_frames]
                        if conditions_to_use.cryptomatte_id is not None
                        else None
                    )
                    if sub_crypt is not None and pad_frames > 0 and sub_crypt.shape[0] > 0:
                        pad_c = np.repeat(sub_crypt[-1:], pad_frames, axis=0)
                        sub_crypt = np.concatenate([sub_crypt, pad_c], axis=0)

                    sub_fgpp = (
                        list(fgpp_frames[w.start : w.start + orig_w_num_frames])
                        if fgpp_frames
                        else []
                    )
                    if sub_fgpp and pad_frames > 0:
                        sub_fgpp.extend([sub_fgpp[-1]] * pad_frames)

                    sub_cfg = VideoGenerationConfig(
                        seed=config.seed + w_idx * 17,
                        fps=config.fps,
                        width=config.width,
                        height=config.height,
                        num_frames=w_num_frames,
                        guidance_scale=config.guidance_scale,
                        num_inference_steps=config.num_inference_steps,
                        extra=dict(config.extra),
                    )

                    # --- Scene-cut reanchoring (sw.needs_reanchor) ---
                    # When a discontinuity is detected in this window,
                    # truncate overlap blending and restart the anchor to
                    # prevent cross-cut ghosting artefacts.
                    if sw.needs_reanchor and w_idx > 0:
                        warm_start = []
                        prev_window_tail = []
                    elif w_idx > 0 and sw.window.causal_warmup_prefix_indices and prev_window_tail:
                        warm_start = list(prev_window_tail[max(0, stride - 3) : stride])
                    else:
                        warm_start = []

                    sub_payload = PreparedConditionPayload(
                        control_tensor=sub_control,
                        keyframe_images=warm_start,
                        text_prompt=conditions_to_use.text_prompt,
                        negative_prompt=conditions_to_use.negative_prompt,
                        cryptomatte_id=sub_crypt,
                        fgpp_frames=sub_fgpp,
                        extra=dict(conditions_to_use.extra),
                    )
                    if sw.spatial_ref_depth is not None and not sw.needs_reanchor and w_idx > 0:
                        if (
                            sub_control is not None
                            and sub_control.shape[2:] == sw.spatial_ref_depth.shape
                        ):
                            z_near = float(sub_fgpp[0].camera.z_near) if sub_fgpp else 0.1
                            z_far = float(sub_fgpp[0].camera.z_far) if sub_fgpp else 100.0
                            vm = sub_fgpp[0].camera.view_matrix if sub_fgpp else None
                            sub_control = inject_spatial_memory_control(
                                sub_control,
                                sw.spatial_ref_depth,
                                sw.spatial_ref_normal,
                                view_matrix=vm,
                                overlap_frames=overlap,
                                z_near=z_near,
                                z_far=z_far,
                            )
                            sub_payload.control_tensor = sub_control
                        sub_payload.extra["spatial_ref_depth"] = sw.spatial_ref_depth
                        if sw.spatial_ref_normal is not None:
                            sub_payload.extra["spatial_ref_normal"] = sw.spatial_ref_normal
                        if sw.spatial_consistency_score is not None:
                            sub_payload.extra["spatial_consistency_score"] = (
                                sw.spatial_consistency_score
                            )
                    if warm_start:
                        sub_payload.extra["warm_start_frames"] = warm_start
                    if w_idx > 0 and not sw.needs_reanchor:
                        sub_payload.extra["intermediate_window"] = True

                    sub_hook_ctx = (
                        self._lora_manager.manage_spatial_hooks(
                            model,
                            cryptomatte_ids=sub_crypt,
                            target_entity_ids=target_entity_ids,
                        )
                        if (self._lora_manager is not None and model is not None)
                        else contextlib.nullcontext()
                    )

                    with sub_hook_ctx:
                        sub_result = self._backend.submit(sub_payload, sub_cfg)

                    # Crop any 4k+1 tail padding back to exact original window length
                    if pad_frames > 0 and len(sub_result) > orig_w_num_frames:
                        sub_result = sub_result[:orig_w_num_frames]

                    prev_window_tail = [sub_result[idx] for idx in range(len(sub_result))]

                    if accumulated_frames is None:
                        accumulated_frames = sub_result
                    elif sw.needs_reanchor:
                        # Scene cut: splice cleanly at the exact cut_idx inside the overlap
                        # without replaying overlap frames or truncating the video tail.
                        prev_len = len(accumulated_frames)
                        cut_candidates = [
                            r.frame_index
                            for r in sw.reanchor_requests
                            if (not r.is_physical_anchor or r.kappa > 0.0)
                            and w.start <= r.frame_index <= prev_len
                        ]
                        cut_idx = min(cut_candidates) if cut_candidates else min(w.start, prev_len)
                        sub_offset = max(0, cut_idx - w.start)
                        accumulated_frames = np.concatenate(
                            [accumulated_frames[:cut_idx], sub_result[sub_offset:]],
                            axis=0,
                        )
                    else:
                        actual_overlap = min(overlap, len(accumulated_frames), len(sub_result))
                        if actual_overlap > 0:
                            prev_tail = accumulated_frames[-actual_overlap:].astype(np.float32)
                            curr_head = sub_result[:actual_overlap].astype(np.float32)
                            fused = cross_dissolve_pixels(
                                prev_tail,
                                curr_head,
                                overlap_steps=actual_overlap,
                            )
                            fused_u8 = np.clip(np.rint(fused), 0, 255).astype(np.uint8)
                            accumulated_frames = np.concatenate(
                                [
                                    accumulated_frames[:-actual_overlap],
                                    fused_u8,
                                    sub_result[actual_overlap:],
                                ],
                                axis=0,
                            )
                        else:
                            accumulated_frames = np.concatenate(
                                [accumulated_frames, sub_result],
                                axis=0,
                            )

                raw_frames = (
                    accumulated_frames[:total_frames]
                    if accumulated_frames is not None
                    else np.zeros((0, config.height, config.width, 3), dtype=np.uint8)
                )
            else:
                single_hook_ctx = (
                    self._lora_manager.manage_spatial_hooks(
                        model,
                        cryptomatte_ids=cryptomatte_ids,
                        target_entity_ids=target_entity_ids,
                    )
                    if (self._lora_manager is not None and model is not None)
                    else contextlib.nullcontext()
                )
                with single_hook_ctx:
                    raw_frames = self._backend.submit(conditions_to_use, config)
        else:
            single_hook_ctx = (
                self._lora_manager.manage_spatial_hooks(
                    model,
                    cryptomatte_ids=cryptomatte_ids,
                    target_entity_ids=target_entity_ids,
                )
                if (self._lora_manager is not None and model is not None)
                else contextlib.nullcontext()
            )
            with single_hook_ctx:
                raw_frames = self._backend.submit(conditions_to_use, config)

        from synapse.metrics.image_quality import validate_output_non_degenerate

        validate_output_non_degenerate(raw_frames)

        # --- Traceboard instrumentation ---
        from synapse.observability import get_probe

        probe = get_probe()
        if probe is not None and probe.active:
            probe.log_scalar("adapter/wan/num_output_frames", float(len(raw_frames)))
            probe.log_scalar("adapter/wan/output_height", float(config.height))
            probe.log_scalar("adapter/wan/output_width", float(config.width))
            probe.log_scalar("adapter/wan/guidance_scale", float(config.guidance_scale))
            probe.log_scalar("adapter/wan/num_inference_steps", float(config.num_inference_steps))
            probe.log_scalar("adapter/wan/seed", float(config.seed))
            probe.log_scalar("adapter/wan/gamma_flow_bias", self._gamma_flow_bias)
            probe.log_scalar(
                "adapter/wan/has_lora",
                float(self._lora_manager is not None),
            )
            probe.log_scalar("adapter/wan/total_frames", float(total_frames))
            probe.log_scalar("adapter/wan/window_size", float(window_size))

        return VideoResult(
            frames_srgb_u8=raw_frames,
            fps=config.fps,
            seed=config.seed,
            adapter_id=self.adapter_id,
            metadata={"reanchor_requests": collected_reanchor_requests},
        )
