"""Unit tests for PR-RL02: LocalDPOPairConstructor & DenseDPOAligner."""

from __future__ import annotations

import numpy as np
import pytest
from synapse.adapters.vace import MockVaceBackend, VaceAdapter, VaceTaskMode
from synapse.errors import BackendUnavailableError, ContractValidationError, ExitCode
from synapse.training.dense_dpo import DenseDPOAligner, DenseDPOConfig
from synapse.training.local_dpo import (
    LocalCorruptConfig,
    LocalDPOPairConstructor,
    generate_spatiotemporal_roi_masks,
    validate_roi_mask_coverage,
)


def _synthetic_video(t: int = 8, h: int = 32, w: int = 32) -> np.ndarray:
    rng = np.random.default_rng(123)
    base = np.linspace(0.2, 0.8, h * w, dtype=np.float32).reshape(1, h, w, 1)
    frames = np.broadcast_to(base, (t, h, w, 3)).copy()
    frames += rng.normal(0.0, 0.05, size=frames.shape).astype(np.float32)
    return np.clip(frames, 0.0, 1.0)


def test_r8_mask_coverage_generation_and_validation() -> None:
    masks, union, bboxes = generate_spatiotemporal_roi_masks(
        32, 32, 6, num_regions=2, min_coverage=0.01, max_coverage=0.65, seed=9
    )
    assert len(masks) == 2
    assert len(bboxes) == 2
    assert union.shape == (6, 32, 32)
    cov = validate_roi_mask_coverage(union)
    assert 0.01 <= cov <= 0.65

    too_small = np.zeros((4, 32, 32), dtype=np.float32)
    too_small[0, 0, 0] = 1.0
    with pytest.raises(ContractValidationError) as exc_small:
        validate_roi_mask_coverage(too_small)
    assert exc_small.value.exit_code == ExitCode.CONTRACT_ERROR

    too_large = np.ones((4, 32, 32), dtype=np.float32)
    with pytest.raises(ContractValidationError) as exc_large:
        validate_roi_mask_coverage(too_large)
    assert exc_large.value.exit_code == ExitCode.CONTRACT_ERROR

    # Defect face mask alignment respected when inside [0.01, 0.65]
    dfm = np.zeros((6, 32, 32), dtype=np.float32)
    dfm[:, 8:20, 8:20] = 1.0
    m2, u2, b2 = generate_spatiotemporal_roi_masks(
        32, 32, 6, num_regions=2, defect_face_mask=dfm
    )
    assert np.allclose(u2, dfm)
    assert len(m2) == 2 and len(b2) == 2


def test_local_dpo_model_inpaint_fails_closed_without_vace() -> None:
    constructor = LocalDPOPairConstructor(
        LocalCorruptConfig(strategy="model_inpaint")
    )
    frames = _synthetic_video()
    with pytest.raises(BackendUnavailableError) as exc_info:
        constructor.construct_pair(frames)
    assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE
    assert exc_info.value.agent_fix_hint is not None


def test_local_dpo_model_inpaint_with_vace_adapter() -> None:
    vace = VaceAdapter(
        backend=MockVaceBackend(),
        task_mode=VaceTaskMode.MASKED_VIDEO_TO_VIDEO,
    )
    constructor = LocalDPOPairConstructor(
        LocalCorruptConfig(
            strategy="model_inpaint",
            border_ring_px=4,
            enable_laplacian_blend=True,
        ),
        vace_adapter=vace,
    )
    frames = _synthetic_video(t=4, h=32, w=32)
    pair = constructor.construct_pair(frames, prompt="fix hand")
    assert pair.strategy == "model_inpaint"
    assert 0.01 <= pair.coverage_ratio <= 0.65
    assert pair.rejected_frames.shape == frames.shape
    assert not np.allclose(pair.chosen_frames, pair.rejected_frames)
    # Corner far from center ROI remains untouched
    zero_mask = np.max(pair.union_mask, axis=0) == 0.0
    assert np.any(zero_mask)


def test_local_dpo_procedural_artifact_preserves_outside_roi() -> None:
    constructor = LocalDPOPairConstructor(
        LocalCorruptConfig(
            strategy="procedural_artifact",
            border_ring_px=0,
            num_regions=1,
            min_roi_coverage=0.05,
            max_roi_coverage=0.30,
        )
    )
    frames = _synthetic_video(t=4, h=32, w=32)
    pair = constructor.construct_pair(frames, seed=11)
    assert pair.strategy == "procedural_artifact"
    assert 0.05 <= pair.coverage_ratio <= 0.30
    outside = pair.union_mask < 0.5
    assert np.allclose(pair.chosen_frames[outside], pair.rejected_frames[outside])
    inside = pair.union_mask > 0.5
    assert not np.allclose(pair.chosen_frames[inside], pair.rejected_frames[inside])


def test_dense_dpo_alignment_polarities_and_r7_static_penalty() -> None:
    aligner = DenseDPOAligner(
        DenseDPOConfig(
            t_align_min=0.3,
            t_align_max=0.6,
            num_segments=4,
            static_motion_ratio_threshold=0.25,
            static_penalty_weight=0.25,
        )
    )
    t_sampled = aligner.sample_t_align(seed=7, step=3)
    assert 0.3 <= t_sampled <= 0.6

    rng = np.random.default_rng(42)
    w = rng.normal(size=(1, 2, 8, 8, 8)).astype(np.float32)
    rej = w + 0.5 * rng.normal(size=(1, 2, 8, 8, 8)).astype(np.float32)
    pair = aligner.build_aligned_pair(w, rej, t_align=0.5, seed=5)
    assert pair.t_align == pytest.approx(0.5)
    assert pair.latent_prefix_len == 4
    # Prefix frames up to t_align share exact noisy latent state
    assert np.allclose(
        pair.xt_chosen[:, :, : pair.latent_prefix_len],
        pair.xt_rejected[:, :, : pair.latent_prefix_len],
    )
    # Suffix frames preserve difference
    assert not np.allclose(
        pair.xt_chosen[:, :, pair.latent_prefix_len :],
        pair.xt_rejected[:, :, pair.latent_prefix_len :],
    )
    # Verify t: 0->1 rectified flow target formula x_1 - x_0 and x_t = (1-t) x_0 + t x_1
    expected_x1_w = pair.noise + pair.target_chosen
    assert np.allclose(
        pair.xt_chosen,
        (1.0 - pair.t_align) * pair.noise + pair.t_align * expected_x1_w,
        atol=1e-5,
    )

    # Polarities +1 / 0 / -1
    pol = aligner.compute_segment_polarities(
        [0.9, 0.50, 0.2, 0.8],
        [0.4, 0.51, 0.7, 0.1],
    )
    assert list(pol) == [1.0, 0.0, -1.0, 1.0]

    # Rule R7 static penalty: first half frozen, second half active motion
    frames = np.zeros((9, 8, 8, 3), dtype=np.float32)
    for t_idx in range(5, 9):
        frames[t_idx] = float(t_idx - 4) * 0.2
    weights = aligner.compute_motion_stratification_weights(frames, gt_motion=0.2)
    assert weights[0] == pytest.approx(0.25)
    assert weights[1] == pytest.approx(0.25)
    assert weights[3] == pytest.approx(1.0)
    pol_r7 = aligner.compute_segment_polarities(
        [0.9, 0.9, 0.9, 0.9],
        [0.1, 0.1, 0.1, 0.1],
        chosen_frames=frames,
        gt_motion=0.2,
    )
    assert pol_r7[0] == pytest.approx(0.25)
    assert pol_r7[3] == pytest.approx(1.0)
