# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PLAN-0240 / RFC 0145 PR-240-07 tests covering Serving 46/46, Audio2Viseme, Fauna & Compositional Scene."""

from __future__ import annotations

import pytest
from dervgen_serving._adapters.base import ServiceWeightsUnavailableError
from dervgen_serving._studio.security import CommercialLicenseViolationError
from dervgen_serving.adapters import get_adapter
from dervgen_serving.schemas import SERVING_SERVICES
from synapse.audio_physio.viseme_neural import (
    AudioToVisemeNeuralPipeline,
    AudioViseme52FrameIR,
    AudioViseme52TrackIR,
    validate_audio_viseme_sync_and_sdf,
)
from synapse.bridge._foundary_models import CANONICAL_FOUNDARY_SERVICE_NAMES
from synapse.errors import (
    BackendUnavailableError,
    CircuitBreakerError,
    ContractValidationError,
    ExitCode,
)
from synapse.mocap.fauna_track import (
    FaunaTrackConfig,
    track_fauna_video,
)
from synapse.models.profiles import DOMAIN_AND_LEGACY_MODEL_PROFILES
from synapse.recon.compositional_scene import (
    CompositionalSceneConfig,
    reconstruct_compositional_scene,
)
from synapse.recon.domains.fauna import FaunaReconConfig, reconstruct_fauna_asset


def test_serving_46_services_lockstep_and_spdx_firewall_neg24004_neg24005() -> None:
    assert len(SERVING_SERVICES) == 46
    assert set(SERVING_SERVICES) == set(CANONICAL_FOUNDARY_SERVICE_NAMES)
    for svc in ("audio_to_viseme", "fauna_pose_recon", "compositional_scene_recon"):
        assert svc in SERVING_SERVICES
        assert svc in DOMAIN_AND_LEGACY_MODEL_PROFILES
        assert DOMAIN_AND_LEGACY_MODEL_PROFILES[svc].commercial_allowed is True
        adapter = get_adapter(svc)
        # NEG-240-04: Non-commercial SPDX license MUST be rejected under commercial_only=True
        with pytest.raises(CommercialLicenseViolationError):
            adapter.infer({}, {"commercial_only": True, "weight_license": "CC-BY-NC-4.0"})
        # NEG-240-05: Missing weights under strict_real MUST fail closed (Exit 30)
        with pytest.raises(ServiceWeightsUnavailableError):
            adapter.infer({}, {"strict_real": True, "allow_synthetic_reference": True})


def test_audio_to_viseme_sync_sdf_and_neg24005_neg24006() -> None:
    # NEG-240-05: Missing runner fails closed with Exit 30
    pipe_empty = AudioToVisemeNeuralPipeline(runner=None)
    with pytest.raises(BackendUnavailableError) as exc_info:
        pipe_empty.infer_track(audio_uri="file:///tmp/test.wav", strict_real=True)
    assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    # Live runner produces phase-locked 48 kHz AudioViseme52TrackIR
    def fake_live_runner(req: dict[str, object]) -> dict[str, object]:
        _ = req
        return {
            "sample_rate_hz": 48000,
            "fps_num": 24,
            "fps_den": 1,
            "phase_locked_to_audio_clock": True,
            "observed_sync_error_ms": 18.0,  # 0.43f @ 24fps <= 1.5f
            "spdx_id": "Apache-2.0",
            "commercial_allowed": True,
            "is_mock": False,
            "frames": [
                {
                    "sample_index": 0,
                    "arkit52_weights": [0.0] * 52,
                    "tongue_hyoid_dof": [0.0] * 6,
                    "jaw_open": 0.1,
                    "bilabial_closure_pressure": 0.85,
                    "breath_blink_coupling": 0.1,
                    "lip_gap_mm": 0.05,
                    "tongue_teeth_penetration_verts": 0,
                },
                {
                    "sample_index": 2000,
                    "arkit52_weights": [0.2] * 52,
                    "tongue_hyoid_dof": [0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
                    "jaw_open": 0.45,
                    "bilabial_closure_pressure": 0.0,
                    "breath_blink_coupling": 0.2,
                    "lip_gap_mm": 8.0,
                    "tongue_teeth_penetration_verts": 0,
                },
            ],
        }

    track = AudioToVisemeNeuralPipeline(runner=fake_live_runner).infer_track(
        audio_uri="file:///tmp/voice.wav", strict_real=True
    )
    assert len(track.frames) == 2
    assert track.mock_fallbacks_used == []

    # NEG-240-06: +120ms delayed track (> 1.5f @ 24fps) or tongue penetration MUST fail Exit 40
    delayed_track = AudioViseme52TrackIR(
        observed_sync_error_ms=120.0,
        frames=[AudioViseme52FrameIR(sample_index=0)],
    )
    with pytest.raises(CircuitBreakerError) as delay_exc:
        validate_audio_viseme_sync_and_sdf(delayed_track)
    assert delay_exc.value.exit_code == ExitCode.CIRCUIT_BREAKER

    penetrating_track = AudioViseme52TrackIR(
        observed_sync_error_ms=10.0,
        frames=[AudioViseme52FrameIR(sample_index=0, tongue_teeth_penetration_verts=4)],
    )
    with pytest.raises(CircuitBreakerError):
        validate_audio_viseme_sync_and_sdf(penetrating_track)


def test_fauna_tracking_and_dual_layer_groom_neg24005_neg24007() -> None:
    # NEG-240-05: Missing runner fails closed with Exit 30
    with pytest.raises(BackendUnavailableError) as exc_info:
        reconstruct_fauna_asset(
            image_uris=["view0.png"],
            config=FaunaReconConfig(asset_id="fox_01", archetype="quadruped_canine"),
            runner=None,
        )
    assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    # With contact lock ON -> zero slip (< 2.5 cm/s) and dynamic motion pass
    def moving_dog_runner(req: dict[str, object]) -> dict[str, object]:
        _ = req
        return {
            "is_mock": False,
            "frames": [
                {
                    "frame_index": i,
                    "root_position_m": (0.04 * i, 0.5, 0.0),
                    "foot_positions_m": [
                        (0.005 * i, 0.0, 0.1),  # drifts 12 cm/s if unlocked!
                        (0.04 * i, 0.08 * (i % 2), -0.1),
                    ],
                    "foot_contacts": [True, False],
                    "silhouette_iou": 0.91,
                }
                for i in range(6)
            ],
            "facial_channels": [
                {"channel_kind": "ear_left_pitch", "bone_name": "ear_l", "values": [0.1, 0.2, 0.3]}
            ],
        }

    locked_track = track_fauna_video(
        video_uri="dog_walk.mp4",
        config=FaunaTrackConfig(archetype="quadruped_canine", enable_foot_contact_lock=True),
        runner=moving_dog_runner,
    )
    assert locked_track.bone_count == 42
    assert locked_track.mean_foot_slip_cm_per_s < 2.5
    assert locked_track.inter_frame_diff >= 0.015

    # NEG-240-07: Disabling foot-contact lock exposes > 8 cm/s foot sliding -> Exit 40
    with pytest.raises(CircuitBreakerError) as slip_exc:
        track_fauna_video(
            video_uri="dog_walk.mp4",
            config=FaunaTrackConfig(archetype="quadruped_canine", enable_foot_contact_lock=False),
            runner=moving_dog_runner,
        )
    assert slip_exc.value.exit_code == ExitCode.CIRCUIT_BREAKER


def test_compositional_scene_settling_and_neg24008_neg24009() -> None:
    def messy_room_runner(req: dict[str, object]) -> dict[str, object]:
        _ = req
        # 12 everyday objects (some initially floating 15 cm and overlapping 5 cm) + 3 mechanisms
        objs = [
            {
                "object_id": f"prop_{i:02d}",
                "category": "everyday_prop",
                "position_m": (0.10 * i, 0.15 + 0.15, 0.0),  # 15cm above support!
                "half_extents_m": (0.08, 0.15, 0.08),
                "support_surface_y_m": 0.0,
            }
            for i in range(12)
        ]
        mechs = [
            {
                "mechanism_id": "study_door",
                "kind": "hinge_door",
                "node_index": 0,
                "local_axis": (0.0, 1.0, 0.0),
                "min_limit": 0.0,
                "max_limit": 1.92,
            },
            {
                "mechanism_id": "desk_drawer",
                "kind": "drawer_slide",
                "node_index": 1,
                "local_axis": (0.0, 0.0, 1.0),
                "min_limit": 0.0,
                "max_limit": 0.45,
            },
            {
                "mechanism_id": "desk_lamp_switch",
                "kind": "light_switch",
                "node_index": 2,
                "local_axis": (1.0, 0.0, 0.0),
                "min_limit": 0.0,
                "max_limit": 1.0,
                "trigger_target_id": "desk_lamp_light",
            },
        ]
        return {
            "is_mock": False,
            "objects": objs,
            "articulated_mechanisms": mechs,
            "light_names": ["desk_lamp_light"],
        }

    # Settled run passes G240-08 (<= 2.0 mm drop, <= 0.5 mm penetration)
    res = reconstruct_compositional_scene(
        image_uris=["room_0.png", "room_1.png"],
        config=CompositionalSceneConfig(scene_id="messy_study_01", bypass_settler=False),
        runner=messy_room_runner,
    )
    assert res.settle_report.settled is True
    assert res.settle_report.max_residual_drop_mm <= 2.0
    assert res.settle_report.max_static_penetration_mm <= 0.5
    assert "EXT_wgp_affordance" in res.scene_stage_ir_v3["extensions"]

    # NEG-240-08: Bypassing HeadlessSceneSettler MUST fail closed (Exit 40)
    with pytest.raises(CircuitBreakerError) as unset_exc:
        reconstruct_compositional_scene(
            image_uris=["room_0.png"],
            config=CompositionalSceneConfig(scene_id="messy_study_01", bypass_settler=True),
            runner=messy_room_runner,
        )
    assert unset_exc.value.exit_code == ExitCode.CIRCUIT_BREAKER

    # NEG-240-09: Light switch pointing to missing LightIR MUST fail closed (Exit 10)
    def bad_mech_runner(req: dict[str, object]) -> dict[str, object]:
        data = messy_room_runner(req)
        data["light_names"] = []
        return data

    with pytest.raises(ContractValidationError) as bad_exc:
        reconstruct_compositional_scene(
            image_uris=["room_0.png"],
            config=CompositionalSceneConfig(scene_id="bad_study"),
            runner=bad_mech_runner,
        )
    assert bad_exc.value.exit_code == ExitCode.CONTRACT_ERROR


def test_pr240r03_oral_sdf_geometry_and_jolt_settler_delegation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib
    import types

    from dervgen_serving._adapters.rfc0145_realism import (
        AudioToVisemeAdapter,
        CompositionalSceneReconAdapter,
        FaunaPoseReconAdapter,
    )
    from synapse.audio_physio.viseme_neural import evaluate_oral_dental_arch_sdf

    # 1. Real anatomical oral/dental arch SDF detects protruding tongue & projects cleanly inside arch
    protruding = [0.95, 0.85, 0.1, 0.0, 0.65, 0.0]
    projected, raw_pen = evaluate_oral_dental_arch_sdf(protruding, jaw_open=0.2)
    assert raw_pen > 0
    _, post_pen = evaluate_oral_dental_arch_sdf(projected, jaw_open=0.2)
    assert post_pen == 0

    # When enforce_oral_sdf=False, SDF-detected penetration MUST fail closed (NEG-240-06, Exit 40)
    def bad_tongue_runner(_req: dict[str, object]) -> dict[str, object]:
        return {
            "is_mock": False,
            "observed_sync_error_ms": 8.0,
            "frames": [
                {
                    "sample_index": 0,
                    "arkit52_weights": [0.1] * 52,
                    "tongue_hyoid_dof": protruding,
                    "jaw_open": 0.2,
                    "bilabial_closure_pressure": 0.0,
                    "lip_gap_mm": 4.0,
                    "tongue_teeth_penetration_verts": 0,
                }
            ],
        }

    with pytest.raises(CircuitBreakerError) as sdf_exc:
        AudioToVisemeNeuralPipeline(runner=bad_tongue_runner).infer_track(
            audio_uri="speech.wav", enforce_oral_sdf=False
        )
    assert sdf_exc.value.exit_code == ExitCode.CIRCUIT_BREAKER

    # 2. Compositional scene pipeline genuinely invokes fulgur.settle_scene when fulgur_py is installed
    called_bodies: list[object] = []

    class _FakeBodySpec:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    class _FakeBodyOut:
        def __init__(self, pos: tuple[float, float, float]) -> None:
            self.position_m = pos

    class _FakeRep:
        def __init__(self, n: int) -> None:
            self.substeps_executed = 12
            self.bodies = [_FakeBodyOut((0.5 * i, 0.15, 0.0)) for i in range(n)]

    fake_fulgur = types.ModuleType("fulgur")
    fake_fulgur.SceneSettleBodySpec = _FakeBodySpec  # type: ignore[attr-defined]

    def _fake_settle(bodies: list[object], **_kwargs: object) -> _FakeRep:
        called_bodies.extend(bodies)
        return _FakeRep(len(bodies))

    fake_fulgur.settle_scene = _fake_settle  # type: ignore[attr-defined]
    real_import = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, package=None: fake_fulgur if name == "fulgur" else real_import(name, package),
    )

    res = reconstruct_compositional_scene(
        image_uris=["study.png"],
        config=CompositionalSceneConfig(scene_id="jolt_study"),
        runner=lambda _req: {
            "is_mock": False,
            "objects": [
                {
                    "object_id": f"p{i}",
                    "position_m": (0.5 * i, 0.40, 0.0),
                    "half_extents_m": (0.15, 0.15, 0.15),
                    "support_surface_y_m": 0.0,
                }
                for i in range(3)
            ],
            "articulated_mechanisms": [],
        },
    )
    assert len(called_bodies) == 3
    assert res.settle_report.settler_backend == "fulgur_py_jolt_world_host"
    assert res.settle_report.substeps_executed == 12

    # 3. Verify serving adapters point to real commercial-clean-room HuggingFace repos (no dummy repos)
    assert AudioToVisemeAdapter.meta.model_repo == "openai/whisper-large-v3-turbo"
    assert FaunaPoseReconAdapter.meta.model_repo == "facebook/dinov2-small"
    assert CompositionalSceneReconAdapter.meta.model_repo == "microsoft/TRELLIS-image-large"
