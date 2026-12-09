"""Tests for RFC 0094 PR-131-04: flow_ingest, 65-bone/ARKit52 GLB, interaction_solver, tactile_solver."""

from __future__ import annotations

import ast
import json
import struct
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.adapters.base import VideoGenerationConfig
from synapse.adapters.cloud import (
    CommercialPolicyRefusalError,
    GeminiOmniAdapter,
    GoogleGenAITransport,
    MockCloudTransport,
    VeoAdapter,
)
from synapse.errors import ContentPolicyViolationError, ExitCode
from synapse.fgpp.frame import CameraParams, FGPPFrame, FGPPSequence
from synapse.recon.composable_human import (
    ARKIT52_BLENDSHAPE_NAMES,
    HUMANOID_SKELETON_SPEC,
    _attach_glb_morph_targets,
    build_arkit52_morph_targets,
    build_default_humanoid_skeleton,
    compute_rigid_humanoid_skinning,
    inspect_glb_summary,
)
from synapse.recon.flow_ingest import (
    assign_dual_tone_actor_reid,
    classify_content_policy,
    detect_shot_cuts,
    ingest_performance_video,
)
from synapse.recon.interaction_solver import solve_multi_actor_interaction
from synapse.recon.tactile_solver import solve_tactile_contact_sequence


def test_65_bone_skeleton_and_normalized_skinning_weights() -> None:
    """G131-03: HUMANOID_SKELETON_SPEC has 65 valid hierarchical bones and normalized LBS weights."""
    assert len(HUMANOID_SKELETON_SPEC) == 65
    joints = build_default_humanoid_skeleton()
    assert len(joints) == 65
    for idx, joint in enumerate(joints):
        parent = int(joint["parent_index"])
        assert parent < idx, f"Topological hierarchy violation at {idx}: parent={parent}"

    rng = np.random.default_rng(7)
    verts = rng.uniform([-0.4, 0.0, -0.2], [0.4, 1.75, 0.2], size=(120, 3)).astype(np.float64)
    b_idx, b_wt = compute_rigid_humanoid_skinning(verts, num_joints=65)
    assert b_idx.shape == (120, 4)
    assert b_wt.shape == (120, 4)
    assert int(np.max(b_idx)) < 65 and int(np.min(b_idx)) >= 0
    assert np.allclose(np.sum(b_wt, axis=1), 1.0, atol=1e-4)

    assert len(ARKIT52_BLENDSHAPE_NAMES) == 52
    deltas = build_arkit52_morph_targets(verts)
    assert deltas.shape == (52, 120, 3)
    assert deltas.dtype == np.float32
    assert bool(np.all(np.isfinite(deltas)))


def test_attach_glb_morph_targets_updates_binary_gltf_container(tmp_path: Path) -> None:
    """G131-03: Attaching 52 ARKit morph targets produces valid GLB parseable by inspect_glb_summary."""
    nv = 8
    pos = np.zeros((nv, 3), dtype=np.float32)
    pos[:, 1] = np.linspace(0.0, 1.7, nv, dtype=np.float32)
    doc = {
        "asset": {
            "version": "2.0",
            "extras": {"wearable_manifest": {"schema_version": 1, "parts": []}},
        },
        "buffers": [{"byteLength": nv * 12}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": nv * 12, "target": 34962}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": nv,
                "type": "VEC3",
                "min": [0.0, 0.0, 0.0],
                "max": [0.0, 1.7, 0.0],
            }
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "skins": [{"joints": [0]}],
        "animations": [{"channels": [], "samplers": []}],
    }
    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "
    bin_bytes = pos.tobytes()
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    glb_path = tmp_path / "base.glb"
    glb_path.write_bytes(
        struct.pack("<III", 0x46546C67, 2, total_len)
        + struct.pack("<II", len(json_bytes), 0x4E4F534A)
        + json_bytes
        + struct.pack("<II", len(bin_bytes), 0x004E4942)
        + bin_bytes
    )

    deltas = build_arkit52_morph_targets(pos)
    _attach_glb_morph_targets(glb_path, deltas, ARKIT52_BLENDSHAPE_NAMES)
    summary = inspect_glb_summary(glb_path)
    assert summary["morph_target_count"] == 52
    assert len(summary["morph_target_names"]) == 52
    assert summary["morph_target_names"][0] == "browDownLeft"


def test_flow_ingest_three_state_policy_shot_cuts_and_reid() -> None:
    """PR-131-04 / NEG-131-03: Explicit adult -> Exit 10; commercial refusal -> Wan+VACE fallback."""
    assert classify_content_policy("Dramatic tender cheek touch in warm candlelight") == "allowed"
    assert (
        classify_content_policy("Shoulder strap slip by bedside", commercial_refused=True)
        == "fallback_wan_vace"
    )
    assert (
        classify_content_policy("Explicit adult porn scene", commercial_refused=False) == "blocked"
    )

    with pytest.raises(ContentPolicyViolationError) as exc_info:
        ingest_performance_video("explicit adult pornographic scene")
    assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR
    assert int(exc_info.value.exit_code) == 10

    refused_res = ingest_performance_video(
        "Dramatic cheek caress on sofa",
        commercial_refused=True,
    )
    assert refused_res.policy_state == "fallback_wan_vace"
    assert refused_res.fallback_route == "wan_vace"
    assert refused_res.frames.ndim == 4 and refused_res.frames.shape[0] > 0

    # Shot cut detection & dual-tone Re-ID
    frames = np.zeros((6, 32, 32, 3), dtype=np.uint8)
    frames[:3, :, :12, :] = np.array([220, 130, 80], dtype=np.uint8)
    frames[:3, :, 20:, :] = np.array([90, 150, 225], dtype=np.uint8)
    frames[3:, :, :, :] = np.array([240, 240, 240], dtype=np.uint8)
    cuts = detect_shot_cuts(frames, threshold=0.25)
    assert 3 in cuts
    reid = assign_dual_tone_actor_reid(frames[:3])
    assert reid["actor_a"][0][0] < reid["actor_b"][0][0]


def test_google_genai_transport_and_gemini_omni_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify GoogleGenAITransport lazy import, safety refusal mapping, and GeminiOmniAdapter."""
    fake_safety_called = False

    class _FakeModels:
        def generate_videos(self, *, model: str, prompt: str, **_kwargs: Any) -> Any:
            nonlocal fake_safety_called
            fake_safety_called = True
            raise RuntimeError("RAI safety policy blocked request")

    fake_client_cls = lambda api_key: types.SimpleNamespace(models=_FakeModels())  # noqa: E731
    fake_genai = types.SimpleNamespace(Client=fake_client_cls)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)

    cam = CameraParams(fx=64.0, fy=64.0, cx=16.0, cy=16.0, width=32, height=32)
    seq = FGPPSequence(
        frames=[
            FGPPFrame(
                camera=cam,
                depth=np.full((32, 32), 2.0, dtype=np.float32),
                world_normal=np.zeros((32, 32, 3), dtype=np.float16),
                direct_radiance=np.full((32, 32, 3), 0.4, dtype=np.float16),
                frame_index=i,
            )
            for i in range(3)
        ],
        fps=24.0,
        scene_id="omni_test",
    )
    cfg = VideoGenerationConfig(seed=1, fps=24.0, width=32, height=32, num_frames=3)

    # Mock transport smoke
    omni = GeminiOmniAdapter(transport=MockCloudTransport())
    res = omni.generate(omni.prepare_conditions(seq, cfg), cfg)
    assert res.frames_srgb_u8.shape == (3, 32, 32, 3)

    # Real GoogleGenAITransport safety refusal mapping -> CommercialPolicyRefusalError
    veo_genai = VeoAdapter(transport=GoogleGenAITransport(api_key="test-key"))
    with pytest.raises(CommercialPolicyRefusalError):
        veo_genai.generate(veo_genai.prepare_conditions(seq, cfg), cfg)
    assert fake_safety_called is True


def test_interaction_solver_and_tactile_solver_contracts() -> None:
    """G131-03: interaction_solver drives overlap < 0.5%; tactile_solver classifies continuous phases."""
    rng = np.random.default_rng(11)
    actor_a = rng.uniform([-0.15, 0.0, -0.15], [0.15, 1.7, 0.15], size=(64, 3)).astype(np.float32)
    actor_b = actor_a + np.array([0.002, 0.0, 0.0], dtype=np.float32)
    res = solve_multi_actor_interaction(
        actor_a, actor_b, max_iters=32, clearance_m=0.012, device="cpu"
    )
    assert res.final_interpenetration_ratio < 0.005
    assert len(res.contact_pairs) > 0

    surf_pts = np.array([[0.0, 1.5, 0.08], [0.05, 1.5, 0.08], [0.1, 1.5, 0.08]], dtype=np.float32)
    surf_nrm = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (3, 1))
    hands = np.array(
        [
            [0.0, 1.5, 0.095],  # HoverApproach
            [0.02, 1.5, 0.079],  # LightStroke
            [0.06, 1.5, 0.0765],  # KneadCycle
            [0.06, 1.5, 0.0765],  # SustainedPress
            [0.06, 1.5, 0.092],  # ViscoelasticRelease
        ],
        dtype=np.float32,
    )
    tactile = solve_tactile_contact_sequence(hands, surf_pts, surf_nrm, fps=30.0, zone_hint="cheek")
    assert tactile.phases[0] == "HoverApproach"
    assert tactile.phases[-1] == "ViscoelasticRelease"
    assert float(np.max(tactile.indentation_mm)) > 1.0


def test_composable_human_ast_zero_mesh_loops_preserved() -> None:
    """G125-13 regression guard: ensure 65-bone + ARKit52 upgrade keeps zero Python vertex loops."""
    repo_root = Path(__file__).resolve().parent.parent
    src_path = repo_root / "python" / "synapse" / "recon" / "composable_human.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    banned_targets = {"verts", "vertices", "faces", "tris", "bone_indices", "bone_weights"}
    for node in ast.walk(tree):
        if isinstance(node, ast.For):
            iter_dump = ast.dump(node.iter)
            for name in banned_targets:
                assert name not in iter_dump, (
                    f"Disallowed mesh loop over {name} at line {node.lineno}"
                )
