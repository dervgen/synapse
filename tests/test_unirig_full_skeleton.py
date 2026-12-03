"""Tests for PLAN-0141 PR-141-04b: UniRig full skeleton + skinning RigOutputV1 & NEG-141-02."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from dervgen_serving.adapters import (
    ServiceWeightsUnavailableError,
    UnirigAdapter,
    get_adapter,
    validate_skeleton_tree,
)
from dervgen_serving.schemas import (
    STUDIO_MODEL_PROFILES,
    RigOutputV1,
    decode_ndarray,
    encode_ndarray,
)
from dervgen_serving.server import ServingEngine


def test_unirig_vram_reconciled_with_studio_profile() -> None:
    """UnirigAdapter.meta.min_vram_gb must reconcile with STUDIO_MODEL_PROFILES['unirig'] (9.8 -> 10)."""
    profile_vram = STUDIO_MODEL_PROFILES["unirig"].min_vram_gb
    assert UnirigAdapter.meta.min_vram_gb == int(math.ceil(profile_vram))
    assert UnirigAdapter.meta.min_vram_gb == 10


def test_unirig_fail_closed_when_allow_mock_false(tmp_path: Path) -> None:
    """Missing weights with allow_mock=False returns HTTP 503 and forbids _infer_synthetic."""
    adp = get_adapter("unirig", cas_dir=tmp_path, allow_mock=False)
    with pytest.raises(ServiceWeightsUnavailableError):
        adp._infer_synthetic({}, {})

    engine = ServingEngine(cas_dir=tmp_path, allow_mock=False)
    try:
        code, resp = engine.infer("unirig", {"service": "unirig", "inputs": {}})
        assert code == 503
        assert resp["error_code"] == "ERR_MODEL_WEIGHTS_INVALID"
    finally:
        engine.close()


def test_neg141_02_validate_skeleton_tree_rejects_cycles_multiroot_oob() -> None:
    """NEG-141-02: skeleton tree validator must reject multi-root, cycles, self-parent, and OOB."""
    # Valid 4-bone single-root tree passes
    validate_skeleton_tree([-1, 0, 1, 1])

    # Empty skeleton rejected
    with pytest.raises(ValueError, match="ERR_INVALID_SKELETON_TREE"):
        validate_skeleton_tree([])

    # Multi-root rejected
    with pytest.raises(ValueError, match="ERR_INVALID_SKELETON_TREE"):
        validate_skeleton_tree([-1, 0, -1, 2])

    # Cycle rejected (no root)
    with pytest.raises(ValueError, match="ERR_INVALID_SKELETON_TREE"):
        validate_skeleton_tree([1, 0])

    # Disconnected cycle alongside root rejected
    with pytest.raises(ValueError, match="ERR_INVALID_SKELETON_TREE"):
        validate_skeleton_tree([-1, 0, 3, 2])

    # Out-of-range parent rejected
    with pytest.raises(ValueError, match="ERR_INVALID_SKELETON_TREE"):
        validate_skeleton_tree([-1, 99])


def test_unirig_emits_full_rig_output_v1_humanoid_and_general(tmp_path: Path) -> None:
    """UniRig emits full RigOutputV1 (names, parents, positions, IBMs, indices, weights) for E2 & E3."""
    rng = np.random.default_rng(42)
    verts = rng.uniform([-0.4, 0.0, -0.2], [0.4, 1.75, 0.2], size=(32, 3)).astype(np.float32)

    adp = get_adapter("unirig", cas_dir=tmp_path, allow_mock=True)
    for kind, nj in (("humanoid", 17), ("humanoid", 65), ("general", 12)):
        out = adp.infer(
            {"vertices": encode_ndarray(verts)},
            {"skeleton_kind": kind, "num_joints": nj},
        )
        parsed = RigOutputV1.model_validate(out)
        assert parsed.skeleton_kind == kind
        assert parsed.num_joints == nj
        assert len(parsed.joint_names) == nj
        assert len(parsed.bone_parents) == nj
        validate_skeleton_tree(parsed.bone_parents)

        jp = decode_ndarray(parsed.joint_positions)
        ibms = decode_ndarray(parsed.inverse_bind_matrices)
        bi = decode_ndarray(parsed.bone_indices)
        bw = decode_ndarray(parsed.bone_weights)
        assert jp.shape == (nj, 3)
        assert ibms.shape == (nj, 16)
        assert bi.shape == (32, 4)
        assert bw.shape == (32, 4)
        assert np.all(np.isfinite(jp))
        assert np.all(np.isfinite(ibms))
        assert np.allclose(bw.sum(axis=1), 1.0, atol=1e-4)
        if kind == "humanoid":
            assert "Hips" in parsed.joint_names
            assert "LeftUpperArm" in parsed.joint_names
            assert "RightFoot" in parsed.joint_names


def test_unirig_exports_skinned_glb_when_aether_geo_available(tmp_path: Path) -> None:
    """When compiled aether_geo is present, UniRig exports a valid skinned GLB (require_skinning=True)."""
    if importlib.util.find_spec("aether_geo") is None:
        pytest.skip("aether_geo extension not installed in this venv")

    verts = np.array(
        [
            [-0.2, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.0, 1.7, 0.0],
            [0.0, 0.85, 0.25],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]], dtype=np.int32)
    glb_path = tmp_path / "unirig_skinned.glb"

    adp = get_adapter("unirig", cas_dir=tmp_path, allow_mock=True)
    out = adp.infer(
        {"vertices": encode_ndarray(verts), "faces": encode_ndarray(faces)},
        {"skeleton_kind": "humanoid", "num_joints": 17, "export_glb_path": str(glb_path)},
    )
    assert out["exported_glb_path"] == str(glb_path.resolve())
    assert glb_path.is_file()
    raw = glb_path.read_bytes()
    assert raw[:4] == b"glTF"
    assert b'"skins"' in raw
    assert b'"JOINTS_0"' in raw
    assert b'"WEIGHTS_0"' in raw
