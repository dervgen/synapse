# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Boundary and fail-closed unit tests for python/synapse/inspect/ (PLAN-0226 PR-226-07).

Covers:
  - geometry_gate.py: invalid backend rejection, native backend fail-closed without aether_geo,
    degenerate zero-area / high-aspect sliver detection, non-manifold 3-face fin detection,
    open-mesh watertight rejection, and floating island face detection.
  - auto_fix.py: missing mesh AssetNotFoundError (Exit 20), invalid .npz schema
    ContractValidationError (Exit 10), degenerate/NaN/OOB/duplicate face culling,
    corrupted OBJ remediation to 0 non-manifold/degenerate faces, strict mode fail-closed
    when native remesh or inpaint backend is unavailable.
  - model_evaluator.py: unknown gate profile ContractValidationError (Exit 10), fail-closed
    gate evaluation on missing required metrics (reference/UV/topology) and NaN/Inf values,
    profile-specific watertight enforcement (TRACK_A_ASSET vs TRACK_B_VIDEO), and
    evaluate_single_model fail-closed on bad profile or unreadable mesh path.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from synapse.errors import (
    AssetNotFoundError,
    BackendUnavailableError,
    ContractValidationError,
    ExitCode,
)
from synapse.inspect import auto_fix, geometry_gate
from synapse.inspect.auto_fix import (
    _cull_degenerate_and_duplicate_faces,
    default_mesh_auto_fix,
)
from synapse.inspect.geometry_gate import validate_mesh_geometry
from synapse.inspect.model_evaluator import (
    evaluate_profile_gates,
    evaluate_single_model,
    normalize_eval_profile,
)

from tests._helpers import make_unit_cube_mesh

# ---------------------------------------------------------------------------
# geometry_gate.py: invalid/degenerate mesh & backend fail-closed boundaries
# ---------------------------------------------------------------------------


def test_geometry_gate_rejects_invalid_backend_and_missing_native(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown backend raises ValueError; native backend fails closed with Exit 30 if missing."""
    verts, faces = make_unit_cube_mesh()
    with pytest.raises(ValueError, match="Invalid backend"):
        validate_mesh_geometry(verts, faces, backend="gpu_fake")  # type: ignore[arg-type]

    def _missing_native() -> object:
        raise BackendUnavailableError("aether_geo extension not built")

    monkeypatch.setattr(geometry_gate, "require_aether_geo", _missing_native)
    with pytest.raises(BackendUnavailableError) as exc_info:
        validate_mesh_geometry(verts, faces, backend="native")
    assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE


def test_geometry_gate_rejects_degenerate_zero_area_and_sliver_triangles() -> None:
    """Collinear zero-area and needle-sliver triangles fail geometry gate with explicit reasons."""
    # Collinear zero-area triangle
    v_collinear = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    f_one = np.array([[0, 1, 2]], dtype=np.int64)
    res_zero = validate_mesh_geometry(v_collinear, f_one, backend="python")
    assert res_zero.passed is False
    assert res_zero.degenerate_face_indices == [0]
    assert any("degenerate" in r.lower() for r in res_zero.failure_reasons)

    # Needle sliver with aspect ratio >> 100
    v_sliver = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 1e-4, 0.0]], dtype=np.float64)
    res_sliver = validate_mesh_geometry(
        v_sliver, f_one, max_aspect_ratio=100.0, min_area=1e-12, backend="python"
    )
    assert res_sliver.passed is False
    assert res_sliver.degenerate_face_indices == [0]


def test_geometry_gate_rejects_non_manifold_fin_and_open_mesh_when_watertight_required() -> None:
    """3 triangles sharing one edge fail manifold check; open single triangle fails watertight."""
    # Non-manifold fin: edge (0, 1) shared by 3 triangles
    v_fin = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, -1.0, 0.0],
            [0.5, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    f_fin = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]], dtype=np.int64)
    res_fin = validate_mesh_geometry(v_fin, f_fin, backend="python")
    assert res_fin.is_manifold is False
    assert res_fin.passed is False
    assert any("2-manifold" in r for r in res_fin.failure_reasons)

    # Open single triangle: manifold but not watertight
    v_open = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    f_open = np.array([[0, 1, 2]], dtype=np.int64)
    res_open_wt = validate_mesh_geometry(v_open, f_open, require_watertight=True, backend="python")
    assert res_open_wt.is_manifold is True
    assert res_open_wt.is_watertight is False
    assert res_open_wt.passed is False
    assert any("watertight" in r.lower() for r in res_open_wt.failure_reasons)


def test_geometry_gate_detects_floating_island_component() -> None:
    """A disconnected 1-triangle island beside a 12-face cube fails with floating island indices."""
    cube_v, cube_f = make_unit_cube_mesh()
    island_v = np.array([[5.0, 5.0, 5.0], [6.0, 5.0, 5.0], [5.0, 6.0, 5.0]], dtype=np.float32)
    verts = np.vstack([cube_v, island_v])
    island_f = np.array([[8, 9, 10]], dtype=np.int32)
    faces = np.vstack([cube_f, island_f])

    res = validate_mesh_geometry(verts, faces, min_face_ratio=0.10, backend="python")
    assert res.num_connected_components == 2
    assert res.floating_island_face_indices == [12]
    assert res.passed is False
    assert any("floating islands" in r for r in res.failure_reasons)


# ---------------------------------------------------------------------------
# auto_fix.py: invalid input, degenerate culling & strict fail-closed
# ---------------------------------------------------------------------------


def test_auto_fix_rejects_missing_mesh_and_malformed_npz_schema(tmp_path: Path) -> None:
    """Missing mesh fails with Exit 20; .npz missing vertices/faces fails with Exit 10."""
    with pytest.raises(AssetNotFoundError) as missing_exc:
        default_mesh_auto_fix(tmp_path / "does_not_exist.obj", {}, tmp_path / "out")
    assert missing_exc.value.exit_code == ExitCode.RESOURCE_MISSING

    bad_npz = tmp_path / "bad_mesh.npz"
    np.savez(bad_npz, only_points=np.zeros((4, 3), dtype=np.float32))
    with pytest.raises(ContractValidationError) as npz_exc:
        default_mesh_auto_fix(bad_npz, {}, tmp_path / "out")
    assert npz_exc.value.exit_code == ExitCode.CONTRACT_ERROR


def test_auto_fix_culls_oob_nan_duplicate_and_degenerate_faces() -> None:
    """_cull_degenerate_and_duplicate_faces drops OOB, negative, NaN, zero-area, and dup tris."""
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],  # collinear with 0,1
            [float("nan"), 0.0, 0.0],  # NaN vertex
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],  # valid
            [2, 1, 0],  # duplicate canonical vertex set
            [0, 1, 3],  # zero-area collinear
            [0, 0, 1],  # repeated vertex index
            [-1, 0, 1],  # negative OOB index
            [0, 1, 99],  # positive OOB index
            [0, 1, 4],  # NaN vertex
        ],
        dtype=np.int64,
    )
    kept = _cull_degenerate_and_duplicate_faces(verts, faces)
    assert kept.shape == (1, 3)
    assert kept[0].tolist() == [0, 1, 2]

    # All-invalid faces return empty (0, 3)
    all_bad = _cull_degenerate_and_duplicate_faces(verts, faces[2:])
    assert all_bad.shape == (0, 3)


def test_auto_fix_remediates_corrupt_obj_and_strict_mode_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Corrupt OBJ with degenerate + non-manifold fin is remediated; strict mode fails closed."""
    cube_v, cube_f = make_unit_cube_mesh()
    obj_lines = [f"v {v[0]} {v[1]} {v[2]}" for v in cube_v]
    # Add extra fin vertex and collinear vertex
    obj_lines.append("v 0.0 0.0 2.0")  # idx 8 (1-based 9)
    for tri in cube_f:
        obj_lines.append(f"f {tri[0] + 1} {tri[1] + 1} {tri[2] + 1}")
    # Degenerate zero-area triangle + non-manifold fin attached to cube edge (1, 2)
    obj_lines.append("f 1 1 2")
    obj_lines.append("f 1 2 9")
    corrupt_obj = tmp_path / "corrupt_cube.obj"
    corrupt_obj.write_text("\n".join(obj_lines) + "\n", encoding="utf-8")

    monkeypatch.setattr(auto_fix, "get_aether_geo", lambda: None)
    res = default_mesh_auto_fix(
        corrupt_obj,
        {"defect_id": "d-1", "category": "topology"},
        tmp_path / "remediated",
        action="auto_remesh",
        backend="python",
        strict=False,
    )
    assert res["after_non_manifold"] == 0
    assert res["after_degenerate"] == 0
    assert Path(res["remediated_mesh_path"]).is_file()

    # strict=True auto_remesh fails closed when aether_geo is unavailable
    with pytest.raises(BackendUnavailableError) as remesh_exc:
        default_mesh_auto_fix(
            corrupt_obj,
            {"defect_id": "d-2"},
            tmp_path / "strict_remesh",
            action="auto_remesh",
            backend="python",
            strict=True,
        )
    assert remesh_exc.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    # strict=True auto_inpaint_texture without backend fails closed
    with pytest.raises(BackendUnavailableError) as inpaint_exc:
        default_mesh_auto_fix(
            corrupt_obj,
            {"defect_id": "d-3"},
            tmp_path / "strict_inpaint",
            action="auto_inpaint_texture",
            backend="python",
            strict=True,
            inpaint_backend=None,
        )
    assert inpaint_exc.value.exit_code == ExitCode.BACKEND_UNAVAILABLE


# ---------------------------------------------------------------------------
# model_evaluator.py: profile schema & fail-closed gate boundaries
# ---------------------------------------------------------------------------


def test_model_evaluator_rejects_unknown_profile_and_normalizes_valid() -> None:
    """normalize_eval_profile raises ContractValidationError (Exit 10) on invalid profiles."""
    assert normalize_eval_profile("track_a_asset") == "TRACK_A_ASSET"
    assert normalize_eval_profile("  TRACK_B_VIDEO ") == "TRACK_B_VIDEO"

    with pytest.raises(ContractValidationError) as exc_info:
        normalize_eval_profile("NON_EXISTENT_PROFILE_V99")
    assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR


def test_model_evaluator_gates_fail_closed_on_missing_and_non_finite_metrics() -> None:
    """Missing required metrics (reference, UV, topology) and NaN/Inf values never pass gates."""
    # Missing all required metrics under TRACK_A_ASSET with require_reference=True & require_uv=True
    res_empty = evaluate_profile_gates(
        {},
        "TRACK_A_ASSET",
        require_reference=True,
        require_uv=True,
    )
    assert res_empty["is_manifold"] is False
    assert res_empty["is_watertight"] is False
    assert res_empty["chamfer_mm"] is False
    assert res_empty["reference_required_not_evaluated"] is False
    assert res_empty["uv_required_not_evaluated"] is False

    # NaN / +Inf / -Inf metrics must fail closed (False)
    res_nonfinite = evaluate_profile_gates(
        {
            "is_manifold": float("nan"),
            "is_watertight": float("inf"),
            "chamfer_mm": float("-inf"),
            "num_degenerate_faces": float("nan"),
            "self_intersecting_pairs": 0.0,
        },
        "TRACK_A_ASSET",
        require_reference=True,
    )
    assert res_nonfinite["is_manifold"] is False
    assert res_nonfinite["is_watertight"] is False
    assert res_nonfinite["chamfer_mm"] is False
    assert res_nonfinite["num_degenerate_faces"] is False

    # TRACK_B_VIDEO does not require is_watertight when reference is optional, unlike TRACK_A_ASSET
    res_video = evaluate_profile_gates(
        {"is_manifold": 1.0},
        "TRACK_B_VIDEO",
        require_reference=False,
    )
    assert res_video["is_manifold"] is True
    assert "is_watertight" not in res_video


def test_evaluate_single_model_fails_closed_on_invalid_profile_and_unreadable_mesh(
    tmp_path: Path,
) -> None:
    """evaluate_single_model rejects invalid profile (Exit 10) and returns fail-closed result on missing mesh."""
    missing_glb = tmp_path / "missing_asset.glb"
    with pytest.raises(ContractValidationError):
        evaluate_single_model(missing_glb, "BOGUS_PROFILE", geometry_backend="python")

    res = evaluate_single_model(
        missing_glb,
        "TRACK_A_ASSET",
        geometry_backend="python",
        require_reference=False,
    )
    assert res.overall_passed is False
    assert res.gate_results == {"load_mesh": False}
    assert res.topology.is_manifold is False
    assert res.error is not None and len(res.error) > 0
