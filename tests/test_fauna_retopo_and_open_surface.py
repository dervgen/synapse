"""Tests for PLAN-0142 PR-142-13: fauna topology priors, kOpenSurfaceAllowed guard & UniRig prior.

Covers:
- G142-08: All 6 canonical RFC 0101 fauna archetypes resolve valid TopologyGuideSpec payloads
  (both native aether_geo delegation and deterministic metadata fallback).
- NEG-0142-08 / NEG-0100-03: Thin-sheet archetypes (avian_winged, piscean, feather, fin,
  wing_membrane, insect_winged) enforce kOpenSurfaceAllowed and reject forced watertight hole-sealing.
- UnirigAdapter weak fauna_archetype prior forwarding into RigOutputV1 / general_articulated mode
  while keeping the existing humanoid path 100% backward compatible.
- Integration with PLAN-0141 synapse/metrics/{edge_flow,rigging}.py (zero duplication).
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving.adapters import get_adapter, validate_skeleton_tree
from dervgen_serving.postprocess import (
    OpenSurfaceSealingViolationError,
    PostProcessConfig,
    optimize_studio_mesh,
    postprocess_and_export_mesh,
)
from dervgen_serving.schemas import (
    PostProcessRequestV1,
    RigOutputV1,
    ServingRequest,
    decode_ndarray,
    encode_ndarray,
)
from dervgen_serving.server import ServingEngine
from synapse.metrics.edge_flow import evaluate_quad_flow_metrics
from synapse.metrics.rigging import (
    evaluate_skin_weight_metrics,
    evaluate_stress_pose_metrics,
)
from synapse.recon.geometry import (
    CANONICAL_FAUNA_ARCHETYPES as PKG_CANONICAL_FAUNA_ARCHETYPES,
)
from synapse.recon.geometry.topology import (
    CANONICAL_FAUNA_ARCHETYPES,
    canonicalize_fauna_archetype,
    guard_fauna_open_surface_policy,
    resolve_fauna_open_surface_policy,
    resolve_fauna_topology_guide,
)


class _MockAetherGeoWithFauna:
    """In-memory test double matching @aether@0.11.0 aether_geo PR-142-02a API contract."""

    def __init__(self) -> None:
        self.optimize_calls: list[dict[str, Any]] = []
        self.remesh_calls: list[dict[str, Any]] = []
        self.export_calls: list[dict[str, Any]] = []
        self.repair_calls: int = 0
        self.native_policy_calls: list[str] = []
        self.native_guide_calls: list[tuple[str, float, bool, int]] = []

    def fauna_archetype_requires_open_surface(self, archetype: str) -> bool:
        self.native_policy_calls.append(archetype)
        return archetype in {"piscean", "avian_winged"}

    def build_fauna_topology_guide(
        self,
        archetype: str,
        body_length_m: float = 2.0,
        enforce_x_symmetry: bool = True,
        target_quads: int = 20000,
    ) -> dict[str, Any]:
        self.native_guide_calls.append(
            (archetype, float(body_length_m), bool(enforce_x_symmetry), int(target_quads))
        )
        req_open = self.fauna_archetype_requires_open_surface(archetype)
        return {
            "archetype": archetype,
            "requires_open_surface": req_open,
            "enforce_x_symmetry": bool(enforce_x_symmetry),
            "target_quads": int(target_quads),
            "feature_angle_deg": 25.0 if req_open else 40.0,
            "guide_curve_count": 2 if req_open else 1,
            "joint_ring_count": 7 if archetype == "quadruped_gravigrade" else 4,
            "pole_zone_count": 4 if archetype.startswith("quadruped") else 2,
            "joint_ring_labels": (
                [
                    "shoulder_L",
                    "shoulder_R",
                    "hip_L",
                    "hip_R",
                    "neck",
                    "tail_base",
                    "proboscis_trunk",
                ]
                if archetype == "quadruped_gravigrade"
                else ["ring_0", "ring_1"]
            ),
        }

    def optimize_reconstructed_mesh(
        self,
        input_path_or_bytes: str | bytes,
        output_dir: str,
        *,
        preset: str = "game_ready",
        family_hint: str = "generic",
        policy: str = "auto",
        target_faces: int | None = None,
        texture_resolution: int = 2048,
        gutter_px: int = 8,
        export_formats: list[str] | None = None,
        generate_lods: bool = True,
    ) -> dict[str, Any]:
        self.optimize_calls.append(
            {
                "input": input_path_or_bytes,
                "output_dir": output_dir,
                "preset": preset,
                "family_hint": family_hint,
                "policy": policy,
                "target_faces": target_faces,
                "texture_resolution": texture_resolution,
                "gutter_px": gutter_px,
                "export_formats": list(export_formats or ["glb"]),
                "generate_lods": generate_lods,
            }
        )
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        glb = out / "optimized.glb"
        glb.write_bytes(b"glTF-fauna")
        return {
            "schema_version": "1.0",
            "preset": preset,
            "family_hint": family_hint,
            "effective_policy": policy,
            "passed": True,
            "exported_files": {"glb": str(glb)},
            "baked_maps": {},
        }

    def repair_manifold_for_print(
        self, v: Any, f: Any, weld_epsilon_mm: float = 0.01
    ) -> dict[str, Any]:
        self.repair_calls += 1
        return {
            "vertices": v,
            "faces": f,
            "is_manifold": True,
            "is_watertight": True,
            "non_manifold_edges": 0,
        }

    def remesh_quad_dominant(
        self, v: Any, f: Any, target_quads: int = 15000, feature_angle_deg: float = 35.0
    ) -> dict[str, Any]:
        self.remesh_calls.append(
            {"target_quads": target_quads, "feature_angle_deg": feature_angle_deg}
        )
        return {
            "vertices": v,
            "faces": f,
            "quad_ratio": 0.94,
            "total_polygons": len(f),
        }

    def compute_topology_stats(self, v: Any, f: Any) -> dict[str, Any]:
        return {
            "vertex_count": len(v),
            "triangle_count": len(f),
            "non_manifold_edges": 0,
            "is_manifold": True,
            "is_watertight": False,
        }

    def export_mesh_multi_format(
        self, path: str, v: Any, f: Any, require_watertight_stl: bool = False
    ) -> None:
        self.export_calls.append({"path": path, "require_watertight_stl": require_watertight_stl})
        Path(path).write_bytes(b"MESH-OK")


def _sample_tetrahedron() -> tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]], dtype=np.int32)
    return verts, faces


def test_all_six_canonical_archetypes_resolve_valid_topology_guides() -> None:
    """G142-08: All 6 canonical RFC 0101 fauna clades produce complete TopologyGuideSpec payloads."""
    expected_six = (
        "piscean",
        "theropod",
        "quadruped_carnivore",
        "quadruped_gravigrade",
        "avian_winged",
        "arthropod_segmented",
    )
    assert expected_six == CANONICAL_FAUNA_ARCHETYPES
    assert expected_six == PKG_CANONICAL_FAUNA_ARCHETYPES

    for archetype in expected_six:
        guide = resolve_fauna_topology_guide(
            archetype,
            body_length_m=3.5,
            enforce_x_symmetry=True,
            target_quads=24000,
            backend=object(),  # Force deterministic spec fallback
        )
        assert guide["archetype"] == archetype
        assert guide["guide_backend"] == "spec_fallback"
        assert guide["enforce_x_symmetry"] is True
        assert guide["symmetry_tolerance"] == pytest.approx(0.002)
        assert guide["target_quads"] == 24000
        assert isinstance(guide["requires_open_surface"], bool)
        assert isinstance(guide["guide_curves"], list) and len(guide["guide_curves"]) >= 1
        assert isinstance(guide["joint_rings"], list) and len(guide["joint_rings"]) >= 3
        assert isinstance(guide["pole_zones"], list) and len(guide["pole_zones"]) >= 1
        assert guide["guide_curve_count"] == len(guide["guide_curves"])
        assert guide["joint_ring_count"] == len(guide["joint_rings"])
        assert guide["pole_zone_count"] == len(guide["pole_zones"])
        for ring in guide["joint_rings"]:
            assert ring["radial_segments"] % 2 == 0
            assert ring["require_zero_spiral"] is True
        # Ensure JSON serializability for aether_geo guides_json handoff
        encoded = json.dumps(guide)
        assert json.loads(encoded)["archetype"] == archetype

    mammoth = resolve_fauna_topology_guide(
        "quadruped_gravigrade", body_length_m=5.2, backend=object()
    )
    assert "proboscis_trunk" in mammoth["joint_ring_labels"]
    assert mammoth["requires_open_surface"] is False

    rex = resolve_fauna_topology_guide("theropod", body_length_m=12.0, backend=object())
    assert "tail_cantilever" in rex["joint_ring_labels"]
    assert rex["requires_open_surface"] is False


def test_native_aether_geo_delegation_preferred_when_available() -> None:
    """When aether_geo exposes build_fauna_topology_guide / requires_open_surface, delegate directly."""
    mock_geo = _MockAetherGeoWithFauna()
    policy = resolve_fauna_open_surface_policy("feather", backend=mock_geo)
    assert policy["archetype"] == "avian_winged"
    assert policy["requires_open_surface"] is True
    assert policy["policy_backend"] == "aether_geo_cpp20"
    assert mock_geo.native_policy_calls[-1] == "avian_winged"

    guide = resolve_fauna_topology_guide(
        "quadruped_gravigrade_48",
        body_length_m=5.2,
        enforce_x_symmetry=True,
        target_quads=32000,
        backend=mock_geo,
    )
    assert guide["archetype"] == "quadruped_gravigrade"
    assert guide["guide_backend"] == "aether_geo_cpp20"
    assert guide["requires_open_surface"] is False
    assert "proboscis_trunk" in guide["joint_ring_labels"]
    assert len(guide["guide_curves"]) >= 1
    assert len(guide["joint_rings"]) >= 6
    assert mock_geo.native_guide_calls[-1] == ("quadruped_gravigrade", 5.2, True, 32000)


@pytest.mark.parametrize(
    ("raw_archetype", "expected_canonical"),
    [
        ("avian_winged", "avian_winged"),
        ("piscean", "piscean"),
        ("feather", "avian_winged"),
        ("fin", "piscean"),
        ("wing_membrane", "avian_winged"),
        ("insect_winged", "avian_winged"),
        ("avian_winged_44", "avian_winged"),
        ("piscean_24", "piscean"),
    ],
)
def test_neg0142_08_open_surface_guard_enforces_and_rejects_sealing(
    tmp_path: Path,
    raw_archetype: str,
    expected_canonical: str,
) -> None:
    """NEG-0142-08 / NEG-0100-03: thin-sheet fauna archetypes enforce kOpenSurfaceAllowed & reject sealing."""
    mock_geo = _MockAetherGeoWithFauna()
    policy = resolve_fauna_open_surface_policy(raw_archetype, backend=mock_geo)
    assert policy["archetype"] == expected_canonical
    assert policy["requires_open_surface"] is True
    assert policy["open_surface_allowed"] is True
    assert policy["allow_open_surface"] is True
    assert policy["seal_boundary_holes"] is False
    assert policy["topology_policy"] == "open_surface_allowed"
    assert policy["cpp_topology_policy"] == "kOpenSurfaceAllowed"

    # Reject forced watertight policy, preset, repair_for_print, or seal_boundary_holes
    with pytest.raises(
        OpenSurfaceSealingViolationError, match="ERR_OPEN_SURFACE_SEALING_FORBIDDEN"
    ):
        guard_fauna_open_surface_policy(raw_archetype, policy="strict", backend=mock_geo)
    with pytest.raises(OpenSurfaceSealingViolationError, match="NEG-0142-08"):
        guard_fauna_open_surface_policy(raw_archetype, preset="print_watertight", backend=mock_geo)
    with pytest.raises(OpenSurfaceSealingViolationError, match="repair_for_print=True"):
        guard_fauna_open_surface_policy(raw_archetype, repair_for_print=True, backend=mock_geo)
    with pytest.raises(OpenSurfaceSealingViolationError, match="seal_boundary_holes=True"):
        guard_fauna_open_surface_policy(raw_archetype, seal_boundary_holes=True, backend=mock_geo)

    # optimize_studio_mesh overrides recipe default ("strict") to "open_surface_allowed" when policy=None
    res = optimize_studio_mesh(
        tmp_path / "bird.glb",
        tmp_path / f"out_{raw_archetype}",
        model_id="hunyuan3d",
        preset="game_ready",
        fauna_archetype=raw_archetype,
        backend=mock_geo,
    )
    assert res["passed"] is True
    assert res["effective_policy"] == "open_surface_allowed"
    assert res["seal_boundary_holes"] is False
    assert res["fauna_archetype"] == expected_canonical
    assert res["fauna_topology_guide"]["requires_open_surface"] is True
    assert mock_geo.optimize_calls[-1]["policy"] == "open_surface_allowed"

    # optimize_studio_mesh rejects explicit watertight forcing on open-surface fauna
    with pytest.raises(OpenSurfaceSealingViolationError):
        optimize_studio_mesh(
            tmp_path / "bird.glb",
            tmp_path / f"out_bad_{raw_archetype}",
            model_id="trellis2",
            policy="strict",
            fauna_archetype=raw_archetype,
            backend=mock_geo,
        )
    with pytest.raises(OpenSurfaceSealingViolationError):
        optimize_studio_mesh(
            tmp_path / "bird.glb",
            tmp_path / f"out_bad_preset_{raw_archetype}",
            model_id="trellis2",
            preset="print_watertight",
            fauna_archetype=raw_archetype,
            backend=mock_geo,
        )


def test_postprocess_and_export_mesh_open_surface_guard_and_solid_clades(tmp_path: Path) -> None:
    """postprocess_and_export_mesh blocks repair_for_print on feathers/fins and allows it on theropods."""
    verts, faces = _sample_tetrahedron()
    mock_geo = _MockAetherGeoWithFauna()

    # Open-surface avian_winged MUST reject repair_for_print=True
    with pytest.raises(OpenSurfaceSealingViolationError):
        postprocess_and_export_mesh(
            verts,
            faces,
            tmp_path / "bad_wing",
            "wing",
            config=PostProcessConfig(fauna_archetype="avian_winged", repair_for_print=True),
            backend=mock_geo,
        )
    assert mock_geo.repair_calls == 0

    # Open-surface avian_winged succeeds with repair_for_print=False and attaches TopologyGuideSpec
    ok_wing = postprocess_and_export_mesh(
        verts,
        faces,
        tmp_path / "ok_wing",
        "wing",
        config=PostProcessConfig(
            fauna_archetype="avian_winged",
            repair_for_print=False,
            export_formats=("glb", "stl"),
        ),
        backend=mock_geo,
    )
    assert ok_wing["fauna_archetype"] == "avian_winged"
    assert ok_wing["seal_boundary_holes"] is False
    assert ok_wing["fauna_topology_guide"]["feature_angle_deg"] == pytest.approx(25.0)
    assert mock_geo.remesh_calls[-1]["feature_angle_deg"] == pytest.approx(25.0)
    assert all(call["require_watertight_stl"] is False for call in mock_geo.export_calls)

    # Closed-volume theropod allows repair_for_print=True and attaches theropod TopologyGuideSpec
    ok_rex = postprocess_and_export_mesh(
        verts,
        faces,
        tmp_path / "ok_rex",
        "rex",
        config=PostProcessConfig(
            fauna_archetype="theropod",
            repair_for_print=True,
            export_formats=("glb", "stl"),
        ),
        backend=mock_geo,
    )
    assert ok_rex["fauna_archetype"] == "theropod"
    assert ok_rex["seal_boundary_holes"] is True
    assert mock_geo.repair_calls == 1
    assert mock_geo.remesh_calls[-1]["feature_angle_deg"] == pytest.approx(40.0)


def test_unirig_adapter_forwards_fauna_prior_without_breaking_humanoid(tmp_path: Path) -> None:
    """UnirigAdapter emits fauna_archetype weak prior + general_articulated mode; humanoid unchanged."""
    rng = np.random.default_rng(142)
    verts = rng.uniform([-0.5, 0.0, -0.8], [0.5, 1.4, 0.8], size=(24, 3)).astype(np.float32)

    adp = get_adapter("unirig", cas_dir=tmp_path, allow_mock=True)

    # Existing humanoid path remains 100% backward compatible when fauna_archetype is None
    human_out = adp.infer({"vertices": encode_ndarray(verts)}, {"num_joints": 17})
    human_parsed = RigOutputV1.model_validate(human_out)
    assert human_parsed.skeleton_kind == "humanoid"
    assert human_parsed.rig_mode == "humanoid_4pose"
    assert human_parsed.fauna_archetype is None
    assert human_parsed.archetype_hint is None
    assert human_parsed.fauna_prior is None
    assert "Hips" in human_parsed.joint_names

    # All 6 fauna archetypes route to general_articulated weak prior
    for archetype in CANONICAL_FAUNA_ARCHETYPES:
        out = adp.infer(
            {"vertices": encode_ndarray(verts)},
            {"fauna_archetype": archetype, "num_joints": 18},
        )
        parsed = RigOutputV1.model_validate(out)
        assert parsed.skeleton_kind == "general"
        assert parsed.rig_mode == "general_articulated"
        assert parsed.fauna_archetype == archetype
        assert parsed.archetype_hint == archetype
        assert parsed.fauna_prior is not None
        assert parsed.fauna_prior["archetype"] == archetype
        assert parsed.fauna_prior["rig_mode"] == "general_articulated"
        assert len(parsed.fauna_prior["joint_ring_labels"]) >= 3
        validate_skeleton_tree(parsed.bone_parents)

    # Top-level ServingRequest.fauna_archetype flows through ServingEngine.infer
    req = ServingRequest(
        service="unirig",
        inputs={"vertices": encode_ndarray(verts)},
        params={"num_joints": 14},
        fauna_archetype="quadruped_gravigrade_48",
    )
    assert req.fauna_archetype == "quadruped_gravigrade_48"
    engine = ServingEngine(cas_dir=tmp_path, allow_mock=True)
    try:
        code, resp = engine.infer("unirig", req.model_dump())
        assert code == 200
        parsed_srv = RigOutputV1.model_validate(resp["outputs"])
        assert parsed_srv.fauna_archetype == "quadruped_gravigrade"
        assert parsed_srv.rig_mode == "general_articulated"
        assert parsed_srv.skeleton_kind == "general"
    finally:
        engine.close()

    # Unknown fauna archetype fails closed
    with pytest.raises(ValueError, match="Unknown fauna_archetype"):
        canonicalize_fauna_archetype("mythical_chimera")

    # PostProcessRequestV1 defaults backward-compatibly with fauna_archetype=None
    pp_default = PostProcessRequestV1()
    assert pp_default.fauna_archetype is None
    pp_fauna = PostProcessRequestV1(fauna_archetype="piscean", policy="open_surface_allowed")
    assert pp_fauna.fauna_archetype == "piscean"


def test_integration_with_plan0141_edge_flow_and_rigging_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reuse PLAN-0141 synapse/metrics/{edge_flow,rigging}.py with fauna guides & RigOutputV1."""
    guide = resolve_fauna_topology_guide(
        "quadruped_gravigrade", body_length_m=5.0, backend=object()
    )
    guides_json = json.dumps(guide)

    # Build a synthetic UnirigAdapter fauna rig output
    verts = np.array(
        [
            [-0.2, 0.0, -0.5],
            [0.2, 0.0, -0.5],
            [0.0, 0.6, 0.0],
            [0.0, 0.2, 0.6],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]], dtype=np.int32)
    adp = get_adapter("unirig", cas_dir=tmp_path, allow_mock=True)
    rig_out = adp.infer(
        {"vertices": encode_ndarray(verts)},
        {"fauna_archetype": "quadruped_gravigrade", "num_joints": 10},
    )
    parsed = RigOutputV1.model_validate(rig_out)
    assert parsed.rig_mode == "general_articulated"

    jp = decode_ndarray(parsed.joint_positions, dtype=np.float32)
    bi = decode_ndarray(parsed.bone_indices, dtype=np.int32)
    bw = decode_ndarray(parsed.bone_weights, dtype=np.float32)
    skeleton_payload = [
        {
            "name": name,
            "parent_index": int(parent),
            "position": [float(jp[idx, 0]), float(jp[idx, 1]), float(jp[idx, 2])],
        }
        for idx, (name, parent) in enumerate(
            zip(parsed.joint_names, parsed.bone_parents, strict=True)
        )
    ]

    # Inject a lightweight aether_geo module verifying exact PLAN-0141 call signatures
    recorded: dict[str, Any] = {}
    fake_mod = types.ModuleType("aether_geo")

    def _analyze_edge_flow(mesh_arg: Any, passed_guides_json: str) -> dict[str, Any]:
        recorded["guides_parsed"] = json.loads(passed_guides_json)
        return {
            "total_faces": 1200,
            "quad_faces": 1140,
            "quad_ratio": 0.95,
            "flow_alignment_score": 0.91,
            "x_symmetry_score": 0.98,
            "valence3_poles": 8,
            "valence5_plus_poles": 8,
            "poles_in_avoidance_zones": 0,
            "spiral_ring_count": 0,
            "violation_codes": [],
        }

    def _evaluate_skin_weights(
        v: Any, f: Any, b_idx: Any, b_w: Any, **kwargs: Any
    ) -> dict[str, Any]:
        recorded["skin_shape"] = (np.asarray(b_idx).shape, np.asarray(b_w).shape)
        return {
            "passed": True,
            "invalid_weight_vertex_count": 0,
            "weight_l1": None,
        }

    def _evaluate_rig_stress_deformation(
        v: Any, f: Any, b_idx: Any, b_w: Any, skel: Any, **kwargs: Any
    ) -> dict[str, Any]:
        recorded["stress_mode"] = kwargs.get("mode")
        recorded["stress_joint_count"] = len(skel)
        return {
            "passed": True,
            "jacobian_flip_count": 0,
            "failure_codes": [],
        }

    fake_mod.analyze_edge_flow = _analyze_edge_flow  # type: ignore[attr-defined]
    fake_mod.evaluate_skin_weights = _evaluate_skin_weights  # type: ignore[attr-defined]
    fake_mod.evaluate_rig_stress_deformation = _evaluate_rig_stress_deformation  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "aether_geo", fake_mod)

    edge_rep = evaluate_quad_flow_metrics(b"FMESH-MOCK", None, guides_json=guides_json)
    assert edge_rep["passed"] is True
    assert edge_rep["quad_ratio"] >= 0.92
    assert recorded["guides_parsed"]["archetype"] == "quadruped_gravigrade"
    assert "proboscis_trunk" in recorded["guides_parsed"]["joint_ring_labels"]

    skin_rep = evaluate_skin_weight_metrics(verts, faces, bi, bw)
    assert skin_rep["passed"] is True
    assert recorded["skin_shape"] == ((4, 4), (4, 4))

    stress_rep = evaluate_stress_pose_metrics(
        verts,
        faces,
        bi,
        bw,
        skeleton_payload,
        mode=str(parsed.rig_mode),
        custom_poses=[
            {
                "name": "root_yaw_30",
                "rotations": [{"joint_name": "Root", "axis": [0.0, 1.0, 0.0], "angle_deg": 30.0}],
            }
        ],
    )
    assert stress_rep["passed"] is True
    assert recorded["stress_mode"] == "general_articulated"
    assert recorded["stress_joint_count"] == 10
