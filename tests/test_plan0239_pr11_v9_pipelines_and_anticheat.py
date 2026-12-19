# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PLAN-0239 Wave W4 (PR-239-11) verification & negative mutation gate suite (G239-11 / NEG-239-11).

Covers:
1. 7 -> 4 canonical hybrid 3D asset pipelines (`synapse v9.0.0`) & `Topic 04` AST isolation.
2. `judge_solver_hybrid` Best-of-N monotonic gain & real-PBR provenance enforcement.
3. Real `trellis2_worker` (rejects v1-only runtime, runs `Trellis2ImageTo3DPipeline`) and
   `couture_synth_worker` (multi-part segmented `.glb` + verified OpenPBR microsurface).
4. All 6 anti-cheat / fake-green evaluation fixes (`NEG-239-11`):
   - `CompositeRewardModel` empty / `NaN` / `Inf` metrics fail-closed (`< 0.0` and `ExitCode 60` under `strict_real=True`).
   - `AnalyticalPhysicsEvaluator` 1.0 m levitating pose fails closed (`passed=False`, `score=0.0`, `zmp_margin_m < 0.0`).
   - `MuJoCoPhysicsEvaluator` forward-walking CoM tracking (`cur_com - target_com`, zero false drift penalty).
   - `ReconBench` `strict_real=True` blocks perturbed-GT replay & unhardcodes `cross_renderer_iou=1.0`.
   - `compute_identity_similarity(..., strict_real=True)` blocks 8x8 RGB downsample proxy (Exit 30).
   - `MotionBench` `_evaluate_clip(..., strict_real=True)` blocks tautological `gt_kin` IK self-test (Exit 30).
"""

from __future__ import annotations

import ast
import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.bench._motion_runner.evaluators import _evaluate_clip
from synapse.bench.motion_bench import MotionBenchClip, MotionBenchGatePolicy
from synapse.bench.recon_runner import ReconBenchRunConfig, run_recon_bench
from synapse.errors import (
    BackendUnavailableError,
    ContractValidationError,
    ExitCode,
    QualityGateError,
    RewardHackingError,
)
from synapse.metrics.face_texture import compute_identity_similarity
from synapse.physics import (
    AnalyticalPhysicsEvaluator,
    Humanoid53SkeletonFitter,
    MuJoCoPhysicsEvaluator,
    PhysicsEvaluationConfig,
)
from synapse.pipeline.hybrid_3d_pipelines import (
    LEGACY_PIPELINE_CONVERGENCE_MAP,
    BestOfNCandidate,
    resolve_canonical_pipeline,
    run_pipeline_a_recon_and_classical_post,
    run_pipeline_b_mocap_and_zero_slip_ik,
    run_pipeline_c_direct_wgp_modeling,
    select_best_of_n_hybrid,
)
from synapse.rl.reward_model import CompositeRewardModel
from synapse.rl.schemas import CompositeRewardConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def _closed_tetrahedron() -> tuple[np.ndarray, np.ndarray]:
    v = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int32)
    return v, f


def _standing_skeleton_seq(num_t: int = 8, y_offset: float = 0.0) -> np.ndarray:
    base = np.array(
        [
            [0.0, 0.90, 0.0],
            [0.0, 1.22, 0.0],
            [0.0, 1.52, 0.0],
            [0.0, 1.70, 0.0],
            [-0.23, 1.42, 0.0],
            [-0.25, 1.15, 0.0],
            [-0.26, 0.95, 0.05],
            [0.23, 1.42, 0.0],
            [0.25, 1.15, 0.0],
            [0.26, 0.95, 0.05],
            [-0.10, 0.62, 0.0],
            [-0.10, 0.28, 0.02],
            [-0.10, 0.02, 0.05],
            [0.10, 0.62, 0.0],
            [0.10, 0.28, 0.02],
            [0.10, 0.02, 0.05],
        ],
        dtype=np.float64,
    )
    seq = np.broadcast_to(base[np.newaxis, :, :], (num_t, 16, 3)).copy()
    seq[:, :, 1] += y_offset
    return seq


def test_g239_11_four_canonical_pipelines_and_topic04_ast_isolation(tmp_path: Path) -> None:
    # 1. All legacy pipelines converge to the 4 canonical v9.0 pipelines
    canonical_targets = set(LEGACY_PIPELINE_CONVERGENCE_MAP.values())
    assert canonical_targets == {
        "pipeline_a_recon_parts",
        "pipeline_b_mocap_rig_human",
        "pipeline_c_wgp_direct_modeling",
        "pipeline_d1_qa_best_of_n",
    }
    for legacy_name, expected in LEGACY_PIPELINE_CONVERGENCE_MAP.items():
        assert resolve_canonical_pipeline(legacy_name) == expected
    with pytest.raises(ContractValidationError):
        resolve_canonical_pipeline("nonexistent_legacy_pipeline")

    # 2. Topic 04 AST isolation: hybrid_3d_pipelines.py imports ZERO training/rl/rsi modules
    src_path = REPO_ROOT / "python" / "synapse" / "pipeline" / "hybrid_3d_pipelines.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("synapse.training", "synapse.rl", "synapse.rsi"))
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(("synapse.training", "synapse.rl", "synapse.rsi"))

    # 3. Pipeline A, B, C end-to-end execution
    v, f = _closed_tetrahedron()
    with pytest.raises(BackendUnavailableError):
        run_pipeline_a_recon_and_classical_post(
            asset_id="hero_prop", model_id="trellis2_4b", ai_generator_fn=None
        )
    res_a = run_pipeline_a_recon_and_classical_post(
        asset_id="hero_prop",
        model_id="trellis2_4b",
        ai_generator_fn=lambda: (v, f),
        allow_python_oracle=True,
    )
    assert res_a.tier0_passed is True
    assert res_a.lod_levels >= 0
    assert res_a.convex_hull_count >= 0

    seq_sunk = _standing_skeleton_seq(6, y_offset=-0.05)
    res_b = run_pipeline_b_mocap_and_zero_slip_ik(
        joint_positions=seq_sunk,
        foot_indices=(12, 15),
        ground_y_m=0.0,
        allow_python_oracle=True,
    )
    assert float(np.min(res_b["joint_positions"][:, [12, 15], 1])) >= 0.0

    from synapse.recon.wgp_geo import GeoPart, PrimOp, WgpGeoBlueprint, format_wgp_geo_dsl

    dsl_1 = format_wgp_geo_dsl(
        WgpGeoBlueprint(
            blueprint_id="pedestal_cand0",
            category="prop",
            metric_bbox_m=(1.0, 0.2, 1.0),
            parts=[GeoPart(part_id="base", operator=PrimOp(kind="box", size_m=(1.0, 0.2, 1.0)))],
        )
    )
    dsl_2 = format_wgp_geo_dsl(
        WgpGeoBlueprint(
            blueprint_id="pedestal_cand1",
            category="prop",
            metric_bbox_m=(1.0, 1.4, 1.0),
            parts=[
                GeoPart(part_id="base", operator=PrimOp(kind="box", size_m=(1.0, 0.2, 1.0))),
                GeoPart(
                    part_id="pillar",
                    attach_to="base",
                    local_offset_m=(0.0, 0.7, 0.0),
                    operator=PrimOp(
                        kind="cylinder", radius_m=0.2, height_m=1.2, radial_segments=16
                    ),
                ),
            ],
        )
    )
    winner, sel = run_pipeline_c_direct_wgp_modeling(
        [dsl_1, dsl_2],
        out_dir=tmp_path / "wgp_out",
        prefer_native_worker=False,
        strict_real_pbr=False,
        allow_python_oracle=True,
        vlm_critic_fn=lambda comp: 0.9 if len(comp.parts) == 2 else 0.5,
    )
    assert sel.selected_index == 1
    assert sel.monotonic_gain_over_first > 0.0
    assert len(winner.parts) == 2


def test_g239_11_best_of_n_monotonic_gain_and_software_clay_rejection() -> None:
    v, f = _closed_tetrahedron()
    c0 = BestOfNCandidate(
        candidate_id="c0_weak",
        vertices=v,
        faces=f,
        pbr_view_uris=("cas://fulgur_pbr/v0.png",),
        renderer_provenance={"renderer_backend": "fulgur_vulkan_pbr"},
        geometric_fidelity_score=0.42,
        physical_equilibrium_score=0.55,
        vlm_cleanliness_score=0.50,
    )
    c1_broken = BestOfNCandidate(
        candidate_id="c1_nonmanifold",
        vertices=v,
        faces=f,
        tier0_override=False,
        geometric_fidelity_score=0.99,
        physical_equilibrium_score=0.99,
        vlm_cleanliness_score=0.99,
    )
    c2_best = BestOfNCandidate(
        candidate_id="c2_strong",
        vertices=v,
        faces=f,
        pbr_view_uris=("cas://fulgur_pbr/v2.png",),
        renderer_provenance={"renderer_backend": "fulgur_vulkan_pbr"},
        geometric_fidelity_score=0.91,
        physical_equilibrium_score=0.94,
        vlm_cleanliness_score=0.88,
    )
    sel = select_best_of_n_hybrid([c0, c1_broken, c2_best], allow_python_oracle=True)
    assert sel.selected.candidate_id == "c2_strong"
    assert sel.selected_composite_score > sel.first_sample_composite_score
    assert sel.monotonic_gain_over_first > 0.35
    assert sel.candidate_scores[1] < 0.0  # Lexicographic Tier-0 barrier beat 0.99 VLM!

    # Software clay view URI must fail closed (Exit 30) in strict_real_pbr=True
    clay_cand = BestOfNCandidate(
        candidate_id="clay_cheat",
        vertices=v,
        faces=f,
        renderer_provenance={"renderer_backend": "software_clay_CpuRasterizer"},
        geometric_fidelity_score=0.9,
    )
    with pytest.raises(BackendUnavailableError) as exc_info:
        select_best_of_n_hybrid([clay_cand], strict_real_pbr=True, allow_python_oracle=True)
    assert int(exc_info.value.exit_code) == int(ExitCode.BACKEND_UNAVAILABLE) == 30

    with pytest.raises(QualityGateError):
        select_best_of_n_hybrid([c1_broken], require_tier0_winner=True, allow_python_oracle=True)


def test_neg_m105_02_native_fail_closed_and_knee_ankle_ik_writeback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NEG-M105-02: Pipelines A/B/C/D1 fail closed (Exit 30) without native kernels; Pipeline B writes back knees+ankles."""
    import synapse.pipeline.hybrid_3d_pipelines as hp

    v, f = _closed_tetrahedron()
    seq = _standing_skeleton_seq(4, y_offset=0.0)

    # Simulate absent native kernels
    monkeypatch.setattr(
        hp,
        "validate_mesh_geometry",
        lambda *_a, backend="native", **_kw: (
            (_ for _ in ()).throw(BackendUnavailableError("missing aether_geo"))
            if backend == "native"
            else None
        ),
    )
    monkeypatch.setattr(hp, "native_solve_zero_slip_foot_ik", lambda *_a, **_kw: None)

    with pytest.raises(BackendUnavailableError) as exc_a:
        run_pipeline_a_recon_and_classical_post(
            asset_id="p", model_id="trellis2_4b", ai_generator_fn=lambda: (v, f)
        )
    assert int(exc_a.value.exit_code) == 30

    with pytest.raises(BackendUnavailableError) as exc_b:
        run_pipeline_b_mocap_and_zero_slip_ik(joint_positions=seq, foot_indices=(10, 11))
    assert int(exc_b.value.exit_code) == 30

    from synapse.recon.wgp_geo import GeoPart, PrimOp, WgpGeoBlueprint, format_wgp_geo_dsl

    dsl = format_wgp_geo_dsl(
        WgpGeoBlueprint(
            blueprint_id="probe",
            category="prop",
            metric_bbox_m=(1.0, 1.0, 1.0),
            parts=[GeoPart(part_id="b", operator=PrimOp(kind="box", size_m=(1.0, 1.0, 1.0)))],
        )
    )
    with pytest.raises(BackendUnavailableError) as exc_c:
        run_pipeline_c_direct_wgp_modeling([dsl])
    assert int(exc_c.value.exit_code) == 30

    with pytest.raises(BackendUnavailableError) as exc_d1:
        select_best_of_n_hybrid(
            [
                BestOfNCandidate(
                    candidate_id="d1",
                    vertices=v,
                    faces=f,
                    geometric_fidelity_score=0.8,
                )
            ]
        )
    assert int(exc_d1.value.exit_code) == 30

    # Pipeline B MUST write back BOTH knees and ankles conserving rigid bone lengths (< 1e-4 m)
    jp = np.zeros((4, 22, 3), dtype=np.float32)
    jp[:, 1, :] = [0.0, 0.9, 0.0]  # L_Hip
    jp[:, 4, :] = [0.0, 0.45, 0.0]  # L_Knee
    jp[:, 10, :] = [0.0, 0.0, 0.0]  # L_Foot
    thigh_orig = float(np.linalg.norm(jp[0, 4] - jp[0, 1]))
    shin_orig = float(np.linalg.norm(jp[0, 10] - jp[0, 4]))

    # Rotate leg slightly forward while keeping exact bone lengths
    theta = 0.2
    new_knee = jp[:, 1, :] + np.array(
        [0.0, -thigh_orig * np.cos(theta), thigh_orig * np.sin(theta)], dtype=np.float32
    )
    new_ankle = new_knee + np.array(
        [0.0, -shin_orig * np.cos(theta), -shin_orig * np.sin(theta)], dtype=np.float32
    )
    monkeypatch.setattr(
        hp,
        "native_solve_zero_slip_foot_ik",
        lambda *_a, **_kw: {"limbs": [{"knees": new_knee, "ankles": new_ankle}]},
    )
    res_ik = run_pipeline_b_mocap_and_zero_slip_ik(joint_positions=jp, foot_indices=(10,))
    assert res_ik["ik_backend"] == "aether_animation_cpp20"
    out_jp = res_ik["joint_positions"]
    assert np.allclose(out_jp[:, 4, :], new_knee, atol=1e-6)
    assert np.allclose(out_jp[:, 10, :], new_ankle, atol=1e-6)
    assert abs(float(np.linalg.norm(out_jp[0, 4] - out_jp[0, 1])) - thigh_orig) < 1e-4
    assert abs(float(np.linalg.norm(out_jp[0, 10] - out_jp[0, 4])) - shin_orig) < 1e-4


def test_g239_11_trellis2_and_couture_workers_real_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    from scripts.workers import couture_synth_worker, trellis2_worker

    model_dir = tmp_path / "trellis2_4b"
    model_dir.mkdir()
    (model_dir / "model.safetensors").write_bytes(b"safetensors_stub")
    img_path = tmp_path / "input.png"
    Image.fromarray(np.full((16, 16, 3), 180, dtype=np.uint8)).save(img_path)

    # 1. If ONLY legacy trellis v1 (`trellis.pipelines`) is installed without `trellis2.pipelines`,
    #    trellis2_worker MUST fail closed with Exit 30 (never silently run TRELLIS v1!).
    v1_mod = types.ModuleType("trellis.pipelines")
    v1_mod.TrellisImageTo3DPipeline = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "trellis", types.ModuleType("trellis"))
    monkeypatch.setitem(sys.modules, "trellis.pipelines", v1_mod)
    monkeypatch.delitem(sys.modules, "trellis2", raising=False)
    monkeypatch.delitem(sys.modules, "trellis2.pipelines", raising=False)

    rc_v1, payload_v1 = trellis2_worker.run_worker(
        {"image_path": str(img_path)}, model_dir=model_dir
    )
    assert rc_v1 == int(ExitCode.BACKEND_UNAVAILABLE) == 30
    assert "trellis2" in payload_v1["error"].lower()

    # 2. With genuine `trellis2.pipelines.Trellis2ImageTo3DPipeline`, both trellis2_worker and
    #    couture_synth_worker execute and couture_synth_worker emits multi-part segmented .glb!
    v_tet, f_tet = _closed_tetrahedron()

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _FakeTrellis2Pipe:
        @classmethod
        def from_pretrained(cls, _path: str) -> _FakeTrellis2Pipe:
            return cls()

        def run(self, _img: Any) -> dict[str, Any]:
            mesh_obj = types.SimpleNamespace(
                vertices=_FakeTensor(v_tet),
                faces=_FakeTensor(f_tet),
            )
            return {"mesh": [mesh_obj]}

    t2_pkg = types.ModuleType("trellis2")
    t2_pipes = types.ModuleType("trellis2.pipelines")
    t2_pipes.Trellis2ImageTo3DPipeline = _FakeTrellis2Pipe  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "trellis2", t2_pkg)
    monkeypatch.setitem(sys.modules, "trellis2.pipelines", t2_pipes)

    rc_t2, out_t2 = trellis2_worker.run_worker({"image_path": str(img_path)}, model_dir=model_dir)
    assert rc_t2 == 0
    assert out_t2["generator_backend"] == "trellis2_4b"
    assert len(out_t2["vertices"]) == 4

    # NEG-M104-02: inline __ndarray__ payload MUST decode via synapse.bridge.wire_codec
    # (never fail with ModuleNotFoundError for nonexistent dervgen_serving.protocol).
    from synapse.bridge.wire_codec import encode_wire_ndarray

    arr_rgb = np.full((16, 16, 3), 128, dtype=np.uint8)
    rc_nd, out_nd = trellis2_worker.run_worker(
        {"inputs": {"image": encode_wire_ndarray(arr_rgb)}},
        model_dir=model_dir,
    )
    assert rc_nd == 0
    assert out_nd["generator_backend"] == "trellis2_4b"

    out_dir = tmp_path / "couture_out"
    rc_cs, out_cs = couture_synth_worker.run_worker(
        {
            "image_path": str(img_path),
            "category": "footwear",
            "out_dir": str(out_dir),
        },
        model_dir=model_dir,
    )
    assert rc_cs == 0, out_cs
    assert out_cs["service"] == "couture_synth"
    assert out_cs["generator_backend"] == "trellis2_4b"
    assert len(out_cs["parts"]) >= 2
    glb_file = Path(out_cs["glb_path"])
    assert glb_file.is_file()
    assert glb_file.read_bytes()[:4] == b"glTF"
    assert out_cs["microsurface_report"]["passed"] is True


def test_neg239_11_all_six_anticheat_evaluation_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v_tet, f_tet = _closed_tetrahedron()

    # --- Anti-Cheat 1: CompositeRewardModel empty metrics & NaN/Inf fail-closed ---
    rm = CompositeRewardModel(CompositeRewardConfig(mode="hard_veto"))
    # Even with valid manifold geometry, zero measured L1/L2/L3 metrics MUST fail closed (< 0.0)!
    bd_unmeasured = rm.evaluate({"vertices": v_tet, "faces": f_tet, "metrics": {}})
    assert bd_unmeasured.layer0_passed is False
    assert bd_unmeasured.total_reward < 0.0

    bd_nan = rm.evaluate(
        {
            "vertices": v_tet,
            "faces": f_tet,
            "metrics": {"chamfer_mm": float("nan"), "neural_score": 0.95},
        }
    )
    assert bd_nan.layer0_passed is False
    assert math.isfinite(bd_nan.total_reward) and bd_nan.total_reward < 0.0

    with pytest.raises(RewardHackingError) as exc_rh_empty:
        rm.evaluate({"vertices": v_tet, "faces": f_tet, "metrics": {}}, strict_real=True)
    assert int(exc_rh_empty.value.exit_code) == int(ExitCode.REWARD_HACKING) == 60

    with pytest.raises(RewardHackingError) as exc_rh_nan:
        rm.evaluate(
            {"vertices": v_tet, "faces": f_tet, "metrics": {"chamfer_mm": float("nan")}},
            strict_real=True,
        )
    assert int(exc_rh_nan.value.exit_code) == int(ExitCode.REWARD_HACKING) == 60

    # --- Anti-Cheat 2: AnalyticalPhysicsEvaluator 1.0 m levitating pose fails closed ---
    phys = AnalyticalPhysicsEvaluator(PhysicsEvaluationConfig(ground_y_m=0.0))
    floating_seq = _standing_skeleton_seq(8, y_offset=1.0)
    res_float = phys.evaluate(skeleton=floating_seq)
    assert res_float.passed is False
    assert res_float.physics_score == 0.0
    assert res_float.zmp_margin_m < 0.0
    assert any("levitat" in r.lower() or "floating" in r.lower() for r in res_float.failure_reasons)

    # --- Anti-Cheat 3: MuJoCoPhysicsEvaluator forward walking tracks target_com ---
    walk_seq = _standing_skeleton_seq(6, y_offset=0.0)
    for t in range(6):
        walk_seq[t, :, 2] += 0.16 * t  # Walks +0.80 m forward along +Z
    skel_walk = Humanoid53SkeletonFitter().fit_from_keypoints(walk_seq)

    class _FakeMjModel:
        @staticmethod
        def from_xml_string(_xml: str) -> Any:
            return types.SimpleNamespace(
                opt=types.SimpleNamespace(timestep=0.004),
                ngeom=2,
            )

    class _FakeMjData:
        def __init__(self, _m: Any) -> None:
            self.qpos = np.zeros(7, dtype=np.float64)
            self.qvel = np.zeros(6, dtype=np.float64)
            self.qacc = np.zeros(6, dtype=np.float64)
            self.qfrc_applied = np.zeros(6, dtype=np.float64)
            self.subtree_com = np.array([[0.0, 0.90, 0.0]], dtype=np.float64)
            self.ncon = 0
            self.contact = []

    step_counter = {"i": 0}
    total_sim_steps = 24

    def _fake_mj_step(_m: Any, d: _FakeMjData) -> None:
        f_idx = min(5, (step_counter["i"] * 6) // total_sim_steps)
        step_counter["i"] += 1
        z_now = 0.16 * f_idx
        d.qpos[:3] = [0.0, 0.90, z_now]
        d.subtree_com[0] = [0.0, 0.90, z_now]

    fake_mj = types.SimpleNamespace(
        MjModel=_FakeMjModel,
        MjData=_FakeMjData,
        mj_step=_fake_mj_step,
        mjtObj=types.SimpleNamespace(mjOBJ_GEOM=5),
        mj_name2id=lambda *_a: 0,
    )
    monkeypatch.setitem(sys.modules, "mujoco", fake_mj)
    mj_res = MuJoCoPhysicsEvaluator().evaluate(skeleton=skel_walk, sim_steps=total_sim_steps)
    assert mj_res.metrics["mujoco_com_drift_m"] < 0.05
    assert mj_res.metrics["mujoco_stability_score"] > 0.90

    # --- Anti-Cheat 4: ReconBench strict_real=True blocks perturbed-GT replay ---
    cfg_strict = ReconBenchRunConfig(
        manifest_path=REPO_ROOT / "benchmarks" / "recon_bench" / "manifest_v1.json",
        recipes_path=REPO_ROOT / "benchmarks" / "recon_bench" / "recipes_v1.yaml",
        mode="fast",
        models=("replay",),
        recipes=("raw_baseline",),
        strict_real=True,
    )
    with pytest.raises(BackendUnavailableError) as exc_rb:
        run_recon_bench(cfg_strict)
    assert int(exc_rb.value.exit_code) == 30

    # --- Anti-Cheat 5: FaceTex compute_identity_similarity(..., strict_real=True) blocks 8x8 RGB proxy ---
    rgb_img = np.full((32, 32, 3), 0.5, dtype=np.float32)
    with pytest.raises(BackendUnavailableError) as exc_ft:
        compute_identity_similarity(rgb_img, rgb_img, strict_real=True)
    assert int(exc_ft.value.exit_code) == 30
    emb_512 = np.ones(512, dtype=np.float32)
    sim_val, sim_be = compute_identity_similarity(emb_512, emb_512, strict_real=True)
    assert sim_be == "embedding_cosine" and sim_val == pytest.approx(1.0)

    # --- Anti-Cheat 6: MotionBench _evaluate_clip(..., strict_real=True) blocks tautological GT IK self-test ---
    clip = MotionBenchClip(
        clip_id="A01_test",
        name="jog_turn_test",
        tier="tier_a_gt",
        source_type="3d_render_gt",
        character_rig="humanoid_53",
        camera_mode="static",
        frame_count=12,
        fps=30.0,
        has_3d_gt=True,
    )
    with pytest.raises(BackendUnavailableError) as exc_mb:
        _evaluate_clip(
            clip,
            mode="fast",
            backend="alltracker",
            data_dir=tmp_path,
            hero_rigs_dir=None,
            policy=MotionBenchGatePolicy(),
            strict_real=True,
        )
    assert int(exc_mb.value.exit_code) == 30
