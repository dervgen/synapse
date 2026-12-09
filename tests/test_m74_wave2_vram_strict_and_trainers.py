"""Regression tests for PLAN-M74 Wave 2 (TD-P0-02, TD-P0-03, TD-P0-04, TD-P0-05)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving.adapters import get_adapter
from dervgen_serving.schemas import encode_ndarray
from dervgen_serving.server import ServingEngine
from dervgen_serving.studio_adapters import (
    Base3DModelAdapter,
    Real3DRuntimeUnavailableError,
    ReconModelRunnerRegistry,
)
from dervgen_serving.vram_manager import VRAMBudgetManager
from synapse.inspect.jev_critic import MockJevTransport, QuadJevCritic
from synapse.inspect.schemas import CalibrationProfileV1
from synapse.pipeline.rsi_quadforge import (
    JudgeIdentitySpec,
    QuadForgeRsiCandidate,
    run_quadforge_rsi_round,
)
from synapse.rsi.promotion_gate import ReconTriDomainBenchReport
from synapse.training.jev_trainer import JevTrainConfig, JevTwoStageTrainer
from synapse.training.quadforge_tracks import QuadForgeTrackTrainer

_HAS_TORCH = importlib.util.find_spec("torch") is not None


def _tet_mesh() -> dict[str, Any]:
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, 0.3, 1.0]],
        dtype=np.float32,
    )
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int32)
    return {"vertices": encode_ndarray(verts), "faces": encode_ndarray(faces)}


def test_td_p0_04_serving_engine_wires_vram_manager_and_evicts_handles(tmp_path: Path) -> None:
    """TD-P0-04: ServingEngine tracks live VRAM slots, evicts LRU adapter handles, and rejects OOM."""
    ReconModelRunnerRegistry.clear_custom_runners()
    try:
        ReconModelRunnerRegistry.register("instantmesh", lambda _d, _i, _p: _tet_mesh())
        ReconModelRunnerRegistry.register("triposg", lambda _d, _i, _p: _tet_mesh())
        ReconModelRunnerRegistry.register("hunyuan3d", lambda _d, _i, _p: _tet_mesh())

        mgr = VRAMBudgetManager(max_vram_gb=14.5, cuda_cleanup_hook=lambda: None)
        engine = ServingEngine(
            cas_dir=tmp_path, allow_mock=False, allow_non_commercial=True, vram_manager=mgr
        )
        # Re-bind on_evict via ServingEngine's default constructor path as well
        mgr._on_evict = engine._evict_adapter_handle
        try:
            # 1. instantmesh (9.0 GB) acquires a live VRAM slot
            code1, resp1 = engine.infer("instantmesh", {"inputs": {"prompt": "vase"}})
            assert code1 == 200
            assert resp1["status"] == "ok"
            snap1 = engine.list_models()["vram"]
            assert snap1["loaded_models"] == ["instantmesh"]
            assert snap1["used_vram_gb"] == pytest.approx(9.0, abs=1e-3)

            # Simulate cached handle on instantmesh; loading triposg (12.8 GB) must evict instantmesh
            engine.adapters["instantmesh"]._model_handle = object()
            code2, _ = engine.infer("triposg", {"inputs": {"prompt": "statue"}})
            assert code2 == 200
            assert engine.adapters["instantmesh"]._model_handle is None
            assert mgr.eviction_count() >= 1
            assert mgr.snapshot()["loaded_models"] == ["triposg"]

            # 2. Oversized non-offload model (hunyuan3d, 19.5 GB > 14.5 GB, supports_offload=False) -> 503
            code3, resp3 = engine.infer("hunyuan3d", {"inputs": {"prompt": "knight"}})
            assert code3 == 503
            assert resp3.get("error_code") == "ERR_INSUFFICIENT_VRAM"
        finally:
            engine.close()
    finally:
        ReconModelRunnerRegistry.clear_custom_runners()


def test_td_p0_03_strict_real_3d_defaults_true_and_covers_all_studio_3d_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TD-P0-03: strict_real_3d defaults to True and covers composable_human & mv_adapter_iclight."""
    monkeypatch.delenv("DERVGEN_STRICT_REAL_3D", raising=False)
    ReconModelRunnerRegistry.clear_custom_runners()

    for model_id, keys in (
        ("trellis2", ("slat_flow.blocks.0.attn.qkv.weight", "pbr_decoder.head.weight")),
        ("composable_human", ("part_encoder.blocks.0.attn.weight", "garment_head.proj.weight")),
        (
            "mv_adapter_iclight",
            ("mv_unet.mid_block.attentions.0.to_q.weight", "iclight.relight.weight"),
        ),
    ):
        assert ReconModelRunnerRegistry.get_spec(model_id) is not None
        mdir = tmp_path / model_id
        mdir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(7)
        payload: dict[str, Any] = {k: rng.standard_normal((8, 8)).astype(np.float32) for k in keys}
        np.savez(mdir / "weights.npz", **payload)

        adp = get_adapter(model_id, cas_dir=tmp_path, allow_mock=False)
        assert isinstance(adp, Base3DModelAdapter)
        # Default strict_real_3d=True must fail closed without a real 3D runner
        with pytest.raises(Real3DRuntimeUnavailableError):
            adp._infer_torch({"prompt": "asset"}, {}, mdir / "weights.npz")


def test_td_p0_02_base_adapter_prefers_native_runner_over_synthetic_net(tmp_path: Path) -> None:
    """TD-P0-02: Legacy BaseServingAdapter dispatches to ReconModelRunnerRegistry before synthetic nets."""
    ReconModelRunnerRegistry.clear_custom_runners()
    try:
        ReconModelRunnerRegistry.register(
            "trellis",
            lambda _d, _i, _p: {**_tet_mesh(), "source": "real_trellis_runner"},
        )
        # Create dummy weight file so BaseServingAdapter.weights_ready() is True
        svc_dir = tmp_path / "trellis"
        svc_dir.mkdir(parents=True)
        (svc_dir / "model.safetensors").write_bytes(b"\x01" * 64)

        adp = get_adapter("trellis", cas_dir=tmp_path, allow_mock=False)
        out = adp.infer({"prompt": "lamp"}, {})
        assert out["real_3d_model"] is True
        assert out["source"] == "real_trellis_runner"
    finally:
        ReconModelRunnerRegistry.clear_custom_runners()


def test_td_p0_05_rsi_quadforge_invokes_live_heterogeneous_dual_judge() -> None:
    """TD-P0-05: run_quadforge_rsi_round invokes live EnsembleJevCritic when critics + image_uris exist."""
    cal_a = CalibrationProfileV1(
        model_id="qwen2.5-vl-7b",
        val_calib_sha256="aaaa111122223333",
        ece_10bin=0.03,
        macro_auroc=0.90,
        probe_temperatures={"mesh_crumple": 1.4},
    )
    cal_b = CalibrationProfileV1(
        model_id="internvl2.5-8b",
        val_calib_sha256="bbbb444455556666",
        ece_10bin=0.03,
        macro_auroc=0.89,
        probe_temperatures={"mesh_crumple": 1.5},
    )
    c1 = QuadJevCritic(transport=MockJevTransport(), calibration_profile=cal_a)
    c2 = QuadJevCritic(transport=MockJevTransport(), calibration_profile=cal_b)

    j1 = JudgeIdentitySpec("qwen2.5-vl-7b", "aaaa111122223333", trained_round_id=0, critic=c1)
    j2 = JudgeIdentitySpec("internvl2.5-8b", "bbbb444455556666", trained_round_id=0, critic=c2)

    base = ReconTriDomainBenchReport(
        round_id=0,
        s_quadflow=0.78,
        s_rig_stress=0.76,
        s_uv_bake=0.80,
        s_e2e=0.78,
        jev_macro_auroc=0.88,
        jev_ece=0.035,
        anchor_mix_ratio=0.40,
        per_task_scores={"task_a": 0.78},
        adapter_bundle_sha256="1111222233334444",
    )
    cand_rep = base.model_copy(
        update={
            "round_id": 1,
            "s_quadflow": 0.84,
            "s_rig_stress": 0.82,
            "s_uv_bake": 0.85,
            "s_e2e": 0.835,
            "per_task_scores": {"task_a": 0.84},
            "adapter_bundle_sha256": "5555666677778888",
        }
    )

    cand = QuadForgeRsiCandidate(
        sample_id="live_cand_1",
        physics_metrics={
            "is_manifold": True,
            "scaled_jacobian_min": 0.45,
            "self_intersection_count": 0,
            "hausdorff_p95": 0.003,
            "quad_score_total": 0.88,
            "rig_stress_score": 0.86,
            "uv_bake_score": 0.87,
        },
        jev_score=0.0,  # Intentionally 0; live EnsembleJevCritic must override it
        is_anchor_sample=True,
        image_uris=("file:///view0.png", "file:///view1.png"),
        prompt="Inspect quad wireframe",
    )

    res = run_quadforge_rsi_round(
        round_id=1,
        primary_judge=j1,
        secondary_judge=j2,
        candidates=[cand],
        baseline_report=base,
        candidate_report=cand_rep,
    )
    assert res.live_judged_count == 1
    assert "live_cand_1" in res.live_judge_scores
    assert res.live_judge_scores["live_cand_1"] > 0.7
    assert res.accepted_sample_ids == ["live_cand_1"]


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch unavailable in pure-CPU venv")
def test_td_p0_05_real_pytorch_qlora_jev_and_quadforge_trainers(tmp_path: Path) -> None:
    """TD-P0-05: JevTwoStageTrainer & QuadForgeTrackTrainer execute real PyTorch QLoRA & export."""
    import torch
    import torch.nn as nn

    class _MiniVlm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.visual = nn.Module()
            self.visual.blocks = nn.ModuleList([nn.Linear(8, 8)])
            self.visual.merger = nn.Module()
            self.visual.merger.mlp = nn.Linear(8, 8)
            self.q_proj = nn.Linear(8, 4)

        def forward(self, x: Any) -> Any:
            h = torch.relu(self.visual.blocks[0](x))
            h = torch.relu(self.visual.merger.mlp(h))
            return self.q_proj(h)

    vlm = _MiniVlm()
    cfg = JevTrainConfig(
        lora_rank=4,
        lora_alpha=8,
        qlora_block_size=16,
        stage_a_epochs=3,
        stage_b_epochs=3,
        learning_rate=0.05,
    )
    trainer = JevTwoStageTrainer(cfg)
    pos = torch.ones(1, 8)
    neg = -torch.ones(1, 8)
    res = trainer.train_qlora_module(
        vlm,
        batches=[
            {"inputs": pos, "target": 1.0, "anchor_ce": 0.1},
            {"inputs": neg, "target": 0.0, "anchor_ce": 0.1},
        ],
        preference_batches=[{"worse_inputs": pos, "better_inputs": neg}],
        yes_token_ids=(0, 1),
        no_token_ids=(2, 3),
        output_dir=tmp_path / "jev_adapter",
    )
    assert res.injected_layers == 2
    assert res.frozen_vision_params == 8 * 8 + 8
    assert res.trainable_params > 0
    assert res.adapter_weights_path is not None and Path(res.adapter_weights_path).is_file()
    assert res.adapter_config_path is not None
    meta = json.loads(Path(res.adapter_config_path).read_text(encoding="utf-8"))
    assert meta["r"] == 4
    assert meta["tensor_count"] == 4  # 2 injected layers * (lora_A, lora_B)

    class _MiniSeamHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seam_mlp = nn.Linear(8, 4)

        def forward(self, x: Any) -> Any:
            return self.seam_mlp(x)

    track_trainer = QuadForgeTrackTrainer()
    seam_res = track_trainer.train_track_qlora(
        "u",
        _MiniSeamHead(),
        batches=[
            {
                "inputs": torch.randn(2, 8),
                "targets": torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]]),
            }
        ],
        anchor_count=4,
        synthetic_count=6,
        steps=3,
        output_dir=tmp_path / "track_u_adapter",
    )
    assert seam_res.injected_layers == 1
    assert seam_res.trainable_params > 0
    assert (
        seam_res.adapter_weights_path is not None and Path(seam_res.adapter_weights_path).is_file()
    )
