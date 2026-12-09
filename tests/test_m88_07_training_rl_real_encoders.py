"""Tests for PR-M88-07 / NEG-M88-07: Real Wan VAE/T5 encoders, VACE Local-DPO, 5D Flow-GRPO Oracle, SPDX Guard."""

from __future__ import annotations

import http.server
import json
import sys
import threading
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.adapters.vace import _encode_vace_ndarray
from synapse.cli._app import main_synapse
from synapse.errors import BackendUnavailableError, ContractValidationError, ExitCode
from synapse.pipeline.manifest import BundleManifest
from synapse.pipeline.stages.rl import (
    handle_rl_flow_grpo_train,
    handle_rl_local_dpo_construct,
)
from synapse.pipeline.stages.training import handle_lora_preencode
from synapse.rl.flow_grpo import (
    FlowGRPOConfig,
    FlowGRPOTrainer,
    _normalize_latent_shape,
    run_flow_grpo_training,
)
from synapse.rl.sde_explorer import SDETrajectory
from synapse.training._license_guard import (
    COMMERCIAL_SPDX_ALLOWLIST,
    NON_COMMERCIAL_SOURCE_MODELS,
    assert_commercial_training_license,
)
from synapse.training.feature_store import (
    FeatureStoreBuilder,
    LinearProjectionEncoder,
    LinearProjectionTextEncoder,
    UMT5TextEncoder,
    WanCausalVAEEncoder,
    iter_feature_shards,
)
from synapse.training.local_dpo import (
    LocalCorruptConfig,
    LocalDPOPairConstructor,
    run_local_dpo_construct_job,
)
from synapse.training.trainer import LoRATrainConfig, StatelessLoRATrainer
from synapse.training.ui_causal_distillation import (
    SCHEMA_VERSION_V3,
    CausalRationaleRecord,
    UiCausalGroupRecord,
    UiDistillationPackager,
)


def _make_valid_raw_fgpp(num_frames: int = 5, h: int = 16, w: int = 16) -> np.ndarray:
    """Create a synthetic [T, H, W, 15] raw FGPP tensor passing all 5 ingestion gates."""
    fgpp = np.zeros((num_frames, h, w, 15), dtype=np.float32)
    # Channel 0: depth with span > 0.1m
    fgpp[..., 0] = np.linspace(1.0, 5.0, w, dtype=np.float32)[None, None, :]
    # Channels 1..3: direct radiance well below 65504
    fgpp[..., 1:4] = 0.5
    # Channels 4..6: unit normals (0, 0, 1)
    fgpp[..., 6] = 1.0
    # Channel 14: cryptomatte foreground coverage > 5%
    fgpp[:, 2:14, 2:14, 14] = 1.0
    return fgpp


def _make_valid_cameras(num_frames: int = 5) -> np.ndarray:
    mats = np.zeros((num_frames, 4, 4), dtype=np.float32)
    for t in range(num_frames):
        mats[t] = np.eye(4, dtype=np.float32)
        mats[t, 0, 3] = float(t) * 0.1
    return mats


# ---------------------------------------------------------------------------
# 1. Real Wan Causal VAE & UMT5-XXL Encoders + lora_preencode / CLI + c_jev
# ---------------------------------------------------------------------------


def test_wan_vae_and_umt5_encoders_fail_closed_exit_30_without_weights(tmp_path: Path) -> None:
    """WanCausalVAEEncoder and UMT5TextEncoder fail closed (Exit 30) without local weights."""
    frames = np.full((5, 16, 16, 3), 128, dtype=np.uint8)

    vae_no_path = WanCausalVAEEncoder(model_path=None)
    assert not vae_no_path.is_available()
    with pytest.raises(BackendUnavailableError) as exc_vae:
        vae_no_path.encode(frames)
    assert exc_vae.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    vae_missing_dir = WanCausalVAEEncoder(model_path=tmp_path / "missing_wan")
    with pytest.raises(BackendUnavailableError) as exc_vae2:
        vae_missing_dir.ensure_loaded()
    assert exc_vae2.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    t5_no_path = UMT5TextEncoder(model_path=None)
    assert not t5_no_path.is_available()
    with pytest.raises(BackendUnavailableError) as exc_t5:
        t5_no_path.encode("a robot walking in studio lighting")
    assert exc_t5.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    t5_missing_dir = UMT5TextEncoder(model_path=tmp_path / "missing_t5")
    with pytest.raises(BackendUnavailableError) as exc_t52:
        t5_missing_dir.ensure_loaded()
    assert exc_t52.value.exit_code == ExitCode.BACKEND_UNAVAILABLE


def test_wan_vae_and_umt5_encoders_load_local_files_only_and_encode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WanCausalVAEEncoder & UMT5TextEncoder invoke from_pretrained(local_files_only=True)."""
    model_root = tmp_path / "wan_local"
    (model_root / "vae").mkdir(parents=True)
    (model_root / "vae" / "config.json").write_text('{"_class_name": "AutoencoderKLWan"}')
    (model_root / "text_encoder").mkdir(parents=True)
    (model_root / "text_encoder" / "config.json").write_text('{"model_type": "umt5"}')
    (model_root / "tokenizer").mkdir(parents=True)
    (model_root / "tokenizer" / "tokenizer_config.json").write_text("{}")

    recorded_calls: list[dict[str, Any]] = []

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)
            self.shape = self._arr.shape
            self.ndim = self._arr.ndim
            self.device = "cpu"
            self.dtype = "float32"

        def to(self, *_args: Any, **_kwargs: Any) -> _FakeTensor:
            return self

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def view(self, *shape: int) -> _FakeTensor:
            return _FakeTensor(self._arr.reshape(*shape))

        def mean(self) -> float:
            return float(np.mean(self._arr))

        def __sub__(self, other: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(self._arr - other._arr)

        def __truediv__(self, other: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(self._arr / other._arr)

        def __getitem__(self, item: Any) -> _FakeTensor:
            return _FakeTensor(self._arr[item])

    class _NoGradCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: Any) -> None:
            return None

    fake_torch = types.SimpleNamespace(
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
        cuda=types.SimpleNamespace(is_available=lambda: False),
        from_numpy=lambda arr: _FakeTensor(arr),
        as_tensor=lambda arr, **_kw: _FakeTensor(np.asarray(arr, dtype=np.float32)),
        clamp=lambda t, **kw: _FakeTensor(np.maximum(t._arr, kw.get("min", 1e-6))),
        no_grad=lambda: _NoGradCtx(),
    )

    class _FakeLatentDist:
        def __init__(self, mean: _FakeTensor) -> None:
            self.mean = mean

    class _FakeVaeOut:
        def __init__(self, mean: _FakeTensor) -> None:
            self.latent_dist = _FakeLatentDist(mean)

    class _FakeAutoencoderKLWan:
        config = types.SimpleNamespace(
            latents_mean=[0.0, 0.0, 0.0, 0.0],
            latents_std=[1.0, 1.0, 1.0, 1.0],
        )

        @classmethod
        def from_pretrained(cls, path: str, **kwargs: Any) -> _FakeAutoencoderKLWan:
            recorded_calls.append({"kind": "vae", "path": path, "kwargs": kwargs})
            return cls()

        def to(self, _dev: str) -> _FakeAutoencoderKLWan:
            return self

        def eval(self) -> _FakeAutoencoderKLWan:
            return self

        def encode(self, x: _FakeTensor) -> _FakeVaeOut:
            # x: [1, 3, T, H, W] -> [1, 4, tau, H//8, W//8]
            b, _c, t, h, w = x.shape
            tau = (t - 1) // 4 + 1
            mean = _FakeTensor(np.full((b, 4, tau, h // 8, w // 8), x.mean(), dtype=np.float32))
            return _FakeVaeOut(mean)

    class _FakeTokenizer:
        @classmethod
        def from_pretrained(cls, path: str, **kwargs: Any) -> _FakeTokenizer:
            recorded_calls.append({"kind": "tokenizer", "path": path, "kwargs": kwargs})
            return cls()

        def __call__(self, text: str, **_kwargs: Any) -> dict[str, Any]:
            return {
                "input_ids": _FakeTensor(np.array([[len(text), 1, 2, 3]], dtype=np.float32)),
                "attention_mask": _FakeTensor(np.ones((1, 4), dtype=np.float32)),
            }

    class _FakeUMT5EncoderModel:
        @classmethod
        def from_pretrained(cls, path: str, **kwargs: Any) -> _FakeUMT5EncoderModel:
            recorded_calls.append({"kind": "text_encoder", "path": path, "kwargs": kwargs})
            return cls()

        def to(self, _dev: str) -> _FakeUMT5EncoderModel:
            return self

        def eval(self) -> _FakeUMT5EncoderModel:
            return self

        def __call__(self, input_ids: _FakeTensor, attention_mask: Any = None) -> Any:
            _ = attention_mask
            b, seq_len = input_ids.shape
            return types.SimpleNamespace(
                last_hidden_state=_FakeTensor(np.full((b, seq_len, 16), 0.25, dtype=np.float32))
            )

    fake_diffusers = types.SimpleNamespace(AutoencoderKLWan=_FakeAutoencoderKLWan)
    fake_transformers = types.SimpleNamespace(
        AutoTokenizer=_FakeTokenizer,
        UMT5EncoderModel=_FakeUMT5EncoderModel,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    vae_enc = WanCausalVAEEncoder(model_path=model_root, device="cpu")
    t5_enc = UMT5TextEncoder(model_path=model_root, device="cpu", max_length=4)

    frames = np.full((5, 16, 16, 3), 200, dtype=np.uint8)
    lat = vae_enc.encode(frames)
    emb = t5_enc.encode("studio lighting test")

    assert lat.shape == (4, 2, 2, 2)
    assert lat.dtype == np.float32
    assert emb.shape == (4, 16)
    assert emb.dtype == np.float32
    assert len(recorded_calls) == 3
    assert all(call["kwargs"].get("local_files_only") is True for call in recorded_calls)


def test_lora_preencode_fails_closed_without_weights_and_passes_fgpp_and_cameras(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """NEG-M88-07: lora_preencode exits 30 by default without weights; passes FGPP/cameras with mock."""
    ds_dir = tmp_path / "dataset"
    ds_dir.mkdir()
    frames = np.full((9, 16, 16, 3), 120, dtype=np.uint8)
    np.save(ds_dir / "clip0.npy", frames)
    (ds_dir / "clip0.txt").write_text("sks, knight, studio, static, photo", encoding="utf-8")
    np.save(ds_dir / "clip0.fgpp_cond.npy", _make_valid_raw_fgpp(num_frames=9, h=16, w=16))
    np.save(ds_dir / "clip0.camera.npy", _make_valid_cameras(num_frames=9))

    # 1. Stage without allow_mock_encoder and without weights -> Exit 30
    manifest_fail = BundleManifest(
        job_id="m88-07-preencode-fail",
        stage="lora_preencode",
        inputs={"dataset_dir": str(ds_dir)},
        outputs={"shards_dir": str(tmp_path / "shards_fail")},
        params={"num_frames": 5},
    )
    with pytest.raises(BackendUnavailableError) as exc_stage:
        handle_lora_preencode(manifest_fail)
    assert exc_stage.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    # 2. CLI prepare-data without --mock-encoder and without weights -> Exit 30
    rc_fail = main_synapse(
        [
            "--json",
            "lora",
            "prepare-data",
            "--input",
            str(ds_dir),
            "--output",
            str(tmp_path / "cli_shards_fail"),
        ]
    )
    assert rc_fail == 30
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload["exit_code"] == 30

    # 3. Stage with allow_mock_encoder=True -> succeeds, trims to num_frames=5, keeps fgpp_cond
    shards_ok = tmp_path / "shards_ok"
    manifest_ok = BundleManifest(
        job_id="m88-07-preencode-ok",
        stage="lora_preencode",
        inputs={"dataset_dir": str(ds_dir)},
        outputs={"shards_dir": str(shards_ok)},
        params={"num_frames": 5, "allow_mock_encoder": True},
    )
    res_ok = handle_lora_preencode(manifest_ok)
    assert res_ok["accepted_samples"] == 1
    assert res_ok["mock_encoder"] is True
    assert res_ok["num_frames"] == 5
    assert res_ok["fgpp_cond_count"] == 1
    assert res_ok["camera_matrices_count"] == 1

    samples = list(iter_feature_shards(sorted(shards_ok.glob("shard-*.tar"))))
    assert len(samples) == 1
    assert samples[0]["fgpp_cond"] is not None
    # Trimmed from 9 frames to 5 frames
    assert samples[0]["fgpp_cond"].shape == (5, 16, 16, 15)
    # Latent tau for 5 frames = (5-1)//4 + 1 = 2 (not 3 for 9 frames!)
    assert samples[0]["latent"].shape == (16, 2, 2, 2)

    # 4. Verify bad SO(3) camera_matrices is actually forwarded into Gate 5 and rejected!
    bad_ds = tmp_path / "bad_cam_ds"
    bad_ds.mkdir()
    np.save(bad_ds / "clip0.npy", frames)
    np.save(bad_ds / "clip0.fgpp_cond.npy", _make_valid_raw_fgpp(num_frames=9, h=16, w=16))
    bad_cam = _make_valid_cameras(num_frames=9)
    bad_cam[0, :3, :3] = np.eye(3, dtype=np.float32) * 3.0  # det=27 != 1 -> Gate 5 rejects
    np.save(bad_ds / "clip0.camera.npy", bad_cam)
    manifest_bad_cam = BundleManifest(
        job_id="m88-07-bad-cam",
        stage="lora_preencode",
        inputs={"dataset_dir": str(bad_ds)},
        outputs={"shards_dir": str(tmp_path / "shards_bad_cam")},
        params={"allow_mock_encoder": True},
    )
    from synapse.errors import QualityGateError

    with pytest.raises(QualityGateError) as exc_q:
        handle_lora_preencode(manifest_bad_cam)
    assert exc_q.value.exit_code == ExitCode.CIRCUIT_BREAKER


def test_lora_cli_track_c_jev_executes_real_trainer(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`synapse lora train --track c_jev` fails closed without data, runs JevTwoStageTrainer with data."""
    # Fail closed without dataset or --mock-backbone
    rc_missing = main_synapse(
        [
            "--json",
            "lora",
            "train",
            "--track",
            "c_jev",
            "--output",
            str(tmp_path / "jev_fail"),
        ]
    )
    assert rc_missing == 20
    capsys.readouterr()

    # With --mock-backbone, actually executes Stage A & Stage B optimization
    out_dir = tmp_path / "jev_ok"
    rc_ok = main_synapse(
        [
            "--json",
            "lora",
            "train",
            "--track",
            "c_jev",
            "--config",
            '{"stage_a_epochs": 3, "stage_b_epochs": 3}',
            "--mock-backbone",
            "--output",
            str(out_dir),
        ]
    )
    assert rc_ok == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["track"] == "c_jev"
    assert len(payload["stage_a_losses"]) == 3
    assert len(payload["stage_b_losses"]) == 3
    assert payload["stage_a_losses"][-1] < payload["stage_a_losses"][0]
    assert len(payload["weights"]) == 4
    assert Path(payload["result_path"]).is_file()


# ---------------------------------------------------------------------------
# 2. LocalDPOPairConstructor wired to FoundaryVaceBackend over loopback HTTP
# ---------------------------------------------------------------------------


def test_local_dpo_model_inpaint_e2e_via_foundary_vace_http_server(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """rl_local_dpo_construct & CLI run E2E model_inpaint against loopback FoundaryVaceBackend."""
    received_requests: list[dict[str, Any]] = []

    class _VaceHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            _ = (format, args)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
            received_requests.append(req)
            p = req.get("params", {})
            t = int(p.get("num_frames", 4))
            h = int(p.get("height", 32))
            w = int(p.get("width", 32))
            # Return distinct inpainted frames (bright magenta tint) so rejected != chosen inside ROI
            out_frames = np.zeros((t, h, w, 3), dtype=np.uint8)
            out_frames[..., 0] = 230
            out_frames[..., 1] = 30
            out_frames[..., 2] = 210
            resp = {
                "status": "ok",
                "outputs": {"frames": _encode_vace_ndarray(out_frames)},
            }
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = http.server.HTTPServer(("127.0.0.1", 0), _VaceHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        serving_url = f"http://127.0.0.1:{port}/v1/vace"
        video_npy = tmp_path / "clean_video.npy"
        clean_frames = np.full((4, 32, 32, 3), 100, dtype=np.uint8)
        np.save(video_npy, clean_frames)

        # Stage execution
        stage_out = tmp_path / "stage_vace_pairs"
        manifest = BundleManifest(
            job_id="m88-07-vace-dpo",
            stage="rl_local_dpo_construct",
            inputs={"video": str(video_npy)},
            outputs={"pairs_dir": str(stage_out)},
            params={
                "strategy": "model_inpaint",
                "serving_url": serving_url,
                "num_regions": 1,
                "seed": 7,
            },
        )
        res = handle_rl_local_dpo_construct(manifest)
        assert res["strategy"] == "model_inpaint"
        assert res["vace_backend"] == "foundary_http"
        assert (stage_out / "chosen.npy").is_file()
        assert (stage_out / "rejected.npy").is_file()
        chosen = np.load(stage_out / "chosen.npy")
        rejected = np.load(stage_out / "rejected.npy")
        assert chosen.shape == clean_frames.shape
        assert not np.array_equal(chosen, rejected)

        # CLI execution with --serving-url
        cli_out = tmp_path / "cli_vace_pairs"
        rc = main_synapse(
            [
                "--json",
                "rl",
                "construct-local",
                "--strategy",
                "model_inpaint",
                "--video",
                str(video_npy),
                "--serving-url",
                serving_url,
                "--output",
                str(cli_out),
            ]
        )
        assert rc == 0
        cli_payload = json.loads(capsys.readouterr().out)
        assert cli_payload["strategy"] == "model_inpaint"
        assert cli_payload["vace_backend"] == "foundary_http"

        assert len(received_requests) == 2
        assert all(req["mode"] == "mv2v" for req in received_requests)
        assert all("spatiotemporal_mask" in req["inputs"] for req in received_requests)
        assert all("reference_frames" in req["inputs"] for req in received_requests)
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 3. FlowGRPOTrainer 5D DiT + Custom Physical Reward Oracle + Proxy Guard
# ---------------------------------------------------------------------------


def test_flow_grpo_rejects_missing_oracle_when_proxy_disabled(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """NEG-M88-07: allow_proxy_candidate=False without candidate_builder fails closed (Exit 10) even without torch."""
    with pytest.raises(ContractValidationError) as exc_proxy:
        run_flow_grpo_training(
            category="motion",
            rank=4,
            steps=1,
            mock_backbone=True,
            allow_proxy_candidate=False,
            candidate_builder=None,
            output_dir=tmp_path / "grpo_proxy_blocked",
        )
    assert exc_proxy.value.exit_code == ExitCode.CONTRACT_ERROR

    manifest_no_proxy = BundleManifest(
        job_id="m88-07-stage-no-proxy",
        stage="rl_flow_grpo_train",
        params={
            "category": "motion",
            "rank": 4,
            "steps": 1,
            "mock_backbone": True,
            "allow_proxy_candidate": False,
        },
        outputs={"weights_dir": str(tmp_path / "stage_no_proxy")},
    )
    with pytest.raises(ContractValidationError) as exc_stage:
        handle_rl_flow_grpo_train(manifest_no_proxy)
    assert exc_stage.value.exit_code == ExitCode.CONTRACT_ERROR

    rc_no_proxy = main_synapse(
        [
            "--json",
            "rl",
            "train-grpo",
            "--mock-backbone",
            "--no-proxy-candidate",
            "--output",
            str(tmp_path / "cli_no_proxy"),
        ]
    )
    assert rc_no_proxy == 10
    capsys.readouterr()

    # Validate 5D & 2D latent_shape normalization and invalid shape rejection
    assert _normalize_latent_shape((1, 4, 5, 4, 4)) == (1, 4, 5, 4, 4)
    assert _normalize_latent_shape("1,16,5,8,8") == (1, 16, 5, 8, 8)
    assert _normalize_latent_shape("[1, 64]") == (1, 64)
    for bad_shape in ((1,), (1, 0, 5), "invalid"):
        with pytest.raises(ContractValidationError) as exc_shape:
            _normalize_latent_shape(bad_shape)
        assert exc_shape.value.exit_code == ExitCode.CONTRACT_ERROR

    # Exercise 5D trajectory scoring via external 3-arg physical oracle without requiring torch
    class _Fake5DTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def detach(self) -> _Fake5DTensor:
            return self

        def cpu(self) -> _Fake5DTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    rng = np.random.default_rng(17)
    trajs = [
        SDETrajectory(
            member_idx=i,
            initial_noise=_Fake5DTensor(np.zeros((1, 4, 5, 4, 4), dtype=np.float32)),
            final_latent=_Fake5DTensor(
                rng.normal(scale=0.1 * (i + 1), size=(1, 4, 5, 4, 4)).astype(np.float32)
            ),
            transitions=[],
            mean_log_prob=-0.5,
        )
        for i in range(3)
    ]

    oracle_steps: list[tuple[int, int, tuple[int, ...]]] = []

    def _oracle_3arg(traj: SDETrajectory, idx: int, step: int) -> dict[str, Any]:
        arr = traj.final_latent.detach().cpu().numpy()
        oracle_steps.append((idx, step, tuple(int(d) for d in arr.shape)))
        tdiff = float(np.mean(np.abs(np.diff(arr, axis=2))))
        return {
            "sample_id": f"s{step}_m{idx}",
            "metrics": {
                "chamfer_mm": float(np.clip(tdiff + 0.1 * idx, 0.05, 10.0)),
                "foot_sliding_cm": 0.1,
                "neural_score": 0.9,
                "non_manifold_edges": 0.0,
                "degenerate_faces": 0.0,
                "self_intersections": 0.0,
                "finite_ratio": 1.0,
            },
        }

    grpo = FlowGRPOTrainer(FlowGRPOConfig(group_size=3, allow_proxy_candidate=False))
    with pytest.raises(ContractValidationError):
        grpo.score_and_normalize_advantages(trajs, candidate_builder=None, step=2)

    adv, breakdowns, mean_r, std_r = grpo.score_and_normalize_advantages(
        trajs,
        candidate_builder=_oracle_3arg,
        step=2,
    )
    assert adv.shape == (3,)
    assert len(breakdowns) == 3
    assert std_r > 0.0
    assert np.isfinite(mean_r)
    assert oracle_steps == [
        (0, 2, (1, 4, 5, 4, 4)),
        (1, 2, (1, 4, 5, 4, 4)),
        (2, 2, (1, 4, 5, 4, 4)),
    ]


def test_flow_grpo_5d_tensor_model_with_external_reward_oracle_and_proxy_guard(
    tmp_path: Path,
) -> None:
    """FlowGRPOTrainer runs multi-step 5D [1, 4, 5, 4, 4] updates with external oracle and blocks proxy."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    nn_module_cls: Any = torch.nn.Module

    class _Mini5DWanDiT(nn_module_cls):  # type: ignore[misc]
        """Minimal 5D [B, C, T, H, W] video DiT with LoRA-targetable temporal_attn linear layers."""

        def __init__(self, channels: int = 4) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(in_channels=channels)
            self.blocks = torch.nn.ModuleList(
                [
                    torch.nn.ModuleDict(
                        {
                            "temporal_attn": torch.nn.ModuleDict(
                                {
                                    "to_q": torch.nn.Linear(channels, channels),
                                    "to_k": torch.nn.Linear(channels, channels),
                                    "to_v": torch.nn.Linear(channels, channels),
                                }
                            )
                        }
                    )
                ]
            )

        def forward(self, x: Any, t: Any = None) -> Any:
            _ = t
            assert x.ndim == 5, f"Expected 5D [B, C, T, H, W], got {x.shape}"
            # [B, C, T, H, W] -> [B, T, H, W, C] -> Linear -> [B, C, T, H, W]
            h = x.permute(0, 2, 3, 4, 1)
            blk: Any = self.blocks[0]["temporal_attn"]
            h = h + (blk["to_q"](h) + blk["to_k"](h) + blk["to_v"](h)) / 3.0
            return h.permute(0, 4, 1, 2, 3)

    seen_shapes: list[tuple[int, ...]] = []

    def _physical_oracle(traj: SDETrajectory, idx: int) -> dict[str, Any]:
        lat = traj.final_latent.detach().cpu().numpy()
        seen_shapes.append(tuple(int(d) for d in lat.shape))
        # Reward lower temporal jitter + lower chamfer error across 5D [B, C, T, H, W]
        temporal_diff = float(np.mean(np.abs(np.diff(lat, axis=2))))
        return {
            "sample_id": f"phys5d_{idx}",
            "metrics": {
                "chamfer_mm": float(np.clip(temporal_diff + 0.1 * idx, 0.05, 10.0)),
                "foot_sliding_cm": float(np.clip(0.5 * temporal_diff, 0.01, 5.0)),
                "neural_score": 0.9,
                "non_manifold_edges": 0.0,
                "degenerate_faces": 0.0,
                "self_intersections": 0.0,
                "finite_ratio": 1.0,
            },
        }

    # Trainer-level strict proxy rejection
    trainer_strict = FlowGRPOTrainer(FlowGRPOConfig(group_size=2, allow_proxy_candidate=False))
    with pytest.raises(ContractValidationError) as exc_strict:
        trainer_strict.run_steps(_Mini5DWanDiT(4), steps=1, latent_shape=(1, 4, 5, 4, 4))
    assert exc_strict.value.exit_code == ExitCode.CONTRACT_ERROR

    # Succeed with real 5D [1, 4, 5, 4, 4] model + external physical oracle via stage & runner
    model_5d = _Mini5DWanDiT(channels=4)
    out_5d = tmp_path / "grpo_5d_out"
    manifest_5d = BundleManifest(
        job_id="m88-07-grpo-5d",
        stage="rl_flow_grpo_train",
        params={
            "category": "motion",
            "rank": 4,
            "steps": 2,
            "group_size": 3,
            "rollout_steps": 3,
            "lr": 1e-3,
            "model": model_5d,
            "backbone_kind": "real",
            "latent_shape": [1, 4, 5, 4, 4],
            "allow_proxy_candidate": False,
            "candidate_builder": _physical_oracle,
        },
        outputs={"weights_dir": str(out_5d)},
    )
    res_5d = handle_rl_flow_grpo_train(manifest_5d)
    assert res_5d["steps_completed"] == 2
    assert res_5d["skipped_steps"] == 0
    assert res_5d["latent_shape"] == [1, 4, 5, 4, 4]
    assert res_5d["used_proxy_candidate"] is False
    assert Path(res_5d["weights_path"]).is_file()
    assert len(seen_shapes) == 6  # 2 steps * group_size 3
    assert all(shape == (1, 4, 5, 4, 4) for shape in seen_shapes)

    from safetensors.torch import load_file as load_safetensors

    saved = load_safetensors(res_5d["weights_path"])
    lora_b = [v for k, v in saved.items() if "lora_B" in k]
    assert lora_b and any(bool(v.abs().sum().item() > 0.0) for v in lora_b)


# ---------------------------------------------------------------------------
# 4. Training Pipeline SPDX Commercial License Guard (NEG-M88-07)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_spdx",
    [
        "CC-BY-NC-4.0",
        "CC-BY-NC-ND-4.0",
        "SFU-Academic",
        "Adobe-Mixamo-ToS",
        "Research-NC",
        "GPL-3.0-only",
        "LGPL-2.1",
    ],
)
def test_license_guard_blocks_forbidden_spdx_licenses(bad_spdx: str) -> None:
    with pytest.raises(ContractValidationError) as exc:
        assert_commercial_training_license(license_spdx=bad_spdx, commercial_only=True)
    assert exc.value.exit_code == ExitCode.CONTRACT_ERROR


@pytest.mark.parametrize("bad_model", sorted(NON_COMMERCIAL_SOURCE_MODELS))
def test_license_guard_blocks_forbidden_nc_source_models(bad_model: str) -> None:
    with pytest.raises(ContractValidationError) as exc:
        assert_commercial_training_license(source_model_id=bad_model, commercial_only=True)
    assert exc.value.exit_code == ExitCode.CONTRACT_ERROR


def test_license_guard_allows_commercial_allowlist_and_research_opt_out() -> None:
    for spdx in COMMERCIAL_SPDX_ALLOWLIST:
        assert_commercial_training_license(
            license_spdx=spdx,
            source_model_id="wan4_open",
            commercial_only=True,
        )
    # Research-only opt-out allows NC data explicitly
    assert_commercial_training_license(
        license_spdx="CC-BY-NC-ND-4.0",
        source_model_id="gvhmr_motion",
        commercial_only=False,
    )


def test_license_guard_wired_across_all_four_training_modules(tmp_path: Path) -> None:
    """NEG-M88-07: FeatureStoreBuilder, LocalDPOPairConstructor, UiDistillationPackager, StatelessLoRATrainer reject NC."""
    frames = np.full((5, 16, 16, 3), 120, dtype=np.uint8)

    # 1. FeatureStoreBuilder (both add_sample & add_preference_sample)
    fs = FeatureStoreBuilder(
        LinearProjectionEncoder(),
        LinearProjectionTextEncoder(),
        commercial_only=True,
    )
    with pytest.raises(ContractValidationError) as exc_fs1:
        fs.add_sample("s0", frames, "cap", license_spdx="CC-BY-NC-ND-4.0")
    assert exc_fs1.value.exit_code == ExitCode.CONTRACT_ERROR

    with pytest.raises(ContractValidationError) as exc_fs2:
        fs.add_sample("s1", frames, "cap", source_model_id="gvhmr_motion")
    assert exc_fs2.value.exit_code == ExitCode.CONTRACT_ERROR

    with pytest.raises(ContractValidationError) as exc_fs3:
        fs.add_preference_sample("p0", frames, frames, "cap", source_model_id="hunyuan3d")
    assert exc_fs3.value.exit_code == ExitCode.CONTRACT_ERROR

    # Valid commercial sample succeeds
    fs.add_sample("s_ok", frames, "cap", license_spdx="CC0-1.0", source_model_id="wan4_open")
    shards = fs.build_shards(tmp_path / "comm_shards")
    loaded = list(iter_feature_shards(shards))
    assert len(loaded) == 1
    assert loaded[0]["meta"]["license_spdx"] == "CC0-1.0"

    # 2. LocalDPOPairConstructor & run_local_dpo_construct_job
    dpo_ctor = LocalDPOPairConstructor(
        LocalCorruptConfig(strategy="procedural_artifact"),
        commercial_only=True,
    )
    with pytest.raises(ContractValidationError) as exc_dpo1:
        dpo_ctor.construct_pair(frames, license_spdx="CC-BY-NC-ND-4.0")
    assert exc_dpo1.value.exit_code == ExitCode.CONTRACT_ERROR

    with pytest.raises(ContractValidationError) as exc_dpo2:
        run_local_dpo_construct_job(
            strategy="procedural_artifact",
            frames=frames,
            source_model_id="gvhmr_motion",
            commercial_only=True,
        )
    assert exc_dpo2.value.exit_code == ExitCode.CONTRACT_ERROR

    # 3. UiDistillationPackager
    nc_group = UiCausalGroupRecord(
        group_id="grp-nc-1",
        schema_version=SCHEMA_VERSION_V3,
        mcp_calls=({"tool": "mesh_smooth", "args": {}},),
        causal_rationale=CausalRationaleRecord(
            causal_trigger="visual_defect_fix",
            purpose="Smooth crease",
            provenance="user_explicit",
            confidence=0.95,
        ),
        license_spdx="CC-BY-NC-ND-4.0",
    )
    nc_model_group = UiCausalGroupRecord(
        group_id="grp-nc-2",
        schema_version=SCHEMA_VERSION_V3,
        mcp_calls=({"tool": "mesh_smooth", "args": {}},),
        causal_rationale=CausalRationaleRecord(
            causal_trigger="visual_defect_fix",
            purpose="Smooth crease",
            provenance="user_explicit",
            confidence=0.95,
        ),
        source_model_id="gvhmr_motion",
    )
    packager = UiDistillationPackager(commercial_only=True)
    with pytest.raises(ContractValidationError) as exc_ui1:
        packager.package_to_dir([nc_group], tmp_path / "ui_nc1")
    assert exc_ui1.value.exit_code == ExitCode.CONTRACT_ERROR
    with pytest.raises(ContractValidationError) as exc_ui2:
        packager.package_to_dir([nc_model_group], tmp_path / "ui_nc2")
    assert exc_ui2.value.exit_code == ExitCode.CONTRACT_ERROR

    # 4. StatelessLoRATrainer.__init__ commercial license guard (works without torch)
    with pytest.raises(ContractValidationError) as exc_tr_init:
        StatelessLoRATrainer(
            LoRATrainConfig(category="style", rank=4),
            commercial_only=True,
            source_model_id="gvhmr_motion",
        )
    assert exc_tr_init.value.exit_code == ExitCode.CONTRACT_ERROR

    with pytest.raises(ContractValidationError) as exc_tr_init2:
        StatelessLoRATrainer(
            LoRATrainConfig(category="style", rank=4),
            commercial_only=True,
            license_spdx="CC-BY-NC-ND-4.0",
        )
    assert exc_tr_init2.value.exit_code == ExitCode.CONTRACT_ERROR


def test_lora_trainer_train_step_license_guard_no_torch_needed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """StatelessLoRATrainer.train_step rejects non-commercial batch SPDX/source_model_id upfront."""
    if "torch" not in sys.modules:
        monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace())
    trainer = StatelessLoRATrainer(LoRATrainConfig(category="style", rank=4), commercial_only=True)

    with pytest.raises(ContractValidationError) as exc_step1:
        trainer.train_step(
            object(),
            {"license_spdx": "CC-BY-NC-ND-4.0"},
            step=0,
        )
    assert exc_step1.value.exit_code == ExitCode.CONTRACT_ERROR

    with pytest.raises(ContractValidationError) as exc_step2:
        trainer.train_step(
            object(),
            {"meta": {"source_model_id": "gvhmr_motion"}},
            step=0,
        )
    assert exc_step2.value.exit_code == ExitCode.CONTRACT_ERROR


def test_lora_trainer_train_step_license_guard_with_torch() -> None:
    """StatelessLoRATrainer.train_step rejects non-commercial batch SPDX/source_model_id."""
    torch = pytest.importorskip("torch")
    from synapse.training.backbone import build_mock_dit_backbone, resolve_target_modules

    model = build_mock_dit_backbone(dim=16)
    trainer = StatelessLoRATrainer(LoRATrainConfig(category="style", rank=4), commercial_only=True)
    trainer.inject_lora(model, resolve_target_modules(model, "style"))
    trainer.freeze_backbone(model)

    with pytest.raises(ContractValidationError) as exc_tr_step1:
        trainer.train_step(
            model,
            {
                "latent": torch.randn(1, 16),
                "noise": torch.randn(1, 16),
                "license_spdx": "CC-BY-NC-ND-4.0",
            },
            step=0,
        )
    assert exc_tr_step1.value.exit_code == ExitCode.CONTRACT_ERROR

    with pytest.raises(ContractValidationError) as exc_tr_step2:
        trainer.train_step(
            model,
            {
                "latent": torch.randn(1, 16),
                "noise": torch.randn(1, 16),
                "meta": {"source_model_id": "gvhmr_motion"},
            },
            step=0,
        )
    assert exc_tr_step2.value.exit_code == ExitCode.CONTRACT_ERROR
