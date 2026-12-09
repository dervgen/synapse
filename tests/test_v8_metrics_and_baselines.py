"""NEG-V8-04: Metrics honesty, proxy gate blocking, and baseline JSON provenance tiers (PR-M92-04)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.bench.compare import (
    _extract_flat_metrics,
    _normalize_metric,
    aggregate_four_track_scores,
)
from synapse.metrics.face_texture import compute_relight_flip_proxy
from synapse.metrics.perceptual import (
    PerceptualMetricResult,
    dino_cosine_sim_with_meta,
    lpips_vgg_with_meta,
)
from synapse.metrics.profiles import evaluate_metrics_gate
from synapse.metrics.temporal import (
    FVDResult,
    compute_fvd_from_videos,
    temporal_warp_error,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
VALID_PROVENANCE_TIERS = {"Tier-S", "Tier-C", "Tier-G"}


def _full_14_metrics(**overrides: float) -> dict[str, float]:
    base: dict[str, float] = {
        "chamfer_mm": 3.0,
        "f_score_1mm": 0.85,
        "uv_stretch": 1.0,
        "is_watertight": 1.0,
        "fvd": 40.0,
        "temporal_warp_error": 0.005,
        "foot_sliding_cm": 0.1,
        "bone_length_drift_pct": 0.5,
        "volume_breathing_pct": 1.0,
        "silhouette_iou": 0.92,
        "depth_rmse_m": 0.02,
        "border_ring_ciede2000": 1.2,
        "albedo_delta_e00": 1.5,
        "light_dir_error_deg": 6.0,
    }
    base.update(overrides)
    return base


def test_uv_stretch_normalization_isometric_optimum() -> None:
    """Isometric uv_stretch=1.0 must score 1.0 (not 0.5), and 2.0 must score 0.0."""
    assert _normalize_metric(
        1.0, "lower_is_better", 2.0, metric_name="uv_stretch"
    ) == pytest.approx(1.0)
    assert _normalize_metric(
        1.5, "lower_is_better", 2.0, metric_name="uv_stretch"
    ) == pytest.approx(0.5)
    assert _normalize_metric(
        2.0, "lower_is_better", 2.0, metric_name="uv_stretch"
    ) == pytest.approx(0.0)
    assert _normalize_metric(
        3.5, "lower_is_better", 2.0, metric_name="uv_stretch"
    ) == pytest.approx(0.0)


def test_extract_flat_metrics_does_not_double_pool_reports_and_top_level() -> None:
    """Per-scenario reports[*].metrics must not be diluted by top-level payload['metrics']."""
    payload = {
        "metrics": {
            "albedo_delta_e00": 99.0,  # duplicate key already in reports
            "chamfer_mm": 4.0,  # track-level supplement only in top-level metrics
        },
        "reports": [
            {"metrics": {"albedo_delta_e00": 2.0}},
            {"metrics": {"albedo_delta_e00": 4.0}},
        ],
    }
    flat = _extract_flat_metrics(payload)
    assert flat["albedo_delta_e00"] == pytest.approx(3.0)
    assert flat["chamfer_mm"] == pytest.approx(4.0)


@pytest.mark.parametrize(
    ("bad_field", "bad_value", "expected_reason_prefix"),
    [
        ("gate_pass_rate", 0.0, "gate_pass_rate_zero"),
        ("fvd_is_proxy", True, "fvd_is_proxy"),
        ("dino_is_proxy", True, "dino_is_proxy"),
        ("lpips_vgg_is_proxy", True, "lpips_vgg_is_proxy"),
        ("provenance_tier", "Tier-S", "provenance_tier_not_tier_g"),
        ("provenance_tier", "Tier-C", "provenance_tier_not_tier_g"),
    ],
)
def test_compare_rejects_ineligible_runs_from_passed_and_real_winner(
    bad_field: str,
    bad_value: Any,
    expected_reason_prefix: str,
) -> None:
    """NEG-V8-04: gate_pass_rate=0, proxy flags, or non-Tier-G never win real_overall_winner."""
    candidate: dict[str, Any] = {
        "adapter_id": "wan_candidate",
        "is_mock": False,
        "provenance_tier": "Tier-G",
        "fvd_is_proxy": False,
        "dino_is_proxy": False,
        "lpips_vgg_is_proxy": False,
        "gate_pass_rate": 0.75,
        "scenarios_passed": 3,
        "scenarios_failed": 1,
        "metrics": _full_14_metrics(),
    }
    candidate[bad_field] = bad_value

    mock_ref = {
        "adapter_id": "mock_clean",
        "is_mock": True,
        "provenance_tier": "Tier-S",
        "metrics": _full_14_metrics(),
    }
    report = aggregate_four_track_scores({"wan_candidate": candidate, "mock_clean": mock_ref})
    assert report.real_overall_winner is None
    assert report.overall_winner is None
    assert report.passed is False
    real_row = report.real_models[0]
    assert real_row.passed is False
    assert any(r.startswith(expected_reason_prefix) for r in real_row.ineligible_reasons)


def test_compare_awards_winner_to_valid_tier_g_run() -> None:
    """A genuine Tier-G non-proxy run with positive gate_pass_rate passes and wins."""
    good_real: dict[str, Any] = {
        "adapter_id": "wan_tier_g",
        "is_mock": False,
        "provenance_tier": "Tier-G",
        "fvd_is_proxy": False,
        "dino_is_proxy": False,
        "lpips_vgg_is_proxy": False,
        "gate_pass_rate": 0.8,
        "scenarios_passed": 4,
        "scenarios_failed": 1,
        "metrics": _full_14_metrics(),
    }
    mock_ref = {
        "adapter_id": "mock_clean",
        "is_mock": True,
        "provenance_tier": "Tier-S",
        "metrics": _full_14_metrics(),
    }
    report = aggregate_four_track_scores(
        {"wan_tier_g": good_real, "mock_clean": mock_ref},
        strict_coverage=True,
        strict_real_models=True,
    )
    assert report.passed is True
    assert report.real_overall_winner == "wan_tier_g"
    assert report.overall_winner == "wan_tier_g"


def test_evaluate_metrics_gate_blocks_dino_and_lpips_proxies() -> None:
    """evaluate_metrics_gate rejects dino_is_proxy=1.0 and lpips_vgg_is_proxy=1.0."""
    v_dino = evaluate_metrics_gate(
        {"dino_cosine_sim": 0.99, "dino_is_proxy": 1.0},
        profile="track_b_video",
    )
    assert v_dino.passed is False
    assert any(v.metric_name == "dino_cosine_sim" for v in v_dino.violations)

    v_lpips = evaluate_metrics_gate(
        {"lpips_vgg": 0.01, "lpips_vgg_is_proxy": 1.0},
        profile="track_b_video",
    )
    assert v_lpips.passed is False
    assert any(v.metric_name == "lpips_vgg" for v in v_lpips.violations)

    v_container = evaluate_metrics_gate(
        {
            "dino_cosine_sim": PerceptualMetricResult(0.99, True, "hog_oracle"),
            "lpips_vgg": PerceptualMetricResult(0.01, True, "sobel_gradient_proxy"),
        },
        profile="track_b_video",
    )
    assert v_container.passed is False
    assert {v.metric_name for v in v_container.violations} == {"dino_cosine_sim", "lpips_vgg"}

    v_ok = evaluate_metrics_gate(
        {
            "dino_cosine_sim": 0.90,
            "dino_is_proxy": 0.0,
            "lpips_vgg": 0.10,
            "lpips_vgg_is_proxy": 0.0,
        },
        profile="track_b_video",
    )
    assert v_ok.passed is True


def test_temporal_warp_error_l1_delegates_to_native_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default metric='l1' must delegate to @aether//metrics native binding when available."""
    import synapse.metrics.temporal as tmod

    called_with: list[dict[str, Any]] = []

    def _fake_native(
        frames: np.ndarray,
        mvs: np.ndarray,
        occ: np.ndarray | None = None,
        *,
        metric: str = "l1",
    ) -> float:
        called_with.append({"metric": metric, "shape": frames.shape})
        return 0.0123

    monkeypatch.setattr(tmod, "_HAS_NATIVE", True)
    monkeypatch.setattr(tmod, "_native_temporal_warp_error", _fake_native)

    frames = np.zeros((3, 8, 8, 3), dtype=np.float32)
    mvs = np.zeros((2, 8, 8, 2), dtype=np.float32)
    val = temporal_warp_error(frames, mvs)
    assert val == pytest.approx(0.0123)
    assert called_with == [{"metric": "l1", "shape": (3, 8, 8, 3)}]


def test_short_clip_r3d18_fvd_is_flagged_as_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clips shorter than 16 frames cannot claim is_proxy_metric=False under r3d_18."""
    import synapse.metrics.temporal as tmod

    def _fake_r3d18_builder() -> Any:
        def _extract(vids: Any) -> np.ndarray:
            n = len(vids)
            return np.arange(n * 8, dtype=np.float64).reshape(n, 8) * 0.01

        return _extract

    monkeypatch.setattr(tmod, "_build_r3d18_extractor", _fake_r3d18_builder)
    short_real = [np.zeros((5, 16, 16, 3), dtype=np.float32) for _ in range(2)]
    short_gen = [np.ones((5, 16, 16, 3), dtype=np.float32) * 0.1 for _ in range(2)]
    res: FVDResult = compute_fvd_from_videos(short_real, short_gen)
    assert res.is_proxy_metric is True
    assert res.feature_backbone == "r3d_18_short_clip_proxy"


def test_auto_perceptual_probes_neural_and_caches_dinov2(monkeypatch: pytest.MonkeyPatch) -> None:
    """backend='auto' genuinely probes neural DINOv2 when available and caches the model."""
    load_count = {"proc": 0, "model": 0}

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr

        def to(self, _device: Any) -> _FakeTensor:
            return self

        def __mul__(self, other: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(self.arr * other.arr)

        def sum(self, dim: int = -1) -> _FakeTensor:
            return _FakeTensor(self.arr.sum(axis=dim))

        def mean(self) -> _FakeTensor:
            return _FakeTensor(np.array(self.arr.mean()))

        def item(self) -> float:
            return float(self.arr)

        def __getitem__(self, idx: Any) -> _FakeTensor:
            return _FakeTensor(self.arr[idx])

    class _FakeNoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> None:
            return None

    fake_torch = types.ModuleType("torch")
    fake_torch.device = lambda name: name  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_torch.no_grad = _FakeNoGrad  # type: ignore[attr-defined]
    fake_torch.nn = types.SimpleNamespace(  # type: ignore[attr-defined]
        functional=types.SimpleNamespace(
            normalize=lambda t, dim=-1: _FakeTensor(
                t.arr / np.maximum(np.linalg.norm(t.arr, axis=dim, keepdims=True), 1e-8)
            )
        )
    )

    class _FakeModel:
        def eval(self) -> None:
            pass

        def to(self, _device: Any) -> _FakeModel:
            return self

        def __call__(self, **_kwargs: Any) -> Any:
            return types.SimpleNamespace(
                last_hidden_state=_FakeTensor(np.ones((1, 2, 4), dtype=np.float32))
            )

    class _FakeAutoProc:
        @staticmethod
        def from_pretrained(_mid: str, local_files_only: bool = True) -> Any:
            assert local_files_only is True
            load_count["proc"] += 1
            return lambda images, return_tensors="pt": {"pixel_values": _FakeTensor(np.zeros((1,)))}

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(_mid: str, local_files_only: bool = True) -> Any:
            assert local_files_only is True
            load_count["model"] += 1
            return _FakeModel()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoImageProcessor = _FakeAutoProc  # type: ignore[attr-defined]
    fake_transformers.AutoModel = _FakeAutoModel  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    img = np.full((16, 16, 3), 0.5, dtype=np.float32)
    r1 = dino_cosine_sim_with_meta(img, img, backend="auto")
    r2 = dino_cosine_sim_with_meta(img, img, backend="auto")
    assert r1.is_proxy_metric is False
    assert r1.backend_used == "facebook/dinov2-small"
    assert r1.value == pytest.approx(1.0, abs=1e-5)
    assert r2.is_proxy_metric is False
    assert load_count == {"proc": 1, "model": 1}

    # Verify lpips_vgg_with_meta falls back honestly with is_proxy_metric=True when lpips absent
    monkeypatch.setitem(sys.modules, "lpips", None)
    lp_res = lpips_vgg_with_meta(img, img, backend="auto")
    assert lp_res.is_proxy_metric is True
    assert lp_res.backend_used == "sobel_gradient_proxy"


def test_relight_flip_proxy_delegates_to_image_quality_flip_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """compute_relight_flip_proxy must delegate to image_quality.flip_error."""
    import synapse.metrics.image_quality as iq

    seen: list[bool] = []

    def _spy_flip(
        pred: np.ndarray,
        gt: np.ndarray,
        *,
        mask: np.ndarray | None = None,
        use_native: bool = True,
    ) -> float:
        seen.append(mask is not None and use_native)
        return 0.042

    monkeypatch.setattr(iq, "flip_error", _spy_flip)
    a = np.zeros((8, 8, 3), dtype=np.float32)
    m = np.ones((8, 8), dtype=np.float32)
    assert compute_relight_flip_proxy(a, a, mask=m) == pytest.approx(0.042)
    assert seen == [True]


def test_bone_length_drift_pct_uses_reference_bone_length(tmp_path: Path) -> None:
    """Supplemental max_bone_length_drift_mm divides by real bone length (not 1000mm)."""
    from scripts.run_4track_baseline import _load_supplement_track_metrics

    p_explicit = tmp_path / "motion_explicit.json"
    p_explicit.write_text(
        json.dumps(
            {
                "aggregate_metrics": {
                    "max_bone_length_drift_mm": 2.5,
                    "mean_bone_length_mm": 250.0,
                }
            }
        ),
        encoding="utf-8",
    )
    merged, _ = _load_supplement_track_metrics(
        [p_explicit],
        allowed_keys=("bone_length_drift_pct",),
        track_label="track3",
    )
    assert merged["bone_length_drift_pct"] == pytest.approx(1.0)

    p_default = tmp_path / "motion_default.json"
    p_default.write_text(
        json.dumps({"aggregate_metrics": {"max_bone_length_drift_mm": 2.8}}),
        encoding="utf-8",
    )
    merged_def, _ = _load_supplement_track_metrics(
        [p_default],
        allowed_keys=("bone_length_drift_pct",),
        track_label="track3",
    )
    assert merged_def["bone_length_drift_pct"] == pytest.approx(1.0)


def test_all_checked_in_baseline_jsons_strict_rfc8259_and_provenance_tiered() -> None:
    """NEG-V8-04: 100% of baseline JSONs pass strict RFC-8259 (zero NaN/Inf) & carry provenance_tier."""
    baseline_files = sorted(
        list((REPO_ROOT / "data" / "baselines").rglob("*.json"))
        + list((REPO_ROOT / "benchmarks").rglob("baseline*.json"))
    )
    assert len(baseline_files) >= 10

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"Non-RFC8259 JSON constant encountered: {token}")

    for path in baseline_files:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw, parse_constant=_reject_constant)
        assert isinstance(data, dict), f"{path} must be a JSON object"
        tier = data.get("provenance_tier")
        assert tier in VALID_PROVENANCE_TIERS, (
            f"{path.relative_to(REPO_ROOT)} missing valid provenance_tier (got {tier!r})"
        )

    # Specifically verify wan21_1_3b_l4_suite.json no longer carries fabricated Track-1 numbers
    wan_suite = json.loads(
        (
            REPO_ROOT / "data" / "baselines" / "synapse_bench_4track" / "wan21_1_3b_l4_suite.json"
        ).read_text(encoding="utf-8"),
        parse_constant=_reject_constant,
    )
    for fake_key in ("chamfer_mm", "f_score_1mm", "is_watertight", "uv_stretch"):
        assert fake_key not in wan_suite.get("metrics", {})
    assert wan_suite["provenance_tier"] != "Tier-G"
    assert wan_suite["fvd_is_proxy"] is True

    # Specifically verify leaderboard.json has real_overall_winner=None until Tier-G closure
    lb = json.loads(
        (REPO_ROOT / "data" / "baselines" / "synapse_bench_4track" / "leaderboard.json").read_text(
            encoding="utf-8"
        ),
        parse_constant=_reject_constant,
    )
    assert lb["provenance_tier"] == "Tier-S"
    assert lb["real_overall_winner"] is None
    assert lb["overall_winner"] is None
