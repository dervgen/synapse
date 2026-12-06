"""Tests for PR-RU03 Layer-0 aether_metrics wrappers, caelum_bridge, and fulgur_bridge."""

from __future__ import annotations

import importlib
import os
import sys
from enum import IntEnum
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from synapse.bridge import (
    FulgurHeadlessAovProvider,
    aether_bridge,
    apply_ocio_transform,
    compute_outlier_clipped_relmse,
    decompose_noise_and_bias,
    detect_fireflies,
    has_caelum_metrics,
    has_firefly_detector,
    has_fulgur,
    native_acescg_to_linear,
    native_compare_hdr_frames,
    native_compute_flip,
    native_compute_tiled_psnr,
    native_cryptomatte_name_hash_u32,
    native_evaluate_sh_irradiance,
    native_generate_heatmap,
    native_linear_to_acescg,
    native_rotate_sh,
    native_tonemap_image,
)
from synapse.errors import BackendUnavailableError, ExitCode
from synapse.metrics import (
    compare_hdr_frames,
    error_heatmap,
    flip_error,
    tiled_psnr,
)
from synapse.style.aces_color import (
    acescg_to_linear_srgb,
    linear_srgb_to_acescg,
    ocio_color_transform,
    tonemap_hdr_aces,
)


class TestColdImportIsolation:
    """Importing synapse / bridges must never implicitly load heavy upstream backends."""

    def test_cold_import_never_pulls_fulgur_caelum_or_torch(self) -> None:
        # Subprocess check cleanly isolated from prior test imports in pytest
        import subprocess

        code = (
            "import sys, synapse; "
            "bad = [m for m in ('fulgur', 'caelum', '_caelum_core', 'torch') if m in sys.modules]; "
            "assert not bad, f'Unexpected cold imports: {bad}'"
        )
        repo_python = str(Path(__file__).resolve().parent.parent / "python")
        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{repo_python}{os.pathsep}{existing_pp}" if existing_pp else repo_python
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout


class TestAetherMetricsWrappers:
    """Tests for Layer-0 aether_metrics wrappers and metrics/style wiring."""

    def test_wrappers_work_against_mock_or_real_aether_metrics(self) -> None:
        rng = np.random.default_rng(11)
        gt = rng.uniform(0.05, 0.8, (32, 32, 3)).astype(np.float32)
        pred = np.clip(gt + 0.04, 0.0, 1.0).astype(np.float32)

        # Verify style & metrics public APIs succeed whether native extension is present or fallback
        acescg = linear_srgb_to_acescg(gt)
        back = acescg_to_linear_srgb(acescg)
        np.testing.assert_allclose(back, gt, atol=1e-5)

        tm = tonemap_hdr_aces(gt * 3.0)
        assert tm.shape == gt.shape
        assert np.all(np.isfinite(tm))

        fl = flip_error(pred, gt)
        assert 0.0 <= fl <= 1.0
        tp = tiled_psnr(pred, gt, tile_size=16)
        assert "global_psnr" in tp
        assert tp["worst_tile_psnr"] <= tp["global_psnr"] + 1e-4

        hm = error_heatmap(pred, gt)
        assert hm.shape == gt.shape
        cmp_res = compare_hdr_frames(pred, gt, tile_size=16)
        assert isinstance(cmp_res, dict)

        if aether_bridge.has_aether_metrics():
            assert native_compute_flip(pred, gt) == pytest.approx(fl, abs=1e-6)
            assert native_compute_tiled_psnr(pred, gt, tile_size=16) is not None
            hm_nat = native_generate_heatmap(pred, gt)
            assert hm_nat is not None and hm_nat.shape == gt.shape
            cmp_nat = native_compare_hdr_frames(pred, gt, tile_size=16)
            assert cmp_nat is not None
            tm_nat = native_tonemap_image(gt * 2.0)
            assert tm_nat is not None and tm_nat.shape == gt.shape
            n_aces = native_linear_to_acescg(gt)
            assert n_aces is not None
            n_lin = native_acescg_to_linear(n_aces)
            assert n_lin is not None
            # @aether//color kSrgbToAcesCg * kAcesCgToSrgb identity tolerance is 2e-4f
            np.testing.assert_allclose(n_lin, gt, atol=2e-4)

    def test_wrappers_delegate_cleanly_to_injected_aether_metrics(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[str] = []

        class _FakeColor:
            @staticmethod
            def tonemap_image(img: np.ndarray, mode: str, wp: float, exp: float) -> np.ndarray:
                calls.append(f"tonemap:{mode}:{wp}:{exp}")
                return np.clip(img * 0.5, 0.0, 1.0).astype(np.float32)

            @staticmethod
            def linear_to_acescg(r: float, g: float, b: float) -> tuple[float, float, float]:
                calls.append("lin2acescg")
                return (r * 0.5 + g * 0.5, g, b)

            @staticmethod
            def acescg_to_linear(r: float, g: float, b: float) -> tuple[float, float, float]:
                calls.append("acescg2lin")
                return ((r - g * 0.5) * 2.0, g, b)

        class _FakeAM:
            color = _FakeColor()

            @staticmethod
            def compute_flip(_p: np.ndarray, _g: np.ndarray) -> float:
                calls.append("flip")
                return 0.123

            @staticmethod
            def compute_tiled_psnr(*_args: Any) -> dict[str, Any]:
                calls.append("tiled_psnr")
                return {"global_psnr": 40.0, "worst_tile_psnr": 35.0, "defect_tile_count": 0}

            @staticmethod
            def generate_heatmap(p: np.ndarray, _g: np.ndarray, _m: str, _a: float) -> np.ndarray:
                calls.append("heatmap")
                return np.zeros_like(p, dtype=np.float32)

            @staticmethod
            def analyze_and_compare(*_args: Any, **_kw: Any) -> dict[str, Any]:
                calls.append("analyze_and_compare")
                return {"passed": True, "psnr": 40.0}

        monkeypatch.setattr(aether_bridge, "get_aether_metrics", lambda: _FakeAM())
        a = np.ones((8, 8, 3), dtype=np.float32) * 0.25
        b = np.ones((8, 8, 3), dtype=np.float32) * 0.30

        assert native_compute_flip(a, b) == pytest.approx(0.123)
        assert native_compute_tiled_psnr(a, b, tile_size=4)["global_psnr"] == 40.0  # type: ignore[index]
        assert native_generate_heatmap(a, b).shape == (8, 8, 3)  # type: ignore[union-attr]
        assert native_compare_hdr_frames(a, b)["passed"] is True  # type: ignore[index]
        assert native_tonemap_image(a).shape == (8, 8, 3)  # type: ignore[union-attr]
        aces = native_linear_to_acescg(a)
        assert aces is not None
        back = native_acescg_to_linear(aces)
        assert back is not None
        np.testing.assert_allclose(back, a, atol=1e-6)
        assert {"flip", "tiled_psnr", "heatmap", "analyze_and_compare"}.issubset(set(calls))


class TestAetherGeoShAndCryptoWrappers:
    """Tests for RU05 Tier-0 aether_bridge SH irradiance, rotate_sh & cryptomatte wrappers."""

    def test_sh_irradiance_rotate_and_cryptomatte_validation_and_delegation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from synapse.render_core.rasterizer import entity_hash

        # 1. Verify earlier miss does NOT sticky-lock entity_hash against aether_bridge recovery.
        monkeypatch.setattr(aether_bridge, "get_aether_geo", lambda: None)
        monkeypatch.setitem(sys.modules, "caelum._native", None)
        py_fallback = entity_hash("Wall_Test")
        assert py_fallback > 0

        calls: list[str] = []

        class _FakeGeo:
            @staticmethod
            def evaluate_sh_irradiance_batch(
                sh: np.ndarray, flat_normals: np.ndarray
            ) -> np.ndarray:
                calls.append("irradiance")
                assert sh.shape == (9, 3)
                assert flat_normals.ndim == 2 and flat_normals.shape[1] == 3
                return np.ones((flat_normals.shape[0], 3), dtype=np.float64) * 0.42

            @staticmethod
            def rotate_sh(sh: np.ndarray, rot: np.ndarray) -> np.ndarray:
                calls.append("rotate_sh")
                assert rot.shape == (3, 3)
                return np.asarray(sh, dtype=np.float64) * 2.0

            @staticmethod
            def cryptomatte_name_hash_u32(name: str) -> int:
                calls.append(f"crypto:{name}")
                return 0x12345678

        monkeypatch.setattr(aether_bridge, "get_aether_geo", lambda: _FakeGeo())

        # Input validation guards before FFI call
        normals_2x2 = np.array(
            [[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]],
            dtype=np.float64,
        )
        assert (
            native_evaluate_sh_irradiance(np.zeros((3, 9)), normals_2x2) is None
        )  # wrong SH shape
        assert native_evaluate_sh_irradiance(np.full((9, 3), np.nan), normals_2x2) is None
        empty = native_evaluate_sh_irradiance(np.zeros((9, 3)), np.zeros((0, 3)))
        assert empty is not None and empty.shape == (0, 3)

        irr = native_evaluate_sh_irradiance(np.ones((9, 3), dtype=np.float64), normals_2x2)
        assert irr is not None and irr.shape == (2, 2, 3)
        np.testing.assert_allclose(irr, 0.42)

        assert native_rotate_sh(np.zeros((8,)), np.eye(3)) is None
        assert native_rotate_sh(np.ones((9,)), np.eye(2)) is None
        rot_1d = native_rotate_sh(np.ones((9,)), np.eye(3))
        rot_rgb = native_rotate_sh(np.ones((9, 3)), np.eye(3))
        assert rot_1d is not None and rot_1d.shape == (9,)
        assert rot_rgb is not None and rot_rgb.shape == (9, 3)
        np.testing.assert_allclose(rot_rgb, 2.0)

        assert native_cryptomatte_name_hash_u32("Wall_Test") == 0x12345678
        assert entity_hash("Wall_Test") == 0x12345678
        assert calls == [
            "irradiance",
            "rotate_sh",
            "rotate_sh",
            "crypto:Wall_Test",
            "crypto:Wall_Test",
        ]


class TestCaelumBridge:
    """Tests for Tier-0 caelum_bridge optional diagnostics and OCIO transforms."""

    def test_mc_diagnostics_when_caelum_metrics_present(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        img = np.ones((32, 32, 3), dtype=np.float32) * 0.5
        img[8, 8] = 50.0  # firefly spike
        ff = detect_fireflies(img)
        if has_firefly_detector():
            assert ff is not None
            assert int(ff.get("count", ff.get("firefly_count", 0))) >= 1
        if has_caelum_metrics():
            ref = np.ones((16, 16, 3), dtype=np.float32) * 0.5
            nb = decompose_noise_and_bias(ref, ref + 0.01)
            rm = compute_outlier_clipped_relmse(ref, ref + 0.01)
            assert nb is not None
            assert rm is not None and isinstance(rm, dict)

        fake_cm = SimpleNamespace(
            _caelum_diag=object(),
            decompose_noise_and_bias=lambda _r, _t, sigma=2.5: {
                "noise": 0.01,
                "bias": 0.002,
                "sigma": sigma,
            },
            compute_outlier_clipped_relmse=lambda _r, _t, **_kw: {"rel_mse": 0.004},
        )
        monkeypatch.setitem(sys.modules, "caelum.metrics", fake_cm)
        nb_mock = decompose_noise_and_bias(img, img)
        rm_mock = compute_outlier_clipped_relmse(img, img)
        assert nb_mock is not None and nb_mock["noise"] == pytest.approx(0.01)
        assert rm_mock is not None and rm_mock["rel_mse"] == pytest.approx(0.004)

    def test_has_firefly_detector_decoupled_from_caelum_metrics(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from synapse.bridge import caelum_bridge

        img = np.ones((16, 16, 3), dtype=np.float32) * 0.5
        fake_cm_no_ff = SimpleNamespace(
            _caelum_diag=object(),
            decompose_noise_and_bias=lambda _r, _t, sigma=2.5: {"noise": 0.01},
        )
        monkeypatch.setitem(sys.modules, "caelum.metrics", fake_cm_no_ff)
        monkeypatch.setattr(caelum_bridge, "get_aether_metrics", lambda: None)
        monkeypatch.setattr(caelum_bridge, "has_caelum", lambda: False)
        assert has_caelum_metrics() is True
        assert has_firefly_detector() is False
        assert detect_fireflies(img) is None

        fake_cm_with_ff = SimpleNamespace(
            _caelum_diag=object(),
            detect_fireflies=lambda _arr, _ts, _lr: {"count": 2, "mask": []},
        )
        monkeypatch.setitem(sys.modules, "caelum.metrics", fake_cm_with_ff)
        assert has_firefly_detector() is True
        res = detect_fireflies(img)
        assert res is not None and res["count"] == 2

    def test_probe_caelum_backend_restores_sys_path_on_failure_and_restore(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import scripts.prepare_datasets as prep

        fake_repo = tmp_path / "fake_caelum_repo"
        pkg = fake_repo / "caelum"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("Engine = object\nScene = object\n", encoding="utf-8")
        (pkg / "_native.py").write_text("def get_backend():\n    return None\n", encoding="utf-8")

        for mod_name in ("caelum", "caelum.engine", "caelum._native"):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
        monkeypatch.setattr(sys, "path", list(sys.path))

        mod, has_batch, reason = prep._probe_caelum_backend(fake_repo)
        assert mod is None and has_batch is False
        assert "unavailable" in reason.lower()
        assert str(fake_repo) not in sys.path

        # Even when native backend succeeds, restore_sys_path=True keeps sys.path clean.
        (pkg / "_native.py").write_text(
            "def get_backend():\n    return object()\n", encoding="utf-8"
        )
        for mod_name in ("caelum", "caelum.engine", "caelum._native"):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
        mod2, _hb2, reason2 = prep._probe_caelum_backend(fake_repo, restore_sys_path=True)
        assert mod2 is not None and reason2 == "ok"
        assert str(fake_repo) not in sys.path

    def test_ocio_transform_strict_raises_and_mock_succeeds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        arr = np.ones((4, 4, 3), dtype=np.float32) * 0.5

        class _NoOcio:
            @classmethod
            def is_available(cls) -> bool:
                return False

        monkeypatch.setitem(
            sys.modules,
            "caelum.color.ocio_processor",
            SimpleNamespace(OcioProcessor=_NoOcio),
        )
        assert apply_ocio_transform(arr, "sRGB", "ACEScg", strict=False) is None
        with pytest.raises(BackendUnavailableError) as exc_info:
            ocio_color_transform(arr, "sRGB", "ACEScg", strict=True)
        assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

        class _FakeOcio:
            def __init__(self, config_path: str | None = None) -> None:
                self.config_path = config_path

            @classmethod
            def is_available(cls) -> bool:
                return True

            def transform(self, image: np.ndarray, src: str, dst: str) -> np.ndarray:
                return (image * 2.0).astype(np.float32)

        monkeypatch.setitem(
            sys.modules,
            "caelum.color.ocio_processor",
            SimpleNamespace(OcioProcessor=_FakeOcio),
        )
        out = apply_ocio_transform(arr, "Linear", "ACEScg", strict=True)
        assert out is not None
        np.testing.assert_allclose(out, arr * 2.0)


class TestFulgurBridgeFailClosed:
    """Tests for FulgurHeadlessAovProvider fail-closed NULL rejection & readback."""

    def test_backend_null_always_raises_exit_30(self) -> None:
        class _FakeBackend(IntEnum):
            VULKAN = 0
            NULL = 3

        for bad_backend in (_FakeBackend.NULL, 3, "null", "Backend.NULL"):
            with pytest.raises(BackendUnavailableError) as exc_info:
                FulgurHeadlessAovProvider(backend=bad_backend, lazy=True)
            assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE  # 30

        fake_null_dev = SimpleNamespace(backend=_FakeBackend.NULL)
        with pytest.raises(BackendUnavailableError) as exc2:
            FulgurHeadlessAovProvider(device=fake_null_dev, lazy=True)
        assert exc2.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    def test_missing_fulgur_raises_exit_30(self, monkeypatch: pytest.MonkeyPatch) -> None:
        orig_import = importlib.import_module

        def _deny_fulgur(name: str, package: str | None = None) -> Any:
            if name == "fulgur" or name.startswith("fulgur."):
                raise ImportError("No module named 'fulgur'")
            return orig_import(name, package)

        monkeypatch.setattr(importlib, "import_module", _deny_fulgur)
        assert has_fulgur() is False
        with pytest.raises(BackendUnavailableError) as exc_info:
            FulgurHeadlessAovProvider(backend="vulkan")
        assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    def test_mock_non_null_device_readback_works(self) -> None:
        class _FakeBackend(IntEnum):
            VULKAN = 0
            NULL = 3

        class _FakeRG:
            def readback_aov_ex(self, kind: Any, _dev: Any, w: int, h: int) -> np.ndarray:
                return np.ones((h, w, 3), dtype=np.float32) * float(
                    kind if isinstance(kind, int) else 2
                )

            def readback_pin_float(self, _pin: str, _dev: Any, w: int, h: int) -> np.ndarray:
                return np.full((h, w, 4), 0.75, dtype=np.float32)

        dev = SimpleNamespace(backend=_FakeBackend.VULKAN)
        with FulgurHeadlessAovProvider(
            backend=_FakeBackend.VULKAN, device=dev, render_graph=_FakeRG(), width=16, height=12
        ) as prov:
            aov = prov.readback_aov(1)
            pin = prov.readback_pin("Color")
            assert aov.shape == (12, 16, 3)
            assert pin.shape == (12, 16, 4)
