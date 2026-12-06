"""Compatibility tests for caelum-core ``fgpp.v1`` Track-A exports and prepare_datasets.py."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.cli import main_synapse
from synapse.errors import ContractValidationError, ExitCode
from synapse.fgpp import FGPPSequence, import_fgpp, normalize_fgpp_metadata_dict


def _write_4digit_caelum_v1_dir(
    out_dir: Path,
    *,
    num_frames: int = 2,
    w: int = 48,
    h: int = 32,
    include_explicit_file: bool = True,
    explicit_file_override: str | None = None,
) -> tuple[Path, np.ndarray, np.ndarray]:
    """Synthesise an on-disk caelum-core ``fgpp.v1`` directory with 4-digit EXRs."""
    Imath = pytest.importorskip("Imath")
    OpenEXR = pytest.importorskip("OpenEXR")

    out_dir.mkdir(parents=True, exist_ok=True)
    # Non-trivial rigid view matrix in SO(3)
    theta = 0.35
    R = np.array(
        [
            [math.cos(theta), 0.0, math.sin(theta)],
            [0.0, 1.0, 0.0],
            [-math.sin(theta), 0.0, math.cos(theta)],
        ],
        dtype=np.float64,
    )
    t = np.array([1.25, -0.5, -4.0], dtype=np.float64)
    view_row = np.eye(4, dtype=np.float64)
    view_row[:3, :3] = R
    view_row[:3, 3] = t

    fov_deg = 50.0
    sy = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    sx = sy * (float(h) / float(w))
    near, far = 0.2, 200.0
    proj_row = np.array(
        [
            [sx, 0.0, 0.0, 0.0],
            [0.0, sy, 0.0, 0.0],
            [0.0, 0.0, -(far + near) / (far - near), -2.0 * far * near / (far - near)],
            [0.0, 0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )

    frames_meta: list[dict[str, Any]] = []
    for idx in range(num_frames):
        fname = f"frame_{idx:04d}.exr"
        exr_path = out_dir / fname

        header = OpenEXR.Header(w, h)
        header["compression"] = Imath.Compression(Imath.Compression.ZIP_COMPRESSION)
        half_pt = Imath.Channel(Imath.PixelType(Imath.PixelType.HALF))
        float_pt = Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))
        uint_pt = Imath.Channel(Imath.PixelType(Imath.PixelType.UINT))
        header["channels"] = {
            "BaseColor.B": half_pt,
            "BaseColor.G": half_pt,
            "BaseColor.R": half_pt,
            "CameraLinearDepth.Z": float_pt,
            "Cryptomatte.ID": uint_pt,
            "DirectRadiance.B": half_pt,
            "DirectRadiance.G": half_pt,
            "DirectRadiance.R": half_pt,
            "MotionVector.X": half_pt,
            "MotionVector.Y": half_pt,
            "RoughnessMetallic.G": half_pt,
            "RoughnessMetallic.R": half_pt,
            "WorldNormal.X": half_pt,
            "WorldNormal.Y": half_pt,
            "WorldNormal.Z": half_pt,
        }
        rng = np.random.default_rng(77 + idx)
        base = rng.uniform(0.1, 0.9, (h, w, 3)).astype(np.float16)
        depth = rng.uniform(1.0, 25.0, (h, w)).astype(np.float32)
        crypto = rng.integers(1, 2**31, (h, w), dtype=np.uint32)
        rad = rng.uniform(0.0, 2.0, (h, w, 3)).astype(np.float16)
        mv = rng.uniform(-0.1, 0.1, (h, w, 2)).astype(np.float16)
        rm = rng.uniform(0.05, 0.95, (h, w, 2)).astype(np.float16)
        nrm = np.zeros((h, w, 3), dtype=np.float32)
        nrm[..., 1] = 1.0
        nrm_h = nrm.astype(np.float16)

        out_exr = OpenEXR.OutputFile(str(exr_path), header)
        out_exr.writePixels(
            {
                "BaseColor.B": base[..., 2].tobytes(),
                "BaseColor.G": base[..., 1].tobytes(),
                "BaseColor.R": base[..., 0].tobytes(),
                "CameraLinearDepth.Z": depth.tobytes(),
                "Cryptomatte.ID": crypto.tobytes(),
                "DirectRadiance.B": rad[..., 2].tobytes(),
                "DirectRadiance.G": rad[..., 1].tobytes(),
                "DirectRadiance.R": rad[..., 0].tobytes(),
                "MotionVector.X": mv[..., 0].tobytes(),
                "MotionVector.Y": mv[..., 1].tobytes(),
                "RoughnessMetallic.G": rm[..., 1].tobytes(),
                "RoughnessMetallic.R": rm[..., 0].tobytes(),
                "WorldNormal.X": nrm_h[..., 0].tobytes(),
                "WorldNormal.Y": nrm_h[..., 1].tobytes(),
                "WorldNormal.Z": nrm_h[..., 2].tobytes(),
            }
        )
        out_exr.close()

        fr_entry: dict[str, Any] = {
            "frame_index": idx,
            "world_to_camera": view_row.reshape(-1).tolist(),
            "projection_matrix": proj_row.reshape(-1).tolist(),
        }
        if include_explicit_file:
            fr_entry["file"] = (
                explicit_file_override if explicit_file_override is not None else fname
            )
        frames_meta.append(fr_entry)

    # Caelum fgpp.v1 omits top-level resolution, num_frames, total_frames
    meta = {
        "schema_version": "fgpp.v1",
        "scene_id": "caelum_v1_compat",
        "frames": frames_meta,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir, view_row, proj_row


class TestCaelumFgppV1Normalization:
    """Tests for normalize_fgpp_metadata_dict and metadata compatibility."""

    def test_normalize_fgpp_v1_transposes_row_major_and_infers_fov(self) -> None:
        view_row = np.array(
            [
                [0.0, 0.0, 1.0, 3.0],
                [0.0, 1.0, 0.0, -2.0],
                [-1.0, 0.0, 0.0, 5.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        sy = 1.0 / math.tan(math.radians(50.0) * 0.5)
        sx = sy * (480.0 / 640.0)
        proj_row = np.diag([sx, sy, -1.0, 1.0])

        raw = {
            "schema_version": "fgpp.v1",
            "frames": [
                {
                    "frame_index": 0,
                    "file": "frame_0000.exr",
                    "world_to_camera": view_row.reshape(-1).tolist(),
                    "projection_matrix": proj_row.reshape(-1).tolist(),
                }
            ],
        }
        norm = normalize_fgpp_metadata_dict(raw)
        assert norm["schema_version"] == "fgpp.v1.0"
        assert norm["original_schema_version"] == "fgpp.v1"
        assert norm["num_frames"] == 1
        assert norm["total_frames"] == 1
        fr = norm["frames"][0]
        np.testing.assert_allclose(
            np.asarray(fr["view_matrix_col_major"]).reshape(4, 4).T,
            view_row,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            np.asarray(fr["proj_matrix_col_major"]).reshape(4, 4).T,
            proj_row,
            atol=1e-12,
        )
        assert fr["fov_y_deg"] == pytest.approx(50.0, abs=1e-6)
        assert fr["file"] == "frame_0000.exr"

    def test_normalize_rejects_unknown_schema_version(self) -> None:
        with pytest.raises(ContractValidationError) as exc_info:
            normalize_fgpp_metadata_dict({"schema_version": "fgpp.v99", "frames": []})
        assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR

    def test_non_so3_world_to_camera_fails_load_metadata(self, tmp_path: Path) -> None:
        bad_view = np.diag([2.0, 2.0, 2.0, 1.0]).reshape(-1).tolist()
        meta = {
            "schema_version": "fgpp.v1",
            "frames": [{"frame_index": 0, "world_to_camera": bad_view}],
        }
        seq_dir = tmp_path / "bad_so3_v1"
        seq_dir.mkdir()
        (seq_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        with pytest.raises(ContractValidationError, match="determinant"):
            FGPPSequence.load_metadata(seq_dir)


class TestCaelumFgppV1ExrAndCli:
    """Tests for 4-digit EXR resolution, dataWindow backfill, and CLI validation."""

    def test_import_4digit_caelum_v1_with_explicit_file_and_backfill(self, tmp_path: Path) -> None:
        seq_dir, view_row, _ = _write_4digit_caelum_v1_dir(
            tmp_path / "caelum_explicit", num_frames=2, w=48, h=32, include_explicit_file=True
        )
        seq = import_fgpp(seq_dir, lazy=False)
        assert isinstance(seq, FGPPSequence)
        assert len(seq.frames) == 2
        cam = seq.frames[0].camera
        assert cam.width == 48
        assert cam.height == 32
        assert cam.fov_degrees == pytest.approx(50.0, abs=1e-3)
        expected_fy = 16.0 / math.tan(math.radians(50.0) * 0.5)
        assert cam.fy == pytest.approx(expected_fy, abs=1e-3)
        assert cam.fx == pytest.approx(expected_fy, abs=1e-3)
        np.testing.assert_allclose(cam.view_matrix, view_row, atol=1e-12)
        assert seq.frames[0].cryptomatte_id is not None
        assert seq.frames[0].cryptomatte_id.dtype == np.uint32

        lazy_iter = import_fgpp(seq_dir, lazy=True)
        assert not isinstance(lazy_iter, FGPPSequence)
        lazy_frames = list(lazy_iter)
        assert len(lazy_frames) == 2
        assert lazy_frames[1].camera.width == 48

    def test_import_4digit_fallback_without_explicit_file(self, tmp_path: Path) -> None:
        seq_dir, _, _ = _write_4digit_caelum_v1_dir(
            tmp_path / "caelum_fallback", num_frames=2, w=40, h=30, include_explicit_file=False
        )
        seq = import_fgpp(seq_dir, lazy=False)
        assert isinstance(seq, FGPPSequence)
        assert len(seq.frames) == 2
        assert seq.frames[0].camera.width == 40
        assert seq.frames[0].camera.height == 30

    def test_cli_fgpp_validate_accepts_fgpp_v1(self, tmp_path: Path, capsys: Any) -> None:
        seq_dir, _, _ = _write_4digit_caelum_v1_dir(tmp_path / "caelum_cli", num_frames=2)
        code = main_synapse(["--json", "fgpp", "validate", str(seq_dir), "--check-exr"])
        captured = capsys.readouterr()
        assert code == 0, captured.err
        payload = json.loads(captured.out)
        assert payload["valid"] is True
        assert payload["exr_validated"] is True
        assert payload["num_frames"] == 2

    @pytest.mark.parametrize(
        "bad_rel",
        ["../escape.exr", "/abs/path.exr", "subdir/frame_0000.exr", "..\\win.exr"],
    )
    def test_path_traversal_file_entry_rejected_with_contract_error(
        self, tmp_path: Path, bad_rel: str
    ) -> None:
        seq_dir, _, _ = _write_4digit_caelum_v1_dir(
            tmp_path / "traversal",
            num_frames=1,
            include_explicit_file=True,
            explicit_file_override=bad_rel,
        )
        with pytest.raises(ContractValidationError) as exc_info:
            import_fgpp(seq_dir, lazy=False)
        assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR

    @pytest.mark.parametrize("vulkan_y_flip", [False, True])
    def test_backfill_and_load_metadata_agree_on_off_axis_and_vulkan_y_flip(
        self, tmp_path: Path, vulkan_y_flip: bool
    ) -> None:
        """io._backfill_camera_from_data_window matches FGPPSequence.load_metadata for p02!=0 and p11<0."""
        from synapse.fgpp.frame import CameraParams

        w, h = 64, 48
        fx, fy, cx, cy = 72.0, 68.0, 27.5, 29.25
        base_cam = CameraParams(
            fx=fx, fy=fy, cx=cx, cy=cy, width=w, height=h, z_near=0.2, z_far=200.0
        )
        proj_row = base_cam.projection_matrix()
        if vulkan_y_flip:
            # Flip clip-space Y row (negates p11 and p12) and remap z to [0, 1].
            proj_row[1, :] *= -1.0
            proj_row[2, 2] = -200.0 / (200.0 - 0.2)
            proj_row[2, 3] = -(200.0 * 0.2) / (200.0 - 0.2)

        seq_dir, _, _ = _write_4digit_caelum_v1_dir(
            tmp_path / f"off_axis_flip_{vulkan_y_flip}",
            num_frames=1,
            w=w,
            h=h,
            include_explicit_file=True,
        )
        meta_path = seq_dir / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        # Strip explicit camera dict & width/height so both load_metadata and import_fgpp backfill run.
        meta.pop("width", None)
        meta.pop("height", None)
        meta.pop("resolution", None)
        meta["frames"][0]["projection_matrix"] = proj_row.reshape(-1).tolist()
        meta["frames"][0].pop("fov_y_deg", None)
        meta["frames"][0].pop("fov_degrees", None)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        meta_seq = FGPPSequence.load_metadata(seq_dir)
        # load_metadata sees 0x0 initially, resolves cx/cy ratio once size is known via extract helper;
        # import_fgpp(lazy=False) must recover exact (fx, fy, cx, cy) from EXR dataWindow + proj_matrix.
        assert meta_seq.num_frames == 1
        loaded_seq = import_fgpp(seq_dir, lazy=False)
        assert isinstance(loaded_seq, FGPPSequence)
        cam = loaded_seq.frames[0].camera
        assert cam.width == w and cam.height == h
        assert cam.fx == pytest.approx(fx, abs=1e-4)
        assert cam.fy == pytest.approx(fy, abs=1e-4)
        assert cam.cx == pytest.approx(cx, abs=1e-4)
        assert cam.cy == pytest.approx(cy, abs=1e-4)


class TestPrepareDatasetsTrackACaelumProbe:
    """Tests for prepare_datasets.py 3-tier Track-A routing and fail-closed gates."""

    def test_require_real_caelum_flags_fail_closed(self, tmp_path: Path, monkeypatch: Any) -> None:
        import scripts.prepare_datasets as prep

        monkeypatch.setattr(
            prep, "_probe_caelum_backend", lambda _repo: (None, False, "no _caelum_core")
        )
        with pytest.raises(SystemExit) as exc1:
            prep._export_caelum_track_a_17f(
                tmp_path,
                tmp_path / "out1",
                num_frames=1,
                width=32,
                height=24,
                require_real_caelum=True,
            )
        assert exc1.value.code == int(ExitCode.BACKEND_UNAVAILABLE)

        with pytest.raises(SystemExit) as exc2:
            prep._export_caelum_track_a_17f(
                tmp_path,
                tmp_path / "out2",
                num_frames=1,
                width=32,
                height=24,
                require_full_caelum_fgpp=True,
            )
        assert exc2.value.code == int(ExitCode.NOT_IMPLEMENTED)

    def test_tier_a2_never_requests_material_id_and_marks_honest_provenance(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        pytest.importorskip("OpenEXR")
        import scripts.prepare_datasets as prep

        recorded_aovs: list[list[str]] = []

        class _FakeFilm:
            def __init__(self, w: int, h: int) -> None:
                self._w = w
                self._h = h

            def get_hdr_image(self) -> np.ndarray:
                return np.full((self._h, self._w, 3), 0.75, dtype=np.float32)

            def has_aov(self, name: str) -> bool:
                return name in {"albedo", "normal", "depth", "direct_radiance"}

            def get_aov(self, name: str) -> np.ndarray:
                if name == "depth":
                    return np.full((self._h, self._w), 3.0, dtype=np.float32)
                if name == "normal":
                    arr = np.zeros((self._h, self._w, 3), dtype=np.float32)
                    arr[..., 1] = 1.0
                    return arr
                return np.full((self._h, self._w, 3), 0.5, dtype=np.float32)

        class _FakeVec3:
            def __init__(self, x: float, y: float, z: float) -> None:
                self.xyz = (x, y, z)

        class _FakePinholeCamera:
            @classmethod
            def from_look_at(cls, **_kwargs: Any) -> object:
                return object()

        class _FakeScene:
            def __init__(self, camera: Any = None) -> None:
                self.camera = camera

            def add_material(self, _bsdf: Any) -> int:
                return 0

            def add_sphere(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            def add_triangle(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            def add_light(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            def build_bvh(self) -> None:
                pass

        class _FakeDisneyBSDF:
            def __init__(self, **_kwargs: Any) -> None:
                pass

        class _FakePointLight:
            def __init__(self, **_kwargs: Any) -> None:
                pass

        class _FakeRenderConfig:
            def __init__(
                self, width: int, height: int, aovs: list[str] | None = None, **_kw: Any
            ) -> None:
                self.width = width
                self.height = height
                recorded_aovs.append(list(aovs or []))

        class _FakeEngine:
            def __init__(self, cfg: _FakeRenderConfig) -> None:
                self.cfg = cfg

            def render(self, _scene: _FakeScene) -> _FakeFilm:
                return _FakeFilm(self.cfg.width, self.cfg.height)

        class _FakeCaelumMod:
            PinholeCamera = _FakePinholeCamera
            Scene = _FakeScene
            DisneyBSDF = _FakeDisneyBSDF
            PointLight = _FakePointLight
            Vec3 = _FakeVec3
            Engine = _FakeEngine
            RenderConfig = _FakeRenderConfig

        monkeypatch.setattr(
            prep, "_probe_caelum_backend", lambda _repo: (_FakeCaelumMod(), False, "ok")
        )
        out_dir = tmp_path / "caelum_tier_a2"
        res = prep._export_caelum_track_a_17f(
            tmp_path, out_dir, num_frames=2, width=32, height=24, require_real_caelum=True
        )
        assert res["provenance"] == "caelum_engine_beauty_hybrid_fgpp"
        assert len(recorded_aovs) == 2
        for aov_list in recorded_aovs:
            assert "material_id" not in {a.lower() for a in aov_list}
            assert "MaterialId" not in aov_list
        meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
        assert meta["provenance"] == "caelum_engine_beauty_hybrid_fgpp"
        assert (out_dir / "beauty_000000.exr").is_file()
        assert (out_dir / "frame_000000.exr").is_file()

    @pytest.mark.external_data
    def test_tier_a1_caelum_batch_session_live_or_skip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Tier A1 probes caelum.engine.FGPPBatchSession, bakes 15ch EXR + beauty GT, and passes CLI validate."""
        import sys as _sys

        from synapse.cli import main as cli_main
        from synapse.fgpp.io import import_fgpp

        import scripts.prepare_datasets as prep

        pytest.importorskip("OpenEXR")
        monkeypatch.setattr(_sys, "path", list(_sys.path))
        caelum_repo = Path(__file__).resolve().parents[2] / "caelum-core"
        caelum_mod, has_batch, reason = prep._probe_caelum_backend(
            caelum_repo, restore_sys_path=True
        )
        if caelum_mod is None or not has_batch:
            pytest.skip(f"Live caelum FGPPBatchSession unavailable: {reason}")
        if str(caelum_repo) not in _sys.path and (caelum_repo / "caelum").is_dir():
            monkeypatch.syspath_prepend(str(caelum_repo))

        out_dir = tmp_path / "caelum_tier_a1"
        res = prep._export_caelum_track_a_17f(
            caelum_repo,
            out_dir,
            num_frames=3,
            width=48,
            height=32,
            require_real_caelum=True,
            require_full_caelum_fgpp=True,
        )
        assert res["provenance"] == "caelum_path_tracer"
        meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
        assert meta["provenance"] == "caelum_path_tracer"
        assert meta["channels"]["bytes_per_pixel"] == 34
        assert (out_dir / "beauty_000000.exr").is_file()

        seq = import_fgpp(out_dir, lazy=False)
        assert isinstance(seq, FGPPSequence)
        assert seq.num_frames == 3
        f1 = seq.frames[1]
        assert f1.depth is not None and float(np.min(f1.depth)) > 0.0
        assert f1.world_normal is not None
        norms = np.linalg.norm(f1.world_normal.astype(np.float32), axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-2)
        assert f1.roughness_metallic is not None and float(np.max(f1.roughness_metallic)) > 0.05
        assert f1.motion_vector is not None and float(np.max(np.abs(f1.motion_vector))) > 1e-4
        assert f1.cryptomatte_id is not None and len(np.unique(f1.cryptomatte_id)) >= 2

        rc = cli_main(["fgpp", "validate", str(out_dir), "--check-exr", "--json"])
        assert rc == 0
