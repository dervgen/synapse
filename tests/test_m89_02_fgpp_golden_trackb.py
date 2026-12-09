"""Tests for PR-M89-02: Track-B Beauty GT, non-tiled 97f alignment, 4k+1 DatasetConfig, --verify."""

from __future__ import annotations

import json
import shutil
import sys
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.bench.dataset_gen import DatasetConfig, DatasetGenerator
from synapse.errors import BackendUnavailableError, ContractValidationError, ExitCode
from synapse.fgpp.io import import_fgpp
from synapse.fgpp.schema import FGPP_BYTES_PER_PIXEL, FGPP_NUM_CHANNELS, FGPP_SCHEMA_VERSION

import scripts.prepare_datasets as prep
from scripts._prepare_fulgur import (
    _build_long_horizon_97f_from_base,
    _export_software_rasterizer_fallback,
    _sha256_file,
)
from scripts._prepare_verify import _exr_pixel_hash, verify_golden_datasets

REPO_ROOT = Path(__file__).resolve().parent.parent


def _capture_main_synapse(args: list[str]) -> tuple[int, str, str]:
    from synapse.cli import main_synapse

    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = buf_out = StringIO()
    sys.stderr = buf_err = StringIO()
    try:
        code = main_synapse(args)
    except SystemExit as exc:
        code = int(exc.code) if exc.code is not None else 0
    finally:
        sys.stdout, sys.stderr = old_out, old_err
    return code, buf_out.getvalue(), buf_err.getvalue()


class TestTrackBBeautyAndLongHorizon97f:
    """Positive tests for Track-B Beauty GT, non-tiled 97f rendering, and --verify."""

    def test_track_b_17f_and_97f_beauty_gt_non_tiled_and_verify_pass(
        self,
        tmp_path: Path,
    ) -> None:
        pytest.importorskip("OpenEXR", reason="OpenEXR not installed")
        pytest.importorskip("Imath", reason="Imath not installed")
        import Imath
        import OpenEXR

        out_root = tmp_path / "golden"
        dir_17f = out_root / "track_b_fulgur" / "course_102_pbr_17f"
        dir_97f = out_root / "track_b_fulgur" / "course_102_pbr_97f"

        _export_software_rasterizer_fallback(dir_17f, num_frames=17, width=48, height=32)
        _build_long_horizon_97f_from_base(dir_17f, dir_97f, num_frames=97)

        # Verify Track B 17f & 97f both have 15ch FGPP EXRs + paired HALF RGB beauty_XXXXXX.exr
        for seq_dir, expected_n in ((dir_17f, 17), (dir_97f, 97)):
            exr_files = sorted(seq_dir.glob("frame_*.exr"))
            beauty_files = sorted(seq_dir.glob("beauty_*.exr"))
            assert len(exr_files) == expected_n
            assert len(beauty_files) == expected_n

            b_in = OpenEXR.InputFile(str(seq_dir / "beauty_000000.exr"))
            try:
                b_ch = b_in.header()["channels"]
                assert set(b_ch.keys()) == {"R", "G", "B"}
                half_pt = Imath.PixelType(Imath.PixelType.HALF)
                for ch_name in ("R", "G", "B"):
                    assert b_ch[ch_name].type == half_pt
            finally:
                b_in.close()

            meta = json.loads((seq_dir / "metadata.json").read_text(encoding="utf-8"))
            assert meta["has_beauty_gt"] is True
            assert meta["verified_non_tiled"] is True
            assert meta["frames"][0]["beauty_gt_file"] == "beauty_000000.exr"

        # Verify 97f non-tiling (frame 20 != frame 3, frame 17 != frame 0), anchors, and shot cut
        assert _exr_pixel_hash(dir_97f / "frame_000020.exr") != _exr_pixel_hash(
            dir_97f / "frame_000003.exr"
        )
        assert _exr_pixel_hash(dir_97f / "frame_000017.exr") != _exr_pixel_hash(
            dir_97f / "frame_000000.exr"
        )
        assert _exr_pixel_hash(dir_97f / "beauty_000020.exr") != _exr_pixel_hash(
            dir_97f / "beauty_000003.exr"
        )

        meta_97 = json.loads((dir_97f / "metadata.json").read_text(encoding="utf-8"))
        for anchor_idx in (0, 48, 96):
            assert meta_97["frames"][anchor_idx]["is_physical_anchor"] is True
        assert meta_97["frames"][1]["is_physical_anchor"] is False
        assert meta_97["frames"][63]["shot_id"] == 0
        assert meta_97["frames"][64]["shot_id"] == 1

        seq_97 = import_fgpp(dir_97f, lazy=False)
        pos_63 = seq_97.frames[63].camera.position()  # type: ignore[union-attr]
        pos_64 = seq_97.frames[64].camera.position()  # type: ignore[union-attr]
        assert float(np.linalg.norm(pos_64 - pos_63)) > 1.5, "Expected genuine shot cut at t=64"

        # Build manifest and run prepare_datasets.py --verify -> Exit 0
        manifest_datasets: dict[str, Any] = {
            "track_b_course_102_pbr_17f": prep._summarize_sequence(dir_17f, out_root),
            "track_b_course_102_pbr_97f": prep._summarize_sequence(dir_97f, out_root),
        }
        manifest: dict[str, Any] = {
            "schema_version": FGPP_SCHEMA_VERSION,
            "channels_per_frame": FGPP_NUM_CHANNELS,
            "bytes_per_pixel": FGPP_BYTES_PER_PIXEL,
            "datasets": manifest_datasets,
        }
        assert manifest_datasets["track_b_course_102_pbr_17f"]["has_beauty_gt"] is True
        assert manifest_datasets["track_b_course_102_pbr_97f"]["has_beauty_gt"] is True
        assert manifest_datasets["track_b_course_102_pbr_97f"]["verified_non_tiled"] is True

        manifest_path = tmp_path / "golden_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        exit_code = prep.main(
            [
                "--verify",
                "--output-dir",
                str(out_root),
                "--manifest",
                str(manifest_path),
            ]
        )
        assert exit_code == 0

    def test_committed_golden_manifest_schema(self) -> None:
        manifest_path = REPO_ROOT / "data" / "manifests" / "golden_dataset_manifest.json"
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert data["schema_version"] == FGPP_SCHEMA_VERSION
        assert data["channels_per_frame"] == FGPP_NUM_CHANNELS
        assert data["bytes_per_pixel"] == FGPP_BYTES_PER_PIXEL
        datasets = data["datasets"]
        for key in (
            "track_b_course_102_pbr_17f",
            "track_b_course_102_pbr_97f",
            "track_a_cornell_spheres_17f",
        ):
            rec = datasets[key]
            assert rec["num_frames"] >= 1 and (rec["num_frames"] - 1) % 4 == 0
            assert rec["has_beauty_gt"] is True
            assert rec["verified_non_tiled"] is True
            assert len(rec["metadata_sha256"]) == 64
            assert len(rec["frame_000000_sha256"]) == 64


class TestNegM8902:
    """Negative gate NEG-M89-02 assertions."""

    @pytest.mark.parametrize("bad_frames", [0, -1, 2, 4, 10, 60, 96])
    def test_dataset_config_rejects_non_4k_plus_1(self, bad_frames: int) -> None:
        with pytest.raises(ContractValidationError) as exc_info:
            DatasetConfig(num_frames=bad_frames)
        assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR
        assert int(exc_info.value.exit_code) == 10
        assert "4k + 1" in str(exc_info.value)

    def test_dataset_config_defaults(self) -> None:
        cfg = DatasetConfig()
        assert cfg.num_frames == 17
        assert cfg.strict_exr is True

    def test_cli_generate_rejects_60_frames_exit_10(self, tmp_path: Path) -> None:
        code, out, _err = _capture_main_synapse(
            [
                "--json",
                "generate",
                "--model",
                "cube",
                "--frames",
                "60",
                "--res",
                "32",
                "--out",
                str(tmp_path / "bad_60"),
            ]
        )
        assert code == int(ExitCode.CONTRACT_ERROR) == 10
        payload = json.loads(out)
        assert payload["exit_code"] == 10
        assert "agent_fix_hint" in payload

    def test_verify_rejects_tiled_long_sequence_frame20_eq_frame3(
        self,
        tmp_path: Path,
    ) -> None:
        pytest.importorskip("OpenEXR", reason="OpenEXR not installed")
        out_root = tmp_path / "tiled_golden"
        dir_17f = out_root / "track_b_fulgur" / "course_102_pbr_17f"
        dir_21f = out_root / "track_b_fulgur" / "course_102_pbr_21f"

        _export_software_rasterizer_fallback(dir_17f, num_frames=17, width=32, height=24)
        _build_long_horizon_97f_from_base(dir_17f, dir_21f, num_frames=21)

        # Simulate the legacy idx % 17 tiling bug by overwriting frame 20 with frame 3
        shutil.copy2(dir_21f / "frame_000003.exr", dir_21f / "frame_000020.exr")
        shutil.copy2(dir_21f / "beauty_000003.exr", dir_21f / "beauty_000020.exr")

        manifest = {
            "schema_version": FGPP_SCHEMA_VERSION,
            "channels_per_frame": FGPP_NUM_CHANNELS,
            "bytes_per_pixel": FGPP_BYTES_PER_PIXEL,
            "datasets": {
                "track_b_course_102_pbr_97f": {
                    "scene_id": "fulgur_course102_97f",
                    "relative_path": "track_b_fulgur/course_102_pbr_21f",
                    "num_frames": 21,
                    "fps": 24.0,
                    "resolution": [32, 24],
                    "has_beauty_gt": True,
                    "verified_non_tiled": True,
                    "metadata_sha256": _sha256_file(dir_21f / "metadata.json"),
                    "frame_000000_sha256": _sha256_file(dir_21f / "frame_000000.exr"),
                }
            },
        }
        manifest_path = tmp_path / "tiled_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        code, report = verify_golden_datasets(out_root, manifest_path)
        assert code == int(ExitCode.CONTRACT_ERROR) == 10
        assert report["ok"] is False
        assert any("anti-tiling" in err.lower() for err in report["errors"])

    def test_verify_exits_20_on_sha256_mismatch_or_missing_beauty(
        self,
        tmp_path: Path,
    ) -> None:
        pytest.importorskip("OpenEXR", reason="OpenEXR not installed")
        out_root = tmp_path / "tampered"
        dir_17f = out_root / "track_b_fulgur" / "course_102_pbr_17f"
        _export_software_rasterizer_fallback(dir_17f, num_frames=17, width=32, height=24)

        ds_map: dict[str, Any] = {
            "track_b_course_102_pbr_17f": prep._summarize_sequence(dir_17f, out_root),
        }
        manifest: dict[str, Any] = {
            "schema_version": FGPP_SCHEMA_VERSION,
            "channels_per_frame": FGPP_NUM_CHANNELS,
            "bytes_per_pixel": FGPP_BYTES_PER_PIXEL,
            "datasets": ds_map,
        }
        manifest_path = tmp_path / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        # 1. Remove a paired beauty file -> Exit 20
        beauty_last = dir_17f / "beauty_000016.exr"
        saved_bytes = beauty_last.read_bytes()
        beauty_last.unlink()
        code_missing, report_missing = verify_golden_datasets(out_root, manifest_path)
        assert code_missing == int(ExitCode.RESOURCE_MISSING) == 20
        assert any("beauty" in e.lower() for e in report_missing["errors"])

        # Restore beauty, tamper frame_000000_sha256 in manifest -> Exit 20
        beauty_last.write_bytes(saved_bytes)
        ds_map["track_b_course_102_pbr_17f"]["frame_000000_sha256"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        code_hash, report_hash = verify_golden_datasets(out_root, manifest_path)
        assert code_hash == int(ExitCode.RESOURCE_MISSING) == 20
        assert any("frame_000000_sha256" in e for e in report_hash["errors"])

    def test_missing_openexr_strict_raises_30_and_allow_npz_only_records_false(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        pytest.importorskip("cv2", reason="cv2 not installed")
        pytest.importorskip("PIL", reason="Pillow not installed")

        monkeypatch.setitem(sys.modules, "OpenEXR", None)
        monkeypatch.setitem(sys.modules, "Imath", None)

        # strict_exr=True (default) -> BackendUnavailableError(30)
        cfg_strict = DatasetConfig(
            model_name="cube",
            trajectory_type="orbit",
            num_frames=5,
            width=32,
            height=32,
            output_dir=tmp_path / "strict_out",
            strict_exr=True,
        )
        with pytest.raises(BackendUnavailableError) as exc_info:
            DatasetGenerator(cfg_strict).generate()
        assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE
        assert int(exc_info.value.exit_code) == 30
        assert "synapse[image]" in exc_info.value.agent_fix_hint

        # strict_exr=False -> writes .npz and sets manifest["exr_exported"] = False
        out_npz = tmp_path / "npz_only_out"
        cfg_npz = DatasetConfig(
            model_name="cube",
            trajectory_type="orbit",
            num_frames=5,
            width=32,
            height=32,
            output_dir=out_npz,
            strict_exr=False,
        )
        DatasetGenerator(cfg_npz).generate()
        manifest = json.loads((out_npz / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["exr_exported"] is False
        assert (out_npz / "fgpp" / "frame_0000.npz").is_file()
        assert not (out_npz / "fgpp" / "frame_000000.exr").exists()

        # CLI --allow-npz-only flag maps to strict_exr=False
        out_cli = tmp_path / "cli_npz_only"
        code, out, _err = _capture_main_synapse(
            [
                "--json",
                "generate",
                "--model",
                "cube",
                "--frames",
                "5",
                "--res",
                "32",
                "--out",
                str(out_cli),
                "--allow-npz-only",
            ]
        )
        assert code == 0
        payload = json.loads(out)
        assert payload["strict_exr"] is False
        cli_manifest = json.loads((out_cli / "manifest.json").read_text(encoding="utf-8"))
        assert cli_manifest["exr_exported"] is False


def test_prepare_fulgur_and_prepare_datasets_loc_budgets_and_reexports() -> None:
    """PR fix/m89-hardening: _prepare_fulgur <= 750 LOC, prepare_datasets <= 320 LOC, re-exports intact."""
    import scripts._prepare_fulgur as pf
    import scripts._prepare_fulgur_helpers as pfh
    import scripts._prepare_verify as pv

    fulgur_lines = len(
        (REPO_ROOT / "scripts" / "_prepare_fulgur.py").read_text(encoding="utf-8").splitlines()
    )
    datasets_lines = len(
        (REPO_ROOT / "scripts" / "prepare_datasets.py").read_text(encoding="utf-8").splitlines()
    )
    assert fulgur_lines <= 750, f"scripts/_prepare_fulgur.py exceeds 750 LOC ({fulgur_lines})"
    assert datasets_lines <= 320, f"scripts/prepare_datasets.py exceeds 320 LOC ({datasets_lines})"

    for sym in (
        "_sha256_file",
        "_write_beauty_exr",
        "_inject_frame_sha256s",
        "_ensure_track_b_beauty_gt",
        "_track_b_camera_pose",
        "_run_subprocess_with_pgkill",
        "_export_software_rasterizer_fallback",
        "_build_box_mesh_arrays",
        "_compute_lookat_view_and_vulkan_proj",
    ):
        assert getattr(pf, sym) is getattr(pfh, sym)
    assert prep._summarize_sequence is pv._summarize_sequence
