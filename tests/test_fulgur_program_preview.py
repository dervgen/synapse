"""RFC 0160 CompiledSceneProgram -> fulgur.App.show() preview bridge tests (PLAN-0315 + Wave R)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from synapse.bridge import (
    compile_stage_for_fulgur_preview,
    show_program_via_fulgur,
)
from synapse.cli import main_synapse
from synapse.errors import BackendUnavailableError, ContractValidationError


def test_show_program_via_fulgur_rejects_null_backend_by_default() -> None:
    with pytest.raises(BackendUnavailableError):
        show_program_via_fulgur(b"dummy", backend="null")


def test_show_program_via_fulgur_rejects_invalid_dimensions_and_hud() -> None:
    with pytest.raises(ContractValidationError):
        show_program_via_fulgur(b"dummy", width=0, height=64, allow_null_for_test=True)
    with pytest.raises(ContractValidationError):
        show_program_via_fulgur(b"dummy", width=64, height=-1, allow_null_for_test=True)
    with pytest.raises(ContractValidationError):
        show_program_via_fulgur(
            b"dummy", width=64, height=64, hud="bogus", allow_null_for_test=True
        )
    with pytest.raises(ContractValidationError):
        show_program_via_fulgur(
            b"dummy", width=64, height=64, max_frames=-1, allow_null_for_test=True
        )


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


@pytest.mark.skipif(
    not (_has_module("aether.scene") and _has_module("fulgur")),
    reason="aether.scene and fulgur Python control-plane retired per RFC 0168 (replaced by Go SDK)",
)
def test_compile_and_show_program_via_fulgur_zero_callbacks(tmp_path: Path) -> None:
    from aether.scene import CameraIR, CameraProjection, OpenPBRBSDF
    from aether.scene import Scene as AetherScene
    from fulgur import Backend, Device

    scene = AetherScene("SynapsePreviewTest")
    mat = scene.add_material(OpenPBRBSDF(name="Mat", base_color=(0.7, 0.5, 0.3)))
    scene.add_sphere(center=(0.0, 0.0, 0.0), radius=0.5, material=mat, name="PreviewBall")
    cam = CameraIR()
    cam.name = "Cam"
    cam.projection = CameraProjection.PERSPECTIVE
    cam.yfov = 1.0
    cam.znear = 0.1
    cam.zfar = 100.0
    scene.set_camera(cam, position=(0.0, 0.5, 2.5), target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0))

    # 1. Stage/Scene input applies fps/duration_sec cleanly
    prog = compile_stage_for_fulgur_preview(scene, fps=30.0, duration_sec=2.0)
    assert len(prog.manifest_sha256) == 64

    # 2. R315R-01: .asir file Path round-trip via CompiledSceneProgram.load()
    asir_path = tmp_path / "preview.asir"
    prog.save(str(asir_path))
    loaded_from_path = compile_stage_for_fulgur_preview(asir_path)
    assert loaded_from_path.manifest_sha256 == prog.manifest_sha256

    # 3. R315R-01: pre-compiled .asir bytes round-trip via CompiledSceneProgram.from_bytes()
    raw_asir = bytes(prog.asir_bytes())
    loaded_from_bytes = compile_stage_for_fulgur_preview(raw_asir)
    assert loaded_from_bytes.manifest_sha256 == prog.manifest_sha256

    # 4. R315R-01: tampered pre-compiled .asir bytes MUST fail closed (never silently recompiled)
    tampered = bytearray(raw_asir)
    digest_bytes = prog.manifest_sha256.encode("ascii")
    idx = raw_asir.find(digest_bytes)
    if idx >= 0:
        tampered[idx] = ord("0") if tampered[idx] != ord("0") else ord("1")
    else:
        tampered[len(tampered) // 2] ^= 0xFF
    with pytest.raises((ValueError, RuntimeError)):
        compile_stage_for_fulgur_preview(bytes(tampered))

    # 5. Raw SceneIR bytes still compile cleanly
    compiled_from_ir = compile_stage_for_fulgur_preview(
        bytes(scene.to_binary()), fps=24.0, duration_sec=1.0
    )
    assert len(compiled_from_ir.manifest_sha256) == 64

    # 6. R315R-13: caller-supplied Backend.NULL device MUST fail closed when allow_null_for_test=False
    with Device(preferred_backend=Backend.NULL, allow_software_adapter=True) as null_dev:
        with pytest.raises(BackendUnavailableError):
            show_program_via_fulgur(prog, width=64, height=64, device=null_dev, headless=True)

        report = show_program_via_fulgur(
            asir_path,
            title="SynapsePreviewTest",
            width=64,
            height=64,
            device=null_dev,
            max_frames=3,
            headless=True,
            hud="minimal",
            allow_null_for_test=True,
        )
        assert report["frames_executed"] == 3
        assert report["python_callback_invocations"] == 0
        assert report["manifest_sha256"] == prog.manifest_sha256
        assert report["renderer_provenance"] == "fulgur_app_show_rfc0160"

    # 7. R315R-13: CLI `synapse view <file.asir>` wiring
    rc = main_synapse(
        [
            "view",
            str(asir_path),
            "--show",
            "--headless",
            "--backend",
            "null",
            "--allow-null-for-test",
            "--width",
            "64",
            "--height",
            "64",
            "--frames",
            "2",
            "--json",
        ]
    )
    assert rc == 0
