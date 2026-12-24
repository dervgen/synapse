"""RFC 0160 CompiledSceneProgram -> fulgur.App.show() preview bridge tests (PLAN-0315 PR-315-03)."""

from __future__ import annotations

import importlib.util

import pytest
from synapse.bridge.fulgur_bridge import (
    compile_stage_for_fulgur_preview,
    show_program_via_fulgur,
)
from synapse.errors import BackendUnavailableError


def test_show_program_via_fulgur_rejects_null_backend_by_default() -> None:
    with pytest.raises(BackendUnavailableError):
        show_program_via_fulgur(b"dummy", backend="null")


@pytest.mark.skipif(
    importlib.util.find_spec("aether") is None or importlib.util.find_spec("fulgur") is None,
    reason="aether-py>=0.50.1 and fulgur>=1.53.1 required for live preview E2E",
)
def test_compile_and_show_program_via_fulgur_zero_callbacks() -> None:
    from aether.scene import CameraIR, CameraProjection, OpenPBRBSDF
    from aether.scene import Scene as AetherScene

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

    prog = compile_stage_for_fulgur_preview(
        scene, name="SynapsePreviewTest", fps=24.0, duration_sec=1.0
    )
    assert len(prog.manifest_sha256) == 64

    report = show_program_via_fulgur(
        prog,
        title="SynapsePreviewTest",
        width=64,
        height=64,
        backend="null",
        max_frames=3,
        headless=True,
        hud="none",
        allow_null_for_test=True,
    )
    assert report["frames_executed"] == 3
    assert report["python_callback_invocations"] == 0
    assert report["manifest_sha256"] == prog.manifest_sha256
    assert report["renderer_provenance"] == "fulgur_app_show_rfc0160"
