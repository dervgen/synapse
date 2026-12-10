# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Reusable CLI capture, unit-cube mesh, and PNG fixture helpers for Synapse test suites."""

from __future__ import annotations

import io
from collections.abc import Sequence
from contextlib import redirect_stderr, redirect_stdout

import numpy as np
from synapse.cli import main_synapse
from synapse.fgpp.frame import CameraParams, FGPPFrame, FGPPSequence
from synapse.io.png import encode_png_stdlib


def capture_synapse_cli(argv: Sequence[str]) -> tuple[int, str, str]:
    """Invoke :func:`synapse.cli.main_synapse` and return ``(exit_code, stdout, stderr)``."""
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with redirect_stdout(out_buf), redirect_stderr(err_buf):
        try:
            rc = main_synapse(list(argv))
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    return int(rc), out_buf.getvalue(), err_buf.getvalue()


def make_unit_cube_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Return a watertight CCW unit cube ``(vertices[8, 3] float32, faces[12, 3] int32)``."""
    verts = np.array(
        [
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int32,
    )
    return verts, faces


def make_minimal_png_bytes(
    width: int = 8, height: int = 8, rgb: tuple[int, int, int] = (128, 128, 128)
) -> bytes:
    """Create valid solid-color PNG bytes via canonical :func:`synapse.io.png.encode_png_stdlib`."""
    arr = np.empty((height, width, 3), dtype=np.uint8)
    arr[:, :, 0] = rgb[0]
    arr[:, :, 1] = rgb[1]
    arr[:, :, 2] = rgb[2]
    return encode_png_stdlib(arr)


def make_test_camera(
    w: int = 64,
    h: int = 64,
    view_matrix: np.ndarray | None = None,
    *,
    fx: float | None = 100.0,
    fy: float | None = 100.0,
    fov_degrees: float = 60.0,
    z_near: float = 0.1,
    z_far: float = 100.0,
) -> CameraParams:
    """Create a canonical synthetic :class:`CameraParams` for unit tests.

    Pass ``fx=None`` / ``fy=None`` to use ``float(w)`` / ``float(h)``.
    """
    vm = view_matrix if view_matrix is not None else np.eye(4, dtype=np.float64)
    wm = np.linalg.inv(vm) if view_matrix is not None else vm.copy()
    return CameraParams(
        fx=float(w) if fx is None else float(fx),
        fy=float(h) if fy is None else float(fy),
        cx=w / 2.0,
        cy=h / 2.0,
        width=w,
        height=h,
        view_matrix=vm,
        world_matrix=wm,
        fov_degrees=fov_degrees,
        z_near=z_near,
        z_far=z_far,
    )


def make_test_fgpp_sequence(
    n_frames: int = 4,
    h: int = 8,
    w: int = 8,
    view_matrix: np.ndarray | None = None,
    *,
    seed: int = 42,
    scene_id: str = "test",
    fps: float = 24.0,
) -> FGPPSequence:
    """Create a deterministic synthetic :class:`FGPPSequence` with depth, normals & radiance."""
    rng = np.random.RandomState(seed)
    frames: list[FGPPFrame] = []
    for i in range(n_frames):
        cam = make_test_camera(w, h, view_matrix=view_matrix)
        depth = rng.uniform(0.5, 50.0, (h, w)).astype(np.float32)
        wn = rng.randn(h, w, 3).astype(np.float32)
        mag = np.linalg.norm(wn, axis=-1, keepdims=True)
        mag = np.where(mag < 1e-6, 1.0, mag)
        wn = wn / mag
        radiance = rng.uniform(0.0, 2.0, (h, w, 3)).astype(np.float16)
        frames.append(
            FGPPFrame(
                camera=cam,
                depth=depth,
                world_normal=wn,
                direct_radiance=radiance,
                frame_index=i,
            )
        )
    return FGPPSequence(frames=frames, fps=fps, scene_id=scene_id)
