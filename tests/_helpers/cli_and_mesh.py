# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Reusable CLI capture, unit-cube mesh, and PNG fixture helpers for Synapse test suites."""

from __future__ import annotations

import io
from collections.abc import Sequence
from contextlib import redirect_stderr, redirect_stdout

import numpy as np
from synapse.cli import main_synapse
from synapse.io.png import encode_png_stdlib


def capture_synapse_cli(argv: Sequence[str]) -> tuple[int, str, str]:
    """Invoke :func:`synapse.cli.main_synapse` and return ``(exit_code, stdout, stderr)``."""
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with redirect_stdout(out_buf), redirect_stderr(err_buf):
        rc = main_synapse(list(argv))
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
