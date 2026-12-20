"""Subprocess client and ``.fmesh.bin`` wire codec for ``@aether//tools:aether_geo_worker``.

Matches the binary wire format defined in upstream
``aether/asset_ir/include/aether/asset_ir/fmesh_wire.h``:

- ``kFMeshMagic = 0x48534D46`` ("FMSH")
- 64-byte packed ``FMeshHeader`` (``<IHHIIII3f3f16s``)
- 16-byte packed ``FMeshStreamDescriptor`` entries (``<HHIII``)
- 16-byte aligned stream payloads (Position, Normal, TexCoord0, Indices)

CRITICAL CONTRACT (``NEG-100-08``):
Upstream ``aether_geo_worker --algorithm quadriflow`` is currently a stub
returning exit code ``1``.  :meth:`AetherGeoWorkerClient.quadriflow` MUST fail
closed with :class:`~synapse.errors.NotImplementedStageError` (exit code ``50``)
whenever the worker returns a stub error or the binary is unavailable — never
silently succeed with exit code ``0``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import (
    BackendUnavailableError,
    ContractValidationError,
    NotImplementedStageError,
)

__all__ = [
    "FMESH_MAGIC",
    "FMESH_VERSION",
    "AetherGeoWorkerClient",
    "FMeshData",
    "read_fmesh_bin",
    "write_fmesh_bin",
]

FMESH_MAGIC: int = 0x48534D46  # "FMSH" little-endian
FMESH_VERSION: int = 2


def _require_aether_asset_ir() -> Any:
    """Import ``aether.asset_ir`` fail-closed for C++ ``.fmesh.bin`` wire I/O."""
    try:
        from aether import asset_ir

        return asset_ir
    except ImportError as exc:
        raise BackendUnavailableError(
            "aether.asset_ir is required for .fmesh.bin I/O (aether-py>=0.38.0).",
            agent_fix_hint="Install aether-py>=0.38.0 from https://pypi.dervgen.com/simple/.",
        ) from exc


@dataclass
class FMeshData:
    """Decoded triangle or polygon mesh payload from a ``.fmesh.bin`` wire file."""

    vertices: np.ndarray  # (V, 3) float32
    faces: np.ndarray  # (F, 3) or (F, 4) int32
    normals: np.ndarray | None = None  # (V, 3) float32
    uvs: np.ndarray | None = None  # (V, 2) float32
    face_counts: np.ndarray | None = None  # (P,) uint32 polygon arities when kFaceCounts present
    poly_indices: np.ndarray | None = None  # (I,) int32 raw flat polygon indices when mixed


def write_fmesh_bin(
    path: str | Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray | None = None,
    uvs: np.ndarray | None = None,
) -> Path:
    """Encode mesh buffers into a binary ``.fmesh.bin`` file via ``aether.asset_ir.save_fmesh``."""
    v = np.ascontiguousarray(vertices, dtype=np.float32)
    f = np.ascontiguousarray(faces, dtype=np.uint32)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ContractValidationError(
            f"Expected vertices with shape (V, 3), got {v.shape}.",
            agent_fix_hint="Provide (V, 3) float32 vertex positions.",
        )
    if f.ndim != 2 or f.shape[1] != 3:
        raise ContractValidationError(
            f"Expected triangle faces with shape (F, 3), got {f.shape}.",
            agent_fix_hint="Triangulate polygon faces to (F, 3) before encoding .fmesh.bin.",
        )
    n_arr: np.ndarray | None = None
    if normals is not None:
        n_arr = np.ascontiguousarray(normals, dtype=np.float32)
        if n_arr.shape != v.shape:
            raise ContractValidationError(
                f"Normals shape {n_arr.shape} must match vertices {v.shape}.",
                agent_fix_hint="Ensure per-vertex normals match vertex count.",
            )
    uv_arr: np.ndarray | None = None
    if uvs is not None:
        uv_arr = np.ascontiguousarray(uvs, dtype=np.float32)
        if uv_arr.shape != (v.shape[0], 2):
            raise ContractValidationError(
                f"UVs shape {uv_arr.shape} must match ({v.shape[0]}, 2).",
                agent_fix_hint="Ensure per-vertex UVs match vertex count.",
            )

    asset_ir = _require_aether_asset_ir()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    asset_ir.save_fmesh(
        str(out_path),
        v.reshape(-1),
        f.reshape(-1),
        normals=n_arr.reshape(-1) if n_arr is not None else None,
        uvs=uv_arr.reshape(-1) if uv_arr is not None else None,
    )
    return out_path


def read_fmesh_bin(path: str | Path) -> FMeshData:
    """Decode a binary ``.fmesh.bin`` file via ``aether.asset_ir.load_fmesh``."""
    p = Path(path)
    if not p.is_file():
        raise ContractValidationError(
            f".fmesh.bin file not found: {p}",
            agent_fix_hint="Verify the binary mesh output path exists.",
        )

    asset_ir = _require_aether_asset_ir()
    try:
        raw = asset_ir.load_fmesh(str(p))
    except Exception as exc:
        raise ContractValidationError(
            f"Failed to decode .fmesh.bin '{p}': {exc}",
            agent_fix_hint="Ensure the file conforms to aether::asset_ir FMeshHeader.",
        ) from exc

    vertices = np.asarray(raw.positions, dtype=np.float32).reshape(-1, 3).copy()
    normals = (
        np.asarray(raw.normals, dtype=np.float32).reshape(-1, 3).copy()
        if raw.normals is not None
        else None
    )
    uvs = (
        np.asarray(raw.uvs, dtype=np.float32).reshape(-1, 2).copy()
        if raw.uvs is not None
        else None
    )
    if raw.indices is None:
        raise ContractValidationError(
            ".fmesh.bin missing required Indices stream.",
            agent_fix_hint="Include semantic_id 8 (Indices) stream.",
        )
    flat_indices = np.asarray(raw.indices, dtype=np.int32).copy()
    face_counts = (
        np.asarray(raw.face_counts, dtype=np.uint32).copy()
        if raw.face_counts is not None
        else None
    )

    poly_indices: np.ndarray | None = None
    if face_counts is not None and len(face_counts) > 0:
        poly_indices = flat_indices
        if bool(np.all(face_counts == 4)):
            faces = flat_indices.reshape(-1, 4).copy()
        elif bool(np.all(face_counts == 3)):
            faces = flat_indices.reshape(-1, 3).copy()
        else:
            tris: list[tuple[int, int, int]] = []
            cursor = 0
            for arity_u32 in face_counts:
                arity = int(arity_u32)
                if arity >= 3:
                    v0 = int(flat_indices[cursor])
                    for k in range(1, arity - 1):
                        tris.append(
                            (v0, int(flat_indices[cursor + k]), int(flat_indices[cursor + k + 1]))
                        )
                cursor += arity
            faces = np.asarray(tris, dtype=np.int32) if tris else np.zeros((0, 3), dtype=np.int32)
    else:
        if len(flat_indices) % 3 != 0:
            raise ContractValidationError(
                f"Triangle index count ({len(flat_indices)}) is not divisible by 3 and no "
                "kFaceCounts stream was present.",
                agent_fix_hint="Include semantic_id 13 (kFaceCounts) for non-triangle meshes.",
            )
        faces = flat_indices.reshape(-1, 3).copy()

    return FMeshData(
        vertices=vertices,
        faces=faces,
        normals=normals,
        uvs=uvs,
        face_counts=face_counts,
        poly_indices=poly_indices,
    )


class AetherGeoWorkerClient:
    """Subprocess client invoking ``@aether//tools:aether_geo_worker`` on ``.fmesh.bin`` files."""

    def __init__(self, worker_bin: str | Path | None = None) -> None:
        self._explicit_bin = Path(worker_bin) if worker_bin is not None else None

    def resolve_binary(self) -> Path:
        """Locate ``aether_geo_worker`` executable or raise BackendUnavailableError (exit 30)."""
        candidates: list[Path] = []
        if self._explicit_bin is not None:
            candidates.append(self._explicit_bin)
        env_bin = os.environ.get("AETHER_GEO_WORKER_BIN")
        if env_bin:
            candidates.append(Path(env_bin))
        aether_root = os.environ.get("AETHER_ROOT")
        if aether_root:
            candidates.append(Path(aether_root) / "bazel-bin" / "tools" / "aether_geo_worker")
        # Sibling checkout relative to synapse
        sibling_aether = Path(__file__).resolve().parents[4] / "aether"
        candidates.append(sibling_aether / "bazel-bin" / "tools" / "aether_geo_worker")

        for cand in candidates:
            if cand.is_file():
                return cand

        which_bin = shutil.which("aether_geo_worker")
        if which_bin:
            return Path(which_bin)

        raise BackendUnavailableError(
            "aether_geo_worker binary not found.",
            agent_fix_hint=(
                "Build '//tools:aether_geo_worker' in ../aether or set AETHER_GEO_WORKER_BIN."
            ),
        )

    def _run_algorithm(
        self,
        algorithm: str,
        vertices: np.ndarray,
        faces: np.ndarray,
        *,
        normals: np.ndarray | None = None,
        uvs: np.ndarray | None = None,
        extra_args: list[str] | None = None,
        params_payload: dict[str, object] | None = None,
        stage_file_params: dict[str, Path] | None = None,
        timeout_s: float = 60.0,
    ) -> FMeshData:
        worker_path = self.resolve_binary()
        with tempfile.TemporaryDirectory(prefix="aether_geo_") as tmp:
            tmp_dir = Path(tmp)
            in_path = tmp_dir / "input.fmesh.bin"
            out_path = tmp_dir / "output.fmesh.bin"
            write_fmesh_bin(in_path, vertices, faces, normals=normals, uvs=uvs)
            cmd = [
                str(worker_path),
                "--algorithm",
                algorithm,
                "--input",
                str(in_path),
                "--output",
                str(out_path),
                "--sandbox-dir",
                str(tmp_dir),
            ]
            if params_payload is not None:
                merged_params: dict[str, object] = dict(params_payload)
                if stage_file_params:
                    for idx, (key, src_path) in enumerate(stage_file_params.items()):
                        src = Path(src_path)
                        if not src.is_file():
                            raise ContractValidationError(
                                f"Required worker parameter file '{key}' not found: {src}",
                                agent_fix_hint="Ensure guide/config file exists before invoking aether_geo_worker.",
                            )
                        staged = tmp_dir / f"param_{idx}_{src.name}"
                        shutil.copyfile(src, staged)
                        merged_params[key] = str(staged)
                cmd.extend(["--params", json.dumps(merged_params)])
            if extra_args:
                cmd.extend(extra_args)

            proc = subprocess.run(  # noqa: S603
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                shell=False,
                check=False,
            )
            if proc.returncode != 0:
                stderr = (proc.stderr or proc.stdout or "").strip()
                if "not implemented" in stderr.lower() or "stub" in stderr.lower():
                    raise NotImplementedStageError(
                        f"aether_geo_worker --algorithm {algorithm} is unimplemented / failed closed "
                        f"(exit_code={proc.returncode}): {stderr or 'contract stub'}",
                        agent_fix_hint=(
                            "Rebuild upstream @aether//tools:aether_geo_worker with RFC 0100 "
                            "remeshCrossFieldQuad support or invoke quad_remesh with strict_native=False."
                        ),
                        details={"algorithm": algorithm, "worker_returncode": proc.returncode},
                    )
                raise ContractValidationError(
                    f"aether_geo_worker --algorithm {algorithm} failed (rc={proc.returncode}): {stderr}",
                    agent_fix_hint="Inspect input mesh topology and aether_geo_worker stderr.",
                )
            return read_fmesh_bin(out_path)

    def remediate(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        *,
        normals: np.ndarray | None = None,
        uvs: np.ndarray | None = None,
        timeout_s: float = 60.0,
    ) -> FMeshData:
        """Run native topology remediation (``--algorithm remediate``)."""
        return self._run_algorithm(
            "remediate",
            vertices,
            faces,
            normals=normals,
            uvs=uvs,
            timeout_s=timeout_s,
        )

    def quadriflow(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        *,
        target_faces: int = 1500,
        normals: np.ndarray | None = None,
        uvs: np.ndarray | None = None,
        guide_curves_path: str | Path | None = None,
        symmetry_axis: str | None = None,
        timeout_s: float = 120.0,
    ) -> FMeshData:
        """Invoke native cross-field quad remeshing (``--algorithm quadriflow``).

        Passes ``--params '{"targetFaceCount": ...}'`` per RFC 0100 / ``aether#729`` and
        optional SYN-RFC-0077 ``guideCurvesPath`` / ``symmetryAxis`` constraints.
        Fails closed with ``NotImplementedStageError`` (exit code ``50``) only when
        running against a legacy stub worker or when the worker binary is unavailable.
        """
        params_payload: dict[str, object] = {"targetFaceCount": int(target_faces)}
        stage_files: dict[str, Path] = {}
        if guide_curves_path is not None:
            gpath = Path(guide_curves_path)
            if gpath.is_file():
                # Stage inside the worker's per-invocation sandbox directory so
                # aether_geo_worker's strict sandbox containment check passes.
                stage_files["guideCurvesPath"] = gpath
            else:
                params_payload["guideCurvesPath"] = str(gpath)
        if symmetry_axis is not None:
            params_payload["symmetryAxis"] = str(symmetry_axis)
        try:
            return self._run_algorithm(
                "quadriflow",
                vertices,
                faces,
                normals=normals,
                uvs=uvs,
                params_payload=params_payload,
                stage_file_params=stage_files or None,
                timeout_s=timeout_s,
            )
        except BackendUnavailableError as exc:
            raise NotImplementedStageError(
                f"Native quadriflow worker unavailable: {exc}",
                agent_fix_hint=(
                    "Build @aether//tools:aether_geo_worker or use reference-only "
                    "quad_remesh(strict_native=False) in tests."
                ),
            ) from exc

    def bevel_creases(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        *,
        bevel_width_mm: float = 2.0,
        bevel_angle_deg: float = 40.0,
        normals: np.ndarray | None = None,
        uvs: np.ndarray | None = None,
        timeout_s: float = 60.0,
    ) -> FMeshData:
        """Invoke native dihedral crease bevel (``--algorithm bevel_creases``)."""
        return self._run_algorithm(
            "bevel_creases",
            vertices,
            faces,
            normals=normals,
            uvs=uvs,
            params_payload={
                "bevelWidthMm": float(bevel_width_mm),
                "creaseAngleDeg": float(bevel_angle_deg),
            },
            timeout_s=timeout_s,
        )

    def profile_sweep(
        self,
        *,
        mode: str,
        params_payload: dict[str, object],
        timeout_s: float = 60.0,
    ) -> FMeshData:
        """Invoke native ``revolve`` or ``extrude`` profile sweep (``--algorithm profile_sweep``)."""
        worker_path = self.resolve_binary()
        payload = {"op": str(mode), **params_payload}
        with tempfile.TemporaryDirectory(prefix="aether_geo_") as tmp:
            out_path = Path(tmp) / "output.fmesh.bin"
            cmd = [
                str(worker_path),
                "--algorithm",
                "profile_sweep",
                "--output",
                str(out_path),
                "--sandbox-dir",
                str(tmp),
                "--params",
                json.dumps(payload),
            ]
            proc = subprocess.run(  # noqa: S603
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                shell=False,
                check=False,
            )
            if proc.returncode != 0:
                stderr = (proc.stderr or proc.stdout or "").strip()
                raise ContractValidationError(
                    f"aether_geo_worker --algorithm profile_sweep failed "
                    f"(rc={proc.returncode}): {stderr}",
                    agent_fix_hint="Inspect profile_sweep parameters and aether_geo_worker stderr.",
                )
            return read_fmesh_bin(out_path)

    def boolean(
        self,
        vertices_a: np.ndarray,
        faces_a: np.ndarray,
        vertices_b: np.ndarray,
        faces_b: np.ndarray,
        *,
        mode: str = "union",
        timeout_s: float = 60.0,
    ) -> FMeshData:
        """Invoke native exact manifold boolean CSG (``--algorithm manifold``)."""
        worker_path = self.resolve_binary()
        with tempfile.TemporaryDirectory(prefix="aether_geo_") as tmp:
            tmp_dir = Path(tmp)
            a_path = tmp_dir / "operand_a.fmesh.bin"
            b_path = tmp_dir / "operand_b.fmesh.bin"
            out_path = tmp_dir / "output.fmesh.bin"
            write_fmesh_bin(a_path, vertices_a, faces_a)
            write_fmesh_bin(b_path, vertices_b, faces_b)
            cmd = [
                str(worker_path),
                "--algorithm",
                "manifold",
                "--input",
                str(a_path),
                "--output",
                str(out_path),
                "--sandbox-dir",
                str(tmp_dir),
                "--params",
                json.dumps({"op": str(mode), "targetMeshPath": str(b_path)}),
            ]
            proc = subprocess.run(  # noqa: S603
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                shell=False,
                check=False,
            )
            if proc.returncode != 0:
                stderr = (proc.stderr or proc.stdout or "").strip()
                raise ContractValidationError(
                    f"aether_geo_worker --algorithm manifold ({mode}) failed "
                    f"(rc={proc.returncode}): {stderr}",
                    agent_fix_hint="Verify both boolean operands are closed 2-manifold triangle meshes.",
                )
            return read_fmesh_bin(out_path)
