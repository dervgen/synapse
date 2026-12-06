"""RFC 0105 (PLAN-0160 PR-160-08 / DESIGN-0105-02): QuadMesh-Corpus & QuadEdit-Trace Ingestor.

Implements:
- Commercial SPDX allowlist gate (`COMMERCIAL_SPDX_ALLOWLIST`, NEG-105-01) with
  `rejected_license_audit.json` emission and mechanical Tier-C / Tier-R isolation.
- Lossless `.fmesh.bin` v2 (`kFaceCounts=13`) codec and `.obj` quad extractor that
  rejects triangulated `.glb`/`.gltf` sources under `require_lossless_quad=True`
  with `ContractValidationError` (NEG-105-02).
- `decontam_simhash.lock.json` decontamination check (`Hamming >= 6` + SHA-256) with
  whole-group `canonical_asset_id` quarantine (NEG-105-06).
- Deterministic `QuadEdit-Trace` inverse-surgery trajectory synthesis (`M_0 -> M_K`
  paired with exact inverse expert steps and Step-PRM `delta_r`).
- PLAN-0151-compliant `64-256 MiB` `.tar.zst` WebDataset shard packager (`manifest.json`
  + `SHA256SUMS`) and zero-extract streaming reader.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import random
import shutil
import struct
import subprocess
import tarfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from synapse.errors import ContractValidationError, QualityGateError

__all__ = [
    "COMMERCIAL_SPDX_ALLOWLIST",
    "DEFAULT_SHARD_TARGET_BYTES",
    "FMESH_MAGIC",
    "FMESH_VERSION_V2",
    "MAX_SHARD_BYTES",
    "MIN_SHARD_BYTES",
    "DecontamLock",
    "DecontamLockEntry",
    "FMeshV2Data",
    "QuadCorpusIngestConfig",
    "QuadCorpusIngestResult",
    "QuadCorpusRecord",
    "QuadEditStep",
    "QuadEditTraceV1",
    "RawQuadAssetInput",
    "hamming_distance_hex64",
    "ingest_and_package_quad_corpus",
    "is_commercial_spdx",
    "iter_tar_zst_members",
    "load_decontam_lock",
    "parse_quad_obj",
    "read_fmesh_v2",
    "synthesize_quad_edit_trace",
    "validate_lossless_quad_source",
    "write_fmesh_v2",
]

# Exact aether/asset_ir/fmesh_wire.h constants.
FMESH_MAGIC: int = 0x48534D46  # "FMSH" little-endian
FMESH_VERSION_V2: int = 2
FMESH_HEADER_SIZE: int = 64
FMESH_STREAM_DESC_SIZE: int = 16

SEMANTIC_POSITION: int = 1
SEMANTIC_NORMAL: int = 2
SEMANTIC_TEXCOORD0: int = 4
SEMANTIC_JOINTS0: int = 6
SEMANTIC_WEIGHTS0: int = 7
SEMANTIC_INDICES: int = 8
SEMANTIC_EDGE_CREASE: int = 12
SEMANTIC_FACE_COUNTS: int = 13

COMP_FLOAT32: int = 1
COMP_UINT32: int = 2

MIN_SHARD_BYTES: int = 64 * 1024 * 1024
MAX_SHARD_BYTES: int = 256 * 1024 * 1024
DEFAULT_SHARD_TARGET_BYTES: int = 128 * 1024 * 1024

COMMERCIAL_SPDX_ALLOWLIST: frozenset[str] = frozenset(
    {
        "CC0-1.0",
        "MIT",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "CC-BY-4.0",
        "ODC-By-1.0",
    }
)

_FORBIDDEN_LICENSE_TOKENS: tuple[str, ...] = ("NC", "GPL", "AGPL", "LGPL", "PROPRIETARY")

_SABOTAGE_INVERSE_PAIRS: tuple[tuple[str, str, float], ...] = (
    ("spin_quad_edge", "mesh_edit_quad_flow:spin_quad_edge_inverse", 0.06),
    ("delete_joint_ring", "mesh_edit_quad_flow:insert_joint_ring", 0.09),
    ("scramble_uv_seam", "mesh_unwrap_uv:restore_seam_mask", 0.07),
    ("shift_pole_into_joint", "mesh_edit_quad_flow:migrate_poles", 0.08),
    ("inject_valence6_star", "mesh_edit_quad_flow:dissolve_pinch_star", 0.10),
)


def is_commercial_spdx(spdx_license: str) -> bool:
    """Return True iff `spdx_license` is strictly in `COMMERCIAL_SPDX_ALLOWLIST` (NEG-105-01)."""
    normalized = spdx_license.strip()
    if not normalized:
        return False
    upper = normalized.upper()
    if any(tok in upper for tok in _FORBIDDEN_LICENSE_TOKENS):
        return False
    return normalized in COMMERCIAL_SPDX_ALLOWLIST


def _parse_hex64(value: str) -> int:
    text = value.strip().lower()
    if text.startswith("0x"):
        text = text[2:]
    if not text or len(text) > 16:
        raise ContractValidationError(
            f"Invalid 64-bit hex SimHash: {value!r}",
            agent_fix_hint="Provide a 64-bit hex string like '0x8f42a91c03d711be'.",
        )
    try:
        return int(text, 16)
    except ValueError as exc:
        raise ContractValidationError(
            f"Non-hex 64-bit SimHash: {value!r}",
            agent_fix_hint="Provide a valid hexadecimal 64-bit SimHash.",
        ) from exc


def hamming_distance_hex64(hash_a: str, hash_b: str) -> int:
    """Compute bit-level Hamming distance between two 64-bit hexadecimal SimHashes."""
    xor_val = _parse_hex64(hash_a) ^ _parse_hex64(hash_b)
    return xor_val.bit_count()


class DecontamLockEntry(BaseModel):
    """Single benchmark asset fingerprint inside `decontam_simhash.lock.json`."""

    benchmark: str
    task_id: str
    sha256: str
    geometry_simhash64: str
    skeleton_hash: str | None = None


class DecontamLock(BaseModel):
    """Cross-benchmark decontamination lock (`decontam_simhash_lock_v1`)."""

    schema_version: Literal["decontam_simhash_lock_v1"] = "decontam_simhash_lock_v1"
    hamming_threshold: int = Field(default=6, ge=1, le=64)
    locked_benchmarks: list[str] = Field(default_factory=list)
    entries: list[DecontamLockEntry] = Field(default_factory=list)

    def find_collision(
        self,
        *,
        geometry_simhash64: str,
        sha256: str | None = None,
    ) -> tuple[DecontamLockEntry, str] | None:
        """Return `(entry, reason)` if candidate collides by SHA-256 or Hamming < threshold."""
        cand_int = _parse_hex64(geometry_simhash64)
        for entry in self.entries:
            if sha256 and entry.sha256 and sha256.lower() == entry.sha256.lower():
                return entry, "sha256_exact_collision"
            dist = (cand_int ^ _parse_hex64(entry.geometry_simhash64)).bit_count()
            if dist < self.hamming_threshold:
                return entry, f"simhash_hamming_lt_{self.hamming_threshold}:dist={dist}"
        return None


def load_decontam_lock(path: Path) -> DecontamLock:
    """Load and validate a `decontam_simhash.lock.json` file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return DecontamLock.model_validate(raw)


class QuadCorpusRecord(BaseModel):
    """Canonical metadata record for one QuadMesh-Corpus sample (DESIGN-0105-02 §3.2)."""

    sample_id: str
    canonical_asset_id: str
    spdx_license: str
    tier: Literal["Tier-C", "Tier-R", "Tier-G"]
    geometry_simhash64: str
    quad_ratio: float = Field(..., ge=0.0, le=1.0)
    quad_score: float = Field(..., ge=0.0, le=1.0)
    has_skeleton: bool = False
    has_uv0: bool = True
    fmesh_rel_path: str
    rig_json_rel_path: str | None = None
    edit_trace_rel_path: str | None = None

    @field_validator("fmesh_rel_path")
    @classmethod
    def _reject_glb_member_path(cls, value: str) -> str:
        low = value.lower()
        if low.endswith(".glb") or low.endswith(".gltf"):
            raise ValueError(
                "fmesh_rel_path must never reference triangulated .glb/.gltf (NEG-105-02)"
            )
        if not low.endswith(".fmesh.bin"):
            raise ValueError("fmesh_rel_path must end with '.fmesh.bin'")
        return value


class QuadEditStep(BaseModel):
    """One inverse-surgery step inside a `QuadEdit-Trace` trajectory."""

    step_index: int = Field(..., ge=0)
    sabotage_op: str
    expert_action: str
    degraded_quad_score: float = Field(..., ge=0.0, le=1.0)
    restored_quad_score: float = Field(..., ge=0.0, le=1.0)
    delta_r: float


class QuadEditTraceV1(BaseModel):
    """Zero-annotation inverse-surgery demonstration trajectory (`M_K -> ... -> M_0`)."""

    schema_version: Literal["quad_edit_trace_v1"] = "quad_edit_trace_v1"
    sample_id: str
    canonical_asset_id: str
    clean_quad_score: float = Field(..., ge=0.0, le=1.0)
    initial_degraded_score: float = Field(..., ge=0.0, le=1.0)
    num_steps: int = Field(..., ge=1, le=5)
    steps: list[QuadEditStep]


@dataclass(frozen=True)
class FMeshV2Data:
    """In-memory representation of a lossless `.fmesh.bin` v2 quad/polygon mesh."""

    vertices: tuple[tuple[float, float, float], ...]
    face_counts: tuple[int, ...]
    poly_indices: tuple[int, ...]
    uvs: tuple[tuple[float, float], ...] = ()
    edge_creases: tuple[float, ...] = ()

    @property
    def quad_ratio(self) -> float:
        if not self.face_counts:
            return 0.0
        quads = sum(1 for fc in self.face_counts if fc == 4)
        return quads / len(self.face_counts)


def write_fmesh_v2(mesh: FMeshV2Data) -> bytes:
    """Serialize `FMeshV2Data` into canonical 64-byte-header `.fmesh.bin` v2 bytes."""
    if not mesh.vertices or not mesh.face_counts:
        raise ContractValidationError("Cannot encode empty FMeshV2Data")
    if sum(mesh.face_counts) != len(mesh.poly_indices):
        raise ContractValidationError("sum(face_counts) must equal len(poly_indices)")

    xs = [v[0] for v in mesh.vertices]
    ys = [v[1] for v in mesh.vertices]
    zs = [v[2] for v in mesh.vertices]
    bbox_min = (min(xs), min(ys), min(zs))
    bbox_max = (max(xs), max(ys), max(zs))

    pos_bytes = b"".join(struct.pack("<3f", v[0], v[1], v[2]) for v in mesh.vertices)
    idx_bytes = struct.pack(f"<{len(mesh.poly_indices)}I", *mesh.poly_indices)
    fc_bytes = struct.pack(f"<{len(mesh.face_counts)}I", *mesh.face_counts)

    streams: list[tuple[int, int, bytes]] = [
        (SEMANTIC_POSITION, COMP_FLOAT32, pos_bytes),
        (SEMANTIC_INDICES, COMP_UINT32, idx_bytes),
        (SEMANTIC_FACE_COUNTS, COMP_UINT32, fc_bytes),
    ]
    if mesh.uvs:
        if len(mesh.uvs) != len(mesh.vertices):
            raise ContractValidationError("UV count must equal vertex count")
        uv_bytes = b"".join(struct.pack("<2f", u, v) for u, v in mesh.uvs)
        streams.append((SEMANTIC_TEXCOORD0, COMP_FLOAT32, uv_bytes))
    if mesh.edge_creases:
        crease_bytes = struct.pack(f"<{len(mesh.edge_creases)}f", *mesh.edge_creases)
        streams.append((SEMANTIC_EDGE_CREASE, COMP_FLOAT32, crease_bytes))

    header = struct.pack(
        "<IHHIIII6f16s",
        FMESH_MAGIC,
        FMESH_VERSION_V2,
        0,
        len(mesh.vertices),
        len(mesh.poly_indices),
        1,
        len(streams),
        bbox_min[0],
        bbox_min[1],
        bbox_min[2],
        bbox_max[0],
        bbox_max[1],
        bbox_max[2],
        b"\x00" * 16,
    )
    assert len(header) == FMESH_HEADER_SIZE

    data_offset = FMESH_HEADER_SIZE + len(streams) * FMESH_STREAM_DESC_SIZE
    descs = bytearray()
    payload = bytearray()
    for sem_id, comp_type, blob in streams:
        descs.extend(struct.pack("<IIII", sem_id, comp_type, data_offset + len(payload), len(blob)))
        payload.extend(blob)

    return bytes(header) + bytes(descs) + bytes(payload)


def read_fmesh_v2(raw: bytes) -> FMeshV2Data:
    """Decode and validate canonical `.fmesh.bin` v2 bytes, requiring `kFaceCounts=13`."""
    if len(raw) < FMESH_HEADER_SIZE:
        raise ContractValidationError("FMESH buffer shorter than 64-byte FMeshHeader")
    magic, version, _flags, v_cnt, idx_cnt, _sub_cnt, stream_cnt = struct.unpack_from(
        "<IHHIIII", raw, 0
    )
    if magic != FMESH_MAGIC:
        raise ContractValidationError(f"Invalid FMESH magic: 0x{magic:08x}")
    if version < FMESH_VERSION_V2:
        raise ContractValidationError(
            f"Lossless quad ingestion requires FMESH v2 (>=2), got v{version} (NEG-105-02)"
        )
    table_end = FMESH_HEADER_SIZE + stream_cnt * FMESH_STREAM_DESC_SIZE
    if table_end > len(raw):
        raise ContractValidationError("FMESH stream descriptor table exceeds buffer bounds")

    stream_map: dict[int, bytes] = {}
    for s_idx in range(stream_cnt):
        sem_id, _comp, offset, length = struct.unpack_from(
            "<IIII", raw, FMESH_HEADER_SIZE + s_idx * FMESH_STREAM_DESC_SIZE
        )
        if offset + length > len(raw):
            raise ContractValidationError(f"FMESH stream {sem_id} out of bounds")
        stream_map[sem_id] = raw[offset : offset + length]

    if SEMANTIC_POSITION not in stream_map or SEMANTIC_INDICES not in stream_map:
        raise ContractValidationError("FMESH v2 missing required POSITION or INDICES stream")
    if SEMANTIC_FACE_COUNTS not in stream_map:
        raise ContractValidationError(
            "FMESH v2 missing required kFaceCounts (semantic_id=13) quad stream (NEG-105-02)"
        )

    pos_raw = stream_map[SEMANTIC_POSITION]
    if len(pos_raw) != v_cnt * 12:
        raise ContractValidationError("FMESH POSITION byte length mismatch")
    verts = tuple(struct.unpack_from("<3f", pos_raw, i * 12) for i in range(v_cnt))

    idx_raw = stream_map[SEMANTIC_INDICES]
    if len(idx_raw) != idx_cnt * 4:
        raise ContractValidationError("FMESH INDICES byte length mismatch")
    indices = struct.unpack(f"<{idx_cnt}I", idx_raw)

    fc_raw = stream_map[SEMANTIC_FACE_COUNTS]
    if len(fc_raw) % 4 != 0:
        raise ContractValidationError("FMESH kFaceCounts byte length not divisible by 4")
    fc_cnt = len(fc_raw) // 4
    face_counts = struct.unpack(f"<{fc_cnt}I", fc_raw)
    if sum(face_counts) != len(indices):
        raise ContractValidationError("FMESH sum(face_counts) != len(indices)")

    uvs: tuple[tuple[float, float], ...] = ()
    if SEMANTIC_TEXCOORD0 in stream_map:
        uv_raw = stream_map[SEMANTIC_TEXCOORD0]
        if len(uv_raw) == v_cnt * 8:
            uvs = tuple(struct.unpack_from("<2f", uv_raw, i * 8) for i in range(v_cnt))

    creases: tuple[float, ...] = ()
    if SEMANTIC_EDGE_CREASE in stream_map:
        cr_raw = stream_map[SEMANTIC_EDGE_CREASE]
        if len(cr_raw) % 4 == 0:
            creases = struct.unpack(f"<{len(cr_raw) // 4}f", cr_raw)

    return FMeshV2Data(
        vertices=verts,
        face_counts=face_counts,
        poly_indices=indices,
        uvs=uvs,
        edge_creases=creases,
    )


def parse_quad_obj(obj_text: str) -> FMeshV2Data:
    """Losslessly parse a polygon `.obj` file preserving 4-vertex quad faces (no triangulation)."""
    verts: list[tuple[float, float, float]] = []
    face_counts: list[int] = []
    poly_indices: list[int] = []
    for raw_line in obj_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "v" and len(parts) >= 4:
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif parts[0] == "f" and len(parts) >= 4:
            face_verts: list[int] = []
            for tok in parts[1:]:
                idx_str = tok.split("/")[0]
                raw_idx = int(idx_str)
                vi = raw_idx - 1 if raw_idx > 0 else len(verts) + raw_idx
                face_verts.append(vi)
            face_counts.append(len(face_verts))
            poly_indices.extend(face_verts)
    return FMeshV2Data(
        vertices=tuple(verts),
        face_counts=tuple(face_counts),
        poly_indices=tuple(poly_indices),
    )


def validate_lossless_quad_source(
    source_path: Path,
    *,
    require_lossless_quad: bool = True,
) -> FMeshV2Data:
    """Validate and load a lossless quad source, rejecting `.glb`/`.gltf` (NEG-105-02)."""
    suffix = source_path.suffix.lower()
    name_low = source_path.name.lower()
    if suffix in {".glb", ".gltf"}:
        if require_lossless_quad:
            raise ContractValidationError(
                f"Triangulated glTF/GLB input rejected under require_lossless_quad=True: "
                f"{source_path.name} (NEG-105-02)",
                agent_fix_hint=(
                    "Provide lossless .fmesh.bin v2 (kFaceCounts=13) or quad .obj/.usda/.blend "
                    "source instead of triangulated .glb."
                ),
            )
        raise ContractValidationError(
            f"Unsupported glTF reader in pure ingestor: {source_path.name}"
        )

    if name_low.endswith(".fmesh.bin"):
        mesh = read_fmesh_v2(source_path.read_bytes())
    elif suffix == ".obj":
        mesh = parse_quad_obj(source_path.read_text(encoding="utf-8"))
    else:
        raise ContractValidationError(
            f"Unsupported lossless quad source extension: {source_path.name}",
            agent_fix_hint="Use .fmesh.bin v2 or quad .obj input.",
        )

    if require_lossless_quad and mesh.quad_ratio <= 0.0:
        raise ContractValidationError(
            f"Source {source_path.name} has quad_ratio=0.0 (no quad polygons found; NEG-105-02)",
            agent_fix_hint="Re-export without triangulation so kFaceCounts=13 preserves quads.",
        )
    return mesh


def synthesize_quad_edit_trace(
    *,
    sample_id: str,
    canonical_asset_id: str,
    clean_quad_score: float,
    seed: int = 42,
    num_steps: int | None = None,
) -> QuadEditTraceV1:
    """Generate deterministic `QuadEdit-Trace` inverse-surgery trajectory (`M_K -> ... -> M_0`)."""
    rng = random.Random(seed)
    k_steps = num_steps if num_steps is not None else rng.randint(1, 5)
    k_steps = max(1, min(5, k_steps))
    chosen = rng.sample(list(_SABOTAGE_INVERSE_PAIRS), k=k_steps)

    # Walk backward from M_0 (clean) -> M_K (degraded), then emit forward restoration M_K -> M_0.
    scores_clean_to_dirty: list[float] = [float(clean_quad_score)]
    for _sab, _inv, drop in chosen:
        prev = scores_clean_to_dirty[-1]
        scores_clean_to_dirty.append(round(max(0.05, prev - drop), 6))

    steps: list[QuadEditStep] = []
    for idx in range(k_steps):
        rev_pos = k_steps - 1 - idx
        sab_op, inv_action, _drop = chosen[rev_pos]
        before_score = scores_clean_to_dirty[rev_pos + 1]
        after_score = scores_clean_to_dirty[rev_pos]
        steps.append(
            QuadEditStep(
                step_index=idx,
                sabotage_op=sab_op,
                expert_action=inv_action,
                degraded_quad_score=before_score,
                restored_quad_score=after_score,
                delta_r=round(after_score - before_score, 6),
            )
        )

    return QuadEditTraceV1(
        sample_id=sample_id,
        canonical_asset_id=canonical_asset_id,
        clean_quad_score=round(float(clean_quad_score), 6),
        initial_degraded_score=scores_clean_to_dirty[-1],
        num_steps=k_steps,
        steps=steps,
    )


def _compress_tar_bytes_zstd(tar_bytes: bytes, output_path: Path, level: int = 3) -> None:
    """Compress raw tar bytes into a `.tar.zst` file using zstandard or `/usr/bin/zstd`."""
    try:
        zstd_mod: Any = importlib.import_module("zstandard")
        compressor = zstd_mod.ZstdCompressor(level=level)
        output_path.write_bytes(bytes(compressor.compress(tar_bytes)))
        return
    except ImportError:
        pass

    zstd_bin = shutil.which("zstd")
    if zstd_bin is None:
        raise QualityGateError(
            "Neither Python 'zstandard' nor 'zstd' binary is available to write .tar.zst shards",
            agent_fix_hint="Install zstd CLI or zstandard Python package.",
        )
    proc = subprocess.run(  # noqa: S603
        [zstd_bin, f"-{level}", "-q", "-c"],
        input=tar_bytes,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise QualityGateError(
            f"zstd compression failed (rc={proc.returncode}): {proc.stderr.decode('utf-8', 'replace')}"
        )
    output_path.write_bytes(proc.stdout)


def _decompress_zstd_bytes(shard_path: Path) -> bytes:
    raw = shard_path.read_bytes()
    try:
        zstd_mod: Any = importlib.import_module("zstandard")
        decompressor = zstd_mod.ZstdDecompressor()
        return bytes(decompressor.decompress(raw))
    except ImportError:
        pass

    zstd_bin = shutil.which("zstd")
    if zstd_bin is None:
        raise QualityGateError("Neither Python 'zstandard' nor 'zstd' binary is available")
    proc = subprocess.run(  # noqa: S603
        [zstd_bin, "-d", "-q", "-c"],
        input=raw,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise QualityGateError(
            f"zstd decompression failed (rc={proc.returncode}): {proc.stderr.decode('utf-8', 'replace')}"
        )
    return proc.stdout


def iter_tar_zst_members(shard_path: Path) -> Iterator[tuple[str, bytes]]:
    """Stream `(member_name, member_bytes)` directly from a `.tar.zst` shard without disk extract."""
    tar_bytes = _decompress_zstd_bytes(shard_path)
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            extracted = tf.extractfile(member)
            if extracted is not None:
                yield member.name, extracted.read()


@dataclass(frozen=True)
class RawQuadAssetInput:
    """Single candidate quad asset submitted to the QuadMesh-Corpus ingestor."""

    sample_id: str
    canonical_asset_id: str
    source_path: Path
    spdx_license: str
    geometry_simhash64: str
    quad_score: float
    rig_payload: dict[str, Any] | None = None
    has_uv0: bool = True
    synthesize_trace: bool = True
    seed: int = 42


@dataclass(frozen=True)
class QuadCorpusIngestConfig:
    """Configuration for commercial-safe, decontaminated `.tar.zst` QuadMesh-Corpus ingestion."""

    output_dir: Path
    decontam_lock_path: Path
    target_tier: Literal["Tier-C", "Tier-R", "Tier-G"] = "Tier-C"
    min_quad_score: float = 0.85
    require_lossless_quad: bool = True
    target_shard_bytes: int = DEFAULT_SHARD_TARGET_BYTES
    allow_small_test_shards: bool = False


@dataclass(frozen=True)
class QuadCorpusIngestResult:
    """Summary of an ingestion & `.tar.zst` sharding run."""

    accepted_records: tuple[QuadCorpusRecord, ...]
    shard_paths: tuple[Path, ...]
    rejected_license_count: int
    quarantined_decontam_count: int
    rejected_quality_count: int
    manifest_path: Path
    sha256sums_path: Path


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _add_tar_bytes(tf: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(data)
    info.mtime = 0
    tf.addfile(info, io.BytesIO(data))


def ingest_and_package_quad_corpus(
    candidates: Sequence[RawQuadAssetInput],
    config: QuadCorpusIngestConfig,
) -> QuadCorpusIngestResult:
    """Run SPDX allowlist, lossless `.fmesh.bin` v2, group SimHash decontamination, and `.tar.zst` sharding."""
    if not config.allow_small_test_shards and not (
        MIN_SHARD_BYTES <= config.target_shard_bytes <= MAX_SHARD_BYTES
    ):
        raise ContractValidationError(
            f"target_shard_bytes={config.target_shard_bytes} outside PLAN-0151 "
            f"[64 MiB, 256 MiB] window",
            agent_fix_hint="Set target_shard_bytes between 64 MiB and 256 MiB (default 128 MiB).",
        )

    lock = load_decontam_lock(config.decontam_lock_path)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    rejected_license: list[dict[str, Any]] = []
    quarantined_decontam: list[dict[str, Any]] = []
    rejected_quality: list[dict[str, Any]] = []

    # Step 1: Validate lossless source (raises ContractValidationError immediately on .glb NEG-105-02)
    # and collect per-candidate fmesh bytes + sha256.
    parsed_items: list[tuple[RawQuadAssetInput, FMeshV2Data, bytes, str]] = []
    for item in candidates:
        mesh = validate_lossless_quad_source(
            item.source_path, require_lossless_quad=config.require_lossless_quad
        )
        fmesh_bytes = write_fmesh_v2(mesh)
        fmesh_sha = _sha256_bytes(fmesh_bytes)
        parsed_items.append((item, mesh, fmesh_bytes, fmesh_sha))

    # Step 2: Whole-group canonical_asset_id decontamination scan (NEG-105-06).
    quarantined_canonical_ids: dict[str, dict[str, Any]] = {}
    for item, _mesh, _fmesh_bytes, fmesh_sha in parsed_items:
        hit = lock.find_collision(geometry_simhash64=item.geometry_simhash64, sha256=fmesh_sha)
        if hit is not None:
            lock_entry, reason = hit
            quarantined_canonical_ids[item.canonical_asset_id] = {
                "canonical_asset_id": item.canonical_asset_id,
                "trigger_sample_id": item.sample_id,
                "matched_benchmark": lock_entry.benchmark,
                "matched_task_id": lock_entry.task_id,
                "reason": reason,
            }

    # Step 3: Filter SPDX allowlist, decontamination group quarantine, and QuadScore floor.
    accepted_payloads: list[tuple[QuadCorpusRecord, bytes, bytes | None, bytes | None]] = []
    for item, mesh, fmesh_bytes, _fmesh_sha in parsed_items:
        if config.target_tier == "Tier-C" and not is_commercial_spdx(item.spdx_license):
            rejected_license.append(
                {
                    "sample_id": item.sample_id,
                    "canonical_asset_id": item.canonical_asset_id,
                    "spdx_license": item.spdx_license,
                    "reason": "NEG-105-01:spdx_not_in_commercial_allowlist",
                }
            )
            continue

        if item.canonical_asset_id in quarantined_canonical_ids:
            q_info = dict(quarantined_canonical_ids[item.canonical_asset_id])
            q_info["sample_id"] = item.sample_id
            quarantined_decontam.append(q_info)
            continue

        if item.quad_score < config.min_quad_score:
            rejected_quality.append(
                {
                    "sample_id": item.sample_id,
                    "quad_score": item.quad_score,
                    "min_quad_score": config.min_quad_score,
                }
            )
            continue

        fmesh_rel = f"{item.sample_id}.fmesh.bin"
        rig_rel = f"{item.sample_id}.rig.json" if item.rig_payload is not None else None
        rig_bytes = (
            json.dumps(item.rig_payload, sort_keys=True, indent=2).encode("utf-8")
            if item.rig_payload is not None
            else None
        )

        trace_rel: str | None = None
        trace_bytes: bytes | None = None
        if item.synthesize_trace:
            trace = synthesize_quad_edit_trace(
                sample_id=item.sample_id,
                canonical_asset_id=item.canonical_asset_id,
                clean_quad_score=item.quad_score,
                seed=item.seed,
            )
            trace_rel = f"{item.sample_id}.trace.json"
            trace_bytes = trace.model_dump_json(indent=2).encode("utf-8")

        record = QuadCorpusRecord(
            sample_id=item.sample_id,
            canonical_asset_id=item.canonical_asset_id,
            spdx_license=item.spdx_license,
            tier=config.target_tier,
            geometry_simhash64=item.geometry_simhash64,
            quad_ratio=round(mesh.quad_ratio, 6),
            quad_score=round(float(item.quad_score), 6),
            has_skeleton=item.rig_payload is not None,
            has_uv0=item.has_uv0 or bool(mesh.uvs),
            fmesh_rel_path=fmesh_rel,
            rig_json_rel_path=rig_rel,
            edit_trace_rel_path=trace_rel,
        )
        accepted_payloads.append((record, fmesh_bytes, rig_bytes, trace_bytes))

    # Step 4: Pack accepted samples into `.tar.zst` shards respecting `target_shard_bytes`.
    shard_paths: list[Path] = []
    shard_entries_meta: list[dict[str, Any]] = []
    cur_members: list[tuple[str, bytes]] = []
    cur_sample_ids: list[str] = []
    cur_bytes = 0

    def _flush_shard() -> None:
        nonlocal cur_members, cur_sample_ids, cur_bytes
        if not cur_sample_ids:
            return
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:") as tf:
            for member_name, member_data in cur_members:
                _add_tar_bytes(tf, member_name, member_data)
        shard_idx = len(shard_paths)
        shard_path = config.output_dir / f"shard_{shard_idx:05d}.tar.zst"
        _compress_tar_bytes_zstd(buf.getvalue(), shard_path)
        shard_sha = _sha256_bytes(shard_path.read_bytes())
        shard_paths.append(shard_path)
        shard_entries_meta.append(
            {
                "shard_name": shard_path.name,
                "sha256": shard_sha,
                "bytes": shard_path.stat().st_size,
                "sample_count": len(cur_sample_ids),
                "sample_ids": list(cur_sample_ids),
            }
        )
        cur_members = []
        cur_sample_ids = []
        cur_bytes = 0

    for record, fmesh_bytes, rig_bytes, trace_bytes in accepted_payloads:
        meta_bytes = record.model_dump_json(indent=2).encode("utf-8")
        sample_total = (
            len(fmesh_bytes)
            + len(meta_bytes)
            + (len(rig_bytes) if rig_bytes else 0)
            + (len(trace_bytes) if trace_bytes else 0)
        )
        if cur_sample_ids and (cur_bytes + sample_total) > config.target_shard_bytes:
            _flush_shard()

        cur_members.append((record.fmesh_rel_path, fmesh_bytes))
        if record.rig_json_rel_path and rig_bytes is not None:
            cur_members.append((record.rig_json_rel_path, rig_bytes))
        if record.edit_trace_rel_path and trace_bytes is not None:
            cur_members.append((record.edit_trace_rel_path, trace_bytes))
        cur_members.append((f"{record.sample_id}.meta.json", meta_bytes))
        cur_sample_ids.append(record.sample_id)
        cur_bytes += sample_total

    _flush_shard()

    # Step 5: Write audits, manifest.json, and SHA256SUMS.
    (config.output_dir / "rejected_license_audit.json").write_text(
        json.dumps(rejected_license, indent=2) + "\n", encoding="utf-8"
    )
    (config.output_dir / "quarantined_decontam_audit.json").write_text(
        json.dumps(quarantined_decontam, indent=2) + "\n", encoding="utf-8"
    )

    manifest = {
        "schema_version": "quad_corpus_manifest_v1",
        "target_tier": config.target_tier,
        "decontam_lock": config.decontam_lock_path.name,
        "accepted_count": len(accepted_payloads),
        "rejected_license_count": len(rejected_license),
        "quarantined_decontam_count": len(quarantined_decontam),
        "rejected_quality_count": len(rejected_quality),
        "shards": shard_entries_meta,
    }
    manifest_path = config.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    sha_lines = [f"{s['sha256']}  {s['shard_name']}" for s in shard_entries_meta]
    sha_lines.append(f"{_sha256_bytes(manifest_path.read_bytes())}  manifest.json")
    sha256sums_path = config.output_dir / "SHA256SUMS"
    sha256sums_path.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    return QuadCorpusIngestResult(
        accepted_records=tuple(r for r, _, _, _ in accepted_payloads),
        shard_paths=tuple(shard_paths),
        rejected_license_count=len(rejected_license),
        quarantined_decontam_count=len(quarantined_decontam),
        rejected_quality_count=len(rejected_quality),
        manifest_path=manifest_path,
        sha256sums_path=sha256sums_path,
    )
