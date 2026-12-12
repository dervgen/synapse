"""Tests for PLAN-M89 PR-M89-03: AssetRegistry wiring, deterministic staging, and 10 external assets.

Verifies:
1. Local loopback HTTP mirror staging via ``prepare_benchmark_assets.py --dataset all --mirror-url ...``
   and read-only ``--verify`` returning Exit 0.
2. ``AssetRegistry.resolve_with_metadata(..., strict_external=True)`` resolving 10/10 external
   scenarios to real external meshes with ZERO ``fallback_procedural``.
3. ``NEG-M89-03``: 1-byte tamper in a cached asset fails closed with Exit 20 in both ``--verify``
   and ``AssetRegistry(strict_external=True)``.
4. ``resolve_with_metadata`` forwarding ``asset.url`` + ``asset.mirror_urls``, ``allow_download``,
   ``${DERVGEN_ASSET_MIRROR}`` expansion, and remote SHA-256 mismatch Exit 20.
5. Zip-Slip and Tar-Slip path traversal rejection in ``safe_extract_archive`` and remote archives.
6. Alignment across 10 scenario JSONs, ``AssetRegistry._register_builtins()``, and
   ``synapse.training.dataset_ingestion`` (``EXTERNAL_CORPUS_CATALOG`` + ``SCENARIO_EXTERNAL_ID_ALIASES``).
"""

from __future__ import annotations

import functools
import hashlib
import http.server
import io
import json
import stat
import subprocess
import sys
import tarfile
import threading
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import synapse.bench.registry as registry_mod
from synapse.bench.registry import (
    BUILTIN_EXTERNAL_ASSET_SPECS,
    AssetRegistry,
    filter_stage0_quality,
    safe_extract_archive,
)
from synapse.bench.scenario import (
    ALLOWED_EXTERNAL_LICENSES,
    EXTERNAL_ASSET_SOURCES,
    Asset,
    AssetSource,
    list_scenarios,
)
from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.render_core.mesh import load_obj
from synapse.training.dataset_ingestion import (
    EXTERNAL_CORPUS_CATALOG,
    SCENARIO_EXTERNAL_ID_ALIASES,
    ExternalCorpusIngestor,
    resolve_canonical_external_asset_id,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "prepare_benchmark_assets.py"

EXPECTED_10_ASSET_IDS: tuple[str, ...] = (
    "gso_ceramic_mug",
    "gso_sneaker_scan",
    "gso_toy_truck",
    "abo_metal_lamp",
    "abo_wooden_chair",
    "abo_fabric_sofa",
    "omni_scanned_fruit",
    "omni_plush_bear",
    "thingi10k_gear",
    "thingi10k_lattice",
)


def _make_distinct_tetrahedron_obj(asset_id: str, scale: float) -> bytes:
    """Build a valid watertight OBJ mesh unique to *asset_id*."""
    s = float(scale)
    lines = [
        f"# Synapse-Bench fixture mesh for {asset_id}",
        "v 0.000000 0.000000 0.000000",
        f"v {s:.6f} 0.000000 0.000000",
        f"v 0.000000 {s:.6f} 0.000000",
        f"v 0.000000 0.000000 {s:.6f}",
        "f 1 3 2",
        "f 1 2 4",
        "f 2 3 4",
        "f 1 4 3",
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


@contextmanager
def _serve_directory(root: Path) -> Iterator[str]:
    """Serve *root* on an ephemeral 127.0.0.1 HTTP port and yield the base URL."""
    handler = functools.partial(_QuietHandler, directory=str(root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _populate_10_external_mirror(mirror_root: Path) -> dict[str, dict[str, Any]]:
    """Create 10 real .obj meshes + /external/manifest.json under *mirror_root*."""
    ext_scenarios = [s for s in list_scenarios() if s.asset.source in EXTERNAL_ASSET_SOURCES]
    assert len(ext_scenarios) == 10

    assets_manifest: list[dict[str, Any]] = []
    by_asset_id: dict[str, dict[str, Any]] = {}
    for idx, sc in enumerate(ext_scenarios, start=1):
        src = sc.asset.source.value
        aid = sc.asset.id
        rel = f"external/{src}/{aid}.obj"
        fpath = mirror_root / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        payload = _make_distinct_tetrahedron_obj(aid, scale=1.0 + 0.1 * idx)
        fpath.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        entry = {
            "scenario_id": sc.id,
            "source": src,
            "asset_id": aid,
            "relative_path": f"{src}/{aid}.obj",
            "sha256": digest,
            "size_bytes": len(payload),
        }
        assets_manifest.append(entry)
        by_asset_id[aid] = entry

    manifest_file = mirror_root / "external" / "manifest.json"
    manifest_file.write_text(
        json.dumps({"version": "1.0.0", "assets": assets_manifest}, indent=2),
        encoding="utf-8",
    )
    return by_asset_id


def test_ten_external_scenarios_mirror_schema_and_builtins() -> None:
    """All 10 external JSONs pin canonical HF + DERVGEN mirror URLs, permissive license, and sha256 key."""
    scenarios_dir = REPO_ROOT / "python" / "synapse" / "bench" / "scenarios"
    ext_scenarios = [s for s in list_scenarios() if s.asset.source in EXTERNAL_ASSET_SOURCES]
    assert len(ext_scenarios) == 10

    seen_ids = {s.asset.id for s in ext_scenarios}
    assert seen_ids == set(EXPECTED_10_ASSET_IDS)

    for sc in ext_scenarios:
        raw_path = scenarios_dir / f"{sc.id}.json"
        raw_json = json.loads(raw_path.read_text(encoding="utf-8"))
        raw_asset = raw_json["asset"]

        expected_url = (
            "https://huggingface.co/datasets/sautille-stroke/synapse-benchmark-assets/"
            f"resolve/main/external/{sc.asset.source.value}/{sc.asset.id}.glb"
        )
        assert sc.asset.url == expected_url
        assert any("${DERVGEN_ASSET_MIRROR}" in m for m in sc.asset.mirror_urls)
        assert sc.asset.license in ALLOWED_EXTERNAL_LICENSES
        assert "sha256" in raw_asset

    # Builtin registry has the 10 canonical external IDs and fails closed on removed legacy aliases.
    reg = AssetRegistry()
    registered_names = {e.name for e in reg.list_all()}
    assert set(EXPECTED_10_ASSET_IDS).issubset(registered_names)
    assert len(BUILTIN_EXTERNAL_ASSET_SPECS) == 10
    assert not hasattr(registry_mod, "LEGACY_EXTERNAL_ASSET_ALIASES")
    for stale_id in ("gso_shoe", "gso_camera", "objaverse_chair"):
        assert stale_id not in registered_names
        with pytest.raises(KeyError):
            reg.get(stale_id)
        with pytest.raises(AssetNotFoundError):
            reg.resolve(stale_id, strict_external=True)


def test_stage_and_verify_10_external_assets_via_loopback_mirror_and_neg_tamper(
    tmp_path: Path,
) -> None:
    """End-to-end PR-M89-03 + NEG-M89-03: stage 10 assets, verify Exit 0, resolve 10/10, tamper -> Exit 20."""
    mirror_root = tmp_path / "mirror"
    output_dir = tmp_path / "staged"
    expected_by_id = _populate_10_external_mirror(mirror_root)

    with _serve_directory(mirror_root) as mirror_url:
        stage_proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--dataset",
                "all",
                "--mirror-url",
                mirror_url,
                "--output-dir",
                str(output_dir),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert stage_proc.returncode == 0, f"Stage failed: {stage_proc.stderr}\n{stage_proc.stdout}"
        stage_out = json.loads(stage_proc.stdout)
        assert stage_out["status"] == "ok"
        assert stage_out["staged_count"] == 10
        assert stage_out["total_assets"] == 10

    # Read-only --verify after mirror stops must return Exit 0
    verify_proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--dataset",
            "all",
            "--output-dir",
            str(output_dir),
            "--verify",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert verify_proc.returncode == 0, f"Verify failed: {verify_proc.stderr}\n{verify_proc.stdout}"
    verify_out = json.loads(verify_proc.stdout)
    assert verify_out["status"] == "ok"
    assert verify_out["verified_count"] == 10

    # AssetRegistry.resolve_with_metadata(..., strict_external=True) on ALL 10 external scenarios
    # must resolve 10/10 to real external meshes with ZERO fallback_procedural.
    reg = AssetRegistry(cache_dir=tmp_path / "cache")
    ext_scenarios = [s for s in list_scenarios() if s.asset.source in EXTERNAL_ASSET_SOURCES]
    assert len(ext_scenarios) == 10

    for sc in ext_scenarios:
        resolved_path, meta = reg.resolve_with_metadata(
            sc.asset,
            strict_external=True,
            local_root=output_dir,
        )
        assert resolved_path.is_file()
        assert meta["fallback_used"] is False
        assert meta["resolved_via"] == "local_external"
        assert meta["sha256_verified"] is True
        assert meta["sha256"] == expected_by_id[sc.asset.id]["sha256"]

        mesh = load_obj(resolved_path)
        ok_s0, reasons = filter_stage0_quality(mesh.vertices, mesh.faces)
        assert ok_s0 is True, f"{sc.asset.id} failed Stage 0: {reasons}"

    # ExternalCorpusIngestor resolves the EXACT same staged cache directory with zero fallbacks
    ingestor = ExternalCorpusIngestor(registry=reg)
    for src in (
        AssetSource.GSO,
        AssetSource.ABO,
        AssetSource.OMNIOBJECT3D,
        AssetSource.THINGI10K,
    ):
        res = ingestor.ingest_source(
            src,
            local_root=output_dir,
            strict_external=True,
            allow_fallback=False,
        )
        assert res.ingested_count == len(EXTERNAL_CORPUS_CATALOG[src])
        assert res.fallback_count == 0
        assert res.rejected_count == 0
        for rec in res.records:
            assert rec.fallback_used is False
            assert rec.sha256 == expected_by_id[rec.asset_id]["sha256"]

    # NEG-M89-03: Tamper 1 byte in a cached staged asset -> BOTH --verify and
    # AssetRegistry(strict_external=True) fail closed with Exit 20!
    mug_file = output_dir / "external" / "gso" / "gso_ceramic_mug.obj"
    assert mug_file.is_file()
    raw = bytearray(mug_file.read_bytes())
    raw[-1] ^= 0x01
    mug_file.write_bytes(bytes(raw))

    tamper_verify = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--dataset",
            "all",
            "--output-dir",
            str(output_dir),
            "--verify",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert tamper_verify.returncode == 20, tamper_verify.stdout
    tamper_payload = json.loads(tamper_verify.stdout)
    assert tamper_payload["exit_code"] == 20
    assert "SHA256_MISMATCH" in tamper_payload["error"]

    mug_scenario = next(s for s in ext_scenarios if s.asset.id == "gso_ceramic_mug")
    with pytest.raises(AssetNotFoundError) as exc_info:
        reg.resolve_with_metadata(
            mug_scenario.asset,
            strict_external=True,
            local_root=output_dir,
        )
    assert exc_info.value.exit_code == 20
    assert "prepare_benchmark_assets.py" in exc_info.value.agent_fix_hint


def test_asset_registry_allow_download_mirror_and_sha_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """resolve_with_metadata forwards asset.url/mirror_urls, checks SHA-256 (exit 20), and enforces strict mode."""
    mirror_root = tmp_path / "mirror"
    asset_bytes = _make_distinct_tetrahedron_obj("gso_ceramic_mug", scale=1.5)
    asset_sha = hashlib.sha256(asset_bytes).hexdigest()
    (mirror_root / "external" / "gso").mkdir(parents=True)
    (mirror_root / "external" / "gso" / "gso_ceramic_mug.obj").write_bytes(asset_bytes)

    empty_root = tmp_path / "empty_local"
    empty_root.mkdir()
    reg = AssetRegistry(cache_dir=tmp_path / "remote_cache")

    with _serve_directory(mirror_root) as mirror_url:
        monkeypatch.setenv("DERVGEN_ASSET_MIRROR", mirror_url)
        asset_with_mirrors = Asset(
            source=AssetSource.GSO,
            id="gso_ceramic_mug",
            url=f"{mirror_url}/external/gso/does_not_exist_404.obj",
            mirror_urls=["${DERVGEN_ASSET_MIRROR}/external/gso/gso_ceramic_mug.obj"],
            sha256=asset_sha,
            license="CC-BY-4.0",
            fallback_procedural="cylinder",
        )

        # Missing locally + allow_download=False + strict_external=True -> Exit 20 + actionable fix hint
        with pytest.raises(AssetNotFoundError) as missing_exc:
            reg.resolve_with_metadata(
                asset_with_mirrors,
                strict_external=True,
                local_root=empty_root,
                allow_download=False,
            )
        assert missing_exc.value.exit_code == 20
        assert (
            "prepare_benchmark_assets.py --dataset all --verify" in missing_exc.value.agent_fix_hint
        )

        # Missing locally + allow_download=True -> falls over from 404 primary to ${DERVGEN_ASSET_MIRROR}
        resolved_path, meta = reg.resolve_with_metadata(
            asset_with_mirrors,
            strict_external=True,
            local_root=empty_root,
            allow_download=True,
            allow_loopback=True,
        )
        assert resolved_path.is_file()
        assert resolved_path.read_bytes() == asset_bytes
        assert meta["resolved_via"] == "remote_mirror"
        assert meta["fallback_used"] is False
        assert meta["sha256_verified"] is True

        # Wrong expected SHA-256 on remote download -> Exit 20 and no corrupt file cached
        bad_sha_asset = Asset(
            source=AssetSource.GSO,
            id="gso_ceramic_mug_bad",
            url=f"{mirror_url}/external/gso/gso_ceramic_mug.obj",
            sha256="f" * 64,
            license="CC-BY-4.0",
        )
        with pytest.raises(AssetNotFoundError) as sha_exc:
            reg.resolve_with_metadata(
                bad_sha_asset,
                strict_external=True,
                local_root=empty_root,
                allow_download=True,
                allow_loopback=True,
            )
        assert sha_exc.value.exit_code == 20
        assert "SHA256 mismatch" in str(sha_exc.value)

        # file:// URL forbidden
        file_asset = Asset(
            source=AssetSource.GSO,
            id="gso_file_forbidden",
            url="file:///etc/passwd",
            license="CC-BY-4.0",
        )
        with pytest.raises(ContractValidationError):
            reg.resolve_with_metadata(
                file_asset,
                strict_external=True,
                local_root=empty_root,
                allow_download=True,
            )


def test_safe_extract_archive_rejects_zip_slip_and_tar_slip(tmp_path: Path) -> None:
    """Zip-Slip, Tar-Slip, absolute paths, and symlinks are strictly rejected."""
    # 1. Zip-Slip relative traversal
    evil_zip = tmp_path / "evil_rel.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.obj", "v 0 0 0\n")
    with pytest.raises(ContractValidationError, match="traversal"):
        safe_extract_archive(evil_zip, tmp_path / "out_zip_rel")
    assert not (tmp_path / "escape.obj").exists()

    # 2. Zip absolute path
    evil_abs_zip = tmp_path / "evil_abs.zip"
    with zipfile.ZipFile(evil_abs_zip, "w") as zf:
        zf.writestr("/tmp/evil.obj", "v 0 0 0\n")
    with pytest.raises(ContractValidationError, match="absolute"):
        safe_extract_archive(evil_abs_zip, tmp_path / "out_zip_abs")

    # 3. Zip symlink entry
    evil_sym_zip = tmp_path / "evil_sym.zip"
    with zipfile.ZipFile(evil_sym_zip, "w") as zf:
        zi = zipfile.ZipInfo("link.obj")
        zi.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(ContractValidationError, match="symlink"):
        safe_extract_archive(evil_sym_zip, tmp_path / "out_zip_sym")

    # 4. Tar-Slip traversal + symlink
    evil_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(evil_tar, "w:gz") as tf:
        ti = tarfile.TarInfo(name="../../tar_escape.obj")
        data = b"v 0 0 0\n"
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
    with pytest.raises(ContractValidationError, match="traversal"):
        safe_extract_archive(evil_tar, tmp_path / "out_tar_rel")

    evil_tar_sym = tmp_path / "evil_sym.tar.gz"
    with tarfile.open(evil_tar_sym, "w:gz") as tf:
        sym = tarfile.TarInfo(name="bad_link")
        sym.type = tarfile.SYMTYPE
        sym.linkname = "/etc/passwd"
        tf.addfile(sym)
    with pytest.raises(ContractValidationError, match="non-regular"):
        safe_extract_archive(evil_tar_sym, tmp_path / "out_tar_sym")

    # 5. Clean archive download via AssetRegistry._resolve_remote extracts mesh cleanly
    mirror_root = tmp_path / "archive_mirror"
    mirror_root.mkdir()
    bundle_zip = mirror_root / "gso_ceramic_mug.zip"
    mesh_bytes = _make_distinct_tetrahedron_obj("gso_ceramic_mug", scale=1.2)
    with zipfile.ZipFile(bundle_zip, "w") as zf:
        zf.writestr("nested/gso_ceramic_mug.obj", mesh_bytes)
    zip_sha = hashlib.sha256(bundle_zip.read_bytes()).hexdigest()

    empty_root = tmp_path / "empty_for_zip"
    empty_root.mkdir()
    reg = AssetRegistry(cache_dir=tmp_path / "zip_cache")
    with _serve_directory(mirror_root) as mirror_url:
        zip_asset = Asset(
            source=AssetSource.GSO,
            id="gso_ceramic_mug",
            url=f"{mirror_url}/gso_ceramic_mug.zip",
            sha256=zip_sha,
            license="CC-BY-4.0",
        )
        extracted_mesh, meta = reg.resolve_with_metadata(
            zip_asset,
            strict_external=True,
            local_root=empty_root,
            allow_download=True,
            allow_loopback=True,
        )
        assert extracted_mesh.is_file()
        assert extracted_mesh.name == "gso_ceramic_mug.obj"
        assert extracted_mesh.read_bytes() == mesh_bytes
        assert meta["resolved_via"] == "remote_mirror"


def test_search_root_priority_nested_dir_and_scenario_id_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify deterministic search priority, nested asset dir resolution, and SCENARIO_EXTERNAL_ID_ALIASES."""
    root_hi = tmp_path / "hi_prio"
    root_env = tmp_path / "env_prio"
    # Place nested asset in hi_prio and flat asset in env_prio
    hi_mesh = root_hi / "gso" / "gso_toy_truck" / "model.obj"
    hi_mesh.parent.mkdir(parents=True)
    hi_mesh.write_bytes(_make_distinct_tetrahedron_obj("hi_prio_truck", scale=2.0))

    env_mesh = root_env / "gso" / "gso_toy_truck.obj"
    env_mesh.parent.mkdir(parents=True)
    env_mesh.write_bytes(_make_distinct_tetrahedron_obj("env_prio_truck", scale=3.0))

    monkeypatch.setenv("SYNAPSE_EXTERNAL_DATASETS_DIR", str(root_env))
    reg = AssetRegistry(cache_dir=tmp_path / "prio_cache")

    # local_root wins over SYNAPSE_EXTERNAL_DATASETS_DIR, including nested {root}/{source}/{id}/model.obj
    p_hi = reg.resolve(
        "gso_toy_truck",
        source=AssetSource.GSO,
        local_root=root_hi,
        strict_external=True,
    )
    assert p_hi == hi_mesh

    # Without local_root, SYNAPSE_EXTERNAL_DATASETS_DIR resolves
    p_env = reg.resolve(
        "gso_toy_truck",
        source=AssetSource.GSO,
        strict_external=True,
    )
    assert p_env == env_mesh

    # Verify all 10 scenario IDs map via SCENARIO_EXTERNAL_ID_ALIASES to canonical IDs in EXTERNAL_CORPUS_CATALOG
    ext_scenarios = [s for s in list_scenarios() if s.asset.source in EXTERNAL_ASSET_SOURCES]
    catalog_ids = {
        spec.asset_id
        for src in (
            AssetSource.GSO,
            AssetSource.ABO,
            AssetSource.OMNIOBJECT3D,
            AssetSource.THINGI10K,
        )
        for spec in EXTERNAL_CORPUS_CATALOG[src]
    }
    assert catalog_ids == set(EXPECTED_10_ASSET_IDS)
    for sc in ext_scenarios:
        assert sc.id in SCENARIO_EXTERNAL_ID_ALIASES
        assert resolve_canonical_external_asset_id(sc.id) == sc.asset.id


def test_unpinned_tofu_never_stamps_sha256_verified_and_require_pinned_fails_closed(
    tmp_path: Path,
) -> None:
    """P1 TOFU hardening: empty pinned_sha sets sha256_verified=False & require_pinned_sha256 exits 20."""
    # Mirror with GSO meshes but NO external/manifest.json (so pinned_sha is empty for scenarios with sha256="")
    mirror_root = tmp_path / "tofu_mirror"
    gso_scenarios = [s for s in list_scenarios() if s.asset.source == AssetSource.GSO]
    assert len(gso_scenarios) == 3
    for idx, sc in enumerate(gso_scenarios, start=1):
        fpath = mirror_root / "external" / "gso" / f"{sc.asset.id}.obj"
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_bytes(_make_distinct_tetrahedron_obj(sc.asset.id, scale=1.0 + 0.2 * idx))

    output_dir = tmp_path / "tofu_staged"
    with _serve_directory(mirror_root) as mirror_url:
        # 1. --require-pinned-sha256 MUST fail closed with Exit 20 when no pinned SHA-256 exists
        strict_proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--dataset",
                "gso",
                "--mirror-url",
                mirror_url,
                "--output-dir",
                str(tmp_path / "strict_out"),
                "--require-pinned-sha256",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert strict_proc.returncode == 20, strict_proc.stdout + strict_proc.stderr
        strict_payload = json.loads(strict_proc.stdout)
        assert strict_payload["exit_code"] == 20
        assert "Pinned 64-hex SHA-256 required" in strict_payload["error"]

        # 2. Default unpinned TOFU staging succeeds ONLY with honest sha256_verified=False
        tofu_proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--dataset",
                "gso",
                "--mirror-url",
                mirror_url,
                "--output-dir",
                str(output_dir),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert tofu_proc.returncode == 0, tofu_proc.stdout + tofu_proc.stderr
        tofu_payload = json.loads(tofu_proc.stdout)
        assert tofu_payload["staged_count"] == 3
        for rec in tofu_payload["assets"]:
            assert rec["sha256_verified"] is False
            assert rec["verification_mode"] == "unpinned_tofu"

        # 3. --verify --require-pinned-sha256 rejects TOFU-staged records (Exit 20)
        verify_strict = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--dataset",
                "gso",
                "--output-dir",
                str(output_dir),
                "--verify",
                "--require-pinned-sha256",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert verify_strict.returncode == 20
        assert "UNPINNED_TOFU" in verify_strict.stdout

        # 4. AssetRegistry local & remote checks: sha256_verified=False on unpinned, Exit 20 with require_pinned_sha256=True
        reg = AssetRegistry(cache_dir=tmp_path / "tofu_cache")
        sc0 = gso_scenarios[0]
        _, local_meta = reg.resolve_with_metadata(
            sc0.asset,
            strict_external=True,
            local_root=output_dir,
        )
        assert local_meta["sha256_verified"] is False
        assert local_meta["verification_mode"] == "unpinned_tofu"

        with pytest.raises(AssetNotFoundError) as local_pin_exc:
            reg.resolve_with_metadata(
                sc0.asset,
                strict_external=True,
                local_root=output_dir,
                require_pinned_sha256=True,
            )
        assert local_pin_exc.value.exit_code == 20

        # Remote unpinned download
        empty_root = tmp_path / "empty_tofu"
        empty_root.mkdir()
        unpinned_asset = Asset(
            source=AssetSource.GSO,
            id="gso_ceramic_mug",
            url=f"{mirror_url}/external/gso/gso_ceramic_mug.obj",
            sha256="",
            license="CC-BY-4.0",
        )
        with pytest.raises(AssetNotFoundError) as remote_pin_exc:
            reg.resolve_with_metadata(
                unpinned_asset,
                strict_external=True,
                local_root=empty_root,
                allow_download=True,
                allow_loopback=True,
                require_pinned_sha256=True,
            )
        assert remote_pin_exc.value.exit_code == 20

        _, remote_tofu_meta = reg.resolve_with_metadata(
            unpinned_asset,
            strict_external=True,
            local_root=empty_root,
            allow_download=True,
            allow_loopback=True,
            require_pinned_sha256=False,
        )
        assert remote_tofu_meta["sha256_verified"] is False
        assert remote_tofu_meta["verification_mode"] == "unpinned_tofu"
