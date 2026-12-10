# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PR-M98-04 (NEG-M98-04) regression tests: Layer 2.5 boundary, CLI/bridge fixes & wire_guard."""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
from contextlib import redirect_stdout
from pathlib import Path

from synapse.cli import main_synapse
from synapse.cli.common import _run_with_json_mode
from synapse.errors import ExitCode
from synapse.telemetry import TraceContext

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_neg_m98_04_zero_http_status_in_synapse_layer() -> None:
    """python/synapse/ must contain zero HTTPStatus route handlers; morph HTTP lives in dervgen_serving."""
    synapse_root = REPO_ROOT / "python" / "synapse"
    hits = [
        str(p.relative_to(REPO_ROOT))
        for p in sorted(synapse_root.rglob("*.py"))
        if "HTTPStatus" in p.read_text(encoding="utf-8")
    ]
    assert hits == [], f"Found forbidden HTTPStatus in python/synapse/: {hits}"
    assert not (synapse_root / "morph" / "http_service.py").exists()
    assert not (synapse_root / "morph" / "cli.py").exists()

    from dervgen_serving.morph_http import execute_morph_http_request, morph_health_payload
    from synapse.cli._morph import dispatch_morph, register_morph_subparser
    from synapse.morph.spec_loader import load_morph_spec_payload

    assert callable(execute_morph_http_request)
    assert callable(morph_health_payload)
    assert callable(register_morph_subparser)
    assert callable(dispatch_morph)
    assert callable(load_morph_spec_payload)


def test_neg_m98_04_generate_json_invalid_arg_emits_structured_error() -> None:
    """synapse --json generate with unknown flag emits valid JSON and Exit 10."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main_synapse(["--json", "generate", "--definitely-unknown-flag"])
    assert rc == int(ExitCode.CONTRACT_ERROR)
    payload = json.loads(buf.getvalue())
    assert payload["exit_code"] == 10
    assert "agent_fix_hint" in payload


def test_neg_m98_04_common_json_mode_distinguishes_file_not_found() -> None:
    """_run_with_json_mode maps FileNotFoundError -> 20 and ValueError -> 10."""
    trace = TraceContext.from_env_or_dict()

    def _raise_missing(_args: argparse.Namespace) -> dict[str, object]:
        raise FileNotFoundError("missing.json")

    def _raise_val(_args: argparse.Namespace) -> dict[str, object]:
        raise ValueError("bad param")

    buf1 = io.StringIO()
    with redirect_stdout(buf1):
        rc1 = _run_with_json_mode(_raise_missing, argparse.Namespace(), True, trace)
    assert rc1 == int(ExitCode.RESOURCE_MISSING)
    assert json.loads(buf1.getvalue())["exit_code"] == 20

    buf2 = io.StringIO()
    with redirect_stdout(buf2):
        rc2 = _run_with_json_mode(_raise_val, argparse.Namespace(), True, trace)
    assert rc2 == int(ExitCode.CONTRACT_ERROR)
    assert json.loads(buf2.getvalue())["exit_code"] == 10


def test_neg_m98_04_caelum_bridge_removes_nonexistent_probes() -> None:
    """caelum_bridge.py must not probe nonexistent cryptomatte_name_hash or caelum.metrics.detect_fireflies."""
    src = (REPO_ROOT / "python" / "synapse" / "bridge" / "caelum_bridge.py").read_text(
        encoding="utf-8"
    )
    assert "cryptomatte_name_hash" not in src
    assert 'getattr(cm, "detect_fireflies"' not in src


def test_neg_m98_04_wire_guard_catches_schema_and_stage_enum_mutations(tmp_path: Path) -> None:
    """Mutating job_bundle stage enum, closure_type enum, or asset_recon_spec triggers wire_guard errors."""
    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from _wire_guard_schemas import _check_json_schemas

    # Baseline clean copy passes with 0 errors
    schema_copy = tmp_path / "schemas"
    shutil.copytree(REPO_ROOT / "schemas", schema_copy)
    assert _check_json_schemas(strict_unregistered=True, schema_dir=schema_copy) == []

    # 1. Remove one registered stage from job_bundle.v1.0.schema.json -> must fail
    jb_path = schema_copy / "job_bundle.v1.0.schema.json"
    jb = json.loads(jb_path.read_text(encoding="utf-8"))
    jb["oneOf"][0]["properties"]["stage"]["enum"].pop()
    jb_path.write_text(json.dumps(jb), encoding="utf-8")
    errs_stage = _check_json_schemas(strict_unregistered=True, schema_dir=schema_copy)
    assert any("stage enum drift" in e for e in errs_stage), errs_stage

    # Restore job_bundle and mutate asset_recon_spec.v1.schema.json -> must fail
    shutil.copy(REPO_ROOT / "schemas" / "job_bundle.v1.0.schema.json", jb_path)
    ars_path = schema_copy / "asset_recon_spec.v1.schema.json"
    ars = json.loads(ars_path.read_text(encoding="utf-8"))
    ars["properties"]["bogus_unmapped_field"] = {"type": "string"}
    ars_path.write_text(json.dumps(ars), encoding="utf-8")
    errs_ars = _check_json_schemas(strict_unregistered=True, schema_dir=schema_copy)
    assert any("asset_recon_spec.v1.schema.json" in e for e in errs_ars), errs_ars
