"""Release signoff regression tests for PR-M101-03 (synapse v8.1.0 / dervgen-serving v1.1.0)."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import dervgen_serving
import synapse
from dervgen_serving.server import _DEFAULT_SERVING_VERSION

from tools.architecture_hygiene_guard import run_hygiene_guard

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_v8_1_0_and_serving_v1_1_0_version_parity() -> None:
    """pyproject.toml, python/pyproject.toml, and runtime __version__ constants match v8.1.0 / v1.1.0."""
    root_py = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    serving_py = tomllib.loads(
        (REPO_ROOT / "python" / "pyproject.toml").read_text(encoding="utf-8")
    )

    assert root_py["project"]["version"] == "8.1.0"
    assert synapse.__version__ == "8.1.0"

    assert serving_py["project"]["version"] == "1.1.0"
    assert dervgen_serving.__version__ == "1.1.0"
    assert _DEFAULT_SERVING_VERSION == "1.1.0"
    assert any(dep == "synapse>=8.1.0" for dep in serving_py["project"]["dependencies"])


def test_v8_1_signoff_report_is_honest_and_passes_hygiene_guard() -> None:
    """data/baselines/v8_1_signoff_report.json is strict RFC-8259, honest Tier-C, and passes hygiene guard."""
    report_path = REPO_ROOT / "data" / "baselines" / "v8_1_signoff_report.json"
    assert report_path.is_file()
    data = json.loads(report_path.read_text(encoding="utf-8"))

    assert data["release_version"] == "8.1.0"
    assert data["serving_version"] == "1.1.0"
    assert data["provenance_tier"] == "Tier-C"
    assert data["is_synthetic_fixture"] is False
    assert data["readiness_level_verified"] == "L2"

    gates = data["gates_verified_pass"]
    for required_gate in (
        "ruff_check",
        "ruff_format_check",
        "mypy_strict",
        "import_dag_guard",
        "architecture_hygiene_guard",
        "wire_guard",
        "cross_repo_contracts",
        "decontam_lock",
        "doc_links",
        "uv_lock_check",
    ):
        assert gates[required_gate]["status"] == "passed"
        assert gates[required_gate]["exit_code"] == 0

    assert data["gpu_tier_g_replay"]["status"] == "pending_gpu_runtime"
    assert len(data["gpu_tier_g_replay"]["commands_to_run_on_colab_gpu"]) >= 4

    code, payload = run_hygiene_guard(repo_root=REPO_ROOT)
    assert code == 0, payload["violations"]


def test_changelog_announces_v8_1_0() -> None:
    """CHANGELOG.md records Release [8.1.0] and compare links."""
    text = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [8.1.0]" in text
    assert "[8.1.0]: https://github.com/dervgen/synapse/compare/v8.0.0...v8.1.0" in text
