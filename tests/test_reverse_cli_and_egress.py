# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit and negative contract tests for PR-M106-01 (synapse.reverse CLI/Stage/Schema/Egress)."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest
from synapse.cli import main as cli_main
from synapse.pipeline.bundle_worker import JobBundleWorker, get_registered_stages
from synapse.pipeline.manifest import BundleManifest
from synapse.reverse import (
    AI_GATEWAY_URL_ENV,
    BackendConfigError,
    ModelConfig,
    OpenAICompatibleBackend,
    create_backend,
    resolve_prompt_profile,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_neg_m106_01_reverse_cli_missing_corpus_and_host_cli_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """NEG-M106-01: Missing corpus -> Exit 20 JSON; host agent CLI provider -> Exit 10 JSON."""
    rc_missing = cli_main(
        [
            "reverse",
            "extract",
            "--corpus",
            str(tmp_path / "does_not_exist.txt"),
            "--out",
            str(tmp_path / "out"),
            "--json",
        ]
    )
    out_missing = json.loads(capsys.readouterr().out.strip())
    assert rc_missing == 20
    assert out_missing["exit_code"] == 20
    assert "agent_fix_hint" in out_missing

    corpus = tmp_path / "novel.txt"
    corpus.write_text(
        "第一章 开端\n\n主角苏辰在北境山谷醒来，发现一枚青铜罗盘。\n", encoding="utf-8"
    )
    rc_cli_prov = cli_main(
        [
            "reverse",
            "extract",
            "--corpus",
            str(corpus),
            "--out",
            str(tmp_path / "out2"),
            "--provider",
            "claude_cli",
            "--json",
        ]
    )
    out_cli_prov = json.loads(capsys.readouterr().out.strip())
    assert rc_cli_prov == 10
    assert out_cli_prov["exit_code"] == 10
    assert "agent_fix_hint" in out_cli_prov

    with pytest.raises(BackendConfigError, match="Foundary L1 AI Egress"):
        create_backend(ModelConfig(provider="codex_cli"))


def test_reverse_cli_extract_distill_schema_and_ai_gateway_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """synapse reverse extract/distill emit schema-valid JSON and honor AI Gateway env routing."""
    monkeypatch.setenv(AI_GATEWAY_URL_ENV, "https://ai-gw.dervgen.internal/v1")
    backend = OpenAICompatibleBackend(ModelConfig(provider="openai_compatible", model="gpt-5"))
    assert backend._endpoint_url() == "https://ai-gw.dervgen.internal/v1/chat/completions"

    assert resolve_prompt_profile("gemini-2.5-flash").tier == "flash"
    assert resolve_prompt_profile("gemini-4-hydrogen").tier == "flash"
    assert resolve_prompt_profile("claude-sonnet-4-6").tier == "flagship"

    corpus = tmp_path / "sample.txt"
    corpus.write_text(
        "第一章 初入城邦\n\n林风带着旧怀表走进雾港市集，与钟表匠阿泽交换了一枚银币。\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "extracted"
    rc_ext = cli_main(
        [
            "reverse",
            "extract",
            "--corpus",
            str(corpus),
            "--out",
            str(out_dir),
            "--provider",
            "offline",
            "--model",
            "gemini-4-hydrogen",
            "--json",
        ]
    )
    ext_payload = json.loads(capsys.readouterr().out.strip())
    assert rc_ext == 0
    schema = json.loads(
        (_REPO_ROOT / "schemas" / "reverse_outline.v1.schema.json").read_text(encoding="utf-8")
    )
    jsonschema.validate(instance=ext_payload, schema=schema)
    assert ext_payload["prompt_profile_tier"] == "flash"
    assert ext_payload["provenance_tier"] == "Tier-S"

    distilled_path = tmp_path / "distilled.json"
    rc_dis = cli_main(
        [
            "reverse",
            "distill",
            "--structure",
            ext_payload["artifacts"]["book_structure"],
            "--outlines",
            ext_payload["artifacts"]["chapter_outlines"],
            "--out",
            str(distilled_path),
            "--json",
        ]
    )
    dis_payload = json.loads(capsys.readouterr().out.strip())
    assert rc_dis == 0
    assert Path(dis_payload["output_path"]).is_file()

    assert "reverse_extract" in get_registered_stages()
    worker = JobBundleWorker(workspace_root=str(tmp_path))
    ws_corpus = tmp_path / "ws_sample.txt"
    ws_corpus.write_text(corpus.read_text(encoding="utf-8"), encoding="utf-8")
    res = worker.execute(
        BundleManifest(
            job_id="job-reverse-extract-01",
            stage="reverse_extract",
            inputs={"corpus": str(ws_corpus)},
            outputs={},
            params={"provider": "offline", "model": "gemini-4-hydrogen"},
        )
    )
    assert res.exit_code == 0
    assert "bundle_json" in res.output_files
