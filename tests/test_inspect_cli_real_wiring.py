"""PLAN-0160 PR-160-07 tests: real HTTP wiring & NEG-106-02 fail-closed CLI tests."""

from __future__ import annotations

import argparse
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from synapse.cli._inspect import _cmd_inspect_eval
from synapse.errors import NotImplementedStageError


class _StubVllmServer:
    """Minimal real HTTP OpenAI/vLLM chat completions server returning top_logprobs."""

    def __init__(self, yes_prob: float = 0.12) -> None:
        self.yes_prob = yes_prob
        self.received_payloads: list[dict[str, Any]] = []
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                parent.received_payloads.append(payload)

                p = parent.yes_prob
                body = {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "No"},
                            "logprobs": {
                                "content": [
                                    {
                                        "token": "No",
                                        "logprob": math.log(1.0 - p),
                                        "top_logprobs": [
                                            {"token": "No", "logprob": math.log(1.0 - p)},
                                            {"token": "Yes", "logprob": math.log(p)},
                                        ],
                                    }
                                ]
                            },
                        }
                    ]
                }
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                del format, args

        self._server = HTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_port
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1/chat/completions"

    def __enter__(self) -> _StubVllmServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()


def test_cli_inspect_eval_fails_closed_without_endpoint_or_mock() -> None:
    """NEG-106-02: never silently inject MockJevTransport when --endpoint is omitted."""
    args = argparse.Namespace(
        asset_id="a1",
        asset_name="Crate",
        mock=False,
        endpoint="",
        cascade_endpoint="",
        model="visual_jev",
        api_key="",
        timeout=5.0,
        calibration_profile=None,
        critic_kind="quad",
        image_uris=["view0.png"],
    )
    with pytest.raises(NotImplementedStageError):
        _cmd_inspect_eval(args)


def test_cli_inspect_eval_real_http_endpoint_and_calibration_profile(tmp_path: Path) -> None:
    """Real HTTP --endpoint executes 13 QuadJevCritic probes with CalibrationProfileV1."""
    calib_file = tmp_path / "calib.json"
    calib_file.write_text(
        json.dumps(
            {
                "schema_version": "jev_calibration_v1",
                "model_id": "qwen2.5-vl-7b-visual_jev",
                "val_calib_sha256": "0" * 64,
                "ece_10bin": 0.028,
                "macro_auroc": 0.91,
                "probe_temperatures": {"quad_pinch_or_bowtie": 1.1},
            }
        ),
        encoding="utf-8",
    )

    with _StubVllmServer(yes_prob=0.10) as srv:
        args = argparse.Namespace(
            asset_id="a-real",
            asset_name="RealAsset",
            mock=False,
            endpoint=srv.url,
            cascade_endpoint="",
            model="visual_jev",
            api_key="test-token",
            timeout=10.0,
            calibration_profile=str(calib_file),
            critic_kind="quad",
            image_uris=["view0.png", "view1.png"],
        )
        res = _cmd_inspect_eval(args)

    assert res["transport_kind"] == "http"
    assert res["critic_kind"] == "quad"
    assert res["production_eligible"] is True
    assert res["report"]["schema_version"] == "2.1.0"
    assert len(res["report"]["probe_severities"]) == 13
    assert res["report"]["probe_temperatures"]["quad_pinch_or_bowtie"] == pytest.approx(1.1)
    assert len(srv.received_payloads) == 13
    assert srv.received_payloads[0]["model"] == "visual_jev"
    assert srv.received_payloads[0]["max_tokens"] == 1
    assert srv.received_payloads[0]["logprobs"] is True
    assert srv.received_payloads[0]["top_logprobs"] == 5


def test_cli_inspect_eval_cascade_http_and_explicit_mock_non_production() -> None:
    """Cascade --cascade-endpoint escalates gray-zone HTTP queries; --mock marks non-production."""
    with _StubVllmServer(yes_prob=0.50) as lite_srv, _StubVllmServer(yes_prob=0.05) as heavy_srv:
        args = argparse.Namespace(
            asset_id="a-casc",
            asset_name="CascAsset",
            mock=False,
            endpoint=lite_srv.url,
            cascade_endpoint=heavy_srv.url,
            cascade_model="qwen2.5-vl-72b",
            model="visual_jev",
            api_key="",
            timeout=10.0,
            calibration_profile=None,
            critic_kind="visual",
            image_uris=["view0.png"],
        )
        res = _cmd_inspect_eval(args)
        assert res["transport_kind"] == "cascade_http"
        assert res["production_eligible"] is True
        assert len(lite_srv.received_payloads) == 6
        assert len(heavy_srv.received_payloads) == 6

    mock_args = argparse.Namespace(
        asset_id="a-mock",
        asset_name="MockAsset",
        mock=True,
        endpoint="",
        cascade_endpoint="",
        model="visual_jev",
        api_key="",
        timeout=5.0,
        calibration_profile=None,
        critic_kind="visual",
        image_uris=["view0.png"],
    )
    mock_res = _cmd_inspect_eval(mock_args)
    assert mock_res["transport_kind"] == "mock"
    assert mock_res["production_eligible"] is False
