# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Real incremental ``Transfer-Encoding: chunked`` NDJSON streaming for dervgen_serving.

Replaces synchronous buffered fake streaming with a background worker thread +
``queue.Queue`` pipeline that flushes every intermediate stage progress event to the
HTTP client socket immediately as each stage completes (RFC 0129 / PLAN-0207 PR-207-07).
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections.abc import Iterator
from http import HTTPStatus
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from dervgen_serving._studio.security import CommercialLicenseViolationError
from dervgen_serving.schemas import ServingRequest, ServingResponse

if TYPE_CHECKING:
    from http.server import BaseHTTPRequestHandler

    from dervgen_serving.server import ServingEngine

__all__ = [
    "iter_job_events",
    "preflight_stream_request",
    "send_ndjson_chunked",
    "stream_job_events_sync",
]


def preflight_stream_request(
    engine: ServingEngine,
    service: str,
    payload: dict[str, Any],
) -> tuple[int, dict[str, Any]] | None:
    """Validate service existence, request schema, and commercial firewall before streaming.

    Returns ``(http_status_code, error_body)`` on failure, or ``None`` when preflight passes.
    """
    key = service.strip().lower()
    adapter = engine.adapters.get(key)
    if adapter is None:
        resp = ServingResponse(
            status="error",
            service=key,
            error_message=f"Unknown or disabled service '{key}'.",
        )
        return int(HTTPStatus.NOT_FOUND), resp.model_dump()
    try:
        req = ServingRequest(
            service=key,
            job_id=str(payload.get("job_id", "")),
            inputs=dict(payload.get("inputs", {})),
            params=dict(payload.get("params", {})),
        )
    except (TypeError, ValueError, ValidationError) as exc:
        body = ServingResponse(
            status="error",
            service=key,
            error_message=f"Invalid request payload: {exc}",
        ).model_dump()
        body["error_code"] = "ERR_INVALID_REQUEST"
        return int(HTTPStatus.BAD_REQUEST), body

    if "worker_cmd" in req.params:
        body = ServingResponse(
            status="error",
            service=key,
            error_message=(
                "ERR_UNTRUSTED_WORKER_CMD: untrusted worker_cmd in request params is forbidden."
            ),
        ).model_dump()
        body["error_code"] = "ERR_UNTRUSTED_WORKER_CMD"
        return int(HTTPStatus.BAD_REQUEST), body

    effective_params = engine._build_effective_params(req)
    try:
        adapter.assert_commercial_policy(effective_params)
    except CommercialLicenseViolationError as exc:
        body = ServingResponse(
            status="error",
            service=key,
            error_message=f"{exc} Hint: {exc.agent_fix_hint}",
        ).model_dump()
        body["error_code"] = exc.error_code
        body["exit_code"] = int(exc.exit_code)
        body["commercial_allowed"] = False
        body["agent_fix_hint"] = exc.agent_fix_hint
        return int(HTTPStatus.FORBIDDEN), body
    return None


def iter_job_events(
    engine: ServingEngine,
    service: str,
    payload: dict[str, Any],
) -> tuple[int, Iterator[dict[str, Any]]]:
    """Start background inference and return ``(initial_http_status, incremental_event_iterator)``.

    Pre-flight errors (404 unknown service, 400 invalid payload, 403 commercial firewall)
    return their exact HTTP status code immediately with ``[queued, failed]`` frames.
    Valid jobs return HTTP ``200`` and yield ``queued`` immediately, followed by every live
    intermediate stage frame pushed via ``progress_callback`` as the background worker runs,
    ending with ``completed`` or ``failed``.
    """
    t0 = time.perf_counter()
    preflight_err = preflight_stream_request(engine, service, payload)
    if preflight_err is not None:
        err_code, err_resp = preflight_err

        def _err_gen() -> Iterator[dict[str, Any]]:
            yield {
                "stage": "queued",
                "pct": 10,
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                "vram_used_gb": engine.vram_manager.used_vram_gb(),
                "preview_path": None,
            }
            yield {
                "stage": "failed",
                "pct": 100,
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                "vram_used_gb": engine.vram_manager.used_vram_gb(),
                "http_status": err_code,
                "error_code": err_resp.get("error_code", "ERR_SERVING_FAILED"),
                "error_message": err_resp.get("error_message", ""),
                "agent_fix_hint": err_resp.get("agent_fix_hint", ""),
            }

        return err_code, _err_gen()

    ev_queue: queue.Queue[tuple[str, Any]] = queue.Queue()

    def _progress_cb(stage: str, pct: int, extra: dict[str, Any] | None = None) -> None:
        frame: dict[str, Any] = {
            "stage": str(stage),
            "pct": int(pct),
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            "vram_used_gb": engine.vram_manager.used_vram_gb(),
        }
        if extra:
            frame["meta"] = extra
        ev_queue.put(("event", frame))

    def _worker() -> None:
        try:
            code, resp = engine.infer(service, payload, progress_callback=_progress_cb)
            ev_queue.put(("done", (code, resp)))
        except Exception as exc:  # pragma: no cover - defensive guard
            ev_queue.put(
                (
                    "done",
                    (
                        int(HTTPStatus.INTERNAL_SERVER_ERROR),
                        {
                            "error_code": "ERR_INTERNAL_SERVER_ERROR",
                            "error_message": str(exc),
                        },
                    ),
                )
            )

    def _stream_gen() -> Iterator[dict[str, Any]]:
        yield {
            "stage": "queued",
            "pct": 10,
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            "vram_used_gb": engine.vram_manager.used_vram_gb(),
            "preview_path": None,
        }
        worker = threading.Thread(
            target=_worker,
            name=f"dervgen-stream-{service}",
            daemon=True,
        )
        worker.start()
        while True:
            kind, item = ev_queue.get()
            if kind == "event":
                yield item
                continue
            code, resp = item
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            if code >= 400:
                yield {
                    "stage": "failed",
                    "pct": 100,
                    "elapsed_ms": elapsed_ms,
                    "vram_used_gb": engine.vram_manager.used_vram_gb(),
                    "http_status": int(code),
                    "error_code": resp.get("error_code", "ERR_SERVING_FAILED"),
                    "error_message": resp.get("error_message", ""),
                    "agent_fix_hint": resp.get("agent_fix_hint", ""),
                }
            else:
                yield {
                    "stage": "completed",
                    "pct": 100,
                    "elapsed_ms": elapsed_ms,
                    "vram_used_gb": engine.vram_manager.used_vram_gb(),
                    "outputs": resp.get("outputs", {}),
                }
            break

    return int(HTTPStatus.OK), _stream_gen()


def stream_job_events_sync(
    engine: ServingEngine,
    service: str,
    payload: dict[str, Any],
) -> tuple[int, list[dict[str, Any]]]:
    """Backward-compatible helper returning ``(status_code, collected_events)``."""
    initial_code, gen = iter_job_events(engine, service, payload)
    events = list(gen)
    if events and events[-1].get("stage") == "failed":
        final_code = int(events[-1].get("http_status", initial_code))
        return final_code, events
    return initial_code, events


def send_ndjson_chunked(
    handler: BaseHTTPRequestHandler,
    status_code: int,
    event_iter: Iterator[dict[str, Any]],
) -> None:
    """Write NDJSON frames incrementally using HTTP/1.1 ``Transfer-Encoding: chunked``."""
    handler.send_response(status_code)
    handler.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
    handler.send_header("Transfer-Encoding", "chunked")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Connection", "close")
    if hasattr(handler, "_emit_cors_headers"):
        handler._emit_cors_headers()
    handler.end_headers()
    handler.wfile.flush()
    for ev in event_iter:
        line = (json.dumps(ev, default=str) + "\n").encode("utf-8")
        chunk = f"{len(line):x}\r\n".encode("ascii") + line + b"\r\n"
        handler.wfile.write(chunk)
        handler.wfile.flush()
    handler.wfile.write(b"0\r\n\r\n")
    handler.wfile.flush()
