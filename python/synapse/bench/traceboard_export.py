"""Convert Synapse-Bench reports to OTLP JSONL (RFC 0170) or legacy Traceboard ``.tbevt``.

Provides a zero-dependency standard OTLP JSONL (``.otlp.jsonl``) exporter aligned
with RFC 0170 and ``solum/telemetry`` alongside the legacy ``aether.traceboard``
``.tbevt`` exporter, reusing identical pillar scoring (``compute_pillar_scores``)
and unified ``bench/scenario/{name}/*``, ``bench/summary/*``, ``bench/pillar/*``
tag namespaces.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from synapse.bench.report import compute_pillar_scores

if TYPE_CHECKING:
    from synapse.observability import ProbeProtocol

logger = logging.getLogger(__name__)

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _otlp_str_attr(key: str, value: str) -> dict[str, Any]:
    return {"key": key, "value": {"stringValue": value}}


def _otlp_int_attr(key: str, value: int) -> dict[str, Any]:
    return {"key": key, "value": {"intValue": str(value)}}


def _otlp_bool_attr(key: str, value: bool) -> dict[str, Any]:
    return {"key": key, "value": {"boolValue": value}}


def _otlp_gauge(
    name: str,
    value: float,
    *,
    time_unix_nano: str,
    run_id: str,
    step: int = 0,
    extra_attrs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    attrs = [
        _otlp_str_attr("run_id", run_id),
        _otlp_int_attr("step", step),
        _otlp_str_attr("tag", name),
    ]
    if extra_attrs:
        attrs.extend(extra_attrs)
    return {
        "name": name,
        "gauge": {
            "dataPoints": [
                {
                    "timeUnixNano": time_unix_nano,
                    "asDouble": float(value),
                    "attributes": attrs,
                }
            ]
        },
    }


def export_reports_to_otlp_jsonl(
    reports: list[Any],
    *,
    output_path: str | Path,
    run_name: str = "synapse-bench",
    engine: str = "synapse-bench",
    run_id: str | None = None,
    step: int = 0,
    artifact_uris: dict[str, str] | None = None,
) -> Path:
    """Export benchmark reports to a zero-dependency RFC 0170 OTLP JSONL file.

    Emits standard OTLP/JSON envelopes (``resourceMetrics``, ``resourceSpans``,
    and ``resourceLogs`` when errors or artifact URIs are present), one JSON
    object per line, directly ingestible by ``solum/telemetry`` OTLP endpoints
    or offline viewers without requiring ``aether.traceboard`` or
    ``opentelemetry-sdk``.

    Parameters
    ----------
    reports:
        Sequence of scenario run report objects.
    output_path:
        Target ``.otlp.jsonl`` / ``.jsonl`` file path, or a directory under
        which ``<run_name>.otlp.jsonl`` will be created.
    run_name:
        Logical benchmark run name.
    engine:
        ``service.name`` resource attribute value.
    run_id:
        Optional stable run identifier; defaults to a generated UUID hex.
    step:
        Monotonic evaluation step index stored on each metric data point.
    artifact_uris:
        Optional mapping of artifact tag to RFC 0169 ResourceURI (e.g. EXR/PNG
        paths or CAS URIs) emitted as structured OTLP log events.

    Returns
    -------
    Path
        Path to the written ``.otlp.jsonl`` file.
    """
    target = Path(output_path)
    if target.suffix == ".jsonl":
        target.parent.mkdir(parents=True, exist_ok=True)
        out_file = target
    else:
        target.mkdir(parents=True, exist_ok=True)
        safe_run = _SAFE_NAME_RE.sub("_", run_name).strip("._-") or "synapse-bench"
        out_file = target / f"{safe_run}.otlp.jsonl"

    resolved_run_id = run_id or uuid.uuid4().hex
    now_ns = time.time_ns()
    now_ns_str = str(now_ns)
    trace_id = uuid.uuid4().hex  # 128-bit W3C trace_id (32 lowercase hex chars)

    resource = {
        "attributes": [
            _otlp_str_attr("service.name", engine),
            _otlp_str_attr("run_id", resolved_run_id),
            _otlp_str_attr("dervgen.run_id", resolved_run_id),
            _otlp_str_attr("dervgen.run_name", run_name),
            _otlp_str_attr("dervgen.telemetry.protocol", "rfc-0170-otlp-jsonl"),
            _otlp_int_attr("dervgen.num_scenarios", len(reports)),
        ]
    }
    scope = {"name": "synapse.bench", "version": "1.0.0"}

    metrics_list: list[dict[str, Any]] = []
    spans_list: list[dict[str, Any]] = []
    log_records: list[dict[str, Any]] = []

    n_pass = 0
    n_fail = 0
    cursor_ns = now_ns

    for report in reports:
        passed = report.error is None and (
            report.gate_verdict is None or report.gate_verdict.passed
        )
        if passed:
            n_pass += 1
        else:
            n_fail += 1

        adapter_id = str(getattr(report, "adapter_id", "unknown"))
        prefix = f"bench/scenario/{report.scenario_name}"
        scenario_attrs = [
            _otlp_str_attr("scenario_name", str(report.scenario_name)),
            _otlp_str_attr("adapter_id", adapter_id),
        ]

        metrics_list.append(
            _otlp_gauge(
                f"{prefix}/passed",
                1.0 if passed else 0.0,
                time_unix_nano=now_ns_str,
                run_id=resolved_run_id,
                step=step,
                extra_attrs=scenario_attrs,
            )
        )
        metrics_list.append(
            _otlp_gauge(
                f"{prefix}/num_frames",
                float(report.num_frames),
                time_unix_nano=now_ns_str,
                run_id=resolved_run_id,
                step=step,
                extra_attrs=scenario_attrs,
            )
        )

        if report.metrics:
            for key, value in sorted(report.metrics.items()):
                if (
                    not isinstance(value, bool)
                    and isinstance(value, (int, float))
                    and math.isfinite(float(value))
                ):
                    metrics_list.append(
                        _otlp_gauge(
                            f"{prefix}/metrics/{key}",
                            float(value),
                            time_unix_nano=now_ns_str,
                            run_id=resolved_run_id,
                            step=step,
                            extra_attrs=scenario_attrs,
                        )
                    )

        duration_ns = 0
        if report.timings:
            for key, value in sorted(report.timings.items()):
                if (
                    not isinstance(value, bool)
                    and isinstance(value, (int, float))
                    and math.isfinite(float(value))
                ):
                    metrics_list.append(
                        _otlp_gauge(
                            f"{prefix}/timing/{key}",
                            float(value),
                            time_unix_nano=now_ns_str,
                            run_id=resolved_run_id,
                            step=step,
                            extra_attrs=scenario_attrs,
                        )
                    )
                    if key == "total_ms" and float(value) > 0:
                        duration_ns = int(float(value) * 1_000_000)

        span_start_ns = cursor_ns
        span_end_ns = span_start_ns + max(duration_ns, 1)
        cursor_ns = span_end_ns

        if report.error is not None:
            span_status: dict[str, Any] = {"code": 2, "message": str(report.error)}
            log_records.append(
                {
                    "timeUnixNano": now_ns_str,
                    "severityNumber": 17,
                    "severityText": "ERROR",
                    "body": {"stringValue": str(report.error)},
                    "attributes": [
                        _otlp_str_attr("run_id", resolved_run_id),
                        _otlp_str_attr("tag", f"{prefix}/error"),
                        _otlp_str_attr("scenario_name", str(report.scenario_name)),
                        _otlp_str_attr("adapter_id", adapter_id),
                    ],
                }
            )
        elif report.gate_verdict is not None and not report.gate_verdict.passed:
            span_status = {"code": 2, "message": "gate_failed"}
        else:
            span_status = {"code": 1}

        spans_list.append(
            {
                "traceId": trace_id,
                "spanId": uuid.uuid4().hex[:16],
                "name": f"bench/{report.scenario_name}",
                "kind": 1,
                "startTimeUnixNano": str(span_start_ns),
                "endTimeUnixNano": str(span_end_ns),
                "attributes": [
                    _otlp_str_attr("run_id", resolved_run_id),
                    _otlp_str_attr("scenario_name", str(report.scenario_name)),
                    _otlp_str_attr("adapter_id", adapter_id),
                    _otlp_bool_attr("passed", passed),
                    _otlp_int_attr("num_frames", int(report.num_frames)),
                ],
                "status": span_status,
            }
        )

    metrics_list.extend(
        [
            _otlp_gauge(
                "bench/summary/total_scenarios",
                float(len(reports)),
                time_unix_nano=now_ns_str,
                run_id=resolved_run_id,
                step=step,
            ),
            _otlp_gauge(
                "bench/summary/passed",
                float(n_pass),
                time_unix_nano=now_ns_str,
                run_id=resolved_run_id,
                step=step,
            ),
            _otlp_gauge(
                "bench/summary/failed",
                float(n_fail),
                time_unix_nano=now_ns_str,
                run_id=resolved_run_id,
                step=step,
            ),
            _otlp_gauge(
                "bench/summary/pass_rate",
                float(n_pass) / max(len(reports), 1),
                time_unix_nano=now_ns_str,
                run_id=resolved_run_id,
                step=step,
            ),
        ]
    )

    pillar_scores = compute_pillar_scores(reports)
    for pillar, score in sorted(pillar_scores.items()):
        metrics_list.append(
            _otlp_gauge(
                f"bench/pillar/{pillar}",
                float(score),
                time_unix_nano=now_ns_str,
                run_id=resolved_run_id,
                step=step,
            )
        )

    if artifact_uris:
        for tag, uri in sorted(artifact_uris.items()):
            uri_str = str(uri)
            log_records.append(
                {
                    "timeUnixNano": now_ns_str,
                    "severityNumber": 9,
                    "severityText": "INFO",
                    "body": {"stringValue": uri_str},
                    "attributes": [
                        _otlp_str_attr("run_id", resolved_run_id),
                        _otlp_str_attr("tag", str(tag)),
                        _otlp_str_attr("artifact.tag", str(tag)),
                        _otlp_int_attr("step", step),
                        _otlp_str_attr("artifact.uri", uri_str),
                        _otlp_str_attr("resource_uri", uri_str),
                        _otlp_str_attr("dervgen.resource_uri", uri_str),
                    ],
                }
            )

    envelopes: list[dict[str, Any]] = [
        {
            "resourceMetrics": [
                {
                    "resource": resource,
                    "scopeMetrics": [{"scope": scope, "metrics": metrics_list}],
                }
            ]
        }
    ]
    if spans_list:
        envelopes.append(
            {
                "resourceSpans": [
                    {
                        "resource": resource,
                        "scopeSpans": [{"scope": scope, "spans": spans_list}],
                    }
                ]
            }
        )
    if log_records:
        envelopes.append(
            {
                "resourceLogs": [
                    {
                        "resource": resource,
                        "scopeLogs": [{"scope": scope, "logRecords": log_records}],
                    }
                ]
            }
        )

    with out_file.open("w", encoding="utf-8") as fh:
        for envelope in envelopes:
            fh.write(
                json.dumps(envelope, separators=(",", ":"), sort_keys=False, allow_nan=False)
            )
            fh.write("\n")

    logger.info(
        "OTLP JSONL export complete: %d scenarios -> %s",
        len(reports),
        out_file,
    )
    return out_file


@dataclass
class _StageReportRecord:
    """Lightweight report adapter normalizing experiment stage dicts for OTLP JSONL export."""

    scenario_name: str
    adapter_id: str = "stage"
    metrics: dict[str, float] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    num_frames: int = 1
    gate_verdict: Any | None = None
    error: str | None = None


def export_stage_dict_to_otlp_jsonl(
    stages: dict[str, dict[str, Any]],
    *,
    output_path: str | Path,
    run_name: str = "synapse-verify",
    engine: str = "synapse",
    run_id: str | None = None,
    step: int = 0,
    artifact_uris: dict[str, str] | None = None,
) -> Path:
    """Export experiment stage dictionaries (E1-E7 CPU/Colab suites) to RFC 0170 OTLP JSONL."""
    synthetic_reports: list[_StageReportRecord] = []
    for stage_name, payload in stages.items():
        if not isinstance(payload, dict):
            continue
        metrics_map: dict[str, float] = {}
        timings_map: dict[str, float] = {}
        elapsed_sec = payload.get("elapsed_sec")
        if (
            not isinstance(elapsed_sec, bool)
            and isinstance(elapsed_sec, (int, float))
            and math.isfinite(float(elapsed_sec))
        ):
            timings_map["total_ms"] = float(elapsed_sec) * 1000.0

        num_frames = 1
        raw_frames = payload.get("num_frames")
        if not isinstance(raw_frames, bool) and isinstance(raw_frames, int) and raw_frames > 0:
            num_frames = raw_frames

        for k, v in payload.items():
            if k in ("elapsed_sec", "num_frames"):
                continue
            if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)):
                metrics_map[str(k)] = float(v)

        status_val = str(payload.get("status", "PASS")).upper()
        err_msg: str | None = None
        if status_val not in ("PASS", "OK", "COMPLETED"):
            err_msg = str(payload.get("error") or f"stage_status={status_val}")

        adapter_label = str(payload.get("execution_tier") or payload.get("mode") or "stage")
        synthetic_reports.append(
            _StageReportRecord(
                scenario_name=str(stage_name),
                adapter_id=adapter_label,
                metrics=metrics_map,
                timings=timings_map,
                num_frames=num_frames,
                error=err_msg,
            )
        )

    return export_reports_to_otlp_jsonl(
        synthetic_reports,
        output_path=output_path,
        run_name=run_name,
        engine=engine,
        run_id=run_id,
        step=step,
        artifact_uris=artifact_uris,
    )


def export_reports_to_traceboard(
    reports: list[Any],
    *,
    log_dir: str | Path,
    run_name: str = "synapse-bench",
    engine: str = "synapse-bench",
    probe: ProbeProtocol | None = None,
) -> bool:
    """Export benchmark reports to Traceboard ``.tbevt`` events.

    Creates a standalone Traceboard run with one stage per scenario when *probe*
    is *None*, or writes into an existing caller-managed *probe* without
    closing it.

    Returns
    -------
    bool
        ``True`` if export succeeded, ``False`` if ``aether-traceboard``
        is unavailable or an error occurred.
    """
    owns_probe = probe is None
    active_probe: Any = probe

    if owns_probe:
        try:
            from aether.traceboard import FileCollector, Probe
        except ImportError:
            logger.info(
                "aether.traceboard not installed; skipping Traceboard export. "
                "Install with: pip install aether-py>=0.38.0"
            )
            return False
    else:
        if active_probe is None or not active_probe.active:
            return False

    collector: Any = None
    run_opened = False
    had_error = False

    try:
        if owns_probe:
            log_path = Path(log_dir)
            log_path.mkdir(parents=True, exist_ok=True)
            active_probe = Probe()
            collector = FileCollector(log_path)
            active_probe.add_collector(collector)
            active_probe.activate()
            active_probe.begin_run(
                run_name,
                engine=engine,
                num_scenarios=str(len(reports)),
            )
            run_opened = True

        n_pass = 0
        n_fail = 0
        for report in reports:
            passed = report.error is None and (
                report.gate_verdict is None or report.gate_verdict.passed
            )
            if passed:
                n_pass += 1
            else:
                n_fail += 1

            prefix = f"bench/scenario/{report.scenario_name}"
            with active_probe.begin_stage(
                f"bench/{report.scenario_name}",
                adapter=str(getattr(report, "adapter_id", "unknown")),
            ) as stage:
                active_probe.log_scalar(f"{prefix}/passed", 1.0 if passed else 0.0)
                active_probe.log_scalar(f"{prefix}/num_frames", float(report.num_frames))

                if report.metrics:
                    for key, value in sorted(report.metrics.items()):
                        if (
                            not isinstance(value, bool)
                            and isinstance(value, (int, float))
                            and math.isfinite(float(value))
                        ):
                            active_probe.log_scalar(f"{prefix}/metrics/{key}", float(value))

                if report.timings:
                    for key, value in sorted(report.timings.items()):
                        if (
                            not isinstance(value, bool)
                            and isinstance(value, (int, float))
                            and math.isfinite(float(value))
                        ):
                            active_probe.log_scalar(f"{prefix}/timing/{key}", float(value))

                if report.error is not None:
                    active_probe.log_text(f"{prefix}/error", str(report.error))
                    stage.set_fail(str(report.error))
                elif report.gate_verdict is not None and not report.gate_verdict.passed:
                    stage.set_fail("gate_failed")
                else:
                    stage.set_pass()

        active_probe.log_scalar("bench/summary/total_scenarios", float(len(reports)))
        active_probe.log_scalar("bench/summary/passed", float(n_pass))
        active_probe.log_scalar("bench/summary/failed", float(n_fail))
        active_probe.log_scalar(
            "bench/summary/pass_rate",
            float(n_pass) / max(len(reports), 1),
        )

        pillar_scores = compute_pillar_scores(reports)
        for pillar, score in sorted(pillar_scores.items()):
            active_probe.log_scalar(f"bench/pillar/{pillar}", float(score))

        logger.info(
            "Traceboard export complete: %d scenarios",
            len(reports),
        )
        return True

    except Exception:
        had_error = True
        logger.warning("Traceboard export failed", exc_info=True)
        return False
    finally:
        if owns_probe:
            if run_opened and active_probe is not None:
                with contextlib.suppress(Exception):
                    active_probe.end_run("failed" if had_error else "finished")
            elif collector is not None:
                with contextlib.suppress(Exception):
                    collector.on_run_close()
